*                                                                      *
*=== mgdraw ===========================================================*
*                                                                      *
      SUBROUTINE MGDRAW ( ICODE, MREG )
*
*     Per-event scoring for the scattering and bremsstrahlung comparison.
*
*     EVENTBIN (see build_input.py) gives energy deposition only. This
*     routine adds the two quantities it cannot give:
*
*       - the direction of the primary electron at every boundary crossing,
*         which gives the entry and exit direction at the sample disc;
*       - the bremsstrahlung photons above 1 MeV created inside a region,
*         counted at interaction time, not after transport.
*
*     Output is one line per item, keyed by the primary number so that the
*     Python side can attach it to the matching EVENTBIN event whatever
*     order FLUKA calls the entries in:
*
*         C  primary  mreg newreg  cx  cy  cz   a primary-electron crossing
*         G  primary  region count              photons > 1 MeV this event
*
*     compare_fluka.py reads the sample region number from the .out file by
*     name, so no region number is written into this routine and a change
*     in the geometry order cannot point it at the wrong region.
*
*     Three details are easy to get wrong, all checked on this install:
*
*       - LTRACK is the generation number: 1 is the primary, 2 and up are
*         secondaries. LLOUSE is a user flag and stays 0 for every track,
*         so filtering on it silently keeps secondary electrons too.
*       - The electron id is 3 (positive; the charge is in the id itself).
*       - USERDUMP WHAT(3)=3 produces no BXDRAW calls at all in this FLUKA
*         version; WHAT(3)=2 does. That is why the input asks for 2, which
*         also costs one MGDRAW call per step - the body below is empty.
*
      INCLUDE 'dblprc.inc'
      INCLUDE 'dimpar.inc'
      INCLUDE 'iounit.inc'
      INCLUDE 'caslim.inc'
      INCLUDE 'comput.inc'
      INCLUDE 'genstk.inc'
      INCLUDE 'mgddcm.inc'
      INCLUDE 'paprop.inc'
      INCLUDE 'trackr.inc'
*
      INTEGER IUNIT, IDBG, IP, NBREM
      DOUBLE PRECISION EBRMX
      LOGICAL LFOPEN
      SAVE IUNIT, LFOPEN
      DATA LFOPEN / .FALSE. /
*
*     MGDRAW is called at every step: nothing to do, and nothing may be
*     reset here.
      RETURN
*
*======================================================================*
*                                                                      *
*     Boundary-(X)crossing DRAWing                                     *
*                                                                      *
*======================================================================*
      ENTRY BXDRAW ( ICODE, MREG, NEWREG, XSCO, YSCO, ZSCO )
      IF ( ICODE .NE. 29 ) RETURN
*     Primary electron only: the deflection of the beam particle.
      IF ( JTRACK .NE. 3 .OR. LTRACK .NE. 1 ) RETURN
      IF ( NEWREG .EQ. MREG ) RETURN
      CALL MGOPEN ( LFOPEN, IUNIT )
      WRITE ( IUNIT, '(A1,I10,2I4,3F12.7)' )
     &      'C', NCASE, MREG, NEWREG, CXTRCK, CYTRCK, CZTRCK
      RETURN
*
*======================================================================*
*                                                                      *
*     Event End DRAWing: the lines are already written, nothing to add *
*                                                                      *
*======================================================================*
      ENTRY EEDRAW ( ICODE )
      RETURN
*
*======================================================================*
*                                                                      *
*     ENergy deposition DRAWing: nothing to add to EVENTBIN            *
*                                                                      *
*======================================================================*
      ENTRY ENDRAW ( ICODE, MREG, RULL, XSCO, YSCO, ZSCO )
      RETURN
*
*======================================================================*
*                                                                      *
*     SOurce particle DRAWing: nothing to add                          *
*                                                                      *
*======================================================================*
      ENTRY SODRAW
      RETURN
*
*======================================================================*
*                                                                      *
*     USer dependent DRAWing: bremsstrahlung secondaries               *
*                                                                      *
*======================================================================*
      ENTRY USDRAW ( ICODE, MREG, XSCO, YSCO, ZSCO )
*     208: bremsstrahlung secondaries from the electron module.
      IF ( ICODE .NE. 208 ) RETURN
      IF ( MREG .LT. 1 ) RETURN
*     Same 1 MeV threshold as the Geant4 stepping action.
      EBRMX = 1.0D-3
      NBREM = 0
      DO IP = 1, NP
         IF ( KPART (IP) .NE. 7 ) CYCLE
         IF ( TKI (IP) .LE. EBRMX ) CYCLE
         NBREM = NBREM + 1
      END DO
      IF ( NBREM .EQ. 0 ) RETURN
      CALL MGOPEN ( LFOPEN, IUNIT )
      WRITE ( IUNIT, '(A1,I10,I4,I4)' ) 'G', NCASE, MREG, NBREM
      RETURN
      END
*                                                                      *
*=== MGOPEN ===========================================================*
*                                                                      *
      SUBROUTINE MGOPEN ( LFOPEN, IUNIT )
*     Open the scoring file once, on the first item of the whole run.
      INCLUDE 'dblprc.inc'
      LOGICAL LFOPEN
      INTEGER IUNIT
      IF ( LFOPEN ) RETURN
      LFOPEN = .TRUE.
      IUNIT = 61
      OPEN ( UNIT = IUNIT, FILE = 'dutdraw.dat', STATUS = 'UNKNOWN',
     &       FORM = 'FORMATTED' )
      RETURN
      END
