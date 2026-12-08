# FLUKA cross-check

An independent re-run of the transport in FLUKA, to check that the Geant4 energy
deposition is a property of the physics and not of one code.

Scope: **energy deposition and the trigger only.** The optical ray tracer has no
FLUKA counterpart here — light collection is checked internally (Fresnel/TIR
behaviour, convergence, seed studies) rather than by a second code.

## Prerequisites

| What | Why |
| --- | --- |
| FLUKA 4-5.2 | the transport code |
| `gcc@13` from Homebrew (macOS) | the package ships compiled libraries; executables link locally |
| `. fluka/env.sh` | two macOS toolchain fixes, see below |
| `data/neutron/JEFF-3.3` (about 1.1 GB) | point-wise neutron data; without it `PRECISIO` aborts |

`fluka/env.sh` exists because of two failures that are easy to hit and hard to
read: FLUKA's `config.mk` only applies its gfortran flag block when `FC` is
literally `gfortran` (so a `gfortran-13` shim is created), and Homebrew's gcc
hardcodes a Command Line Tools sysroot that is not the one installed here (so
`SDKROOT` is exported). Miss either and the build fails on `-lSystem`, `-lz` or
`sys/cdefs.h`.

The neutron library is login-gated at fluka.cern (the URL redirects to
`auth.cern.ch`), so it needs a CERN account. Unpack it inside `$FLUPRO`; it lands
as `data/neutron/JEFF-3.3`. Without it the code falls back to `DEFAULTS EM-CASCA`
automatically; `--defaults PRECISIO` forces the default set and then aborts at
initialisation with `XSREAD: Point wise neutron data not found`.

## Running

```bash
. fluka/env.sh
conda run -n thin-scint python fluka/run_fluka.py --events 25000
conda run -n thin-scint python fluka/run_fluka.py --material Composite_A --thickness 3
conda run -n thin-scint python fluka/compare_fluka.py
```

Other switches: `--energy 1`, `--prod-cut 0.25`, `--defaults EM-CASCA`,
`--skip-run`.

Each configuration gets `fluka/run/<tag>/` with its input, FLUKA output and a
formatted `EVENTBIN` file per detector. Run products are gitignored.

`run_fluka.py` treats a run as failed unless it produced output **and** its
`.err` carries no `STOP`/`abort`: `rfluka` exits 0 even when FLUKA aborts, so the
exit code alone cannot be trusted. Stale output is deleted before each launch for
the same reason.

## Materials and geometry

`build_input.py` reads the same config as the Geant4 pipeline and rebuilds the
disc materials from it: a single composition plus density for a homogeneous
sample, or a filler/matrix pair for a composite, in which case the composite
density is the rule-of-mixtures value at the configured filler weight fraction.
Nothing about a formulation is written into the FLUKA sources.

Geometry, beam energy, spread and spot size come from the config too. The
detector dimensions that live only in `src/sim.cc` (paddle and telescope sizes,
SiPM thickness, beam start) are repeated as named constants at the top of
`build_input.py`, each marked with its source line.

## What is scored

`EVENTBIN` gives the energy per bin per primary, so a 1×1×1 mesh over each
detector yields one number per event: the disc, S1 and S2. The trigger is then
applied offline as `S1 > 0.05 MeV && S2 > 0.05 MeV`, matching
`EventAction::EndOfEventAction` in `src/sim.cc`.

`compare_fluka.py` recomputes both sides from the per-event files — Geant4 from
`results/raw_csv/*.csv`, FLUKA from `EVENTBIN` — and flags any MPV or mean-energy
disagreement above 5%. Run `run_pipeline.py` first so the Geant4 CSVs exist.

## What is not modelled

`EVENTBIN` gives neither a per-primary exit angle nor secondary photons, so the
scattering-angle RMS and the bremsstrahlung yield cannot be compared; the
comparison prints them as `not scored` instead of estimating them. Producing them
would need a user routine (`mgdraw.f`) in the build. The lead-glass calorimeter
is also absent from the FLUKA geometry, so any backscatter from it into the disc
is untested, as is the silicon telescope's tracking response.

## Failure modes worth knowing

- `rfluka` exits 0 on abort, and `End of FLUKA run` is printed by `rfluka` to
  stdout rather than into `.out`; on success `.err` carries no STOP marker and
  `.log` is empty.
- FLUKA is not bit-reproducible across reruns: `rfluka` persists and advances its
  seed, so a second run is a fresh sample. Geant4 is deterministic at a fixed
  seed.
- A card value is written with six significant digits into a ten-column field. A
  fixed `%10.4f` used to round a 0.25 MeV production cut to 0.30 MeV.
- `EMFCUT … PROD-CUT` applies to material 3 by default; name the DUT material
  explicitly (the generator does) or the card does nothing.
