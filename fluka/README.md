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
`--skip-run`. The user routine is rebuilt automatically when `mgdraw.f` changes;
its build products stay in `fluka/build/`, which is not tracked.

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

`fluka/mgdraw.f` is a user routine that adds the two quantities `EVENTBIN`
cannot give. `run_fluka.py` compiles it, links it into its own FLUKA executable
and passes that to `rfluka -e`, so nothing has to be built by hand:

- the direction cosines of the primary electron at every boundary crossing, so
the entry and exit direction at the disc are known from the run itself and
upstream beam divergence cancels in the difference;
- the bremsstrahlung photons above 1 MeV created in each region, counted at
interaction time with the same threshold as the Geant4 stepping action.

The routine writes `C` and `G` lines keyed by primary number; `compare_fluka.py`
attaches them to the matching `EVENTBIN` event, takes the sample region number
from the `.out` file by name rather than from a constant, and applies the same
estimators the Geant4 side uses: planar RMS over the 98% core for the angle,
triggered-event fraction for the yield.

`compare_fluka.py` recomputes both sides from the per-event files — Geant4 from
`results/raw_csv/*.csv`, FLUKA from `EVENTBIN` and the routine's output — and
flags MPV or mean-energy disagreement above 5%, exit-angle disagreement above
7% and bremsstrahlung disagreement above 15%. Run `run_pipeline.py` first so the
Geant4 CSVs exist.

## What is not modelled

The exit-angle comparison is a cross-check, not a validation. On the shipped
configuration the two codes agree within 5% for the plastic reference and differ
by 10–90% for the heavy samples: the multiple-scattering tails are where the
codes disagree, and the 98% trim is sensitive to them. Do not quote the
scattering comparison as agreement without looking at the flags first.

The lead-glass calorimeter is absent from the FLUKA geometry, so any backscatter
from it into the disc is untested, as is the silicon telescope's tracking
response.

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
- `USERDUMP` field 3 chooses which entries are called, and the manual's table
  does not match this build: the value that claims to enable `BXDRAW` (3) never
  calls it, while 2 does. The input asks for 2, which costs one empty `MGDRAW`
  call per step.
- `LTRACK` is the generation number (1 is the primary). `LLOUSE` is a user flag
  and reads 0 for every track, so filtering on it keeps secondary electrons and
  spoils the exit-angle sample.
