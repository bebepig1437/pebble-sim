# AI_CONTEXT.md — working notes for this repository

> **Instructions for AI assistants:** read this file before changing code. It
> describes what each piece does and which invariants must not be broken.

## 1. What the project is

A general framework for simulating **thin composite scintillator discs** in an
electron beam:

- **Transport (Geant4).** `src/sim.cc` steps primaries through two trigger
  paddles, a six-plane silicon telescope, the device-under-test disc, a silicon
  photomultiplier and a lead-glass calorimeter. It writes one CSV row per event
  plus a `.meta.json` with the material density and radiation length Geant4
  computed.
- **Optics (NumPy).** `src/optical_mc.py` traces scintillation photons from
  production to the SiPM aperture: Fresnel and total-internal reflection, bulk
  absorption, isotropic scattering, specular wrap, coupling and window layers.
- **Orchestration.** `run_pipeline.py` builds the binary, runs the sweep in
  parallel, calls the optics, fits the energy-loss spectra, cross-checks
  scattering against the Highland formula and writes figures and a summary table.
- **Independent check (FLUKA).** `fluka/` rebuilds the same materials and
  geometry, runs `rfluka`, and compares energy deposition and trigger fraction.

## 2. Core invariants

1. **One source of truth for materials is the config.** Every material enters
   the Geant4 binary as `--nist-material` or as a filler/matrix composition with
   densities, and enters FLUKA through `fluka/build_input.py`. Neither code may
   hardcode a formulation, and the two must describe the same matter: composite
   density is always the rule-of-mixtures value
   `rho = (w/rho_f + (1-w)/rho_m)^-1`, never a transcribed number.
2. **Do not move the optics into Geant4.** `G4OpticalPhysics` is orders of
   magnitude slower and fragile across Geant4 versions. The ray tracer in
   `src/optical_mc.py` is the supported path.
3. **Generated output is not version-controlled.** `results/`, the CMake build
   tree, per-event CSVs and their metadata are gitignored.
4. **Private configurations stay local.** `run_pipeline.py` prefers
   `config.local.json` and falls back to `config.json`; the local file is
   gitignored. Never paste its contents into tracked files, docs or commit
   messages.
5. **A FLUKA run is not verified by its exit code.** `rfluka` returns 0 even
   when FLUKA aborts. `run_fluka.py` deletes stale output before launch and
   accepts a run only with exit 0, a fresh `fort.52`, and no `STOP`/`Abort called`
   in the `.err` file.

## 3. Safe-editing rules

- **`config.json`**: beam, geometry, materials, event counts and optical
  properties live here. Do not hardcode numbers in `run_pipeline.py` or
  `src/sim.cc`.
- **`src/sim.cc`**: GTFP_BERT-style physics list with
  `G4EmStandardPhysics_option4`; parameters strictly via CLI flags. Compositions
  are parsed from `Element:count` strings and scaled to integer stoichiometry,
  so fractional recipes are supported.
- **`src/optical_mc.py`**: keep it vectorised; it is the reason the optics are
  cheap. Preserve the return convention (collected photons / generated photons).
- **`run_pipeline.py`**: jobs are queued per material with `seed += 17`, so a
  job's seed depends on its position in the queue. Reproducing a single job by
  hand means using that same seed.
- **FLUKA inputs** are fixed-format: a value is written with six significant
  digits in a ten-column field. A fixed `%10.4f` silently rounds (a 0.25 MeV cut
  became 0.30 MeV). `EMFCUT ... PROD-CUT` defaults to material 3 only, so the DUT
  material must be named explicitly or the card is inert.

## 4. Verification

Always run `python run_pipeline.py --smoke-test` after a change: 2,000 events
exercises the geometry, the material builder, the optics and every figure in
about half a minute. Full statistics and the FLUKA cross-check are for final
numbers, not for iteration.
