# PEBBLE

**A Geant4 + 3D optical Monte Carlo framework for thin composite scintillators.**

**PEBBLE** — **P**erovskite **E**lectron **B**eam **B**enchmark for **L**ight
**E**mission. Six letters, six words; each one names a load-bearing piece of the
simulation:

| Letter | Word | What it names here |
| --- | --- | --- |
| **P** | Perovskite | the class of composite scintillator the framework is built to evaluate |
| **E** | Electron | the single-electron beam this code models |
| **B** | Beam | the trigger telescope and beam-spot geometry reproduced from `config.json` |
| **B** | Benchmark | the reference quantities — energy-loss MPV, collection efficiency, photoelectron yield, scattering RMS — a sample is judged against |
| **L** | Light | scintillation photons traced through total internal reflection, bulk scattering and wrap reflection |
| **E** | Emission | the photoelectron yield at the SiPM aperture |

PEBBLE models a thin scintillator disc in an electron beam and answers two
separate questions about it from one configuration file:

- **How much energy does the beam leave in the disc?** A Geant4 application
  steps each primary through a trigger telescope, the disc and a downstream
  calorimeter, and writes one CSV row per event.
- **How much of the resulting light reaches the photodetector?** A vectorised
  NumPy ray tracer follows scintillation photons through the disc to a silicon
  photomultiplier aperture, including Fresnel reflection, total internal
  reflection, bulk absorption, scattering, and a reflective wrap.

A third layer re-runs the transport in **FLUKA** so that the Geant4 energy
deposition can be checked against an independent code rather than trusted on its
own.

The framework is material-agnostic: a sample is described by a composition, a
density and a set of optical parameters in `config.json`, with a generic
reference plastic and two generic composite samples shipped as a working
template.

## Architecture

```
config.json ──► run_pipeline.py ──► src/sim.cc          (Geant4 transport)
    │                 │             └─► results/raw_csv/*.csv + *.meta.json
    │                 │
    │                 ├────────────► src/optical_mc.py   (NumPy photon tracer)
    │                 │
    │                 └────────────► Moyal fit / Highland cross-check
    │                                └─► results/summary_table.md, fig1..fig4
    │
    └────────────► fluka/build_input.py ──► rfluka ──► fluka/run/<tag>/EVENTBIN
                                            └─► fluka/compare_fluka.py
                                                └─► results/fluka_crosscheck_table.csv
```

**Transport.** A single-file C++ application on `FTFP_BERT` with
`G4EmStandardPhysics_option4`, chosen for thin-slab electromagnetic accuracy. It
records energy deposition in each trigger paddle and in the disc, the primary's
entry and exit direction across the disc, and the bremsstrahlung photons created
inside it. The downstream calorimeter is represented only by the kinetic energy
entering its front face; developing a full electromagnetic shower there
dominates the runtime and adds nothing to the disc measurement, so the track is
stopped at the face.

**Optics.** Photons are traced from their production point to the detector
through Fresnel and total-internal reflection at the disc faces, absorption and
isotropic scattering in the bulk, specular reflection off the wrap, and
transmission through the coupling and window layers. A 100,000-photon sample
takes about a second per disc, which is why the optics run outside Geant4.

**Checks.** Energy-loss spectra are fitted with a Moyal distribution, whose
location parameter estimates the Landau most-probable value. The simulated
multiple-scattering angle is compared with the PDG Highland formula.

## Quick start

```bash
conda env create -f environment.yml
conda activate thin-scint

python run_pipeline.py --smoke-test    # 2,000 events, about 30 s
python run_pipeline.py                 # full statistics, about 2–3 min
python run_pipeline.py --skip-geant4   # re-plot from existing CSVs, about 3 s
```

`environment.yml` pins the headless `geant4=*=noqt*` build, so `--vis` reports
that no viewer is available; a Qt build plus `-DTHIN_SCINT_VIS=ON` at configure
time enables it. The `expat` and `zlib` entries are there because Geant4's CMake
config requires versions newer than the ones the macOS SDK ships.

## Configuring a scan

`config.json` is the only file you need to edit for a sweep. It has four blocks:

| Block | Contents |
| --- | --- |
| `project` | Run label, particle, seed, full and smoke event counts, worker count |
| `beam` | Nominal energy, energy scan, energy spread, beam spot diameter |
| `geometry` | Disc diameter, nominal thickness, thickness scan, trigger and SiPM sizes |
| `materials` | One entry per sample: transport and optical properties |
| `optical_mc` | Photon count, bounce limit, interface indices, wrap reflectivity, PDE, threshold |

A material entry describes its transport properties in one of two ways:

```jsonc
// A single known composition (Geant4 builds it from NIST when nist_material is set)
{ "id": "Reference_Plastic",
  "nist_material": "G4_PLASTIC_SC_VINYLTOLUENE",
  "composition": { "C": 10, "H": 11 }, "density_g_cm3": 1.032, "loading_wt": 0.0 }

// A two-component composite: filler loading in a matrix, rule-of-mixtures density
{ "id": "Composite_A",
  "filler": { "composition": { "Ti": 1, "O": 2 }, "density_g_cm3": 4.23 },
  "matrix": { "composition": { "C": 8, "H": 8 }, "density_g_cm3": 1.05 },
  "loading_wt": 0.25 }
```

Every entry also carries optical parameters (`rindex`, `abs_length_mm`,
`scat_length_mm`) and a light-yield estimate (`light_yield_nominal/_min/_max`)
used to translate deposited energy into photoelectrons.

`run_pipeline.py` reads `config.local.json` when it exists and falls back to
`config.json`. The local file is gitignored: use it to keep private material
definitions and their calibration out of version control while the public
template keeps the smoke test working. The shipped `config.json` therefore holds
only generic template materials — a reference plastic and two TiO₂-loaded
composites — and says nothing about any particular sample; keep your own
definitions in `config.local.json`.

## Command line

`run_pipeline.py`:

| Flag | Effect |
| --- | --- |
| `--smoke-test` | 2,000 events and a reduced photon sample for a fast check |
| `--skip-geant4` | Reuse the cached per-event CSVs, re-run optics and plots only |
| `--paper-figures` | Also write one file per figure panel to `results/paper/` (PNG and PDF), so a paper figure carries one claim |

The Geant4 executable can also be driven directly, which is useful when
debugging one configuration:

```bash
./build/thin_scint_sim --material Composite_A --loading 0.25 \
  --thickness 2.0 --diameter 25.0 --energy 3.0 --espread 0.15 \
  --beam-diam 20.0 --particle e- --events 5000 --seed 12345 --out /tmp/x.csv

# the same sample expressed as a NIST material instead of a composite
./build/thin_scint_sim --nist-material G4_PLASTIC_SC_VINYLTOLUENE --events 5000
```

`--material` is a label carried into the output metadata; the physics comes from
`--nist-material` or from `--filler-composition` / `--matrix-composition` with
`--filler-density` / `--matrix-density` and `--loading`. Compositions use
`Element:count` pairs, for example `--filler-composition Ti:1,O:2`.

## Repository layout

| Path | Contents |
| --- | --- |
| `config.json` | Generic beam, geometry, material and optical parameters |
| `src/sim.cc` | Geant4 application: geometry, stepping action, CSV output |
| `src/optical_mc.py` | Vectorised photon transport and collection efficiency |
| `run_pipeline.py` | Builds the code, runs the sweep in parallel, fits, cross-checks, plots |
| `fluka/build_input.py` | Writes FLUKA inputs from the same config |
| `fluka/run_fluka.py` | Runs `rfluka` and parses its per-event `EVENTBIN` output |
| `fluka/compare_fluka.py` | Side-by-side FLUKA vs Geant4 comparison table and figure |
| `tools/build_dataset.py` | Consolidates `results/` into a tidy, documented dataset bundle |
| `tools/build_report.py` | Builds one shareable PDF report and a headline CSV from `results/` |
| `tools/export_release.py` | Copies the headline and sample tables into `dist/<tag>/` for a release |
| `results/` | Generated figures, per-job metrics and the summary table (gitignored) |

## Consolidating the results

`python tools/build_dataset.py` reads whatever is already in `results/` and
writes a self-contained bundle to `results/dataset/`: `runs_tidy.csv` (one row
per run and metric), `events.csv` (every simulated primary, tagged with its
run), `samples.csv`, `fluka_crosscheck.csv`, plus `DATA_DICTIONARY.md`,
`RESULTS_SUMMARY.md` and a `manifest.json` carrying row counts, checksums and
provenance. It re-derives the trigger counts from the event files and refuses
to report success if they disagree with `all_metrics.csv`. Nothing is
re-simulated; no numbers are invented.

## Sharing the results

`python tools/build_report.py` reads the same files and writes
`results/<project>_report.pdf` (the name comes from `project.name` in the
config), a report with the headline table, the figures, the FLUKA cross-check
and the open gaps, plus `results/<project>_headline.csv` for anyone who wants
the table in a spreadsheet.
The PDF is the file to send; the CSVs in `results/dataset/` are the readable
backup for whoever repeats the analysis. Both outputs come from the files on
disk, so regenerate them after a run instead of editing them by hand. The
script stops with an error instead of drawing a stale page: the nominal point
must come from the config and exist in the metrics table, the photon count behind
the optical efficiency must equal `optical_mc.n_photons` in the config, and
`results/` must not be newer than the dataset build it is checked against.

## Releasing the numbers

`results/` is gitignored, so a paper must never link a path inside it: the link
would 404 for every reader. Tag the commit instead, and attach the tables to
the tag.

```bash
python tools/build_report.py
python tools/export_release.py --tag v1.0.0
```

`dist/v1.0.0/` then holds `headline.csv`, `samples.csv`, a short `README.md` and
`SHA256SUMS`. Upload those four files as release assets, or as a Zenodo record
built from the same tag, and cite the tag and its DOI in the paper. `dist/` is
gitignored like `results/`, so the bundle only ever travels as a release asset.

## FLUKA cross-check

`fluka/` re-runs the same geometry and beam in FLUKA, scores the disc and both
trigger paddles with `EVENTBIN`, and reports the trigger fraction and the
energy-loss MPV next to Geant4's values. It builds the materials from the same
config through `fluka/build_input.py`, so the two codes describe the same matter.

```bash
. fluka/env.sh                                   # macOS FLUKA toolchain fixes
conda run -n thin-scint python fluka/run_fluka.py --events 25000
conda run -n thin-scint python fluka/compare_fluka.py
```

The comparison flags MPV or mean-energy disagreement above 5%, exit-angle
disagreement above 7% and bremsstrahlung disagreement above 15%. The exit angle
and the bremsstrahlung yield come from `fluka/mgdraw.f`, a user routine that
`run_fluka.py` compiles and links for you: `EVENTBIN` gives neither, but the
routine sees every boundary crossing and every secondary at creation. See
[`fluka/README.md`](fluka/README.md) for the details, including the failure modes
worth knowing about (`rfluka` exits 0 even when FLUKA aborts).

## Scope and limits

Everything here is simulation, not measurement: it tells you whether a sample is
worth building and what size the detector needs to be.

Material parameters are literature values or estimates. Light yields are ranges
and the figures show those ranges as bands. Absorption and scattering lengths
are nominal, scattering is isotropic rather than angularly resolved, and the
optical model works at a single design wavelength of 450 nm. Electronics, timing
resolution and calibration are not simulated, and the calorimeter is a front-face
energy tally rather than a shower model.

The FLUKA side covers energy deposition and the trigger only; light collection is
checked internally (Fresnel/TIR behaviour, convergence, seed studies) rather than
by a second code.

## License

Released under the [GNU General Public License v3.0](LICENSE). Contributions are
accepted under the same license; see [CONTRIBUTING.md](CONTRIBUTING.md).
