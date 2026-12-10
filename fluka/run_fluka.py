#!/usr/bin/env python3
"""Run the FLUKA cross-check and compare it with the Geant4 results.

Generates the inputs, runs rfluka, parses the formatted EVENTBIN files (one
number per event per detector) and prints the comparison that is the point of
the exercise: does a second, independent code reproduce the Geant4 energy-loss
spectrum and trigger fraction?

Reference values are read from results/all_metrics.csv so there is one source
of truth; run `python run_pipeline.py` first if that file is missing.

Note on failure detection: rfluka returns exit code 0 even when FLUKA aborts on
a nonsense input, so a run is only accepted when it produced output AND its
.err file carries no STOP/abort. Stale outputs are deleted before each launch,
otherwise a failed rerun would silently re-analyse the previous numbers.

Usage:
    python fluka/run_fluka.py --events 5000
    python fluka/run_fluka.py --events 500 --material Reference_Plastic
    python fluka/run_fluka.py --skip-run --thickness 3
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import build_input as bi

ROOT = Path(__file__).resolve().parent.parent
FLUKA_DIR = Path(__file__).resolve().parent
RUN_DIR = ROOT / "fluka" / "run"
GEANT4_CSV = ROOT / "results" / "all_metrics.csv"
RUN_TIMEOUT_S = 6 * 3600          # a wedged job must not block the pool forever
MGDRAW_SRC = FLUKA_DIR / "mgdraw.f"
MGDRAW_BUILD = FLUKA_DIR / "build" / "mgdraw"
MGDRAW_UNIT_FILE = "dutdraw.dat"   # name mgdraw.f opens, rfluka renames it

sys.path.insert(0, str(ROOT))      # for the shared Moyal fitter

ABORT_MARKERS = ("STOP", "Abort called")


def clear_outputs(directory, tag):
    """Remove this run's previous outputs so a failure cannot look like success."""
    for pattern in (f"{tag}001_fort.*", f"{tag}001.err", f"{tag}001.log",
                    f"{tag}001.out", f"ran{tag}001",
                    f"{tag}001_{MGDRAW_UNIT_FILE}"):
        for stale in directory.glob(pattern):
            stale.unlink()


def build_mgdraw(force=False):
    """Compile fluka/mgdraw.f and link it into a FLUKA executable.

    Returns the executable path, or None when the build tools are not set up.
    The executable carries the user routine that scores the exit angle and the
    bremsstrahlung yield; rfluka is pointed at it with -e.

    FLUKA's own libfluka.a already contains a dummy mgdraw object, so the new
    object replaces that member in a private copy of the archive instead of
    being linked beside it, which would be a duplicate symbol.
    """
    exe = MGDRAW_BUILD / "fluka_mgdraw"
    if exe.exists() and not force and exe.stat().st_mtime >= MGDRAW_SRC.stat().st_mtime:
        return exe
    if shutil.which("fff") is None or shutil.which("lfluka") is None:
        return None
    fluka_pro = os.environ.get("FLUPRO")
    if not fluka_pro:
        return None
    MGDRAW_BUILD.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MGDRAW_SRC, MGDRAW_BUILD / "mgdraw.f")
    steps = [
        ["fff", "mgdraw.f"],
    ]
    for cmd in steps:
        proc = subprocess.run(cmd, cwd=MGDRAW_BUILD, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed:\n{proc.stdout}{proc.stderr}")
    library = Path(fluka_pro) / "lib" / "libfluka.a"
    shutil.copy2(library, MGDRAW_BUILD / "libfluka.a")
    subprocess.run(["ar", "r", "libfluka.a", "mgdraw.o"], cwd=MGDRAW_BUILD, check=True)
    proc = subprocess.run(["lfluka", f"-L{MGDRAW_BUILD}", "-o", str(exe), "-m", "fluka",
                           "mgdraw.o"], cwd=MGDRAW_BUILD, capture_output=True, text=True)
    if proc.returncode != 0 or not exe.exists():
        raise SystemExit(f"lfluka failed:\n{proc.stdout}{proc.stderr}")
    return exe


def run_one(job):
    """Run one rfluka job. Returns (tag, ok, message)."""
    tag, path, exe = job
    directory = path.parent
    clear_outputs(directory, tag)
    command = ["rfluka"]
    if exe is not None:
        command += ["-e", str(exe)]
    command += ["-M", "1", path.name]
    try:
        proc = subprocess.run(command, cwd=directory,
                              capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return tag, False, f"rfluka timed out after {RUN_TIMEOUT_S} s"

    if proc.returncode != 0:
        return tag, False, f"rfluka exited with {proc.returncode}"
    if not (directory / f"{tag}001_fort.52").exists():
        return tag, False, "no EVENTBIN output was produced"

    err = directory / f"{tag}001.err"
    text = err.read_text(errors="replace") if err.exists() else ""
    if any(marker in text for marker in ABORT_MARKERS):
        first = text.strip().splitlines()[0] if text.strip() else "FLUKA aborted"
        return tag, False, first[:300]
    return tag, True, ""


EVENT_RE = re.compile(r"Event #:\s*(\d+)")
NUMBER_RE = re.compile(r"[-+]?\d\.\d+E[-+]\d+")


def parse_eventbin(path):
    """Read a formatted EVENTBIN file: one energy per event (GeV).

    Each event block is a header line 'Binning n: .., Event #: N, ..' followed
    by the matrix, one line per y-row. With a 1x1x1 mesh the matrix is a single
    number, so the parser pairs each header with the value that follows it.
    """
    values, pending = [], False
    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if EVENT_RE.search(line):
                pending = True
                continue
            if pending:
                match = NUMBER_RE.search(line)
                if match:
                    values.append(float(match.group()))
                    pending = False
    return np.array(values)


REGION_RE = re.compile(r"Region n\.\s+(\d+)\s+(\S+)")


def region_numbers(out_path):
    """{region name: region number} from the table FLUKA prints in its .out.

    Keeps the sample region a property of the geometry that actually ran, not a
    constant in the scoring code or in this file.
    """
    found = {}
    if not out_path.exists():
        return found
    for line in out_path.read_text(errors="replace").splitlines():
        match = REGION_RE.search(line)
        if match:
            found.setdefault(match.group(2), int(match.group(1)))
    return found


def parse_mgdraw(path, dut_region, n_events):
    """Per-event scoring from fluka/mgdraw.f, in EVENTBIN event order.

    'C' lines hold a primary-electron boundary crossing ('C primary mreg
    newreg cx cy cz'), 'G' lines hold the number of photons above 1 MeV
    created in a region in that event. The direction values are cosines, so
    the angle is taken with atan2 exactly as the Geant4 CSV stores it. Which
    region is the sample comes from the .out file, never a constant here.
    """
    theta_x = np.full(n_events, np.nan)
    theta_y = np.full(n_events, np.nan)
    brem = np.zeros(n_events, dtype=int)
    try:
        text = path.read_text(errors="replace")
    except OSError:
        raise SystemExit(f"no per-event scoring file at {path}; rerun fluka/run_fluka.py "
                         "so the user routine produces it")
    if dut_region is None:
        raise SystemExit("cannot find regDUT in the FLUKA .out region table")
    crossings, counts = {}, {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 7 and parts[0] == "C":
            crossings.setdefault(int(parts[1]), []).append(
                (int(parts[2]), int(parts[3]), *(float(v) for v in parts[4:7])))
        elif len(parts) == 4 and parts[0] == "G" and int(parts[2]) == dut_region:
            counts[int(parts[1])] = counts.get(int(parts[1]), 0) + int(parts[3])
    for event, seen in crossings.items():
        if not 1 <= event <= n_events:
            continue
        entry = next((c for c in seen if c[1] == dut_region), None)
        exit_ = next((c for c in reversed(seen) if c[0] == dut_region), None)
        if entry is not None and exit_ is not None:
            i = event - 1
            # tuple layout: (mreg, newreg, cx, cy, cz)
            theta_x[i] = (np.arctan2(exit_[2], exit_[4]) - np.arctan2(entry[2], entry[4])) * 1e3
            theta_y[i] = (np.arctan2(exit_[3], exit_[4]) - np.arctan2(entry[3], entry[4])) * 1e3
    for event, count in counts.items():
        if 1 <= event <= n_events:
            brem[event - 1] = count
    return {
        "n": n_events,
        "theta_x": theta_x,
        "theta_y": theta_y,
        "brem": brem,
        "entered": np.isfinite(theta_x),
    }


def core_rms(theta_x, theta_y):
    """Planar RMS over the 98% core, the same estimator run_pipeline uses."""
    core_x = theta_x[np.abs(theta_x) < np.percentile(np.abs(theta_x), 98.0)]
    core_y = theta_y[np.abs(theta_y) < np.percentile(np.abs(theta_y), 98.0)]
    return float(np.sqrt(0.5 * (np.mean(core_x ** 2) + np.mean(core_y ** 2))))


def moyal_mpv(edep):
    """Moyal location parameter, from the pipeline's own fitter.

    Imported rather than reimplemented so that "same estimator as Geant4" is a
    fact about the code rather than a comment: both sides now use
    run_pipeline.fit_moyal_mpv, including its 0.01 MeV floor and 98.5% trim.
    """
    if len(edep[edep > 0.01]) < 100:
        return float("nan")
    from run_pipeline import fit_moyal_mpv
    loc, _scale, _err = fit_moyal_mpv(edep)
    return float(loc)


def analyse(tag, directory, expected_events=None):
    """Per-event arrays -> the numbers the cross-check compares."""
    paths = [directory / f"{tag}001_fort.{unit}" for unit in (52, 53, 54)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing FLUKA output for {tag}: {', '.join(missing)}")
    dut, s1, s2 = (parse_eventbin(p) for p in paths)

    if not len(dut) == len(s1) == len(s2):
        raise SystemExit(
            f"inconsistent event counts for {tag}: {len(dut)}/{len(s1)}/{len(s2)}")
    # A parser drop or a truncated file would otherwise halve the statistics silently.
    if expected_events is not None and len(dut) != expected_events:
        raise SystemExit(f"{tag}: FLUKA output holds {len(dut)} events, "
                         f"the input asked for {expected_events}")

    dut, s1, s2 = dut * 1e3, s1 * 1e3, s2 * 1e3             # GeV -> MeV
    triggered = (s1 > 0.05) & (s2 > 0.05)

    # Exit angle and bremsstrahlung yield come from the user routine.
    regions = region_numbers(directory / f"{tag}001.out")
    mg = parse_mgdraw(directory / f"{tag}001_{MGDRAW_UNIT_FILE}", regions.get("regDUT"),
                      len(dut))
    core = triggered & mg["entered"]
    theta = core_rms(mg["theta_x"][core], mg["theta_y"][core]) if core.sum() > 100 else float("nan")
    brem = 100.0 * float(np.mean(mg["brem"][triggered] > 0)) if triggered.sum() else float("nan")
    return {
        "n": int(len(dut)),
        "trigger_pct": 100.0 * float(triggered.mean()),
        "mpv_all": moyal_mpv(dut),
        "mpv_trig": moyal_mpv(dut[triggered]) if triggered.sum() > 100 else float("nan"),
        "theta_rms_mrad": theta,
        "brem_rate_pct": brem,
        "n_angle": int(core.sum()),
    }


def input_provenance(path):
    """Read back DEFAULTS, primaries, the cut and the seed from the input that ran.

    Everything the report prints has to come from here rather than from this
    invocation's arguments: with --skip-run the two are different files.
    """
    if not path.exists():
        raise SystemExit(f"no input file at {path}")
    defaults, events, cut_mev, seed = None, None, None, None
    for line in path.read_text().splitlines():
        if line.startswith("DEFAULTS"):
            defaults = line[70:].strip()
        elif line.startswith("START"):
            try:
                events = int(float(line[10:20]))
            except ValueError as exc:
                raise SystemExit(f"cannot read START from {path}") from exc
        elif line.startswith("EMFCUT"):
            cut_mev = abs(float(line[10:20])) * 1e3      # GeV -> MeV
        elif line.startswith("RANDOMIZ"):
            # WHAT(1) is the seed-file unit; the seed is WHAT(2). One field
            # means the seed sits in the wrong place and was never used.
            fields = line[10:].split()
            if len(fields) > 1:
                try:
                    seed = int(float(fields[1]))
                except ValueError:
                    seed = None
    if events is None:
        raise SystemExit(f"no START card in {path}")
    return defaults, events, cut_mev, seed


def geant4_reference(thickness, energy):
    """Geant4 MPV per material for this configuration, from the pipeline CSV."""
    if not GEANT4_CSV.exists():
        return {}
    frame = pd.read_csv(GEANT4_CSV)
    match = frame[np.isclose(frame["thickness_mm"], thickness)
                  & np.isclose(frame["energy_GeV"], energy)]
    return dict(zip(match["mat_id"], match["mpv_MeV"]))


def geant4_scatter_reference(thickness, energy):
    """Geant4 (theta_rms, brem_rate) per material for this configuration."""
    if not GEANT4_CSV.exists():
        return {}
    frame = pd.read_csv(GEANT4_CSV)
    match = frame[np.isclose(frame["thickness_mm"], thickness)
                  & np.isclose(frame["energy_GeV"], energy)]
    return {r["mat_id"]: (r["rms_scatter_mrad"], r["brem_rate_pct"])
            for _, r in match.iterrows()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", type=int, default=5000)
    parser.add_argument("--material", action="append", default=None)
    parser.add_argument("--thickness", type=float, default=None)
    parser.add_argument("--energy", type=float, default=None)
    parser.add_argument("--prod-cut", type=float, default=None,
                        help="electron/photon production cut [MeV] applied to the DUT material")
    parser.add_argument("--defaults", default=None,
                        help="physics default set (PRECISIO, EM-CASCA); default: PRECISIO if the "
                             "JEFF-3.3 neutron library is installed, else EM-CASCA")
    parser.add_argument("--skip-run", action="store_true",
                        help="reuse the existing FLUKA output and its input files")
    args = parser.parse_args()

    from run_pipeline import load_config

    cfg, config_path = load_config()
    print(f"Configuration: {config_path.name}")
    thickness = args.thickness if args.thickness is not None else cfg["geometry"]["nominal_thickness_mm"]
    energy = args.energy if args.energy is not None else cfg["beam"]["nominal_energy_GeV"]
    materials = [m for m in cfg["materials"] if not args.material or m["id"] in args.material]
    if not materials:
        known = ", ".join(m["id"] for m in cfg["materials"])
        raise SystemExit(f"no material matched {args.material}; known: {known}")

    if not args.skip_run and shutil.which("rfluka") is None:
        raise SystemExit("rfluka is not on PATH; run '. fluka/env.sh' first")

    exe = None
    if not args.skip_run:
        exe = build_mgdraw()
        if exe is None:
            raise SystemExit("cannot build fluka/mgdraw.f: run '. fluka/env.sh' first "
                             "so fff, lfluka and FLUPRO are set")
        print(f"user routine: {exe.relative_to(ROOT)}")

    jobs, inputs = [], []
    for i, mat in enumerate(materials):
        tag = bi.tag_for(mat, thickness, energy)
        if args.skip_run:
            path = RUN_DIR / tag / f"{tag}.inp"
        else:
            path = bi.write_input(cfg, mat, thickness, energy, args.events,
                                  cfg["project"]["seed"] + 17 * i, args.prod_cut,
                                  args.defaults)
        jobs.append((tag, path, exe))
        inputs.append(path)

    if args.skip_run:
        absent = [p.name for p in inputs if not p.exists()]
        if absent:
            raise SystemExit(f"--skip-run but no input found for: {', '.join(absent)}")
    else:
        workers = min(len(jobs), cfg["project"]["max_workers"])
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_one, jobs))
        for tag, ok, message in results:
            print(f"  {'ok  ' if ok else 'FAIL'} {tag}" + ("" if ok else f"\n{message}"))
        failed = [tag for tag, ok, _ in results if not ok]
        if failed:
            raise SystemExit(f"{len(failed)} FLUKA run(s) failed: {', '.join(failed)}")

    # Report what actually produced the data, not what was asked for now.
    defaults, events_in_input, cut_in_input, seed_in_input = input_provenance(inputs[0])
    print()
    print(f"{thickness:g} mm disc, {energy:g} GeV electrons")
    print(f"DEFAULTS: {defaults or 'unknown'}")
    if not args.skip_run:
        print(f"neutron library: {bi.neutron_library() or 'not installed'}")
    if events_in_input is not None:
        print(f"primaries per material: {events_in_input}")
        if not args.skip_run and events_in_input != args.events:
            print(f"  note: you passed --events {args.events}; the input says {events_in_input}")
    if cut_in_input is not None:
        print(f"production cut: {cut_in_input:g} MeV on the DUT material")
    if seed_in_input is None:
        print("random seed: none in RANDOMIZ WHAT(2); this input used FLUKA's "
              "default sequence and cannot be reproduced")
    else:
        print(f"random seed: {seed_in_input}")
    if args.skip_run:
        print("(--skip-run: existing output reused, nothing regenerated)")
        if args.defaults and args.defaults.upper() != defaults:
            print(f"  note: --defaults {args.defaults.upper()} ignored; "
                  f"the existing input uses {defaults}")
        if args.prod_cut is not None and cut_in_input != args.prod_cut:
            print(f"  note: --prod-cut {args.prod_cut:g} MeV ignored; the existing "
                  f"input uses {cut_in_input if cut_in_input is not None else 'no cut'}")

    reference = geant4_reference(thickness, energy)
    scatter_ref = geant4_scatter_reference(thickness, energy)
    print(f"{'material':<22}{'N':>6}{'trig%':>8}{'MPV all':>10}{'MPV trig':>10}"
          f"{'Geant4':>9}{'delta%':>9}")
    rows = {}
    for mat in materials:
        tag = bi.tag_for(mat, thickness, energy)
        result = analyse(tag, RUN_DIR / tag, events_in_input)
        rows[mat["id"]] = result
        ref = reference.get(mat["id"], float("nan"))
        delta = 100.0 * (result["mpv_trig"] - ref) / ref if np.isfinite(ref) else float("nan")
        mpv = f"{result['mpv_trig']:.3f}" if np.isfinite(result["mpv_trig"]) else "n/a"
        delta_txt = f"{delta:.1f}" if np.isfinite(delta) else "n/a"
        ref_txt = f"{ref:.3f}" if np.isfinite(ref) else "n/a"
        print(f"{mat['id']:<22}{result['n']:>6}{result['trigger_pct']:>8.1f}"
              f"{result['mpv_all']:>10.3f}{mpv:>10}{ref_txt:>9}{delta_txt:>9}")

    # The two metrics the user routine adds, against the same Geant4 numbers.
    print()
    print(f"{'material':<22}{'theta G4':>10}{'theta FL':>9}{'dtheta%':>9}"
          f"{'brem G4%':>10}{'brem FL%':>10}{'dbrem%':>9}")
    for mat in materials:
        result = rows[mat["id"]]
        th4, br4 = scatter_ref.get(mat["id"], (float("nan"), float("nan")))
        thf, brf = result["theta_rms_mrad"], result["brem_rate_pct"]
        dth = 100.0 * (thf - th4) / th4 if np.isfinite(thf) and np.isfinite(th4) else float("nan")
        dbr = brf - br4 if np.isfinite(brf) and np.isfinite(br4) else float("nan")
        print(f"{mat['id']:<22}{th4:>10.3f}{thf:>9.3f}{dth:>7.1f}  "
              f"{br4:>10.2f}{brf:>10.2f}{dbr:>7.2f}")
    print("  theta: 98% core planar RMS over triggered events with an entry and an exit"
          " crossing; brem: % of triggered events with a >1 MeV photon from the sample,"
          " difference in percentage points")

    out = RUN_DIR / "fluka_comparison.json"
    out.write_text(json.dumps({"thickness_mm": thickness, "energy_GeV": energy,
                               "events": events_in_input, "defaults": defaults,
                               "prod_cut_MeV": cut_in_input,
                               "user_routine": str(exe.relative_to(ROOT)) if exe else None,
                               "results": rows}, indent=2, default=str))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
