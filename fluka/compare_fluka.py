#!/usr/bin/env python3
"""Side-by-side FLUKA vs Geant4 cross-check, read from the files on disk.

Sources, both required to exist:
  Geant4  results/raw_csv/<tag>.csv          (+ <tag>.csv.meta.json)
  FLUKA   fluka/run/<tag>/<tag>001_fort.{52,53,54}

No physics number is written into this file: the Geant4 side is recomputed from
the per-event CSV, the FLUKA side from the per-event EVENTBIN files, and the
only constants here are the discrepancy thresholds to flag and the nominal
configuration to look at.

Energy deposition, the trigger, the exit angle and the bremsstrahlung yield all
come from the files on disk. The angle and the yield come from `mgdraw.f`, the
user routine that `run_fluka.py` compiles and links; without it the last two
columns cannot be filled, and this script says so instead of guessing.

Usage:
    python fluka/compare_fluka.py
    python fluka/compare_fluka.py --thickness 2 --energy 3
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FLUKA_DIR = Path(__file__).resolve().parent
ROOT = FLUKA_DIR.parent
sys.path.insert(0, str(FLUKA_DIR))     # build_input / run_fluka live here
sys.path.insert(0, str(ROOT))          # run_pipeline holds the shared fitter

import build_input as bi               # fluka_name: one naming source
import run_fluka                       # parse_eventbin, moyal_mpv  (reused, not copied)
from run_pipeline import fit_moyal_mpv, load_config  # same estimator and config

LIMITS = {"mpv_pct": 5.0, "mean_pct": 5.0, "theta_pct": 7.0, "brem_pct": 15.0}


def tag_for(mat_id, thickness, energy):
    return f"{mat_id}_t{thickness:.1f}mm_E{energy:.1f}GeV"


def geant4_metrics(csv_path, meta_path):
    """Recompute the Geant4 metrics from the per-event CSV alone.

    Mirrors run_pipeline.collect_metrics exactly: Moyal fit on the triggered
    DUT spectrum, planar RMS over the 98% core, brems rate from brem_photons.
    """
    frame = pd.read_csv(csv_path)
    meta = json.loads(meta_path.read_text())
    trig = frame.query("triggered == 1")

    mpv, _scale, mpv_err = fit_moyal_mpv(trig["edep_DUT_MeV"].to_numpy())

    sx = trig["scatter_x_mrad"].to_numpy()
    sy = trig["scatter_y_mrad"].to_numpy()
    core_x = sx[np.abs(sx) < np.percentile(np.abs(sx), 98.0)]
    core_y = sy[np.abs(sy) < np.percentile(np.abs(sy), 98.0)]

    return {
        "n": int(len(frame)),
        "n_triggered": int(len(trig)),
        "trigger_pct": 100.0 * len(trig) / len(frame),
        "mpv_MeV": mpv,
        "mpv_err_MeV": mpv_err,
        "mean_edep_MeV": float(frame["edep_DUT_MeV"].mean()),
        "theta_rms_mrad": float(np.sqrt(0.5 * (np.mean(core_x ** 2) + np.mean(core_y ** 2)))),
        "brem_rate_pct": float(100.0 * np.mean(trig["brem_photons"] > 0)),
        "density_g_cm3": meta["density_g_cm3"],
    }


def fluka_metrics(directory, tag):
    """Per-event arrays from FLUKA's EVENTBIN files -> the same metrics."""
    if not directory.is_dir():
        raise SystemExit(f"no FLUKA output directory at {directory}; run fluka/run_fluka.py first")
    paths = [directory / f"{tag}001_fort.{unit}" for unit in (52, 53, 54)]
    missing = [p.name for p in paths if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise SystemExit(f"missing or empty FLUKA output for {tag}: {', '.join(missing)}")

    dut, s1, s2 = (run_fluka.parse_eventbin(p) * 1e3 for p in paths)   # GeV -> MeV
    if not len(dut) == len(s1) == len(s2):
        raise SystemExit(f"inconsistent event counts for {tag}: {len(dut)}/{len(s1)}/{len(s2)}")
    triggered = (s1 > 0.05) & (s2 > 0.05)

    # Exit angle and bremsstrahlung yield come from the user routine, in the
    # same per-event form as the Geant4 CSV, so the same estimators apply.
    regions = run_fluka.region_numbers(directory / f"{tag}001.out")
    mg = run_fluka.parse_mgdraw(directory / f"{tag}001_{run_fluka.MGDRAW_UNIT_FILE}",
                                regions.get("regDUT"), len(dut))
    core = triggered & mg["entered"]
    theta = (run_fluka.core_rms(mg["theta_x"][core], mg["theta_y"][core])
             if core.sum() > 100 else None)
    brem = 100.0 * float(np.mean(mg["brem"][triggered] > 0)) if triggered.sum() else None

    return {
        "n": int(len(dut)),
        "n_triggered": int(triggered.sum()),
        "trigger_pct": 100.0 * float(triggered.mean()),
        "mpv_MeV": run_fluka.moyal_mpv(dut[triggered]),
        "mean_edep_MeV": float(dut.mean()),
        "theta_rms_mrad": theta,
        "brem_rate_pct": brem,
        "n_angle": int(core.sum()),
        "dut": dut, "s1": s1, "s2": s2,
    }


MATERIAL_RE = re.compile(
    r"MATERIAL\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+"
    r"([-\d.E+]+)\s+([-\d.E+]+)\s+(\S+)")


def printed_densities(out_path, names):
    """Densities as FLUKA echoes the MATERIAL cards into its .out file."""
    found = {}
    for line in out_path.read_text(errors="replace").splitlines():
        match = MATERIAL_RE.search(line)
        if match and match.group(7) in names:
            # field 1 is Z for elements, 0 for compounds; field 3 is the density
            found[match.group(7)] = float(match.group(3))
    return found


def input_densities(inp_path, names):
    """Densities exactly as written in the .inp (six significant digits)."""
    found = {}
    for line in inp_path.read_text().splitlines():
        if line.startswith("MATERIAL") and len(line) > 70:
            name = line[70:].strip()
            if name in names:
                found[name] = float(line[30:40])   # third 10-column field = density
    return found


def pct(a, b):
    if a is None or b is None or b == 0 or not np.isfinite(a) or not np.isfinite(b):
        return None
    return 100.0 * (a - b) / b


def fmt(value, spec="{:.3f}"):
    return spec.format(value) if value is not None and np.isfinite(value) else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--thickness", type=float, default=2.0)
    parser.add_argument("--energy", type=float, default=3.0)
    args = parser.parse_args()

    cfg, _config_path = load_config()
    mats = {m["id"]: m for m in cfg["materials"]}
    order = [m["id"] for m in cfg["materials"]]

    # A run whose RANDOMIZ card has no WHAT(2) used FLUKA's default sequence and
    # cannot be reproduced from its own input, so the comparison would not be a
    # check anyone can repeat. Every material is checked, not just the first.
    expected = {}
    for mat_id in order:
        tag = tag_for(mat_id, args.thickness, args.energy)
        _defs, _events, _cut, seed_used = run_fluka.input_provenance(
            FLUKA_DIR / "run" / tag / f"{tag}.inp")
        expected[mat_id] = _events
        if not seed_used:
            raise SystemExit(
                f"RANDOMIZ in {tag}.inp has no seed in WHAT(2); that run used "
                "FLUKA's default sequence. Re-run fluka/run_fluka.py, which now writes "
                "WHAT(1)=1.0 and WHAT(2)=the seed.")

    rows, raw = [], {}
    for mat_id in order:
        tag = tag_for(mat_id, args.thickness, args.energy)
        g4_csv = ROOT / "results" / "raw_csv" / f"{tag}.csv"
        g4_meta = ROOT / "results" / "raw_csv" / f"{tag}.csv.meta.json"
        if not g4_csv.exists():
            raise SystemExit(f"missing Geant4 CSV {g4_csv}")
        g4 = geant4_metrics(g4_csv, g4_meta)
        fl = fluka_metrics(FLUKA_DIR / "run" / tag, tag)
        raw[mat_id] = (g4_csv, FLUKA_DIR / "run" / tag / f"{tag}001_fort.52",
                       fl["dut"], g4)
        rows.append({
            "material": mat_id,
            "fluka_name": bi.fluka_name(mats[mat_id]),
            "thickness_mm": args.thickness, "energy_GeV": args.energy,
            "n_geant4": g4["n"], "n_fluka": fl["n"],
            "trig_geant4_pct": g4["trigger_pct"], "trig_fluka_pct": fl["trigger_pct"],
            "mpv_geant4_MeV": g4["mpv_MeV"], "mpv_fluka_MeV": fl["mpv_MeV"],
            "mpv_err_geant4_MeV": g4["mpv_err_MeV"],
            "delta_mpv_pct": pct(fl["mpv_MeV"], g4["mpv_MeV"]),
            "mean_geant4_MeV": g4["mean_edep_MeV"], "mean_fluka_MeV": fl["mean_edep_MeV"],
            "delta_mean_pct": pct(fl["mean_edep_MeV"], g4["mean_edep_MeV"]),
            "theta_rms_geant4_mrad": g4["theta_rms_mrad"],
            "theta_rms_fluka_mrad": fl["theta_rms_mrad"],
            "delta_theta_pct": pct(fl["theta_rms_mrad"], g4["theta_rms_mrad"]),
            "brem_geant4_pct": g4["brem_rate_pct"], "brem_fluka_pct": fl["brem_rate_pct"],
            "delta_brem_pct": pct(fl["brem_rate_pct"], g4["brem_rate_pct"]),
            "n_angle_fluka": fl["n_angle"],
            "density_geant4_g_cm3": g4["density_g_cm3"],
        })

    table = pd.DataFrame(rows)

    print(f"{args.thickness:g} mm disc, {args.energy:g} GeV electrons, "
          f"{int(table['n_geant4'].iloc[0])} primaries per material")
    print()
    print(f"{'material':<20}{'trig% G4':>9}{'trig% FL':>9}{'MPV G4':>9}{'MPV FL':>9}"
          f"{'dMPV%':>8}{'mean G4':>9}{'mean FL':>9}{'dmean%':>8}")
    for row in rows:
        print(f"{row['material']:<20}{row['trig_geant4_pct']:>9.2f}{row['trig_fluka_pct']:>9.2f}"
              f"{row['mpv_geant4_MeV']:>9.3f}{row['mpv_fluka_MeV']:>9.3f}"
              f"{row['delta_mpv_pct']:>8.1f}{row['mean_geant4_MeV']:>9.4f}"
              f"{row['mean_fluka_MeV']:>9.4f}{row['delta_mean_pct']:>8.1f}")

    print()
    print(f"{'material':<20}{'theta G4':>10}{'theta FL':>10}{'dtheta%':>9}"
          f"{'brem G4%':>10}{'brem FL%':>10}{'dbrem%':>9}")
    for row in rows:
        print(f"{row['material']:<20}{row['theta_rms_geant4_mrad']:>10.3f}"
              f"{fmt(row['theta_rms_fluka_mrad']):>10}{fmt(row['delta_theta_pct'], '{:+.1f}'):>9}"
              f"{row['brem_geant4_pct']:>10.2f}{fmt(row['brem_fluka_pct'], '{:.2f}'):>10}"
              f"{fmt(row['delta_brem_pct'], '{:+.1f}'):>9}")
    print("  theta: 98% core planar RMS over triggered events with both crossings;"
          " brem: triggered-event fraction with a >1 MeV photon from the sample")

    flags = []
    for row in rows:
        for key, label, limit in (("delta_mpv_pct", "MPV", LIMITS["mpv_pct"]),
                                  ("delta_mean_pct", "mean edep", LIMITS["mean_pct"])):
            value = row[key]
            if value is not None and abs(value) > limit:
                flags.append(f"FLAG  {row['material']}: {label} {value:+.1f}% "
                             f"(threshold {limit:g}%)")
    for row in rows:
        for key, label, limit in (("delta_theta_pct", "theta_RMS", LIMITS["theta_pct"]),
                                  ("delta_brem_pct", "brem yield", LIMITS["brem_pct"])):
            value = row[key]
            if value is not None and abs(value) > limit:
                flags.append(f"FLAG  {row['material']}: {label} {value:+.1f}% "
                             f"(threshold {limit:g}%)")
    print()
    print("\n".join(flags))

    # A run killed before its last event still has three equal-length files, so
    # compare the count with the START card and say so instead of passing it off.
    short = [(row["material"], row["n_fluka"], expected[row["material"]])
             for row in rows if row["n_fluka"] < expected[row["material"]]]
    if short:
        print()
        for name, got, want in short:
            print(f"WARN  {name}: {got:,} events in the FLUKA output, {want:,} in START; "
                  "the run was cut short.")

    # Densities: what FLUKA printed, what the input asked for, what Geant4 used.
    tag_ej = tag_for(order[0], args.thickness, args.energy)
    out_path = FLUKA_DIR / "run" / tag_ej / f"{tag_ej}001.out"
    inp_path = FLUKA_DIR / "run" / tag_ej / f"{tag_ej}.inp"
    names = {bi.fluka_name(m) for m in cfg["materials"]}
    printed = printed_densities(out_path, names)
    written = input_densities(inp_path, names)
    print()
    print("Densities [g/cm3]  (FLUKA .out MATERIAL echo | FLUKA .inp value | "
          "Geant4 meta.json)")
    for row in rows:
        name = bi.fluka_name(mats[row["material"]])
        g4_density = row["density_geant4_g_cm3"]
        fl_inp = written.get(name, float("nan"))
        print(f"  {row['material']:<20}{printed.get(name, float('nan')):>8.4f}"
              f"{fl_inp:>10.6f}{g4_density:>12.6f}"
              f"   |diff| {abs(fl_inp - g4_density):.2e}")

    # Raw event rows, first five, side by side.
    g4_csv, fl_path, dut, g4 = raw[order[0]]
    g4_head = pd.read_csv(g4_csv, nrows=5)
    print()
    print(f"First 5 events, {order[0]}: Geant4 CSV (edep_DUT_MeV | scatter | brem | trig)"
          "   vs   FLUKA fort.52 (edep_DUT_MeV)")
    print(f"{'ev':>4}{'G4 DUT':>10}{'G4 sct':>10}{'G4 brem':>8}{'G4 trig':>8}"
          f"{'FL DUT':>10}")
    for i, (_, r) in enumerate(g4_head.iterrows()):
        print(f"{int(r['event_id']):>4}{r['edep_DUT_MeV']:>10.5f}"
              f"{r['scatter_total_mrad']:>10.5f}{int(r['brem_photons']):>8}"
              f"{int(r['triggered']):>8}{dut[i]:>10.5f}")

    out_csv = ROOT / "results" / "fluka_crosscheck_table.csv"
    table.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv.relative_to(ROOT)}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    x = np.arange(len(rows))
    width = 0.38
    labels = [mats[r["material"]]["label"].split(" (")[0] for r in rows]

    ax = axes[0, 0]
    ax.bar(x - width / 2, [r["mpv_geant4_MeV"] for r in rows], width,
           label="Geant4", color="#2563EB")
    ax.bar(x + width / 2, [r["mpv_fluka_MeV"] for r in rows], width,
           label="FLUKA", color="#DC2626")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("Moyal MPV [MeV]")
    ax.set_title("Triggered energy-loss MPV")
    ax.legend()

    ax = axes[0, 1]
    ax.bar(x - width / 2, [r["mean_geant4_MeV"] for r in rows], width, color="#2563EB")
    ax.bar(x + width / 2, [r["mean_fluka_MeV"] for r in rows], width, color="#DC2626")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("mean DUT edep [MeV]")
    ax.set_title("Mean energy deposition, all primaries")

    ax = axes[1, 0]
    ax.bar(x - width / 2, [r["trig_geant4_pct"] for r in rows], width, color="#2563EB")
    ax.bar(x + width / 2, [r["trig_fluka_pct"] for r in rows], width, color="#DC2626")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("trigger fraction [%]")
    ax.set_title("S1 > 0.05 MeV && S2 > 0.05 MeV")

    ax = axes[1, 1]
    deltas = [r["delta_mpv_pct"] for r in rows]
    colors = ["#DC2626" if abs(d) > LIMITS["mpv_pct"] else "#16A34A" for d in deltas]
    ax.bar(x, deltas, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(LIMITS["mpv_pct"], color="#DC2626", linestyle="--", linewidth=1)
    ax.axhline(-LIMITS["mpv_pct"], color="#DC2626", linestyle="--", linewidth=1)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("FLUKA - Geant4 [%]")
    ax.set_title(f"MPV discrepancy (dashed: {LIMITS['mpv_pct']:g}% flag)")

    fig.suptitle(f"FLUKA vs Geant4 cross-check, {args.thickness:g} mm, "
                 f"{args.energy:g} GeV, {int(table['n_geant4'].iloc[0])} primaries")
    fig.tight_layout()
    out_png = ROOT / "results" / "fig5_fluka_crosscheck.png"
    fig.savefig(out_png, dpi=160)
    print(f"wrote {out_png.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
