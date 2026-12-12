#!/usr/bin/env python3
"""Consolidate the raw pipeline output into a tidy, documented dataset.

Reads everything already on disk in ``results/`` and writes a self-contained
bundle to ``results/dataset/``:

    runs_tidy.csv        one row per (run, metric) -- long format
    events.csv           every simulated event, tagged with its run
    samples.csv          per-sample material properties
    fluka_crosscheck.csv FLUKA vs Geant4 comparison, gaps marked explicitly
    DATA_DICTIONARY.md   what every column means, with units
    RESULTS_SUMMARY.md   human-readable interpretation of the numbers
    manifest.json        provenance, row counts, checksums, validation outcome

Nothing here invents a number: every value is copied or recomputed from
``results/``. Validation failures are reported and make the script exit 1.

Usage:
    python tools/build_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RAW = RESULTS / "raw_csv"
OUT = RESULTS / "dataset"

# Long-format metric inventory: (column in all_metrics.csv, unit, description)
METRICS = [
    ("density_g_cm3", "g/cm3", "Composite mass density from the Geant4 material table"),
    ("radlen_mm", "mm", "Radiation length X0 of the composite"),
    ("x_over_X0_pct", "%", "Sample thickness in radiation lengths, 100*t/X0"),
    ("mpv_MeV", "MeV", "Landau/Moyal most-probable energy deposit in the sample"),
    ("mpv_lo_MeV", "MeV", "Lower bound of the bootstrap 95% interval on the MPV"),
    ("mpv_hi_MeV", "MeV", "Upper bound of the bootstrap 95% interval on the MPV"),
    ("mpv_err_MeV", "MeV", "Fit diagnostic, Moyal scale/sqrt(N); not a standard error"),
    ("moyal_scale", "MeV", "Moyal scale parameter (width of the Landau core)"),
    ("eps_geo_pct", "%", "Optical collection efficiency, mean over independent photon streams"),
    ("eps_geo_sd_pct", "%", "Seed-to-seed spread of the collection efficiency"),
    ("eps_geo_seeds", "count", "Number of photon streams behind the collection efficiency"),
    ("n_pe_nom", "p.e.", "Expected SiPM photoelectrons at nominal light yield"),
    ("n_pe_min", "p.e.", "Expected photoelectrons at the low light-yield bound"),
    ("n_pe_max", "p.e.", "Expected photoelectrons at the high light-yield bound"),
    ("rms_scatter_mrad", "mrad", "Planar RMS scattering angle, 98% core trimmed"),
    ("highland_mrad", "mrad", "Highland formula prediction for the same t/X0"),
    ("brem_rate_pct", "%", "Fraction of triggered events with a >1 MeV bremsstrahlung photon"),
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_config() -> tuple[dict, str]:
    """Prefer the private config, exactly like run_pipeline.py does."""
    for name in ("config.local.json", "config.json"):
        path = ROOT / name
        if path.exists():
            return json.loads(path.read_text()), name
    raise SystemExit("No config.json or config.local.json found.")


def read_meta(path: Path) -> dict:
    return json.loads(Path(f"{path}.meta.json").read_text())


def load_runs() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Return (all_metrics, metadata frames, validation results)."""
    checks: list[dict] = []

    metrics_path = RESULTS / "all_metrics.csv"
    if not metrics_path.exists():
        raise SystemExit("results/all_metrics.csv missing; run the pipeline first.")
    metrics = pd.read_csv(metrics_path)

    raw_files = sorted(p for p in RAW.glob("*.csv"))
    meta_files = sorted(RAW.glob("*.csv.meta.json"))

    missing_meta = [p.name for p in raw_files if not Path(f"{p}.meta.json").exists()]
    orphan_meta = [p.name.replace(".csv.meta.json", ".csv")
                   for p in meta_files if not (RAW / p.name.replace(".meta.json", "")).exists()]
    checks.append({
        "check": "every raw CSV has a matching .meta.json",
        "status": "PASS" if not missing_meta and not orphan_meta else "FAIL",
        "detail": f"{len(raw_files)} raw, {len(meta_files)} meta"
                  + (f"; missing={missing_meta}; orphan={orphan_meta}" if missing_meta or orphan_meta else ""),
    })

    metas = []
    for path in raw_files:
        m = read_meta(path)
        m["run_id"] = path.stem
        m["path"] = str(path.relative_to(ROOT))
        n_rows = sum(1 for _ in path.open()) - 1
        m["rows_on_disk"] = n_rows
        metas.append(m)
    meta = pd.DataFrame(metas)

    checks.append({
        "check": "row count in each raw CSV equals its declared event count",
        "status": "PASS" if bool((meta["rows_on_disk"] == meta["events"]).all()) else "FAIL",
        "detail": f"{int(meta['rows_on_disk'].sum())} event rows for "
                  f"{int(meta['events'].sum())} declared events across {len(meta)} runs",
    })

    if "seed" in meta.columns and meta["seed"].notna().all():
        seed_check = ("PASS", f"{len(meta)} runs carry a seed")
    else:
        recorded = int(meta["seed"].notna().sum()) if "seed" in meta.columns else 0
        seed_check = ("WARN", f"{recorded}/{len(meta)} runs carry a seed; rerun the pipeline "
                               "so src/sim.cc writes one")
    checks.append({
        "check": "every run's .meta.json records its random seed",
        "status": seed_check[0],
        "detail": seed_check[1],
    })
    return metrics, meta, checks


def build_events(meta: pd.DataFrame) -> pd.DataFrame:
    """Concatenate every per-run event file into one tagged table."""
    frames = []
    for _, m in meta.iterrows():
        df = pd.read_csv(ROOT / m["path"])
        df.insert(0, "run_id", m["run_id"])
        df.insert(1, "sample_id", m["material"])
        df.insert(2, "thickness_mm", float(m["thickness_mm"]))
        df.insert(3, "energy_GeV", float(m["energy_GeV"]))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(metrics: pd.DataFrame, meta: pd.DataFrame, events: pd.DataFrame,
             checks: list[dict]) -> list[dict]:
    """Cross-check the summary table against the event-level truth."""
    # Recompute the trigger count from the events and compare with all_metrics.
    trig = events[events["triggered"] == 1].groupby("run_id").size()
    recomputed = meta[["run_id", "material", "thickness_mm", "energy_GeV"]].copy()
    recomputed["n_triggered_recomputed"] = recomputed["run_id"].map(trig).fillna(0).astype(int)
    merged = metrics.merge(
        recomputed,
        left_on=["mat_id", "thickness_mm", "energy_GeV"],
        right_on=["material", "thickness_mm", "energy_GeV"],
        how="left", suffixes=("", "_meta"),
    )
    matches = (merged["n_triggered"] == merged["n_triggered_recomputed"]).sum()
    checks.append({
        "check": "n_triggered in all_metrics.csv matches the event files",
        "status": "PASS" if matches == len(merged) else "FAIL",
        "detail": f"{matches}/{len(merged)} runs agree",
    })

    key = ["mat_id", "thickness_mm", "energy_GeV"]
    dupes = int(metrics.duplicated(key).sum())
    checks.append({
        "check": "one row per (sample, thickness, energy)",
        "status": "PASS" if dupes == 0 and len(metrics) == len(meta) else "FAIL",
        "detail": f"{len(metrics)} rows, {dupes} duplicate keys, {len(meta)} runs on disk",
    })

    nan_cols = [c for c in metrics.columns if metrics[c].isna().any()]
    checks.append({
        "check": "no missing values in the metrics table",
        "status": "PASS" if not nan_cols else "FAIL",
        "detail": "none" if not nan_cols else f"NaN in {nan_cols}",
    })

    eps_ok = bool(((metrics["eps_geo_pct"] > 0) & (metrics["eps_geo_pct"] < 100)).all())
    checks.append({
        "check": "optical efficiency is a physical percentage",
        "status": "PASS" if eps_ok else "FAIL",
        "detail": f"range {metrics['eps_geo_pct'].min():.2f}-{metrics['eps_geo_pct'].max():.2f}%",
    })

    bracket = bool(((metrics["n_pe_min"] <= metrics["n_pe_nom"]) &
                    (metrics["n_pe_nom"] <= metrics["n_pe_max"])).all())
    checks.append({
        "check": "nominal photoelectron yield lies inside its light-yield bracket",
        "status": "PASS" if bracket else "FAIL",
        "detail": "min <= nominal <= max for every run" if bracket else "bracket violated",
    })

    # Coverage: the scan should be a full thickness ladder at nominal energy
    # plus one thickness at the other energies. Read it from the config itself.
    cfg, _ = load_config()
    scan = cfg["geometry"]["thickness_scan_mm"]
    e_nom = cfg["beam"]["nominal_energy_GeV"]
    t_nom = cfg["geometry"]["nominal_thickness_mm"]
    problems = []
    for mat in cfg["materials"]:
        sub = metrics[metrics["mat_id"] == mat["id"]]
        at_nom = sorted(sub[sub["energy_GeV"] == e_nom]["thickness_mm"].round(3).tolist())
        if at_nom != sorted(round(t, 3) for t in scan):
            problems.append(f"{mat['id']}: thicknesses at {e_nom} GeV = {at_nom}")
        others = sorted(sub[sub["energy_GeV"] != e_nom]["energy_GeV"].round(3).tolist())
        if others and len(sub[sub["thickness_mm"] == t_nom]) != len(others) + 1:
            problems.append(f"{mat['id']}: energy ladder incomplete at {t_nom} mm")
    checks.append({
        "check": "thickness scan and energy ladder cover every material",
        "status": "PASS" if not problems else "FAIL",
        "detail": "complete grid" if not problems else "; ".join(problems),
    })

    # FLUKA cross-check gaps are reported, never silently dropped.
    fluka_path = RESULTS / "fluka_crosscheck_table.csv"
    if fluka_path.exists():
        # A table older than the FLUKA output it summarises would publish a
        # superseded sample while every other check still passes.
        outputs = list((ROOT / "fluka" / "run").glob("*/*001_fort.52"))
        if outputs:
            newest = max(outputs, key=lambda p: p.stat().st_mtime)
            if newest.stat().st_mtime > fluka_path.stat().st_mtime + 5:
                raise SystemExit(
                    f"{fluka_path.name} is older than {newest.relative_to(ROOT)}; "
                    "the report would show a superseded FLUKA run. Run "
                    "fluka/compare_fluka.py, then this script.")
        fl = pd.read_csv(fluka_path)
        empty = [c for c in fl.columns if fl[c].isna().all()]
        checks.append({
            "check": "FLUKA cross-check table is complete",
            "status": "PASS" if not empty else "WARN",
            "detail": f"{len(fl)} materials compared; empty columns: {empty}" if empty
                      else f"{len(fl)} materials compared, no gaps",
        })
    return checks


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------
def write_runs_tidy(metrics: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Melt the wide metrics table into one row per (run, metric)."""
    meta_small = meta[["material", "thickness_mm", "energy_GeV", "events", "loading_wt", "run_id"]]
    wide = metrics.merge(
        meta_small, left_on=["mat_id", "thickness_mm", "energy_GeV"],
        right_on=["material", "thickness_mm", "energy_GeV"], how="left",
    )
    rows = []
    for _, r in wide.iterrows():
        for col, unit, desc in METRICS:
            value = r[col]
            if pd.isna(value):
                continue
            rows.append({
                "run_id": r["run_id"],
                "sample_id": r["mat_id"],
                "sample_label": r["label"],
                "loading_wt": r.get("loading_wt", np.nan),
                "thickness_mm": r["thickness_mm"],
                "energy_GeV": r["energy_GeV"],
                "n_events": int(r["events"]) if pd.notna(r["events"]) else np.nan,
                "metric": col,
                "value": float(value),
                "unit": unit,
            })
    tidy = pd.DataFrame(rows).sort_values(
        ["sample_id", "thickness_mm", "energy_GeV", "metric"]).reset_index(drop=True)
    tidy.to_csv(OUT / "runs_tidy.csv", index=False)
    return tidy


def write_samples(metrics: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    per = []
    for mat_id, sub in meta.groupby("material"):
        m = metrics[metrics["mat_id"] == mat_id].iloc[0]
        per.append({
            "sample_id": mat_id,
            "sample_label": m["label"],
            "loading_wt": sub["loading_wt"].iloc[0],
            "density_g_cm3": sub["density_g_cm3"].iloc[0],
            "radlen_mm": sub["radlen_mm"].iloc[0],
            "thicknesses_mm": " ".join(f"{t:g}" for t in sorted(sub["thickness_mm"].unique())),
            "energies_GeV": " ".join(f"{e:g}" for e in sorted(sub["energy_GeV"].unique())),
            "n_runs": len(sub),
            "n_events_total": int(sub["events"].sum()),
        })
    samples = pd.DataFrame(per).sort_values("sample_id").reset_index(drop=True)
    samples.to_csv(OUT / "samples.csv", index=False)
    return samples


def write_fluka() -> pd.DataFrame | None:
    path = RESULTS / "fluka_crosscheck_table.csv"
    if not path.exists():
        return None
    fl = pd.read_csv(path)
    fl["missing_fields"] = fl.apply(
        lambda r: "; ".join(c for c in fl.columns if c != "missing_fields" and pd.isna(r[c])), axis=1)
    fl.to_csv(OUT / "fluka_crosscheck.csv", index=False)
    return fl


def write_events(events: pd.DataFrame) -> None:
    events.to_csv(OUT / "events.csv", index=False)


def write_dictionary(events: pd.DataFrame) -> None:
    lines = [
        "# Data dictionary",
        "",
        "Generated by `tools/build_dataset.py`. Units are in the column names; every",
        "value is either copied from `results/` or recomputed from the event files.",
        "",
        "## `runs_tidy.csv` — one row per run and metric",
        "",
        "| column | meaning |",
        "| :--- | :--- |",
        "| `run_id` | file stem of the source run, e.g. `<sample>_t<mm>mm_E<GeV>GeV` |",
        "| `sample_id` | material identifier from the configuration |",
        "| `sample_label` | human-readable sample name |",
        "| `loading_wt` | filler mass fraction, if the sample is a composite |",
        "| `thickness_mm` | sample thickness |",
        "| `energy_GeV` | primary electron energy |",
        "| `n_events` | primaries simulated for this run |",
        "| `metric` | which quantity the row measures |",
        "| `value`, `unit` | the measurement and its unit |",
        "",
        "### Metrics",
        "",
        "| metric | unit | definition |",
        "| :--- | :---: | :--- |",
    ]
    for col, unit, desc in METRICS:
        lines.append(f"| `{col}` | {unit} | {desc} |")

    lines += [
        "",
        "## `events.csv` — one row per simulated primary",
        "",
        "| column | meaning |",
        "| :--- | :--- |",
        "| `run_id`, `sample_id`, `thickness_mm`, `energy_GeV` | which run the event belongs to |",
    ]
    for col in events.columns:
        if col in {"run_id", "sample_id", "thickness_mm", "energy_GeV"}:
            continue
        lines.append(f"| `{col}` | per-event output of the Geant4 application |")

    lines += [
        "",
        "`triggered == 1` selects events passing the two-paddle coincidence. Metrics in",
        "`runs_tidy.csv` are computed from the triggered subset only.",
        "",
        "## `samples.csv`",
        "",
        "One row per material: density, radiation length, filler loading and the grid",
        "of thicknesses and energies actually simulated.",
        "",
    ]
    (OUT / "DATA_DICTIONARY.md").write_text("\n".join(lines))


def write_summary(metrics: pd.DataFrame, meta: pd.DataFrame, samples: pd.DataFrame,
                  fluka: pd.DataFrame | None, checks: list[dict], cfg: dict,
                  config_name: str, events: pd.DataFrame) -> None:
    e_nom = cfg["beam"]["nominal_energy_GeV"]
    t_nom = cfg["geometry"]["nominal_thickness_mm"]
    nom = metrics[(metrics["energy_GeV"] == e_nom) & (metrics["thickness_mm"] == t_nom)]
    # The reference control is the lowest-density sample (a plastic reference
    # in the shipped template); derive it rather than hardcoding an id.
    control = samples.sort_values("density_g_cm3").iloc[0]["sample_id"] if len(samples) else None

    def row_table(df: pd.DataFrame) -> list[str]:
        out = [
            "| Sample | Density (g/cm³) | $X_0$ (mm) | $t/X_0$ (%) | MPV ΔE (MeV) "
            "| $\\epsilon_{geo}$ (%) | SiPM p.e. | $\\theta_{RMS}$ (mrad) | Highland (mrad) | Brem >1 MeV (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for _, r in df.iterrows():
            out.append(
                f"| {r['label']} | {r['density_g_cm3']:.2f} | {r['radlen_mm']:.1f} "
                f"| {r['x_over_X0_pct']:.2f} | {r['mpv_MeV']:.3f} "
                f"({r['mpv_lo_MeV']:.3f}–{r['mpv_hi_MeV']:.3f}) "
                f"| {r['eps_geo_pct']:.1f} ± {r['eps_geo_sd_pct']:.1f} | {r['n_pe_nom']:.0f} "
                f"({r['n_pe_min']:.0f}–{r['n_pe_max']:.0f}) "
                f"| {r['rms_scatter_mrad']:.2f} | {r['highland_mrad']:.2f} "
                f"| {r['brem_rate_pct']:.2f} |")
        return out

    n_runs = len(metrics)
    total_events = int(meta["events"].sum())
    trig_rows = int(metrics["n_triggered"].sum())

    lines = [
        f"# {cfg['project']['name']} — results summary",
        "",
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from "
        f"`{config_name}` by `tools/build_dataset.py`.",
        "",
        "## What was run",
        "",
        f"- **{n_runs} runs** ({len(samples)} samples), "
        f"{int(meta['events'].iloc[0]):,} primaries each — **{total_events:,} events** total, "
        f"{trig_rows:,} of them triggered ({100.0 * trig_rows / total_events:.1f}%).",
        f"- Beam: {cfg['beam'].get('particle', 'e-')} at {e_nom:g} GeV nominal, "
        f"with an energy ladder of "
        f"{', '.join(f'{e:g}' for e in sorted(meta['energy_GeV'].unique()))} GeV.",
        f"- Geometry: sample disc of "
        f"{', '.join(f'{t:g}' for t in sorted(meta['thickness_mm'].unique()))} mm "
        f"at the nominal energy, {t_nom:g} mm nominal.",
        f"- Random seed {cfg['project'].get('seed', 'n/a')}; optical Monte Carlo photon "
        "count is per-run as configured.",
        "",
        "## Nominal configuration",
        "",
        f"All values below are at {e_nom:g} GeV and {t_nom:g} mm.",
        "",
        *row_table(nom),
        "",
        "## How to read these numbers",
        "",
        "- **MPV ΔE** is the Moyal location parameter of the energy deposit in the sample,",
        "  fitted between a fixed 10 keV floor and the 98.5th percentile of the triggered",
        "  distribution. The bracket is a bootstrap 95% interval over triggered events, so",
        "  it reflects the event count, not detector resolution. The `mpv_err_MeV` column is",
        "  the fit diagnostic scale/sqrt(N) and is not a standard error.",
        "- **$\\epsilon_{geo}$** is the fraction of generated scintillation photons that",
        "  reach the readout face, from the 3D ray-traced Monte Carlo. It is the mean over",
        "  several independent photon streams, and the quoted spread is the seed-to-seed",
        "  standard deviation, so differences smaller than that spread are not resolved.",
        "- **SiPM p.e.** is $\\Delta E_{MPV} \\times$ light yield $\\times\\ \\epsilon_{geo} \\times$ PDE.",
        "  The bracket spans the light-yield range assumed for that material, so it is a",
        "  parameter uncertainty, not a statistical one.",
        "- **$\\theta_{RMS}$** is the planar RMS of the triggered scattering-angle core,",
        "  trimmed at 98% to suppress Rutherford tails; **Highland** is the analytic",
        "  prediction for the same $t/X_0$. Agreement within ~10% is what the comparison",
        "  is for.",
        "- **Brem >1 MeV** is the triggered-event fraction containing at least one",
        "  bremsstrahlung photon above 1 MeV — the signature that grows with $Z$ and $t/X_0$.",
        "",
    ]

    # Simple derived observations, computed rather than asserted.
    if len(nom) > 1 and control is not None and (nom["mat_id"] == control).any():
        ctrl = nom[nom["mat_id"] == control].iloc[0]
        best = nom.sort_values("n_pe_nom", ascending=False).iloc[0]
        lines += [
            "## Comparisons within the nominal run",
            "",
            f"- Highest photoelectron yield: **{best['label']}** at {best['n_pe_nom']:.0f} p.e., "
            f"**{best['n_pe_nom'] / ctrl['n_pe_nom']:.2f}×** the reference control "
            f"({ctrl['label']}, {ctrl['n_pe_nom']:.0f} p.e.).",
        ]
        heavy = nom.sort_values("brem_rate_pct", ascending=False).iloc[0]
        lines.append(
            f"- Strongest bremsstrahlung signature: **{heavy['label']}** at "
            f"{heavy['brem_rate_pct']:.1f}% of triggered events, "
            f"{heavy['brem_rate_pct'] - ctrl['brem_rate_pct']:.1f} percentage points above control.")
        worst = nom.assign(d=nom["rms_scatter_mrad"] / nom["highland_mrad"]).sort_values("d").iloc[-1]
        lines.append(
            f"- Largest Geant4/Highland scattering deviation: **{worst['label']}** "
            f"({worst['rms_scatter_mrad']:.2f} vs {worst['highland_mrad']:.2f} mrad, "
            f"{100 * (worst['rms_scatter_mrad'] / worst['highland_mrad'] - 1):+.0f}%).")
        lines.append("")

    # Thickness scaling, per sample, at the nominal energy.
    lines += ["## Scaling with thickness (nominal energy)", "",
              "| Sample | MPV slope (MeV/mm) | p.e. slope (p.e./mm) | Brem slope (%/mm) |",
              "| :--- | :---: | :---: | :---: |"]
    for mat_id, sub in metrics[metrics["energy_GeV"] == e_nom].groupby("mat_id"):
        sub = sub.sort_values("thickness_mm")
        if len(sub) < 2:
            continue
        t = sub["thickness_mm"].to_numpy()
        slopes = [np.polyfit(t, sub[c].to_numpy(), 1)[0]
                  for c in ("mpv_MeV", "n_pe_nom", "brem_rate_pct")]
        lines.append(f"| {sub['label'].iloc[0]} | {slopes[0]:.3f} | {slopes[1]:.0f} | {slopes[2]:.2f} |")
    lines += ["", "Slopes are least-squares fits over the thickness ladder; with three points "
              "they indicate trend, not a validated power law.", ""]

    # Energy dependence at the nominal thickness.
    e_rows = metrics[metrics["thickness_mm"] == t_nom].sort_values(["mat_id", "energy_GeV"])
    if e_rows["energy_GeV"].nunique() > 1:
        lines += ["## Scaling with energy (nominal thickness)", "",
                  "| Sample | MPV ΔE by energy (MeV) |", "| :--- | :--- |"]
        for mat_id, sub in e_rows.groupby("mat_id"):
            cells = ", ".join(f"{r['energy_GeV']:g} GeV: {r['mpv_MeV']:.3f}"
                              for _, r in sub.iterrows())
            lines.append(f"| {sub['label'].iloc[0]} | {cells} |")
        lines.append("")

    def num(value, spec="{:.3f}"):
        return "n/a" if pd.isna(value) else spec.format(value)

    if fluka is not None and len(fluka):
        lines += ["## FLUKA cross-check", "",
                  "| Material | MPV Geant4 (MeV) | MPV FLUKA (MeV) | Δ MPV "
                  "| θ G4 (mrad) | θ FLUKA (mrad) | Δ θ "
                  "| Brem G4 (%) | Brem FLUKA (%) | Δ Brem "
                  "| Trigger G4 (%) | Trigger FLUKA (%) |",
                  "| :--- | :---: | :---: | :---: | :---: | :---: | :---: "
                  "| :---: | :---: | :---: | :---: | :---: |"]
        for _, r in fluka.iterrows():
            lines.append(
                f"| {r['material']} | {r['mpv_geant4_MeV']:.3f} "
                f"| {r['mpv_fluka_MeV']:.3f} | {num(r.get('delta_mpv_pct'), '{:+.1f}%')} "
                f"| {num(r.get('theta_rms_geant4_mrad'))} | {num(r.get('theta_rms_fluka_mrad'))} "
                f"| {num(r.get('delta_theta_pct'), '{:+.1f}%')} "
                f"| {num(r.get('brem_geant4_pct'), '{:.2f}')} "
                f"| {num(r.get('brem_fluka_pct'), '{:.2f}')} "
                f"| {num(r.get('delta_brem_pct'), '{:+.1f}%')} "
                f"| {r['trig_geant4_pct']:.1f} | {r['trig_fluka_pct']:.1f} |")
        gaps = [c for c in fluka.columns if fluka[c].isna().all()]
        lines += [""]
        if gaps:
            verb = "is" if len(gaps) == 1 else "are"
            lines.append(
                f"**Incomplete:** {', '.join(f'`{g}`' for g in gaps)} {verb} empty for all "
                f"{len(fluka)} materials, so scattering and bremsstrahlung agreement with "
                "FLUKA is **not** validated by this table — only energy deposit and trigger "
                "rate are. Fill those columns from the FLUKA output before quoting any "
                "scattering comparison.")
        lines.append("")

    lines += ["## Data quality checks", ""]
    for c in checks:
        mark = {"PASS": "PASS", "WARN": "WARN", "FAIL": "**FAIL**"}[c["status"]]
        lines.append(f"- {mark} — {c['check']}: {c['detail']}")
    lines.append("")

    # Explicit inventory of what the data cannot currently support.
    items = []
    if fluka is not None and len(fluka):
        empty = [c for c in fluka.columns if fluka[c].isna().all()]
        if empty:
            items.append(
                f"**FLUKA scattering and bremsstrahlung** — {', '.join(f'`{e}`' for e in empty)} "
                "empty. Fix: export those two quantities from the FLUKA scoring and re-run "
                "`fluka/compare_fluka.py`.")
        # The two columns are filled now, so say what they actually show.
        for column, label, limit in (("delta_theta_pct", "exit-angle RMS", 7.0),
                                     ("delta_brem_pct", "bremsstrahlung yield", 15.0)):
            if column not in fluka.columns or fluka[column].isna().all():
                continue
            over = fluka[fluka[column].abs() > limit]
            if len(over):
                worst = over.loc[over[column].abs().idxmax()]
                items.append(
                    f"**FLUKA and Geant4 disagree on the {label}** — "
                    f"{len(over)} of {len(fluka)} samples are more than {limit:g}% apart, "
                    f"worst {worst['material']} at {worst[column]:+.1f}%. Fix: do not quote "
                    "this comparison as agreement; find out whether the difference is the "
                    "transport model or the 98%-core trim before using it.")
    items += [
        f"**Statistical reach** — {int(meta['events'].min()):,} primaries per run, so the "
        "Moyal errors are fit errors only. Fix: rerun without `--smoke-test` for the full "
        "event count.",
        "**No systematics budget** — light yield, PDE, attenuation length and surface "
        "finish are fixed point values; only light yield is bracketed. Fix: a small parameter "
        "scan, or quote the bracket explicitly wherever the numbers are used.",
        "**No digitization** — photoelectron counts are a linear estimate, with no SiPM "
        "saturation, cross-talk, afterpulse or electronics threshold. Fix: only needed if "
        "these numbers are compared against measured spectra.",
    ]
    lines += ["## Open gaps in the data", "",
              "What this dataset does **not** yet support, and the smallest fix for each:", ""]
    for number, item in enumerate(items, 1):
        lines.append(f"{number}. {item}")
    lines.append("")

    failed = [c for c in checks if c["status"] == "FAIL"]
    lines += ["## Caveats", "",
              "- Every number here comes from the events already on disk; nothing was "
              "re-simulated to produce this summary.",
              "- Statistical reach is 2 000 primaries per run, which is a verification-scale "
              "sample. Quoted fit errors will shrink if the full run is repeated with more events.",
              "- Event files are the ground truth. If `runs_tidy.csv` ever disagrees with them, "
              "the event files win — rerun this script rather than editing the tables.",
              ]

    if failed:
        lines += ["", f"> {len(failed)} validation check(s) failed. See the table above before "
                      "using these numbers."]

    (OUT / "RESULTS_SUMMARY.md").write_text("\n".join(lines) + "\n")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_seeds() -> list[int]:
    """Seeds written by each run's own metadata, so the archive names them all."""
    seeds = []
    for path in sorted(RAW.glob("*.csv.meta.json")):
        seed = json.loads(path.read_text()).get("seed")
        if seed is not None:
            seeds.append(int(seed))
    return sorted(set(seeds))


def write_manifest(cfg: dict, config_name: str, samples: pd.DataFrame, tidy: pd.DataFrame,
                   events: pd.DataFrame, checks: list[dict]) -> None:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:
        commit = None
    files = {}
    for name in sorted(p.name for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json"):
        p = OUT / name
        files[name] = {"bytes": p.stat().st_size, "sha256": sha256_of(p),
                       "rows": max(sum(1 for _ in p.open()) - 1, 0) if p.suffix == ".csv" else None}
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_used": config_name,
        "git_commit": commit,
        "seed": cfg["project"].get("seed"),
        "seeds": run_seeds() or None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "counts": {
            "samples": len(samples),
            "runs": len(tidy["run_id"].unique()),
            "tidy_rows": len(tidy),
            "event_rows": len(events),
        },
        "validation": {"failed": [c for c in checks if c["status"] == "FAIL"],
                       "warnings": [c for c in checks if c["status"] == "WARN"],
                       "passed": sum(1 for c in checks if c["status"] == "PASS")},
        "files": files,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


# ---------------------------------------------------------------------------
def main() -> int:
    if not RAW.is_dir():
        raise SystemExit("results/raw_csv missing; run the pipeline first.")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, config_name = load_config()

    metrics, meta, checks = load_runs()
    events = build_events(meta)
    checks = validate(metrics, meta, events, checks)

    tidy = write_runs_tidy(metrics, meta)
    samples = write_samples(metrics, meta)
    fluka = write_fluka()
    write_events(events)
    write_dictionary(events)
    write_summary(metrics, meta, samples, fluka, checks, cfg, config_name, events)
    write_manifest(cfg, config_name, samples, tidy, events, checks)

    print(f"config          : {config_name}")
    print(f"runs            : {len(meta)}  events: {len(events):,}")
    print(f"tidy rows       : {len(tidy)}")
    print(f"output          : {OUT.relative_to(ROOT)}/")
    for c in checks:
        print(f"  [{c['status']:4}] {c['check']}")
    failed = [c for c in checks if c["status"] == "FAIL"]
    if failed:
        print(f"\n{len(failed)} check(s) FAILED")
        return 1
    print("\nAll validation checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
