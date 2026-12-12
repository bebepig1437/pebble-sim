#!/usr/bin/env python3
"""Build one single-file PDF report from the results already on disk.

Writes, named after ``project.name`` in the config:

    results/<project>_report.pdf      one file to send: tables, figures, caveats
    results/<project>_headline.csv    the headline table only, for Excel

Sources: ``config*.json`` for the nominal point, ``results/all_metrics.csv`` for
the numbers, ``results/dataset/`` for the FLUKA table and provenance, and the
figure PNGs in ``results/``.

Nothing is recomputed and nothing is invented. Every number and file name in
the prose is read from the config, the data or the manifest, and the report
refuses to build when an input could make a sentence wrong or stale:

* the config must name a nominal thickness and energy, and that exact point must
  be in ``all_metrics.csv``, once per material in the config;
* ``all_metrics.csv`` must record the photon count behind every optical
  efficiency, and it must equal ``optical_mc.n_photons`` in the config;
* the dataset manifest must name the config actually used and the same seed;
* ``results/dataset/`` must still match its own manifest hashes, and its
  per-run trigger counts must match ``all_metrics.csv``;
* ``all_metrics.csv`` and the FLUKA table must not be newer than the dataset
  build (run ``tools/build_dataset.py`` again instead of trusting the old copy);
* every figure must exist and must not be older than ``all_metrics.csv``.

Exit status: 0 on success, 1 when an input check fails.

Usage:
    python tools/build_report.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))    # run_pipeline holds the trim the report quotes

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from run_pipeline import SCATTER_TRIM_PCT

RESULTS = ROOT / "results"
DATASET = RESULTS / "dataset"
METRICS = RESULTS / "all_metrics.csv"

PAGE = (8.27, 11.69)   # A4 portrait, inches
PT = 1.0 / 72.0 / PAGE[1]   # one point as a fraction of the page height

X = 0.08
TABLE_X, TABLE_W = 0.055, 0.89
INK = "#111827"
MUTED = "#4b5563"
ACCENT = "#0f766e"

# Same thresholds as LIMITS in fluka/compare_fluka.py: the gap it flags is the
# gap this report calls a disagreement.
LIMITS = {"mpv_pct": 5.0, "theta_pct": 7.0, "brem_pct": 15.0}

PAGES = 4


# ---------------------------------------------------------------------------
# Inputs and checks
# ---------------------------------------------------------------------------
def plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def count_word(n: int) -> str:
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    return words.get(n, str(n))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_config() -> tuple[dict, str]:
    for name in ("config.local.json", "config.json"):
        path = ROOT / name
        if path.exists():
            return json.loads(path.read_text()), name
    raise SystemExit("No config.local.json or config.json; cannot fix the nominal point.")


def nominal_point(cfg: dict, metrics: pd.DataFrame) -> tuple[float, float, pd.DataFrame]:
    """Return the configured nominal (thickness, energy) and its rows.

    The point comes from the config only. There is no fallback: a fallback can
    silently report a different working point than the one the beam and the
    geometry were built for.
    """
    try:
        t_nom = float(cfg["geometry"]["nominal_thickness_mm"])
        e_nom = float(cfg["beam"]["nominal_energy_GeV"])
    except (KeyError, TypeError) as exc:
        raise SystemExit(f"Config has no nominal point ({exc}); add it, do not guess one.")

    at_t = (metrics["thickness_mm"] - t_nom).abs() < 1e-6
    at_e = (metrics["energy_GeV"] - e_nom).abs() < 1e-6
    rows = metrics[at_t & at_e].sort_values("density_g_cm3")
    if rows.empty:
        pairs = ", ".join(f"{e:g} GeV/{t:g} mm"
                          for t, e in sorted(metrics[["thickness_mm", "energy_GeV"]]
                                             .drop_duplicates().itertuples(index=False)))
        raise SystemExit(f"Config nominal point {e_nom:g} GeV/{t_nom:g} mm is not in "
                         f"all_metrics.csv. Available: {pairs}. Rerun the pipeline at the "
                         "nominal point, or fix the config.")

    materials = cfg.get("materials", [])
    expected = {m["id"] for m in materials}
    if expected and set(rows["mat_id"]) != expected:
        raise SystemExit("Samples at the nominal point do not match the config: "
                         f"missing {sorted(expected - set(rows['mat_id']))}, "
                         f"extra {sorted(set(rows['mat_id']) - expected)}.")
    if rows["mat_id"].duplicated().any():
        dupes = sorted(rows.loc[rows["mat_id"].duplicated(), "mat_id"])
        raise SystemExit("More than one row per sample at the nominal point: "
                         f"{dupes}.")

    for column in ("mpv_lo_MeV", "mpv_hi_MeV", "eps_geo_sd_pct"):
        if column not in rows.columns:
            raise SystemExit(f"all_metrics.csv has no {column} column, so the quoted "
                             "intervals would be guesses. Run python run_pipeline.py again.")

    for m in materials:
        for key in ("light_yield_min", "light_yield_max"):
            if key not in m:
                raise SystemExit(f"Material {m['id']} has no {key}; the p.e. bracket column "
                                 "would be a guess.")
    return t_nom, e_nom, rows


def check_optics(metrics: pd.DataFrame, cfg: dict) -> int:
    """Confirm the optical Monte Carlo used the photon count in the config.

    A run with too few photons makes every p.e. number noisier than the config
    says, and no other check would show it, so this is a hard stop.
    """
    column = "n_photons_optics"
    if column not in metrics.columns:
        raise SystemExit(f"all_metrics.csv has no {column} column, so the photon count "
                         "behind eps_geo cannot be checked. Run python run_pipeline.py again.")
    used = sorted({int(v) for v in metrics[column]})
    if len(used) != 1:
        raise SystemExit(f"all_metrics.csv mixes {len(used)} photon counts {used}; "
                         "the table must come from one optical run. Run python run_pipeline.py again.")

    try:
        want = int(cfg["optical_mc"]["n_photons"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Config has no integer optical_mc.n_photons ({exc}); "
                         "the photon count cannot be checked.")

    if used[0] != want:
        raise SystemExit(f"Optical efficiencies used {used[0]:,} photons per sample but the "
                         f"config says {want:,}. The p.e. column would not match the config. "
                         "Run python run_pipeline.py again, then rebuild the dataset.")
    return want


def check_dataset(metrics: pd.DataFrame, cfg: dict, config_name: str) -> tuple[dict, pd.DataFrame]:
    """Verify the dataset bundle is present, unedited and newer than its sources."""
    required = ("manifest.json", "events.csv", "runs_tidy.csv", "samples.csv",
                "fluka_crosscheck.csv", "RESULTS_SUMMARY.md")
    missing = [n for n in required if not (DATASET / n).exists()]
    if missing:
        raise SystemExit(f"results/dataset/ is incomplete: {missing}. "
                         "Run python tools/build_dataset.py first.")

    manifest = json.loads((DATASET / "manifest.json").read_text())
    for name, info in manifest.get("files", {}).items():
        path = DATASET / name
        if not path.exists() or sha256_of(path) != info["sha256"]:
            raise SystemExit(f"results/dataset/{name} no longer matches its manifest hash. "
                             "Run python tools/build_dataset.py again.")

    if manifest.get("config_used") != config_name:
        raise SystemExit(f"The dataset was built from {manifest.get('config_used')}, not "
                         f"{config_name}. Run python tools/build_dataset.py again.")
    if manifest.get("seed") != cfg.get("project", {}).get("seed"):
        raise SystemExit(f"The dataset seed ({manifest.get('seed')}) differs from the config "
                         f"seed ({cfg.get('project', {}).get('seed')}). "
                         "Run python tools/build_dataset.py again.")

    built = datetime.fromisoformat(manifest["generated_utc"])
    for source in (METRICS, RESULTS / "fluka_crosscheck_table.csv"):
        if not source.exists():
            continue
        mtime = datetime.fromtimestamp(source.stat().st_mtime, timezone.utc)
        if mtime > built + timedelta(seconds=5):
            raise SystemExit(f"{source.name} is newer than the dataset build "
                             f"({mtime:%Y-%m-%d %H:%M} > {built:%Y-%m-%d %H:%M}). "
                             "Run python tools/build_dataset.py, then this script.")

    if manifest.get("counts", {}).get("runs") != len(metrics):
        raise SystemExit(f"The dataset holds {manifest.get('counts', {}).get('runs')} runs but "
                         f"all_metrics.csv holds {len(metrics)}. Rebuild the dataset.")

    fluka = pd.read_csv(DATASET / "fluka_crosscheck.csv")
    # A table built at another thickness or energy would be presented as the
    # nominal cross-check, so the working point is checked, not assumed.
    for col, want, label in (
            ("thickness_mm", cfg["geometry"]["nominal_thickness_mm"], "thickness"),
            ("energy_GeV", cfg["beam"]["nominal_energy_GeV"], "energy")):
        if col in fluka.columns and not np.allclose(fluka[col].to_numpy(dtype=float), want):
            got = sorted({float(v) for v in fluka[col]})
            raise SystemExit(f"The FLUKA table is for {label} {got}, not the nominal "
                             f"{want:g}. Run fluka/compare_fluka.py at the nominal point, "
                             "then rebuild the dataset.")
    source_path = RESULTS / "fluka_crosscheck_table.csv"
    if source_path.exists():
        source = pd.read_csv(source_path)
        cols = [c for c in ("mpv_fluka_MeV", "theta_rms_fluka_mrad", "brem_fluka_pct")
                if c in source.columns]
        if len(source) != len(fluka) or not all(
                np.allclose(source[c].to_numpy(), fluka[c].to_numpy(), rtol=1e-9)
                for c in cols):
            raise SystemExit("results/dataset/fluka_crosscheck.csv differs from the FLUKA table "
                             "in results/. Run python tools/build_dataset.py again.")
    return manifest, fluka


def check_events(metrics: pd.DataFrame, manifest: dict) -> tuple[int, int, float | None]:
    """Read events.csv and confirm the headline numbers come from it.

    Returns (primary particles in total, per run, lowest recorded bremsstrahlung
    energy in MeV or None).
    """
    events = pd.read_csv(DATASET / "events.csv")
    if len(events) != manifest.get("counts", {}).get("event_rows"):
        raise SystemExit(f"events.csv holds {len(events):,} rows, the manifest "
                         f"{manifest.get('counts', {}).get('event_rows')}. "
                         "Run python tools/build_dataset.py again.")

    per_run = events.groupby("run_id").size()
    if per_run.nunique() != 1:
        raise SystemExit("Runs in events.csv do not all hold the same number of primaries "
                         f"({per_run.min()}–{per_run.max()}); the report quotes one number.")

    events = events.rename(columns={"sample_id": "mat_id"})
    key = ["mat_id", "thickness_mm", "energy_GeV"]
    counted = (events[events["triggered"] == 1].groupby(key).size()
               .rename("n_triggered").reset_index())
    merged = (metrics[key + ["n_triggered"]]
              .merge(counted, on=key, how="outer", suffixes=("_metrics", "_events")))
    if merged[[c for c in merged.columns if c.endswith(("_metrics", "_events"))]].isna().any().any() \
            or not (merged["n_triggered_metrics"] == merged["n_triggered_events"]).all():
        raise SystemExit("Triggered counts in all_metrics.csv differ from events.csv. "
                         "Run python tools/build_dataset.py again.")

    brem = events.loc[events["brem_photons"] > 0, "brem_energy_MeV"]
    lowest = float(brem.min()) if len(brem) and brem.min() > 0 else None
    return int(len(events)), int(per_run.iloc[0]), lowest


def check_figures(figures: list[tuple[Path, str]]) -> None:
    """Stop when a figure is missing or older than the metrics it illustrates."""
    metrics_time = METRICS.stat().st_mtime
    for path, _ in figures:
        if not path.exists():
            raise SystemExit(f"Figures are missing from results/: {path.name}. "
                             "Run python run_pipeline.py first.")
        if path.stat().st_mtime < metrics_time - 5:
            age = datetime.fromtimestamp(path.stat().st_mtime)
            made = datetime.fromtimestamp(metrics_time)
            raise SystemExit(f"{path.name} is older ({age:%Y-%m-%d %H:%M}) than "
                             f"all_metrics.csv ({made:%Y-%m-%d %H:%M}); the figure would not "
                             "match the table. Run python run_pipeline.py first.")


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------
def page(title: str) -> plt.Figure:
    fig = plt.figure(figsize=PAGE)
    fig.text(X, 0.945, title, fontsize=17, weight="bold", color=INK)
    fig.add_artist(plt.Line2D([0.08, 0.92], [0.933, 0.933], color=ACCENT, linewidth=1.4))
    return fig


def heading(fig: plt.Figure, y: float, text: str) -> float:
    fig.text(X, y, text, fontsize=10.5, weight="bold", color=ACCENT, va="top")
    return y - 0.026


def para(fig: plt.Figure, y: float, text: str, size: float = 9.0,
         chars: int = 98) -> float:
    """Write wrapped text at x=X and return the y of the next free line."""
    lines = textwrap.wrap(text, chars) or [""]
    for i, line in enumerate(lines):
        fig.text(X, y - i * size * 1.45 * PT, line, fontsize=size, color=INK, va="top")
    return y - len(lines) * size * 1.45 * PT


def block(fig: plt.Figure, y: float, lines: list[str], size: float = 9.0,
          chars: int = 98, gap: float = 0.002) -> float:
    for line in lines:
        y = para(fig, y, line, size=size, chars=chars) - gap
    return y + gap


def table(fig: plt.Figure, y_top: float, data: list[list[str]], header: list[str],
          col_widths: list[float], size: float = 8.0) -> float:
    """Draw a full-width table with its top edge at y_top; return the y below it."""
    height = (len(data) + 1) * (size * 2.1 * PT) + 0.008
    ax = fig.add_axes([TABLE_X, y_top - height, TABLE_W, height])
    ax.axis("off")
    tbl = ax.table(cellText=data, colLabels=header, cellLoc="center", colLoc="center",
                   colWidths=col_widths, bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(size)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#e6f2f0")
            cell.set_text_props(weight="bold", color=INK)
            cell.set_fontsize(size * 0.94)
        elif r % 2 == 0:
            cell.set_facecolor("#f9fafb")
        if c == 0:
            cell.set_text_props(ha="left")
    return y_top - height - 0.004


def image_panel(fig: plt.Figure, rect: list[float], path: Path, caption: str) -> None:
    """Draw a figure with its caption; the number comes from the file name."""
    match = re.match(r"fig(\d+)_", path.name)
    label = f"Fig. {match.group(1)} — {caption}" if match else caption
    ax = fig.add_axes(rect)
    ax.imshow(mpimg.imread(path))
    ax.axis("off")
    fig.text(rect[0], rect[1] - 0.020, label, fontsize=8.5, color=MUTED, va="top")


def footer(fig: plt.Figure, number: int, note: str = "") -> None:
    text = f"Page {number} of {PAGES}"
    fig.text(X, 0.042, f"{text} · {note}" if note else text, fontsize=7.5, color=MUTED)


def count_pages(path: Path) -> int:
    data = path.read_bytes()
    return data.count(b"/Type /Page") - data.count(b"/Type /Pages")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def short_label(row: pd.Series, is_control: bool) -> str:
    """'Bi-Nano PDMS (25 wt%, 1.27 g/cm3)' -> 'Bi-Nano PDMS 25 wt%'."""
    label = str(row["label"])
    name = label.split(" (")[0]
    if is_control:
        return f"{name} (control)"
    match = re.search(r"(\d+(?:\.\d+)?)\s*wt%", label)
    return f"{name} {match.group(1)} wt%" if match else name


def fluka_lines(fluka: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Agreement, disagreement and gap lines, computed from the table itself."""
    n = len(fluka)
    worst_mpv = float(fluka["delta_mpv_pct"].abs().max())
    lower = bool((fluka["delta_mpv_pct"] < 0).all())
    trig = float((fluka["trig_geant4_pct"] - fluka["trig_fluka_pct"]).abs().max())

    def over(col: str, limit: float) -> tuple[int, float]:
        hits = fluka[fluka[col].abs() > limit]
        return len(hits), float(hits[col].abs().max()) if len(hits) else 0.0

    n_mpv, _ = over("delta_mpv_pct", LIMITS["mpv_pct"])
    n_theta, worst_theta = over("delta_theta_pct", LIMITS["theta_pct"])
    n_brem, worst_brem = over("delta_brem_pct", LIMITS["brem_pct"])

    # The deposit is called agreement only when it sits inside the same 5% flag
    # fluka/compare_fluka.py prints, so a page cannot praise a gap it flags.
    deposit = (f"•  Energy deposit: worst {worst_mpv:.0f}% apart, FLUKA "
               f"{'consistently lower' if lower else 'not consistently lower'}")
    deposit += (f"; {n_mpv} of {n} outside the {LIMITS['mpv_pct']:.0f}% flag."
                if n_mpv else ".")
    theta_line = (f"•  Scattering angle: {n_theta} of {n} samples more than "
                  f"{LIMITS['theta_pct']:.0f}% apart, worst {worst_theta:+.0f}%."
                  if n_theta else
                  f"•  Scattering angle: all {n} samples within {LIMITS['theta_pct']:.0f}%.")
    brem_line = (f"•  Bremsstrahlung yield: {n_brem} of {n} samples more than "
                 f"{LIMITS['brem_pct']:.0f}% apart, worst {worst_brem:+.0f}%."
                 if n_brem else
                 f"•  Bremsstrahlung yield: all {n} samples within {LIMITS['brem_pct']:.0f}%.")

    agree = ([] if n_mpv else [deposit]) + ([] if n_theta else [theta_line]) \
        + ([] if n_brem else [brem_line]) + [
            f"•  Trigger rate: within {trig:.1f} points on all {n} samples."]
    disagree = ([deposit] if n_mpv else []) + ([theta_line] if n_theta else []) \
        + ([brem_line] if n_brem else [])
    if n_mpv or n_theta or n_brem:
        disagree.append("•  Cause not isolated yet: transport model, or the "
                        f"{SCATTER_TRIM_PCT:g}%-core trim on the Geant4 side.")

    if n_mpv == 0 and n_theta == 0 and n_brem == 0:
        gaps = [f"5.  Energy deposit, scattering and bremsstrahlung all sit inside the "
                f"cross-check limits ({LIMITS['mpv_pct']:.0f}%, "
                f"{LIMITS['theta_pct']:.0f}% and {LIMITS['brem_pct']:.0f}%)."]
    else:
        parts = []
        if n_mpv:
            parts.append(f"energy deposit {n_mpv} of {n} ({LIMITS['mpv_pct']:.0f}%)")
        if n_theta:
            parts.append(f"scattering {n_theta} of {n} ({LIMITS['theta_pct']:.0f}%)")
        if n_brem:
            parts.append(f"bremsstrahlung {n_brem} of {n} ({LIMITS['brem_pct']:.0f}%)")
        gaps = ["5.  Outside the cross-check limits: " + "; ".join(parts) + "."]
    return agree, disagree, gaps


def build() -> int:
    cfg, config_name = read_config()
    metrics = pd.read_csv(METRICS)
    t_nom, e_nom, nom = nominal_point(cfg, metrics)
    n_photons = check_optics(metrics, cfg)
    manifest, fluka = check_dataset(metrics, cfg, config_name)
    n_events, per_run, brem_min = check_events(metrics, manifest)

    if manifest.get("counts", {}).get("samples") != len(nom):
        raise SystemExit(f"The dataset describes {manifest.get('counts', {}).get('samples')} "
                         f"samples, the nominal point has {len(nom)}. Rebuild the dataset.")

    project = cfg.get("project", {}).get("name", "Results")
    stem = re.sub(r"[^A-Za-z0-9]+", "_", project).strip("_")
    out_pdf = RESULTS / f"{stem}_report.pdf"
    out_csv = RESULTS / f"{stem}_headline.csv"

    figures = [
        (RESULTS / "fig1_setup_3d.png",
         "Geometry as simulated: beam, sample disc, trigger paddles, readout."),
        (RESULTS / "fig2_landau_edep.png",
         "Energy deposit in the sample. The peak position is the number quoted as ΔE MPV."),
        (RESULTS / "fig3_sipm_yield.png",
         "Expected photoelectrons per sample, with the light-yield bracket."),
        (RESULTS / "fig4_scattering_brem.png",
         "Measured scattering angle against the Highland prediction, and the "
         "bremsstrahlung rate."),
    ]
    check_figures(figures)

    headline = pd.DataFrame({
        "sample": [short_label(r, r["mat_id"] == nom["mat_id"].iloc[0])
                   for _, r in nom.iterrows()],
        "sample_id": nom["mat_id"].to_numpy(),
        "density_g_cm3": nom["density_g_cm3"].round(3).to_numpy(),
        "t_over_X0_pct": nom["x_over_X0_pct"].round(2).to_numpy(),
        "mpv_edep_MeV": nom["mpv_MeV"].round(3).to_numpy(),
        "mpv_lo_MeV": nom["mpv_lo_MeV"].round(3).to_numpy(),
        "mpv_hi_MeV": nom["mpv_hi_MeV"].round(3).to_numpy(),
        "mpv_err_MeV": nom["mpv_err_MeV"].round(4).to_numpy(),
        "optical_eff_pct": nom["eps_geo_pct"].round(1).to_numpy(),
        "optical_eff_sd_pct": nom["eps_geo_sd_pct"].round(1).to_numpy(),
        "sipm_pe_nominal": nom["n_pe_nom"].round(0).astype(int).to_numpy(),
        "sipm_pe_low": nom["n_pe_min"].round(0).astype(int).to_numpy(),
        "sipm_pe_high": nom["n_pe_max"].round(0).astype(int).to_numpy(),
        "theta_rms_mrad": nom["rms_scatter_mrad"].round(3).to_numpy(),
        "highland_mrad": nom["highland_mrad"].round(3).to_numpy(),
        "brem_pct": nom["brem_rate_pct"].round(2).to_numpy(),
        "thickness_mm": t_nom,
        "energy_GeV": e_nom,
    })
    headline.to_csv(out_csv, index=False)

    # Facts about the run, all read from the data or the config.
    try:
        particle = cfg["project"]["particle"]
        seed = cfg["project"]["seed"]
        disc_mm = float(cfg["geometry"]["disc_diameter_mm"])
    except KeyError as exc:
        raise SystemExit(f"Config is missing {exc}; the report cannot describe the run.")

    built = manifest["generated_utc"][:16].replace("T", " ")
    n_runs = len(metrics)
    n_trig = int(metrics["n_triggered"].sum())
    runs_per_sample = len(nom) // len({r["mat_id"] for _, r in nom.iterrows()})
    thicknesses = sorted(metrics.loc[(metrics["energy_GeV"] - e_nom).abs() < 1e-6,
                                     "thickness_mm"].unique())
    energies = sorted(metrics.loc[(metrics["thickness_mm"] - t_nom).abs() < 1e-6,
                                  "energy_GeV"].unique())
    control = nom.iloc[0]
    ctrl_name = str(control["label"]).split(" (")[0]
    ctrl_pe = float(control["n_pe_nom"])
    agree, disagree, gap_lines = fluka_lines(fluka)

    n_fl = fluka["n_fluka"]
    fluka_primaries = (f"{int(n_fl.min()):,}" if n_fl.nunique() == 1
                       else f"{int(n_fl.min()):,}–{int(n_fl.max()):,}")

    with PdfPages(out_pdf) as pdf:
        # ---------------- page 1: headline ----------------
        fig = page(f"{project} simulation — results summary")
        y = para(fig, 0.900,
                 f"Thin-scintillator samples in a {e_nom:g} GeV {particle} beam, "
                 f"{disc_mm:g} mm disc. All numbers come from the run archive already on "
                 "disk; nothing was re-simulated for this report.", size=9.5)
        fig.text(X, y - 0.004,
                 f"Seed {seed} · dataset built {built} UTC · nominal point from {config_name}",
                 fontsize=8.5, color=MUTED, va="top")

        y = heading(fig, y - 0.045, "WHAT WAS RUN")
        y = para(fig, y,
                 f"{n_runs} runs on {plural(len(nom), 'sample', 'samples')}, {n_events:,} "
                 f"primary {particle} in total ({per_run:,} per run). {n_trig:,} events "
                 f"({100 * n_trig / n_events:.1f}%) passed the trigger; only those enter the "
                 "numbers below.")
        y = para(fig, y - 0.004,
                 f"Thickness scan {'/'.join(f'{t:g}' for t in thicknesses)} mm at the nominal "
                 f"energy; energy scan {'/'.join(f'{e:g}' for e in energies)} GeV at the "
                 "nominal thickness.")

        y = heading(fig, y - 0.040, f"HEADLINE TABLE — {e_nom:g} GeV, {t_nom:g} mm")
        rows = [[
            r["sample"],
            f"{r['t_over_X0_pct']:.2f}",
            f"{r['mpv_edep_MeV']:.3f} ({r['mpv_lo_MeV']:.3f}–{r['mpv_hi_MeV']:.3f})",
            f"{r['optical_eff_pct']:.1f} ± {r['optical_eff_sd_pct']:.1f}",
            f"{r['sipm_pe_nominal']} ({r['sipm_pe_low']}–{r['sipm_pe_high']})",
            f"{r['theta_rms_mrad']:.2f} / {r['highland_mrad']:.2f}",
            f"{r['brem_pct']:.1f}",
        ] for _, r in headline.iterrows()]
        y = table(fig, y - 0.006, rows,
                  ["Sample", "t/X0 (%)", "ΔE MPV (MeV) [95% CI]", "ε_geo (%)", "SiPM p.e.",
                   "θ RMS G4/Hill", "Brem (%)"],
                  [0.200, 0.090, 0.200, 0.110, 0.150, 0.165, 0.085], size=8.6)
        fig.text(X, y, "θ in mrad (Geant4 / Highland); bremsstrahlung as % of triggered events.",
                 fontsize=7.5, color=MUTED, va="top")
        y -= 0.020

        best = headline.sort_values("sipm_pe_nominal").iloc[-1]
        heavy = headline.sort_values("brem_pct").iloc[-1]
        y = heading(fig, y - 0.042, "WHAT STANDS OUT")
        y = block(fig, y, [
            f"•  Highest light yield: {best['sample']} at {best['sipm_pe_nominal']} p.e., "
            f"{best['sipm_pe_nominal'] / ctrl_pe:.2f}× the {ctrl_name} control ({ctrl_pe:.0f} p.e.).",
            f"•  Strongest bremsstrahlung tag: {heavy['sample']} at {heavy['brem_pct']:.1f}% of "
            f"triggered events, {heavy['brem_pct'] - control['brem_rate_pct']:.1f} points above control.",
            "•  The p.e. bracket is the assumed light-yield range for that material, "
            "not a statistical error.",
        ], size=9.5, chars=92, gap=0.003)

        y = heading(fig, y - 0.038, "HOW TO READ THE COLUMNS")
        brem_note = ("at least one bremsstrahlung photon"
                     + (f" (lowest recorded photon energy {brem_min:.2f} MeV)"
                        if brem_min is not None else ""))
        block(fig, y, [
            "ΔE MPV — most-probable energy deposit in the sample (Moyal fit; the bracket "
            "is a bootstrap 95% interval over triggered events).",
            f"ε_geo — share of generated photons that reach the readout face; mean over "
            f"{count_word(runs_per_sample)} "
            f"{'value' if runs_per_sample == 1 else 'values'} per sample, with the "
            "seed-to-seed spread.",
            f"θ RMS — planar scattering angle of the triggered core, trimmed at "
            f"{SCATTER_TRIM_PCT:g}%; Highland is the analytic prediction.",
            f"Brem — share of triggered events with {brem_note}.",
        ], size=8.5, chars=104, gap=0.001)

        footer(fig, 1, "full tables and caveats: "
                       f"{(DATASET / 'RESULTS_SUMMARY.md').relative_to(ROOT)}")
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- page 2: figures 1-2 ----------------
        fig = page("Setup and energy deposit")
        image_panel(fig, [0.08, 0.615, 0.84, 0.31], *figures[0])
        image_panel(fig, [0.06, 0.205, 0.88, 0.33], *figures[1])
        footer(fig, 2)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- page 3: figures 3-4 ----------------
        fig = page("Light yield and scattering")
        image_panel(fig, [0.05, 0.615, 0.90, 0.30], *figures[2])
        image_panel(fig, [0.05, 0.195, 0.90, 0.33], *figures[3])
        footer(fig, 3)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- page 4: cross-check + gaps ----------------
        fig = page("FLUKA cross-check and open gaps")
        y = para(fig, 0.900,
                 "A second, independent code (FLUKA) runs the same disc, paddles and beam with "
                 f"{fluka_primaries} primaries per sample. Agreement is the check. A "
                 "difference is a finding, not something to hide.", size=9.0)

        y = heading(fig, y - 0.040, "SIDE BY SIDE")
        rows = [[
            r["material"],
            f"{r['mpv_geant4_MeV']:.3f} / {r['mpv_fluka_MeV']:.3f}",
            f"{r['delta_mpv_pct']:+.1f}",
            f"{r['theta_rms_geant4_mrad']:.2f} / {r['theta_rms_fluka_mrad']:.2f}",
            f"{r['delta_theta_pct']:+.1f}",
            f"{r['brem_geant4_pct']:.1f} / {r['brem_fluka_pct']:.1f}",
            f"{r['delta_brem_pct']:+.1f}",
        ] for _, r in fluka.iterrows()]
        y = table(fig, y - 0.004, rows,
                  ["Material", "ΔE G4 / FLUKA", "Δ (%)", "θ G4 / FLUKA", "Δ (%)",
                   "Brem G4 / FLUKA", "Δ (%)"],
                  [0.21, 0.18, 0.09, 0.17, 0.09, 0.18, 0.08], size=7.8)
        fig.text(X, y, "ΔE in MeV, θ in mrad, bremsstrahlung in % of triggered events.",
                 fontsize=7.5, color=MUTED, va="top")
        y -= 0.028

        y = heading(fig, y - 0.030, "WHERE GEANT4 AND FLUKA AGREE")
        y = block(fig, y, agree)
        y = heading(fig, y - 0.032, "WHERE THEY DO NOT AGREE — DO NOT QUOTE AS VALIDATED")
        y = block(fig, y, disagree)

        y = heading(fig, y - 0.032, "OPEN GAPS IN THE DATA")
        y = block(fig, y, [
            f"1.  Optical efficiency has no error bar; "
            f"{count_word(runs_per_sample)} "
            f"{'value' if runs_per_sample == 1 else 'values'} per sample.",
            f"2.  {per_run:,} primaries per run is a verification-scale sample.",
            "3.  No systematics budget; only the light yield is bracketed.",
            "4.  No digitization: no SiPM saturation, cross-talk or electronics threshold.",
        ] + gap_lines, gap=0.001)

        y = heading(fig, y - 0.032, "DATA QUALITY")
        y = para(fig, y, f"{manifest.get('validation', {}).get('passed', 'n/a')} checks passed, "
                         f"{len(manifest.get('validation', {}).get('failed', []))} failed on the "
                         f"dataset this report was built from ({built} UTC).")
        y_end = para(fig, y - 0.002,
                     f"{(DATASET / 'events.csv').relative_to(ROOT)} is the ground truth; every "
                     "table here is derived from it, and the dataset hashes and trigger counts "
                     "were verified before this page was drawn.", chars=96)
        if y_end < 0.055:
            raise SystemExit("Page 4 text reaches the footer; shorten a bullet before shipping.")

        footer(fig, 4, f"generated by {Path(__file__).relative_to(ROOT)} from results/ on disk")
        pdf.savefig(fig)
        plt.close(fig)

    if out_pdf.exists():
        drawn = count_pages(out_pdf)
        if drawn != PAGES:
            out_pdf.unlink()
            raise SystemExit(f"The report came out with {drawn} pages but the footers say "
                             f"{PAGES}; deleted {out_pdf.name}.")

    print(f"nominal point   : {e_nom:g} GeV, {t_nom:g} mm ({config_name})")
    print(f"optics          : {n_photons:,} photons per sample (checked against the config)")
    print(f"wrote {out_pdf.relative_to(ROOT)}  ({out_pdf.stat().st_size / 1024:.0f} kB)")
    print(f"wrote {out_csv.relative_to(ROOT)}  ({len(headline)} rows)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(build())
    except SystemExit as exc:
        # A guard that fires inside PdfPages still leaves a partial file behind.
        out = RESULTS / "PEBBLE_report.pdf"
        if exc.code not in (0, None) and out.exists() and count_pages(out) != PAGES:
            out.unlink()
        raise
