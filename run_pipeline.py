#!/usr/bin/env python3
"""
Master orchestrator for the thin-scintillator framework.

1. Builds src/sim.cc with CMake (incremental).
2. Runs the Geant4 sweeps from config in parallel.
3. Runs the vectorized 3D optical photon Monte Carlo from src/optical_mc.py.
4. Fits Moyal/Landau MPVs, cross-checks Geant4 scattering against the Highland
   formula, and writes results/fig1..fig4.png plus results/summary_table.md.

The configuration is read from config.local.json when it exists (private
formulations) and otherwise from config.json (the generic template).
"""

import argparse
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.stats import moyal

from src.optical_mc import simulate_optical_collection

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"
RESULTS_DIR = ROOT / "results"
DATA_DIR = RESULTS_DIR / "raw_csv"
PAPER_DIR = RESULTS_DIR / "paper"
BIN_PATH = BUILD_DIR / "thin_scint_sim"

# Percentile that cuts the Rutherford tails before the planar RMS is taken.
# The report quotes this number in words, so it lives here only.
SCATTER_TRIM_PCT = 98.0

# Energy-loss fit window. The lower bound is absolute, not a percentage, so the
# generated summary describes this floor and the upper trim, not "the lowest 1%".
FIT_LOWER_MEV = 0.01
FIT_UPPER_PCT = 98.5

# The quoted error on the MPV is a bootstrap interval on the mode; scale/sqrt(N)
# is kept only as a fit diagnostic because it is not a standard error.
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_CI_PCT = 95.0

# Independent photon streams per (sample, thickness). The spread between them is
# the only honest uncertainty on the collection efficiency.
OPTICS_SEEDS = 5


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def load_config():
    """Read the private config when present, else the public template.

    config.local.json is gitignored and holds the real material definitions;
    config.json ships a generic, non-proprietary template so a fresh clone runs
    out of the box.
    """
    local = ROOT / "config.local.json"
    path = local if local.exists() else ROOT / "config.json"
    if not path.exists():
        raise SystemExit(f"no configuration file at {path}")
    return json.loads(path.read_text()), path


def composition_arg(composition):
    """{'C': 8, 'H': 8} -> 'C:8,H:8', the notation src/sim.cc parses."""
    return ",".join(f"{element}:{float(count):g}" for element, count in composition.items())


# ---------------------------------------------------------------------------
# Sweep definition
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Beam:
    """Beamline constants shared by every job."""

    particle: str
    spread_GeV: float
    spot_mm: float
    disc_mm: float


@dataclass(frozen=True)
class Job:
    """One Geant4 run: a material sample in the beam."""

    mat_id: str
    material: str
    nist_material: str
    filler_composition: str
    filler_density: float
    matrix_composition: str
    matrix_density: float
    loading: float
    thickness: float
    energy: float
    events: int
    seed: int
    out_csv: Path
    beam: Beam

    @property
    def tag(self) -> str:
        return f"{self.mat_id}_t{self.thickness:.1f}mm_E{self.energy:.1f}GeV"


def build_jobs(cfg, events):
    """Thickness scan at nominal energy, then energy scan at nominal thickness."""
    beam = Beam(
        particle=cfg["project"]["particle"],
        spread_GeV=cfg["beam"]["energy_spread_GeV"],
        spot_mm=cfg["beam"]["beam_diameter_mm"],
        disc_mm=cfg["geometry"]["disc_diameter_mm"],
    )
    nom_E = cfg["beam"]["nominal_energy_GeV"]
    nom_T = cfg["geometry"]["nominal_thickness_mm"]

    jobs, seen = [], set()
    seed = cfg["project"]["seed"]
    for mat in cfg["materials"]:
        samples = [(t, nom_E) for t in cfg["geometry"]["thickness_scan_mm"]]
        samples += [(nom_T, e) for e in cfg["beam"]["energy_scan_GeV"]]
        for thickness, energy in samples:
            key = (mat["id"], thickness, energy)
            if key in seen:
                continue
            seen.add(key)
            tag = f"{mat['id']}_t{thickness:.1f}mm_E{energy:.1f}GeV"
            filler = mat.get("filler")
            matrix = mat.get("matrix")
            jobs.append(Job(
                mat_id=mat["id"],
                material=mat["id"],
                nist_material=mat.get("nist_material", ""),
                filler_composition=composition_arg(filler["composition"]) if filler else "",
                filler_density=float(filler["density_g_cm3"]) if filler else 0.0,
                matrix_composition=composition_arg(matrix["composition"]) if matrix else "",
                matrix_density=float(matrix["density_g_cm3"]) if matrix else 0.0,
                loading=mat["loading_wt"],
                thickness=thickness,
                energy=energy,
                events=events,
                seed=seed,
                out_csv=DATA_DIR / f"{tag}.csv",
                beam=beam,
            ))
            seed += 17
    return jobs


# ---------------------------------------------------------------------------
# Geant4
# ---------------------------------------------------------------------------
def build():
    """Configure and build the Geant4 executable (CMake is incremental)."""
    print("[1/4] Building the Geant4 executable...")
    subprocess.run(["cmake", "-S", str(ROOT), "-B", str(BUILD_DIR)], check=True)
    subprocess.run(["cmake", "--build", str(BUILD_DIR), "--parallel"], check=True)


def run(job):
    command = [
        str(BIN_PATH),
        "--material", job.material,
        "--loading", f"{job.loading:.4f}",
        "--thickness", f"{job.thickness:.3f}",
        "--diameter", f"{job.beam.disc_mm:.3f}",
        "--energy", f"{job.energy:.3f}",
        "--espread", f"{job.beam.spread_GeV:.3f}",
        "--beam-diam", f"{job.beam.spot_mm:.3f}",
        "--particle", job.beam.particle,
        "--events", str(job.events),
        "--seed", str(job.seed),
        "--out", str(job.out_csv),
    ]
    if job.filler_composition:
        command += [
            "--filler-composition", job.filler_composition,
            "--filler-density", f"{job.filler_density:.6g}",
            "--matrix-composition", job.matrix_composition,
            "--matrix-density", f"{job.matrix_density:.6g}",
        ]
    elif job.nist_material:
        command += ["--nist-material", job.nist_material]

    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return job.tag, job.out_csv


# ---------------------------------------------------------------------------
# Optics and analysis helpers
# ---------------------------------------------------------------------------
def optical_efficiency(cfg, thickness, rindex, abs_mm, scat_mm, n_photons, seed):
    o, g = cfg["optical_mc"], cfg["geometry"]
    return simulate_optical_collection(
        disc_diameter_mm=g["disc_diameter_mm"],
        thickness_mm=thickness,
        trigger_xy_mm=g["trigger_xy_mm"],
        sipm_xy_mm=g["sipm_xy_mm"],
        rindex=rindex,
        abs_length_mm=abs_mm,
        scat_length_mm=scat_mm,
        grease_rindex=o["grease_rindex"],
        sipm_epoxy_rindex=o["sipm_epoxy_rindex"],
        esr_reflectivity=o["esr_reflectivity"],
        n_photons=n_photons,
        max_bounces=o["max_bounces"],
        seed=seed,
    )


def optical_efficiency_spread(cfg, thickness, rindex, abs_mm, scat_mm, n_photons, seed):
    """Collection efficiency as (mean, spread) over OPTICS_SEEDS photon streams."""
    values = [optical_efficiency(cfg, thickness, rindex, abs_mm, scat_mm, n_photons, seed + k)
              for k in range(OPTICS_SEEDS)]
    spread = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return float(np.mean(values)), spread


def closest_clear_sample(cfg, mie_ctrl):
    """The sample whose optics most resemble the hazy control.

    Only used when `mie_control.compare_material` is unset, so the hazy-vs-clear
    sentence always pairs the control with a sample that differs mainly in
    scattering length instead of with whichever entry happens to be last.
    """
    def distance(mat):
        return (abs(mat["rindex"] - mie_ctrl["rindex"])
                + abs(mat["abs_length_mm"] - mie_ctrl["abs_length_mm"])
                / max(mie_ctrl["abs_length_mm"], 1.0))

    return min(cfg["materials"], key=distance)


def highland_mrad(energy_GeV, x_over_X0):
    """PDG Highland formula for the planar RMS scattering angle [mrad]."""
    if x_over_X0 <= 0:
        return 0.0
    theta0_rad = (13.6 / (energy_GeV * 1000.0)) * np.sqrt(x_over_X0) * (1.0 + 0.038 * np.log(x_over_X0))
    return float(theta0_rad * 1000.0)


def fit_moyal_mpv(edep_MeV):
    """Moyal mode of the energy-loss spectrum, with a bootstrap 95% interval.

    The Moyal distribution approximates the Landau core; its location parameter
    estimates the most-probable energy deposit. A bootstrap over triggered
    events is the interval the paper quotes, because the fit has no usable
    analytic standard error on its location parameter.
    """
    edep_MeV = np.asarray(edep_MeV, dtype=float)
    valid = edep_MeV[(edep_MeV > FIT_LOWER_MEV) &
                     (edep_MeV < np.percentile(edep_MeV, FIT_UPPER_PCT))]
    if valid.size < 20:
        raise SystemExit(f"Moyal fit needs at least 20 events in the window, got {valid.size}")

    loc, scale = moyal.fit(valid)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, valid.size, size=(BOOTSTRAP_RESAMPLES, valid.size))
    modes = np.array([moyal.fit(valid[index])[0] for index in draws])
    lo, hi = np.percentile(modes, [50.0 - BOOTSTRAP_CI_PCT / 2.0, 50.0 + BOOTSTRAP_CI_PCT / 2.0])
    return {
        "mpv_MeV": float(loc),
        "mpv_lo_MeV": float(lo),
        "mpv_hi_MeV": float(hi),
        "moyal_scale": float(scale),
        "mpv_fit_err_MeV": float(scale / np.sqrt(valid.size)),
    }


def collect_metrics(cfg, jobs, optics, optics_sd, nom_E, nom_T, n_photons):
    """Per-job physics metrics plus the nominal spectra used by the figures."""
    opt_cfg = cfg["optical_mc"]
    pde = opt_cfg["sipm_pde_450nm"]
    materials = {m["id"]: m for m in cfg["materials"]}

    rows, nominal = [], {}
    for job in jobs:
        if not job.out_csv.exists():
            raise SystemExit(f"Missing {job.out_csv}; run without --skip-geant4 first.")
        meta = json.loads(Path(f"{job.out_csv}.meta.json").read_text())
        trig = pd.read_csv(job.out_csv).query("triggered == 1")
        fit = fit_moyal_mpv(trig["edep_DUT_MeV"].to_numpy())
        mpv = fit["mpv_MeV"]

        # Planar RMS, trimmed at the 98% core to suppress hard Rutherford tails
        # (the regime the Highland formula describes).
        sx = trig["scatter_x_mrad"].to_numpy()
        sy = trig["scatter_y_mrad"].to_numpy()
        core_x = sx[np.abs(sx) < np.percentile(np.abs(sx), SCATTER_TRIM_PCT)]
        core_y = sy[np.abs(sy) < np.percentile(np.abs(sy), SCATTER_TRIM_PCT)]

        mat = materials[job.mat_id]
        eps_geo = optics[(job.mat_id, job.thickness)]
        eps_sd = optics_sd[(job.mat_id, job.thickness)]
        rows.append({
            "mat_id": job.mat_id,
            "label": mat["label"],
            "color": mat["color"],
            "thickness_mm": job.thickness,
            "energy_GeV": job.energy,
            "n_triggered": len(trig),
            "density_g_cm3": meta["density_g_cm3"],
            "radlen_mm": meta["radlen_mm"],
            "x_over_X0_pct": 100.0 * meta["x_over_X0"],
            "mpv_MeV": mpv,
            "mpv_lo_MeV": fit["mpv_lo_MeV"],
            "mpv_hi_MeV": fit["mpv_hi_MeV"],
            "moyal_scale": fit["moyal_scale"],
            "mpv_err_MeV": fit["mpv_fit_err_MeV"],
            "eps_geo_pct": 100.0 * eps_geo,
            "eps_geo_sd_pct": 100.0 * eps_sd,
            "eps_geo_seeds": OPTICS_SEEDS,
            # Photon count behind eps_geo; the report checks it against the config.
            "n_photons_optics": n_photons,
            "n_pe_nom": mpv * mat["light_yield_nominal"] * eps_geo * pde,
            "n_pe_min": mpv * mat["light_yield_min"] * eps_geo * pde,
            "n_pe_max": mpv * mat["light_yield_max"] * eps_geo * pde,
            "rms_scatter_mrad": float(np.sqrt(0.5 * (np.mean(core_x**2) + np.mean(core_y**2)))),
            "highland_mrad": highland_mrad(job.energy, meta["x_over_X0"]),
            "brem_rate_pct": float(100.0 * np.mean(trig["brem_photons"] > 0)),
        })
        if job.thickness == nom_T and job.energy == nom_E:
            nominal[job.mat_id] = trig

    return pd.DataFrame(rows), nominal


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_setup_3d(cfg):
    """3D schematic of the telescope, trigger paddles, DUT, SiPM and calorimeter."""
    fig = plt.figure(figsize=(10, 5.2), dpi=300)
    ax = fig.add_subplot(111, projection="3d")

    def draw_box(z_center, dx, dy, dz, color, alpha=0.55):
        x0, x1 = -dx / 2, dx / 2
        y0, y1 = -dy / 2, dy / 2
        z0, z1 = z_center - dz / 2, z_center + dz / 2
        verts = [
            [(z0, x0, y0), (z0, x1, y0), (z0, x1, y1), (z0, x0, y1)],
            [(z1, x0, y0), (z1, x1, y0), (z1, x1, y1), (z1, x0, y1)],
            [(z0, x0, y0), (z1, x0, y0), (z1, x1, y0), (z0, x1, y0)],
            [(z0, x0, y1), (z1, x0, y1), (z1, x1, y1), (z0, x1, y1)],
            [(z0, x0, y0), (z1, x0, y0), (z1, x0, y1), (z0, x0, y1)],
            [(z0, x1, y0), (z1, x1, y0), (z1, x1, y1), (z0, x1, y1)],
        ]
        ax.add_collection3d(Poly3DCollection(verts, facecolors=color, edgecolors="k", linewidths=0.4, alpha=alpha))

    draw_box(-60, 10, 10, 2, "#2563EB", 0.7)   # S1
    draw_box(+60, 10, 10, 2, "#2563EB", 0.7)   # S2
    for zt in [-42, -30, -18, 18, 30, 42]:     # silicon beam telescope
        draw_box(zt, 20, 20, 0.8, "#64748B", 0.30)

    R = cfg["geometry"]["disc_diameter_mm"] / 2.0
    theta = np.linspace(0, 2 * np.pi, 48)
    xc, yc = R * np.cos(theta), R * np.sin(theta)
    for zface in (-1.0, +1.0):                 # DUT disc faces
        verts = [list(zip(np.full_like(xc, zface), xc, yc))]
        ax.add_collection3d(Poly3DCollection(verts, facecolors="#EA580C", edgecolors="#7C2D12", alpha=0.85))

    draw_box(1.5, 3, 3, 1.0, "#10B981", 0.95)  # SiPM
    draw_box(105, 35, 35, 30, "#CA8A04", 0.35)  # calorimeter front section

    rng = np.random.default_rng(7)
    for _ in range(12):                        # sample beam tracks
        x0, y0 = rng.uniform(-4, 4, 2)
        sx, sy = rng.normal(0, 0.02, 2)
        ax.plot([-90, 0, 105], [x0, x0, x0 + sx * 105], [y0, y0, y0 + sy * 105],
                color="#EF4444", linewidth=0.9, alpha=0.75)

    # Labels sit in two clearly separated bands (above / below the beam axis) so
    # the oblique projection cannot stack them on top of each other.
    above = dict(ha="center", va="bottom", fontsize=8)
    below = dict(ha="center", va="top", fontsize=8)
    ax.text(-74, 0, 22, "S1 Trigger\n(Plastic)", color="#1D4ED8", weight="bold", **above)
    ax.text(58, 0, 22, "S2 Trigger", color="#1D4ED8", weight="bold", **above)
    ax.text(-80, 0, -22, "3x Si Telescope", color="#334155", **below)
    ax.text(8, 0, -22, f"DUT Disc ({2 * R:.0f} mm)\n+ {cfg['geometry']['sipm_xy_mm']:.0f}x{cfg['geometry']['sipm_xy_mm']:.0f} mm SiPM", color="#C2410C", weight="bold", **below)
    ax.text(100, 0, -22, "Pb-Glass\nCalorimeter", color="#854D0E", weight="bold", **below)

    ax.set_xlim(-95, 125)
    ax.set_ylim(-25, 25)
    ax.set_zlim(-25, 25)
    ax.set_xlabel("Beam Axis Z [mm]")
    ax.set_ylabel("X [mm]")
    ax.set_zlabel("Y [mm]")
    ax.view_init(elev=22, azim=-62)
    ax.set_title(f"{cfg['project']['name']} Test-Beam Geometry ({cfg['project']['facility']}) — "
                 f"{cfg['beam']['nominal_energy_GeV']:.0f} GeV {cfg['project']['particle']}",
                 pad=12, weight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig1_setup_3d.png", dpi=300)
    plt.close()


def plot_energy_deposition(summary, nominal, cfg, energy, thickness):
    """Overlaid energy-deposition spectra at nominal energy and thickness."""
    values = np.concatenate([nominal[m["id"]]["edep_DUT_MeV"].to_numpy() for m in cfg["materials"]])
    lo, hi = 0.0, float(np.percentile(values, 99.5))
    x_grid = np.linspace(lo, hi, 400)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    for mat in cfg["materials"]:
        row = summary[(summary["mat_id"] == mat["id"])
                      & (summary["thickness_mm"] == thickness)
                      & (summary["energy_GeV"] == energy)].iloc[0]
        vals = nominal[mat["id"]]["edep_DUT_MeV"].to_numpy()
        ax.hist(vals, bins=75, range=(lo, hi), density=True, histtype="stepfilled",
                alpha=0.22, color=mat["color"])
        ax.hist(vals, bins=75, range=(lo, hi), density=True, histtype="step",
                linewidth=1.5, color=mat["color"],
                label=f"{mat['label']}  |  MPV = {row['mpv_MeV']:.2f} MeV")
        ax.plot(x_grid, moyal.pdf(x_grid, row["mpv_MeV"], row["moyal_scale"]),
                "--", color=mat["color"], linewidth=1.4)

    ax.set_xlabel(f"Energy Deposited in {thickness:.0f} mm DUT Disc, ΔE [MeV]")
    ax.set_ylabel("Normalized Probability Density [MeV⁻¹]")
    ax.set_title(f"{cfg['project']['facility']} {energy:.0f} GeV {cfg['project']['particle']} "
                 f"Energy Deposition (S₁ ∩ S₂ Triggered) with Moyal/Landau Fits", weight="bold")
    ax.legend(frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig2_landau_edep.png", dpi=300)
    plt.close()


def save_panel(ax, stem):
    """Write one axis on its own, for a paper figure that carries one claim."""
    fig = ax.get_figure()
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(PAPER_DIR / f"{stem}.{ext}", bbox_inches=box.expanded(1.03, 1.05), dpi=300)


def plot_sipm_yield(summary, optics, optics_sd, mie_eps, mie_sd, cfg, energy, thickness,
                    paper=False):
    """SiPM photoelectron yield vs. thickness, and Rayleigh vs. Mie collection."""
    opt_cfg = cfg["optical_mc"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=300,
                                   gridspec_kw={"width_ratios": [1.7, 1.0]})

    for mat in cfg["materials"]:
        sub = summary[(summary["mat_id"] == mat["id"])
                      & (summary["energy_GeV"] == energy)].sort_values("thickness_mm")
        ax1.plot(sub["thickness_mm"], sub["n_pe_nom"], "o-", color=mat["color"],
                 linewidth=2.0, label=mat["label"])
        ax1.fill_between(sub["thickness_mm"], sub["n_pe_min"], sub["n_pe_max"],
                         color=mat["color"], alpha=0.16)
    ax1.axhline(opt_cfg["trigger_threshold_pe"], color="#DC2626", linestyle="--", linewidth=1.5,
                label=f"Control Threshold ({opt_cfg['trigger_threshold_pe']:.0f} p.e., not a measured limit)")
    ax1.set_xticks(cfg["geometry"]["thickness_scan_mm"])
    ax1.set_xlabel("DUT Disc Thickness [mm]")
    ax1.set_ylabel("Expected SiPM Signal [Photoelectrons / e⁻]")
    ax1.set_title(f"SiPM Signal Yield (PDE = {100.0 * opt_cfg['sipm_pde_450nm']:.0f}%)", weight="bold")
    ax1.legend(frameon=True, fontsize=8)

    def short_label(text):
        """Keep the bar axis readable without hardcoding any material name.

        The loading is kept: two samples of one family share a name but differ in
        wt%, and identical labels stack two bars on one category.
        """
        name = text.split(" (")[0]
        match = re.search(r"(\d+(?:\.\d+)?)\s*wt%", text)
        if match:
            name = f"{name} {match.group(1)} wt%"
        return name.replace(" ", "\n", 1) if len(name) > 12 else name

    bars = [("Hazy\ncontrol", mie_eps, mie_sd, "#94A3B8")]
    bars += [(short_label(mat["label"]), optics[(mat["id"], thickness)],
              optics_sd[(mat["id"], thickness)], mat["color"])
             for mat in cfg["materials"]]
    rects = ax2.bar([b[0] for b in bars], [100.0 * b[1] for b in bars],
                    yerr=[100.0 * b[2] for b in bars], capsize=3,
                    color=[b[3] for b in bars], edgecolor="k", linewidth=0.6)
    for rect, (_, eps, _sd, _color) in zip(rects, bars):
        ax2.text(rect.get_x() + rect.get_width() / 2, 100.0 * eps + 0.5, f"{100.0 * eps:.1f}%",
                 ha="center", va="bottom", fontsize=8.5, weight="bold")
    ax2.set_ylabel("Optical Collection Efficiency ε_geo [%]")
    ax2.set_title(f"Optical Collection $\\epsilon_{{\\text{{geo}}}}$\n"
                  f"({thickness:.0f} mm Disc → 3×3 mm² SiPM, {OPTICS_SEEDS} seeds)",
                  weight="bold", fontsize=11)
    ax2.tick_params(axis="x", labelsize=8, labelrotation=25)

    fig.tight_layout()
    plt.savefig(RESULTS_DIR / "fig3_sipm_yield.png", dpi=300)
    if paper:
        save_panel(ax1, "fig_yield_vs_thickness")
        save_panel(ax2, "fig_collection_efficiency")
    plt.close()


def plot_scattering(summary, cfg, thickness, paper=False):
    """MCS angle vs. the Highland formula, and Bremsstrahlung rate vs. beam energy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=300)
    for mat in cfg["materials"]:
        sub = summary[(summary["mat_id"] == mat["id"])
                      & (summary["thickness_mm"] == thickness)].sort_values("energy_GeV")
        ax1.plot(sub["energy_GeV"], sub["rms_scatter_mrad"], "o-", color=mat["color"],
                 linewidth=2.0, label=f"{mat['label']} (Geant4)")
        ax1.plot(sub["energy_GeV"], sub["highland_mrad"], "--", color=mat["color"],
                 alpha=0.65, linewidth=1.2)
        ax2.plot(sub["energy_GeV"], sub["brem_rate_pct"], "s-", color=mat["color"],
                 linewidth=2.0, label=mat["label"])

    ax1.plot([], [], "k--", label="Analytical Highland Theory")
    ax1.set_xlabel("Beam Energy [GeV]")
    ax1.set_ylabel("Planar RMS Scattering Angle θ_RMS [mrad]")
    ax1.set_title(f"Multiple Coulomb Scattering ({thickness:.0f} mm Disc)", weight="bold")
    ax1.legend(frameon=True, fontsize=7.5)

    ax2.set_xlabel("Beam Energy [GeV]")
    ax2.set_ylabel("Events with Bremsstrahlung γ > 1 MeV [%]")
    ax2.set_title(f"High-Z Bremsstrahlung Signature ({thickness:.0f} mm Disc)", weight="bold")
    ax2.legend(frameon=True, fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig4_scattering_brem.png", dpi=300)
    if paper:
        save_panel(ax1, "fig_scattering_highland")
        save_panel(ax2, "fig_bremsstrahlung")
    plt.close()


def write_summary_table(summary, optics, optics_sd, mie_eps, mie_sd, mie_ctrl, cfg, energy, thickness):
    """Proposal-ready Markdown benchmark table for the nominal configuration."""
    nominal = summary[(summary["thickness_mm"] == thickness) & (summary["energy_GeV"] == energy)]
    lines = [
        f"# {cfg['project']['name']} Simulation Summary ({cfg['project']['facility']}, "
        f"{energy:.0f} GeV {cfg['project']['particle']}, {thickness:.0f} mm Disc)\n",
        "| Material | Density (g/cm³) | $X_0$ (mm) | $x/X_0$ (%) | Landau MPV ΔE (MeV), 95% CI "
        "| Optical $\\epsilon_{\\text{geo}}$ (%) "
        "| Expected SiPM Yield (p.e.) "
        "| Geant4 $\\theta_{\\text{RMS}}$ (mrad) | Highland $\\theta_0$ (mrad) | Brem γ >1 MeV (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in nominal.iterrows():
        lines.append(
            f"| {r['label']} | {r['density_g_cm3']:.2f} | {r['radlen_mm']:.1f} | {r['x_over_X0_pct']:.2f}% "
            f"| {r['mpv_MeV']:.3f} ({r['mpv_lo_MeV']:.3f}–{r['mpv_hi_MeV']:.3f}) "
            f"| {r['eps_geo_pct']:.1f} ± {r['eps_geo_sd_pct']:.1f} "
            f"| **{r['n_pe_nom']:.0f}** ({r['n_pe_min']:.0f}–{r['n_pe_max']:.0f}) "
            f"| {r['rms_scatter_mrad']:.2f} | {r['highland_mrad']:.2f} | {r['brem_rate_pct']:.2f}% |"
        )

    compare_id = mie_ctrl.get("compare_material")
    if compare_id not in {m["id"] for m in cfg["materials"]}:
        compare_id = closest_clear_sample(cfg, mie_ctrl)["id"]
    rayleigh = optics[(compare_id, thickness)]
    rayleigh_sd = optics_sd[(compare_id, thickness)]
    lines.append(
        f"\n*Hazy vs. clear scattering ({thickness:.0f} mm disc):* the clear `{compare_id}` "
        f"sample collects **{rayleigh / max(mie_eps, 1e-6):.2f}×** more light than the hazy "
        f"control (`scat_length = {mie_ctrl['scat_length_mm']} mm`, "
        f"`abs_length = {mie_ctrl['abs_length_mm']} mm`): "
        f"$\\epsilon_{{\\text{{geo}}}} = {100.0 * rayleigh:.1f} \\pm {100.0 * rayleigh_sd:.1f}\\%$ "
        f"against {100.0 * mie_eps:.1f} \\pm {100.0 * mie_sd:.1f}\\% for the hazy control, "
        f"both {thickness:.0f} mm thick and read out by the same SiPM."
    )
    (RESULTS_DIR / "summary_table.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--smoke-test", action="store_true", help="fast 2,000-event verification run")
    parser.add_argument("--skip-geant4", action="store_true", help="reuse cached CSVs, re-run optics and plots")
    parser.add_argument("--paper-figures", action="store_true",
                        help="also write one file per panel to results/paper/")
    args = parser.parse_args()

    cfg, config_path = load_config()
    print(f"Configuration: {config_path.name}")
    RESULTS_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    events = cfg["project"]["events_smoke" if args.smoke_test else "events_full"]
    nom_E = cfg["beam"]["nominal_energy_GeV"]
    nom_T = cfg["geometry"]["nominal_thickness_mm"]
    jobs = build_jobs(cfg, events)

    if args.skip_geant4:
        print(f"[2/4] Reusing {len(jobs)} cached Geant4 CSVs (--skip-geant4)")
    else:
        build()
        print(f"[2/4] Running {len(jobs)} Geant4 sweeps ({events:,} events each) "
              f"across {cfg['project']['max_workers']} workers...")
        with ProcessPoolExecutor(max_workers=cfg["project"]["max_workers"]) as pool:
            for tag, path in pool.map(run, jobs):
                print(f"   ✓ {tag} -> {path.name}")

    print("[3/4] Running the 3D optical photon Monte Carlo...")
    opt_cfg = cfg["optical_mc"]
    n_photons = 25_000 if args.smoke_test else opt_cfg["n_photons"]
    base_seed = cfg["project"]["seed"]
    optics, optics_sd = {}, {}
    for mat in cfg["materials"]:
        for t in cfg["geometry"]["thickness_scan_mm"]:
            mean_eps, sd_eps = optical_efficiency_spread(
                cfg, t, mat["rindex"], mat["abs_length_mm"], mat["scat_length_mm"],
                n_photons, base_seed)
            optics[(mat["id"], t)] = mean_eps
            optics_sd[(mat["id"], t)] = sd_eps
    mie_ctrl = opt_cfg["mie_control"]
    mie_eps, mie_sd = optical_efficiency_spread(
        cfg, nom_T, mie_ctrl["rindex"], mie_ctrl["abs_length_mm"], mie_ctrl["scat_length_mm"],
        n_photons, base_seed + 99)

    print("[4/4] Generating 300-DPI figures and summary_table.md...")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    summary, nominal = collect_metrics(cfg, jobs, optics, optics_sd, nom_E, nom_T, n_photons)
    summary.to_csv(RESULTS_DIR / "all_metrics.csv", index=False)

    plot_setup_3d(cfg)
    plot_energy_deposition(summary, nominal, cfg, nom_E, nom_T)
    plot_sipm_yield(summary, optics, optics_sd, mie_eps, mie_sd, cfg, nom_E, nom_T,
                    paper=args.paper_figures)
    plot_scattering(summary, cfg, nom_T, paper=args.paper_figures)
    write_summary_table(summary, optics, optics_sd, mie_eps, mie_sd, mie_ctrl, cfg, nom_E, nom_T)

    print("\nDone! Inspect results/summary_table.md and results/fig1..fig4.png.")


if __name__ == "__main__":
    main()
