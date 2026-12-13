#!/usr/bin/env python3
"""Copy the numbers a paper needs into one folder for a tagged release.

Writes ``dist/<tag>/``:

    headline.csv    per-sample results at the nominal point
    samples.csv     every input needed to rebuild each sample
    README.md       what the files are, and what produced them
    SHA256SUMS      checksums of the three files above

``results/`` and ``config.local.json`` are gitignored, so a link to them 404s.
Attach this folder to a GitHub release or a Zenodo record and point the paper at
the tag, never at a path inside the repository. Nothing is recomputed: the
headline table comes from ``tools/build_report.py``, the sample table from the
config that produced it.

Usage:
    python tools/build_report.py
    python tools/export_release.py --tag v1.0.0
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_pipeline import load_config

RESULTS = ROOT / "results"

SAMPLE_COLUMNS = ["mat_id", "label", "loading_wt", "filler", "matrix", "density_g_cm3",
                  "radlen_mm", "x_over_X0_pct", "rindex", "abs_length_mm", "scat_length_mm",
                  "light_yield_min", "light_yield_nominal", "light_yield_max"]


def composition(entry):
    if not entry:
        return ""
    return " ".join(f"{el}{int(n)}" if float(n).is_integer() else f"{el}{n}"
                    for el, n in entry["composition"].items())


def sample_table(cfg, metrics):
    """Sample inputs from the config, with the density and X0 the code derived."""
    nominal = metrics[(metrics["thickness_mm"] == cfg["geometry"]["nominal_thickness_mm"])
                      & (metrics["energy_GeV"] == cfg["beam"]["nominal_energy_GeV"])]
    if nominal["mat_id"].duplicated().any():
        raise SystemExit("all_metrics.csv holds more than one row per sample at the nominal "
                         "point; rerun python run_pipeline.py.")
    derived = nominal.set_index("mat_id")

    rows = []
    for mat in cfg["materials"]:
        if mat["id"] not in derived.index:
            raise SystemExit(f"{mat['id']} has no row at the nominal point in all_metrics.csv; "
                             "rerun python run_pipeline.py.")
        row = derived.loc[mat["id"]]
        rows.append({
            "mat_id": mat["id"],
            "label": mat["label"],
            "loading_wt": mat.get("loading_wt", 0.0),
            "density_g_cm3": row["density_g_cm3"],
            "radlen_mm": row["radlen_mm"],
            "x_over_X0_pct": row["x_over_X0_pct"],
            "filler": composition(mat.get("filler")),
            "matrix": composition(mat.get("matrix")),
            "rindex": mat["rindex"],
            "abs_length_mm": mat["abs_length_mm"],
            "scat_length_mm": mat["scat_length_mm"],
            "light_yield_min": mat["light_yield_min"],
            "light_yield_nominal": mat["light_yield_nominal"],
            "light_yield_max": mat["light_yield_max"],
        })
    return pd.DataFrame(rows, columns=SAMPLE_COLUMNS)


def headline_path(cfg):
    stem = "".join(c if c.isalnum() else "_" for c in cfg["project"]["name"]).strip("_")
    return RESULTS / f"{stem}_headline.csv"


def checksums(folder, names):
    lines = []
    for name in names:
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    return "\n".join(lines) + "\n"


def bundle_readme(cfg, config_name, tag, built):
    project = cfg["project"]
    beam, geometry = cfg["beam"], cfg["geometry"]
    return (
        f"# {project['name']} release bundle ({tag})\n\n"
        f"Results for a {project['particle']} beam at {beam['nominal_energy_GeV']:g} GeV,\n"
        f"{geometry['nominal_thickness_mm']:g} mm disc, {geometry['disc_diameter_mm']:g} mm across.\n\n"
        "| File | Contents |\n"
        "| --- | --- |\n"
        "| `headline.csv` | One row per sample: energy-deposit MPV with its bootstrap\n"
        "interval, optical collection efficiency with its seed spread, photoelectron\n"
        "yield with its light-yield bracket, scattering angle against Highland, and the\n"
        "bremsstrahlung rate |\n"
        "| `samples.csv` | One row per sample: composition, loading, density, optical\n"
        "parameters and the light-yield bracket. Enough to rebuild every disc |\n"
        "| `SHA256SUMS` | Checksums of the two tables |\n\n"
        f"Produced from `{config_name}` with seed {project['seed']} on {built}. Every\n"
        "number is a simulation output, not a measurement. The code that writes them is\n"
        f"the tagged release this bundle is attached to.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--tag", required=True, help="release tag, for example v1.0.0")
    args = parser.parse_args()

    cfg, config_path = load_config()
    headline = headline_path(cfg)
    if not headline.exists():
        raise SystemExit(f"{headline.name} is missing from results/. "
                         "Run python tools/build_report.py first.")

    out = ROOT / "dist" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(RESULTS / "all_metrics.csv")
    samples = sample_table(cfg, metrics)

    (out / "headline.csv").write_text(headline.read_text())
    samples.to_csv(out / "samples.csv", index=False)
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (out / "README.md").write_text(bundle_readme(cfg, config_path.name, args.tag, built))
    (out / "SHA256SUMS").write_text(checksums(out, ["headline.csv", "samples.csv",
                                                   "README.md"]))

    print(f"{args.tag}: {len(cfg['materials'])} samples, "
          f"{len(pd.read_csv(out / 'headline.csv'))} headline rows")
    print(f"written to {out.relative_to(ROOT)} — attach it to the release, do not commit it")


if __name__ == "__main__":
    main()
