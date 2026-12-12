#!/usr/bin/env python3
"""Generate FLUKA inputs for the transport cross-check.

The device-under-test materials are rebuilt here from the same composition,
densities and rule-of-mixtures composite densities that src/sim.cc uses, so the
FLUKA model and the Geant4 model describe the same matter. Nothing about a
specific formulation is hardcoded: every material comes from the config, where
each entry is either a NIST-style composition plus density, or a filler/matrix
pair with a filler weight fraction.

Geometry and beam follow the config; the detector dimensions that live only in
sim.cc are repeated as named constants below and marked with their source line.

Output: fluka/run/<tag>/<tag>.inp, one file per configuration.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "fluka" / "run"

# --- detector constants that live only in src/sim.cc -------------------------
PADDLE_XY_MM = 10.0        # sim.cc: trigSolid is 10 x 10 x 2 mm
PADDLE_T_MM = 2.0
TEL_XY_MM = 20.0           # sim.cc: telSolid is 20 x 20 x 0.05 mm
TEL_T_MM = 0.05
TEL_Z_MM = (-42.0, -30.0, -18.0, 18.0, 30.0, 42.0)
SIPM_T_MM = 0.5            # sim.cc: SiPM solid is 3 x 3 x 0.5 mm (x/y come from config.json)
PADDLE_Z_MM = (-60.0, 60.0)
BEAM_START_Z_MM = -100.0   # sim.cc: primaries start at z = -100 mm

# Atomic masses [g/mol], NIST values as used by G4NistManager.
MASS = {
    "H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Si": 28.085,
    "Ti": 47.867, "Br": 79.904, "Ag": 107.868, "Sb": 121.760, "Cs": 132.905,
    "Bi": 208.980,
}
# FLUKA's built-in element names do not resolve for the heavy elements used
# here (BROMINE, CESIUM are rejected), so every element is defined explicitly
# from its atomic number under a name we control.
FLUKA_ELEMENT = {
    "H": (1, 0.0000899, "ELH"), "C": (6, 2.267, "ELC"), "N": (7, 0.001251, "ELN"),
    "O": (8, 0.001429, "ELO"), "Si": (14, 2.33, "ELSI"), "Br": (35, 3.12, "ELBR"),
    "Ti": (22, 4.54, "ELTI"), "Ag": (47, 10.49, "ELAG"),
    "Sb": (51, 6.697, "ELSB"), "Cs": (55, 1.873, "ELCS"), "Bi": (83, 9.78, "ELBI"),
}


def element_mass(symbol):
    """Atomic mass [g/mol], with a message that names the missing element."""
    if symbol not in MASS:
        raise SystemExit(f"element {symbol!r} has no atomic mass in MASS; add it first")
    return MASS[symbol]


def fluka_element(symbol):
    """(atomic number, density, FLUKA name) for an element, or a clear error."""
    if symbol not in FLUKA_ELEMENT:
        raise SystemExit(f"element {symbol!r} is missing from FLUKA_ELEMENT; add it first")
    return FLUKA_ELEMENT[symbol]


def weight_fractions(formula):
    """Convert {element: atom_count} into normalised mass fractions."""
    total = sum(element_mass(el) * n for el, n in formula.items())
    return {el: element_mass(el) * n / total for el, n in formula.items()}


def mix(a, b, w):
    """Mass-weighted mixture: w of a, (1-w) of b."""
    return {el: w * a.get(el, 0.0) + (1.0 - w) * b.get(el, 0.0) for el in set(a) | set(b)}


def composition_fractions(composition):
    """{element: atom_count} from the config -> normalised mass fractions."""
    return weight_fractions({element: float(count) for element, count in composition.items()})


def rule_of_mixtures(w, rho_a, rho_b):
    return 1.0 / (w / rho_a + (1.0 - w) / rho_b)


def fluka_name(mat):
    """Map a config material to its FLUKA name (<= 8 characters).

    Single source for the naming, used both when defining the materials and
    when assigning one to the DUT region, so the two cannot drift apart. An
    explicit `fluka_name` in the config wins; otherwise the name is derived
    from the id, keeping both ends of long ids so that a suffix such as a
    loading fraction still distinguishes two entries.
    """
    if mat.get("fluka_name"):
        return str(mat["fluka_name"])[:8].upper()
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(mat["id"])).upper()
    if not cleaned:
        raise SystemExit(f"material id {mat['id']!r} has no usable characters")
    return cleaned if len(cleaned) <= 8 else cleaned[:4] + cleaned[-4:]


def material_definition(mat):
    """(fluka_name, density, {element: mass_fraction}) for one config material.

    Composites are described exactly as src/sim.cc builds them: the two
    components keep their own densities and the composite density is the
    rule-of-mixtures value at the filler weight fraction.
    """
    if "filler" in mat:
        filler, matrix = mat["filler"], mat["matrix"]
        w = float(mat["loading_wt"])
        return (fluka_name(mat),
                rule_of_mixtures(w, float(filler["density_g_cm3"]),
                                 float(matrix["density_g_cm3"])),
                mix(composition_fractions(filler["composition"]),
                    composition_fractions(matrix["composition"]), w))

    composition = mat.get("composition")
    if not composition:
        raise SystemExit(f"material {mat['id']} has neither filler/matrix nor composition")
    return fluka_name(mat), float(mat["density_g_cm3"]), composition_fractions(composition)


def material_definitions(cfg):
    """Return [(fluka_name, density, {element: mass_fraction})] for every disc material.

    Every material in the config is generated for every input so that FLUKA's
    material numbering does not depend on which subset the caller asked to run.
    """
    mats = [material_definition(mat) for mat in cfg["materials"]]
    names = [name for name, _, _ in mats]
    if len(names) != len(set(names)):
        raise SystemExit(f"material ids map to duplicate FLUKA names: {names}")
    return mats


def paddle_material_name(cfg):
    """FLUKA name of the trigger-paddle plastic (the first config material)."""
    return fluka_name(cfg["materials"][0])


# --- card helpers -----------------------------------------------------------
def field(value):
    """One 10-column numeric field, keeping the value the caller meant.

    The field is 10 characters wide, so a fixed '%10.4f' would quietly round:
    a 0.25 MeV cut became 0.0003 GeV, i.e. 0.300 MeV, and FLUKA applied a
    different cut than the one written in the input. Six significant digits in
    Fortran notation fit every value this model uses and round nothing that
    matters.
    """
    text = f"{float(value):.6G}"
    if len(text) > 10:
        raise SystemExit(f"value {value!r} does not fit a FLUKA 10-column field")
    return f"{text:>10}"


def card(name, values, sdum=""):
    """Fixed-format FLUKA card: name in cols 1-10, six 10-wide fields, SDUM 71-78.

    None leaves a field blank (deprecated or unused fields).
    """
    values = list(values) + [None] * (6 - len(values))
    line = f"{name:<10}"
    for value in values:
        if value is None:
            line += " " * 10
        elif isinstance(value, str):
            line += f"{value:>10}"
        else:
            line += field(value)
    if sdum:
        line += f"{sdum:>8}"
    return line.rstrip()


def element_cards(elements):
    """MATERIAL cards defining each element by atomic number, under our own names."""
    return [card("MATERIAL", [fluka_element(el)[0], None, fluka_element(el)[1]],
                 fluka_element(el)[2])
            for el in sorted(elements, key=lambda e: fluka_element(e)[0])]


def compound_cards(name, density, fractions):
    """MATERIAL + COMPOUND cards: three (fraction, element) pairs per card.

    COMPOUND reads a positive content as an atom content and only a negative
    one as a mass fraction, so the mass fractions from `material_definition`
    are written with their sign flipped. Positive values gave the heavy
    samples roughly three times their real bismuth mass.
    """
    pairs = sorted(fractions.items(), key=lambda kv: -kv[1])
    cards = [card("MATERIAL", [0.0, None, density], name)]
    for i in range(0, len(pairs), 3):
        values = []
        for element, frac in pairs[i:i + 3]:
            values += [-abs(frac), fluka_element(element)[2]]
        cards.append(card("COMPOUND", values, name))
    return cards


def neutron_library():
    """Path FLUKA uses for the point-wise neutron library, or None.

    FLUKA needs one of these to run with PRECISIO (or with no DEFAULTS card at
    all); without it, initialisation aborts with 'point wise neutron data not
    found'. EM-CASCA is the EM-only default set that does not need it.
    """
    fluka_pro = os.environ.get("FLUPRO")
    if not fluka_pro:
        return None
    path = Path(fluka_pro) / "data" / "neutron" / "JEFF-3.3"
    # An empty directory is not an installed library; FLUKA would abort later.
    if path.is_dir() and any(path.iterdir()):
        return path
    return None


def resolve_defaults(override=None):
    """Pick the physics default set: explicit override, else library-aware."""
    if override:
        return override.upper()
    if os.environ.get("FLUKA_DEFAULTS"):
        return os.environ["FLUKA_DEFAULTS"].upper()
    return "PRECISIO" if neutron_library() else "EM-CASCA"


def build(cfg, mat, thickness_mm, energy_GeV, events, seed, prod_cut_MeV=None,
          defaults=None):
    """Return the FLUKA input file as a list of lines for one configuration."""
    defaults = resolve_defaults(defaults)
    geo = cfg["geometry"]
    radius = geo["disc_diameter_mm"] / 20.0                 # cm
    beam_radius = cfg["beam"]["beam_diameter_mm"] / 20.0    # cm
    t = thickness_mm / 10.0                                 # cm
    zlo, zhi = -t / 2.0, t / 2.0
    pad = PADDLE_XY_MM / 20.0
    tel_half = TEL_XY_MM / 20.0
    tel_t = TEL_T_MM / 10.0
    sipm_half = geo["sipm_xy_mm"] / 20.0
    sipm_t = SIPM_T_MM / 10.0
    sipm_top = zhi + sipm_t

    # FLUKA takes a Gaussian momentum spread as a negative FWHM. At 3 GeV the
    # electron momentum and kinetic energy agree to better than 1e-6.
    fwhm = -2.3548 * float(cfg["beam"]["energy_spread_GeV"])

    lines = [
        "TITLE",
        f"Thin-scintillator FLUKA cross-check - {mat['id']} "
        f"{thickness_mm:.1f}mm {energy_GeV:.1f}GeV",
        f"{'DEFAULTS':<70}{defaults}",
        # WHAT(4)=x width, WHAT(5)=y width, WHAT(6)<0: treat them as the radii
        # of an annular spot, so 0..R is a uniformly filled disc.
        card("BEAM", [-energy_GeV, fwhm, 0.0, beam_radius, 0.0, -1.0], "ELECTRON"),
        card("BEAMPOS", [0.0, 0.0, BEAM_START_Z_MM / 10.0, 0.0, 0.0]),
        f"{'GEOBEGIN':<70}COMBNAME",
        "  0 0                       thin-scintillator detector",
        "SPH blk 0.0 0.0 0.0 100.0",
        "RPP world -20.0 20.0 -20.0 20.0 -60.0 60.0",
        f"RPP s1 {-pad:.4f} {pad:.4f} {-pad:.4f} {pad:.4f} "
        f"{PADDLE_Z_MM[0] / 10 - PADDLE_T_MM / 20:.4f} {PADDLE_Z_MM[0] / 10 + PADDLE_T_MM / 20:.4f}",
        f"RPP s2 {-pad:.4f} {pad:.4f} {-pad:.4f} {pad:.4f} "
        f"{PADDLE_Z_MM[1] / 10 - PADDLE_T_MM / 20:.4f} {PADDLE_Z_MM[1] / 10 + PADDLE_T_MM / 20:.4f}",
    ]
    for i, z_mm in enumerate(TEL_Z_MM, 1):
        z = z_mm / 10.0
        lines.append(
            f"RPP tel{i} {-tel_half:.4f} {tel_half:.4f} {-tel_half:.4f} {tel_half:.4f} "
            f"{z - tel_t / 2:.4f} {z + tel_t / 2:.4f}")
    lines += [
        f"ZCC dutcyl 0.0 0.0 {radius:.4f}",
        f"XYP p1 {zlo:.4f}",
        f"XYP p2 {zhi:.4f}",
        f"RPP sipm {-sipm_half:.4f} {sipm_half:.4f} {-sipm_half:.4f} {sipm_half:.4f} "
        f"{zhi:.4f} {sipm_top:.4f}",
        "END",
        # Plane convention: '+p' is the side at smaller z, so the disc lies
        # between -p1 and +p2. Getting this backwards leaves the DUT region
        # empty and the electron then deposits only ~0.5 keV in air instead of
        # ~0.3 MeV in the disc.
        "regBLK   5 +blk -world",
        "regAIRLO 5 +world +p1 -s1 -tel1 -tel2 -tel3",
        "regDUT   5 +dutcyl -p1 +p2",
        "regMID   5 +world -p1 +p2 -dutcyl",
        "regAIRHI 5 +world -p2 -s2 -tel4 -tel5 -tel6 -sipm",
        "regS1    5 +s1",
        "regS2    5 +s2",
        "regTEL   5 +tel1 | +tel2 | +tel3 | +tel4 | +tel5 | +tel6",
        "regSIPM  5 +sipm",
        "END",
        "GEOEND",
    ]

    definitions = material_definitions(cfg)
    lines += element_cards(set().union(*(f for _, _, f in definitions)))
    for name, density, fractions in definitions:
        lines += compound_cards(name, density, fractions)

    dut_name = fluka_name(mat)
    paddle = paddle_material_name(cfg)
    lines += [
        # ASSIGNMA takes WHAT(2)=first region, WHAT(3)=last region, so each
        # non-contiguous group needs its own card.
        card("ASSIGNMA", ["BLCKHOLE", "regBLK"]),
        card("ASSIGNMA", ["AIR", "regAIRLO"]),
        card("ASSIGNMA", ["AIR", "regMID"]),
        card("ASSIGNMA", ["AIR", "regAIRHI"]),
        card("ASSIGNMA", [dut_name, "regDUT"]),
        card("ASSIGNMA", [paddle, "regS1"]),
        card("ASSIGNMA", [paddle, "regS2"]),
        card("ASSIGNMA", ["SILICON", "regTEL"]),
        card("ASSIGNMA", ["SILICON", "regSIPM"]),
    ]
    if prod_cut_MeV is not None:
        # PROD-CUT defaults to material 3 only, so the material range must be
        # given explicitly or the card silently does nothing.
        # WHAT(3) is the atomic-electron contribution to multiple scattering:
        # it must be 1.0 for cuts above ~30 keV, and FLUKA refuses 0.0 there.
        lines.append(card("EMFCUT", [-prod_cut_MeV * 1e-3, prod_cut_MeV * 1e-3, 1.0,
                                     dut_name, dut_name], "PROD-CUT"))

    # Per-event energy deposition (GeV per bin per event).
    # First card: type, particle, output unit, x_max, y_max, z_max.
    # Continuation: x_min, y_min, z_min, Nx, Ny, Nz.
    lines += [
        card("EVENTBIN", [10.0, "ENERGY", 52.0, radius, radius, zhi], "DUTSCORE"),
        card("EVENTBIN", [-radius, -radius, zlo, 1.0, 1.0, 1.0], "&"),
        card("EVENTBIN", [10.0, "ENERGY", 53.0, pad, pad, PADDLE_Z_MM[0] / 10 + pad], "S1SCORE"),
        card("EVENTBIN", [-pad, -pad, PADDLE_Z_MM[0] / 10 - pad, 1.0, 1.0, 1.0], "&"),
        card("EVENTBIN", [10.0, "ENERGY", 54.0, pad, pad, PADDLE_Z_MM[1] / 10 + pad], "S2SCORE"),
        card("EVENTBIN", [-pad, -pad, PADDLE_Z_MM[1] / 10 - pad, 1.0, 1.0, 1.0], "&"),
        # WHAT(1) is the logical unit of the seed file and must be 1.0; the seed
        # itself is WHAT(2). A seed in WHAT(1) never reaches the generator, so
        # the input cannot reproduce its own run.
        card("RANDOMIZ", [1.0, float(seed)]),
        # WHAT(1)>=100 activates MGDRAW; WHAT(2) is unused because mgdraw.f
        # opens its own file; WHAT(4)=1 adds the USDRAW call that counts
        # bremsstrahlung secondaries at creation.
        # WHAT(3)=2 (MGDRAW, EEDRAW, BXDRAW) and not 3: with 3 the boundary
        # crossing drawing is not called at all in this FLUKA version, which
        # leaves the exit-angle columns empty.
        card("USERDUMP", [200.0, 49.0, 2.0, 1.0]),
        card("START", [float(events)]),
        "STOP",
    ]
    return lines


def tag_for(mat, thickness_mm, energy_GeV):
    return f"{mat['id']}_t{thickness_mm:.1f}mm_E{energy_GeV:.1f}GeV"


def write_input(cfg, mat, thickness_mm, energy_GeV, events, seed, prod_cut_MeV=None,
                defaults=None):
    """Write one input file and return its path."""
    tag = tag_for(mat, thickness_mm, energy_GeV)
    directory = RUN_DIR / tag
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{tag}.inp"
    path.write_text("\n".join(build(cfg, mat, thickness_mm, energy_GeV, events,
                                    seed, prod_cut_MeV, defaults)) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", type=int, default=None,
                        help="primaries per configuration (default: config.json events_smoke)")
    parser.add_argument("--material", action="append", default=None,
                        help="material id to include (repeatable, default: every material in the config)")
    parser.add_argument("--thickness", type=float, default=None, help="disc thickness [mm]")
    parser.add_argument("--energy", type=float, default=None, help="beam kinetic energy [GeV]")
    parser.add_argument("--prod-cut", type=float, default=None,
                        help="electron/photon production cut [MeV] applied to the DUT material")
    parser.add_argument("--defaults", default=None,
                        help="physics default set (PRECISIO, EM-CASCA); default: PRECISIO if the "
                             "JEFF-3.3 neutron library is installed, else EM-CASCA")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    from run_pipeline import load_config

    cfg, _config_path = load_config()
    events = args.events or cfg["project"]["events_smoke"]
    thickness = args.thickness if args.thickness is not None else cfg["geometry"]["nominal_thickness_mm"]
    energy = args.energy if args.energy is not None else cfg["beam"]["nominal_energy_GeV"]

    materials = [m for m in cfg["materials"] if not args.material or m["id"] in args.material]
    if not materials:
        raise SystemExit(f"no material matched {args.material}")

    print(f"DEFAULTS: {resolve_defaults(args.defaults)}")
    for i, mat in enumerate(materials):
        path = write_input(cfg, mat, thickness, energy, events,
                           cfg["project"]["seed"] + 17 * i, args.prod_cut,
                           args.defaults)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
