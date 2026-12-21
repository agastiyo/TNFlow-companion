''' The components useful for the large model + Optical constant sources (may be more than one)

Standard RTM sets where available (see data/optical-constants/README.md); * = stand-in until the standard set is in

H2O   (Water)           - 1.11 22.00  - Mastrapa et al. (2008, 2009); crystalline 20-150 K, amorphous 15-120 K
                        - 0.95 2.78   - Grundy & Schmitt (1998), Ih 20-150 K, SSHADE (dropped, see MAX_RED_GAP_UM)
CO2   (Carbon Dioxide)  - 1.18 5.40   - Quirico & Schmitt (1997), crystalline 179 K + 28 K, SSHADE
                        - todo        - Hansen (1997) 1.80 333.00 + Hansen (2005) 0.17 1.80 (not public)
CO    (Carbon Monoxide) - 3.33 6.67   - Gerakines et al. (2023) *
                        - todo        - Quirico & Schmitt (1997), alpha-CO near-IR (not found on SSHADE)
N2    (Nitrogen)        - 0.30 5.20   - Grundy et al. (1993), alpha/beta 33-43 K, SSHADE; k = 0 assumed outside bands

CH4   (Methane)         - 0.70 5.00   - Grundy et al. (2002), CH4-I 30-90 K, SSHADE; 3.3 um gap + n from Gerakines
CH3OH (Methanol)        - 2.00 25.00  - Gerakines & Hudson (2020)
                        - todo        - Brown et al. (1998) near-IR (not found)
C2H6  (Ethane)          - 2.22 20.00  - Hudson et al. (2014)
C2H4  (Ethylene)        - 2.00 14.29  - Hudson et al. (2014)
C2H2  (Acetylene)       - 2.00 20.00  - Hudson et al. (2014) (the 1.43-2.86 sets are dropped, see MAX_RED_GAP_UM)
NH3   (Ammonia)         - 1.67 15.87  - Hudson et al. (2022)
                        - 1.43 22.70  - Roser et al. (2021)

AC    (Amorphous Carbon)    - 0.001 253.00 - Rouleau & Martin (1991), AC1 / BE1 (via Cloudy)
TTH   (Titan Tholin)        - 0.02 920.00  - Khare et al. (1984)
TrT   (Triton Tholin)       - 0.27 200.00  - Drant et al. (2026), N2:CH4:CO * (Khare 1994 has no published table)
IT    (Ice Tholin)          - 0.06 40.00   - Khare et al. (1993), ice tholin, C2H6:H2O 1:6

Synthetic training corpus straight from the optical constants in data/optical-constants/ (one folder per
component, one file per variant; see its README) to one parquet. The files are read as downloaded: NASA OCdb
csv, SSHADE exports (<name>.data.txt + .header.txt) and Cloudy .rfi tables.

For every spectrum: choose the components, then their proportions, grain sizes and the porosity, then one
optical-constant variant per component, and run the Shkuratov model over the whole wavelength grid. Every
variant is extended to the whole grid when loaded (ices transparent outside their measured range, see ICES),
so every spectrum has the same wavelengths and the range says nothing about the composition. Spectra come in
batches of N_PER_BATCH, one batch per mixture size in N_COMPONENTS.

The parquet holds one row per spectrum, in the format ``src/dataset.py`` reads: id (``<A+B+...>:<index>``,
the present components in COMPONENTS order), synthetic, lams, values, target, grains, plus porosity and
oc_files (the variant used for each present component, same order). target / grains are [K] in COMPONENTS
order (only the components that have optical constants); the names are a JSON list in the schema metadata
under "components", the generator settings under "generator".

Run with::

    python -m src.data_utils.training_data_generator
'''

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import DATA_DIR, SEED

# --- configuration -------------------------------------------------------------------------

N_COMPONENTS = (1, 2, 3, 4, 5, 6, 7)   # mixture sizes, one batch each
N_PER_BATCH = 30_000
MIN_PROPORTION = 0.01                  # floor on every proportion (Dirichlet draw, rejected below it)
GRAIN_RANGE_UM = (5.0, 100.0)          # log-uniform, drawn per component
POROSITY_RANGE = (0.1, 0.7)            # uniform, one value per spectrum
MAX_REDRAWS = 50                       # per spectrum: redraws of variants + parameters before giving up

# Wavelength grid (µm), at the JWST PRISM sampling. Every spectrum covers all of it.
LAM_MIN, LAM_MAX, LAM_STEP = 0.35, 5.10, 0.005
# Outside a variant's measured range, ices are taken as transparent: k = 0, n held at the nearest measured value
# (the transparent-ice assumption). The other components (carbon, tholins) absorb everywhere, so they hold both
# n and k at the nearest measured value instead (only the Drant TrT sets need it, below 0.36 / 0.41 µm).
ICES = ("H2O", "CO2", "CO", "N2", "CH4", "CH3OH", "C2H6", "C2H4", "C2H2", "NH3")
# The transparent extension is only safe where the ice has no strong bands. A variant whose data stops more than
# MAX_RED_GAP_UM short of LAM_MAX is dropped: Grundy & Schmitt's H2O Ih and Hudson's near-IR C2H2 sets end at
# ~2.8 µm, just before their strong 3 µm fundamentals. CH4 (to 5.00 µm) is kept.
MAX_RED_GAP_UM = 0.2
# Shkuratov's reflection approximations break down for n < ~1 (Ri, Rb go negative), which the high-res
# lab data reach in strong band cores (CO2 4.27 µm: n ~ 0.03). n is floored here inside the model.
N_MIN = 1.0

# SSHADE constants measured only in band windows, for ices with no other bands in the grid: k = 0 outside the
# windows, n at the file's (constant) value. N2 ice absorbs only at 2.15 and 4.3 µm here.
TRANSPARENT_OUTSIDE_BANDS = ("N2",)
# SSHADE absorption-coefficient spectra carry no n: n, and k across the saturated band gaps between their valid
# ranges, come from this thin-film set in <component>/companion/ (strong bands are what thin films measure well).
ABSCOEF_COMPANION = {"CH4": "Gerakines_2020_ApJ_dataset-8_ice_CH4_1_31K_Crystalline.csv"}

COMPONENTS = ("H2O", "CO2", "CO", "N2", "CH4", "CH3OH", "C2H6", "C2H4", "C2H2", "NH3", "AC", "TTH", "TrT", "IT")
OC_DIR = DATA_DIR / "optical-constants"
OUT_PATH = DATA_DIR / "train" / "synthetic_spectra.parquet"

# -------------------------------------------------------------------------------------------

GRID = np.round(np.arange(LAM_MIN, LAM_MAX + LAM_STEP / 2, LAM_STEP), 4)


@dataclass
class OpticalConstant:
    """One variant on GRID: n, k [len(GRID)], measured on GRID[lo:hi] and extended outside it."""

    file: str
    n: np.ndarray
    k: np.ndarray
    lo: int
    hi: int


def _read_ocdb(path: Path):
    """OCdb csv -> (lam_n, n, lam_k, k) in µm. n and k can be on separate wavelength grids."""
    lines = path.read_text(encoding="utf-8").splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith(('"Wavenumber"', '"Wavelength"')))
    names = [c.strip().strip('"') for c in lines[head].split("\t")]
    units = lines[head + 1].split("\t")
    cells = [line.split("\t") for line in lines[head + 2:]]

    def column_pair(prefix):
        j = next(i for i, c in enumerate(names) if c.startswith(prefix)) - 1  # x column precedes it
        rows = [(r[j], r[j + 1]) for r in cells if len(r) > j + 1 and r[j].strip() and r[j + 1].strip()]
        x, y = np.array(rows, dtype=np.float64).T
        if "cm" in units[j]:
            x = 1e4 / x
        return x, y

    return (*column_pair("n"), *column_pair("k"))


def _read_rfi(path: Path):
    """Cloudy refractive-index table (.rfi) -> (lam, n, lam, k). Rows are `wavelength_um a b`."""
    lines = path.read_text().splitlines()
    code = int(next(line for line in lines if "complex data code" in line).split()[0])
    if code not in (2, 3):  # 3: (n, k); 2: (n - 1, k); 1 (dielectric function) isn't needed by any file here
        raise ValueError(f"{path.name}: unsupported Cloudy complex data code {code}")
    rows = []
    for line in lines:
        parts = line.split("#")[0].split()
        if len(parts) == 3:
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                pass
    lam, n, k = np.array(rows).T
    return lam, n + (code == 2), lam, k


def _read_sshade(path: Path, component: str):
    """SSHADE export (<name>.data.txt + <name>.header.txt) -> (lam_n, n, lam_k, k) in µm.

    Only the header's valid spectral ranges are kept. Absorption-coefficient spectra (no n) get k = α / (4πν),
    with n, and k across the saturated gaps between valid ranges, from ABSCOEF_COMPANION. Components in
    TRANSPARENT_OUTSIDE_BANDS get k = 0 outside their measured windows, across the whole grid.
    """
    header = path.with_name(path.name.replace(".data.txt", ".header.txt")).read_text(errors="ignore")
    spans = re.search(r"Valid spectral range\(s\): (.*)", header).group(1)
    valid = sorted(tuple(map(float, m)) for m in re.findall(r"([\d.]+)-([\d.]+) cm-1", spans))
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            try:
                rows.append([float(p) for p in parts[:3]])
            except ValueError:
                pass
    wn, a, b = np.array(rows).T
    keep = np.any([(wn >= lo) & (wn <= hi) for lo, hi in valid], axis=0)
    wn, a, b = wn[keep], a[keep], b[keep]
    lam = 1e4 / wn

    if "Spectrum type: absorption coefficient" in header:
        lam_cn, n_c, lam_ck, k_c = _read_ocdb(OC_DIR / component / "companion" / ABSCOEF_COMPANION[component])
        k = a / (4 * np.pi * wn)
        for (_, gap_lo), (gap_hi, _) in zip(valid, valid[1:]):
            if gap_hi > gap_lo:
                fill = (lam_ck > 1e4 / gap_hi) & (lam_ck < 1e4 / gap_lo)
                lam, k = np.concatenate([lam, lam_ck[fill]]), np.concatenate([k, k_c[fill]])
        order = np.argsort(lam_cn)
        n = np.interp(lam, lam_cn[order], n_c[order])  # held at the companion's edge value beyond its range
        return lam, n, lam, k

    n, k = a, b
    if component in TRANSPARENT_OUTSIDE_BANDS:
        # k = 0 just outside each window and out past both ends of the grid
        pad = [1e4 / (hi + 1.0) for _, hi in valid] + [1e4 / (lo - 1.0) for lo, _ in valid] + [0.30, 5.20]
        lam = np.concatenate([lam, pad])
        n = np.concatenate([n, np.full(len(pad), np.median(n))])
        k = np.concatenate([k, np.zeros(len(pad))])
    return lam, n, lam, k


def _bin_average(x, y):
    """Mean of y(x) over each GRID bin [λ ± LAM_STEP/2]; NaN where the bin isn't fully covered.

    Averaging (not point-sampling) keeps narrow lab bands (e.g. CO at 4.67 µm, sampled at <0.001 µm)
    from being aliased onto the coarser grid.
    """
    order = np.argsort(x)
    x, y = x[order], y[order]
    lo_edge, hi_edge = GRID - LAM_STEP / 2, GRID + LAM_STEP / 2
    # Add the bin edges as knots so the trapezoid sums integrate the linear interpolant exactly; without them,
    # data coarser than the grid (Rouleau & Martin, Khare) comes out as a staircase.
    edges = np.concatenate([lo_edge, hi_edge])
    knots = np.union1d(x, edges[(edges > x[0]) & (edges < x[-1])])
    vals = np.interp(knots, x, y)
    area = np.concatenate([[0.0], np.cumsum(np.diff(knots) * (vals[1:] + vals[:-1]) / 2)])
    out = (np.interp(hi_edge, knots, area) - np.interp(lo_edge, knots, area)) / LAM_STEP
    out[(lo_edge < x[0]) | (hi_edge > x[-1])] = np.nan
    return out


def load_variant(path: Path, component: str) -> OpticalConstant | None:
    """One optical-constant file, extended to all of GRID; None if it covers none of GRID, or stops more than
    MAX_RED_GAP_UM short of LAM_MAX."""
    if path.name.endswith(".data.txt"):
        name, (lam_n, n, lam_k, k) = path.name.removesuffix(".data.txt"), _read_sshade(path, component)
    else:
        name, (lam_n, n, lam_k, k) = path.stem, (_read_ocdb if path.suffix == ".csv" else _read_rfi)(path)
    n, k = _bin_average(lam_n, n), _bin_average(lam_k, np.clip(k, 0.0, None))  # k < 0 is baseline noise
    valid = np.nonzero(np.isfinite(n) & np.isfinite(k))[0]
    if len(valid) == 0:
        return None
    lo, hi = int(valid[0]), int(valid[-1]) + 1
    if not np.isfinite(n[lo:hi]).all() or not np.isfinite(k[lo:hi]).all():
        raise ValueError(f"{path.name}: gap inside the measured range")
    if LAM_MAX - GRID[hi - 1] > MAX_RED_GAP_UM:
        return None
    n[:lo], n[hi:] = n[lo], n[hi - 1]
    k[:lo], k[hi:] = (0.0, 0.0) if component in ICES else (k[lo], k[hi - 1])
    return OpticalConstant(name, n, k, lo, hi)


def load_library() -> dict[str, list[OpticalConstant]]:
    """{component: [variants]} for every component in COMPONENTS with at least one usable file."""
    library = {}
    for name in COMPONENTS:
        folder = OC_DIR / name
        paths = sorted([*folder.glob("*.csv"), *folder.glob("*.rfi"), *folder.glob("*.data.txt")])
        variants = [v for v in (load_variant(p, name) for p in paths) if v is not None]
        if variants:
            library[name] = variants
        else:
            print(f"  skipping {name}: no optical constants in {OC_DIR / name}")
    return library


def shkuratov(lams, n, k, proportions, grains_um, porosity) -> np.ndarray:
    """Shkuratov (1999) intimate-mixture reflectance, as implemented in CANA (cana.composition).

    n, k [C, L] per component; proportions, grains_um [C]. ``porosity`` enters exactly as in CANA (and
    so as in the earlier SDOC corpus), where it plays the role of Shkuratov's volume filling factor q.
    n is floored at N_MIN. Returns [L]; NaN where the albedo has no real solution.
    """
    n = np.maximum(n, N_MIN)
    tau = 4 * np.pi * k * np.asarray(grains_um)[:, None] / lams
    r0 = (n - 1) ** 2 / (n + 1) ** 2
    r_e = r0 + 0.05
    r_i = 1.04 - 1 / n ** 2
    r_b = (0.28 * n - 0.2) * r_e
    r_f = r_e - r_b
    t_e, t_i = 1 - r_e, 1 - r_i
    multiple = 0.5 * t_e * t_i * r_i * np.exp(-2 * tau) / (1 - r_i * np.exp(-tau))
    rho_b = porosity * (proportions @ (r_b + multiple))
    rho_f = porosity * (proportions @ (r_f + t_i * t_e * np.exp(-tau) + multiple)) + 1 - porosity
    aux = (1 + rho_b ** 2 - rho_f ** 2) / (2 * rho_b)
    # Where k = 0 the albedo is exactly 1 and aux**2 - 1 lands a rounding error below 0 (CANA returns NaN
    # there); treat that as 0. A genuinely negative value (aux < 1, no real solution) stays NaN.
    disc = aux ** 2 - 1
    disc[(disc < 0) & (disc > -1e-9)] = 0.0
    with np.errstate(invalid="ignore"):
        return aux - np.sqrt(disc)


def draw_proportions(rng: np.random.Generator, k: int) -> np.ndarray:
    """``k`` proportions summing to 1, each at least MIN_PROPORTION (Dirichlet(1))."""
    while True:
        p = rng.dirichlet(np.ones(k))
        if p.min() >= MIN_PROPORTION:
            return p


def draw_spectrum(rng: np.random.Generator, names: list[str], library):
    """One spectrum of the given components: redraw variants + parameters until it is valid.

    Returns: (lams, reflectance, proportions, grains_um, porosity, variants).
    """
    for _ in range(MAX_REDRAWS):
        proportions = draw_proportions(rng, len(names))
        grains = 10.0 ** rng.uniform(*np.log10(GRAIN_RANGE_UM), size=len(names))
        porosity = float(rng.uniform(*POROSITY_RANGE))
        variants = [library[c][rng.integers(len(library[c]))] for c in names]

        n = np.stack([v.n for v in variants])
        k = np.stack([v.k for v in variants])
        reflectance = shkuratov(GRID, n, k, proportions, grains, porosity)
        if np.isfinite(reflectance).all():
            return GRID, reflectance, proportions, grains, porosity, variants
    raise RuntimeError(f"No valid spectrum for {'+'.join(names)} in {MAX_REDRAWS} draws")


def generate(out_path: Path = OUT_PATH, n_per_batch: int = N_PER_BATCH, seed: int = SEED) -> None:
    """Generate every batch and write them to ``out_path``."""
    rng = np.random.default_rng(seed)
    library = load_library()
    components = [c for c in COMPONENTS if c in library]
    index = {c: i for i, c in enumerate(components)}
    print(f"Library: {', '.join(f'{c} ({len(library[c])})' for c in components)}")

    f32 = pa.list_(pa.float32())
    schema = pa.schema([
        ("id", pa.string()), ("synthetic", pa.bool_()), ("lams", f32), ("values", f32),
        ("target", f32), ("grains", f32), ("porosity", pa.float32()), ("oc_files", pa.list_(pa.string())),
    ]).with_metadata({
        "components": json.dumps(components),
        "generator": json.dumps({
            "n_components": N_COMPONENTS, "n_per_batch": n_per_batch, "min_proportion": MIN_PROPORTION,
            "grain_range_um": GRAIN_RANGE_UM, "porosity_range": POROSITY_RANGE, "max_redraws": MAX_REDRAWS,
            "grid_um": [LAM_MIN, LAM_MAX, LAM_STEP], "transparent_ices": ICES,
            "max_red_gap_um": MAX_RED_GAP_UM, "n_min": N_MIN,
            "seed": seed,
        }),
    })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with pq.ParquetWriter(out_path, schema) as writer:
        for k in N_COMPONENTS:
            print(f"Generating {n_per_batch} spectra with {k} components ...", flush=True)
            rows = {name: [] for name in schema.names}
            for _ in range(n_per_batch):
                names = sorted(rng.choice(components, size=k, replace=False), key=index.get)
                lams, values, proportions, grains, porosity, variants = draw_spectrum(rng, names, library)
                target = np.zeros(len(components), np.float32)
                grain_vec = np.full(len(components), np.nan, np.float32)
                target[[index[c] for c in names]] = proportions
                grain_vec[[index[c] for c in names]] = grains

                rows["id"].append(f"{'+'.join(names)}:{total:07d}")
                rows["synthetic"].append(True)
                rows["lams"].append(lams); rows["values"].append(values)
                rows["target"].append(target); rows["grains"].append(grain_vec)
                rows["porosity"].append(porosity); rows["oc_files"].append([v.file for v in variants])
                total += 1
            writer.write_table(pa.table(rows, schema=schema))

    print(f"Wrote {total} spectra, K={len(components)} -> {out_path}")


if __name__ == "__main__":
    generate()