'''Synthetic training corpus: optical constants -> Shkuratov spectra -> one parquet, with splits.

THE OPTICAL-CONSTANT DATA IS SEVERELY LIMITED. The grid runs 0.35-5.10 µm, but lab n and k for most TNO ices
were measured only from ~2 µm (thin films), and a few from ~1 µm. Most of every ice spectrum is therefore the
transparent-ice assumption, not data; several components rest on one file; and some variants stop partway
through a band. What each component actually has, under the rules below (``python -m
src.data_utils.audit_optical_constants`` lists every raw file):

    component  files  measured on the grid (µm)                       grid assumed   source
    H2O          36   22 x 1.11-5.10, 14 x 0.95-2.77                       34%        Mastrapa+ (2008, 2009); Grundy & Schmitt (1998) Ih
    CO2           1   1.18-5.10                                            17%        Quirico & Schmitt (1997)
    CO            2   3.34-5.10                                            63%        Gerakines+ (2023), one 25 K measurement
    N2            6   5 x 2.06-2.19, 1 x 2.06-4.75 (2.19-3.66 bridged)     88%        Grundy+ (1993)
    CH4           1   2.00-5.10                                            35%        Gerakines & Hudson (2020); Grundy+ (2002) has no n, skipped
    CH3OH         2   2.00-5.10                                            35%        Gerakines & Hudson (2020)
    C2H6         18   2.23-5.10                                            39%        Hudson+ (2014)
    C2H4         18   2.00-5.10                                            35%        Hudson+ (2014)
    C2H2         28   14 x 2.00-5.10, 14 x 1.44-2.85                       53%        Hudson+ (2014)
    NH3           3   1.44-5.10, 2 x 1.67-5.10                             26%        Roser+ (2021); Hudson+ (2022)
    AC            2   0.35-5.10, only 47 points                             0%        Rouleau & Martin (1991)
    TTH           1   0.35-5.10, only 36 points                             0%        Khare+ (1984)
    TrT           4   0.35-5.10 (one from 0.41)                             0%        Drant+ (2026)
    IT            1   0.35-5.10, only 43 points                             0%        Khare+ (1993)

"grid assumed" is the share of the grid outside a file's measured range, averaged over its files. No ice has
measured n and k at the 0.9 µm normalization wavelength.

Synthetic training corpus straight from the optical constants in data/optical-constants/ (one folder per
component, one file per variant; see its README) to one parquet. The files are read as downloaded: NASA OCdb
csv, SSHADE exports (<name>.data.txt + .header.txt) and Cloudy .rfi tables.

For every spectrum: choose the components, then their proportions, grain sizes and the porosity, then one
optical-constant variant per component, and run the Shkuratov model over the whole wavelength grid. Every
variant is extended to the whole grid when loaded (ices transparent outside their measured range, see ICES),
so every spectrum has the same wavelengths and the range says nothing about the composition. Spectra come in
batches of N_PER_BATCH, one batch per mixture size in N_COMPONENTS.

Splits are decided here, not at training time (SPLITS, 80 / 10 / 10 by default). The test set holds unseen
mixtures: 10% of the component combinations of each mixture size are held out, and every spectrum of a held-out
combination goes to test, so train and val never contain that set of components. The remaining spectra are dealt
into train and val at random. The assignment uses its own random stream, so changing SPLITS never changes the
spectra themselves.

The parquet holds one row per spectrum, in the format ``src/dataset.py`` reads: id (``<A+B+...>:<index>``,
the present components in COMPONENTS order), split, synthetic, lams, values, target, grains, plus porosity
and oc_files (the variant used for each present component, same order). target / grains are [K] in
COMPONENTS order (only the components that have optical constants); the names are a JSON list in the schema
metadata under "components", the generator settings (SPLITS included) under "generator".

Run with::

    python -m src.data_utils.training_data_generator
'''

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import combinations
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
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}   # test: share of the component combinations; must sum to 1

# Wavelength grid (µm), at the JWST PRISM sampling. Every spectrum covers all of it.
LAM_MIN, LAM_MAX, LAM_STEP = 0.35, 5.10, 0.005
# Every optical-constant file goes through the same rules; there are no file-specific exceptions:
#   1. Only files that give both n and k are used. SSHADE absorption-coefficient spectra (no n) are skipped.
#   2. SSHADE files keep only their header's valid spectral ranges. Any gap inside a file's measured range is
#      bridged by linear interpolation.
#   3. n and k are bin-averaged onto GRID over the measured range; k < 0 (baseline noise) is set to 0.
#   4. Outside the measured range, ices are transparent (the transparent-ice assumption): k = 0, n held at the
#      nearest measured value. Carbon and tholins absorb everywhere, so they hold both n and k instead.
#   5. Inside the Shkuratov model, n is floored at N_MIN.
ICES = ("H2O", "CO2", "CO", "N2", "CH4", "CH3OH", "C2H6", "C2H4", "C2H2", "NH3")
# Shkuratov's reflection approximations break down for n < ~1 (Ri, Rb go negative), which the lab data reach in
# strong band cores (H2O 2.84-3.11 µm, CO 4.66-4.67 µm, C2H2, C2H6, NH3). n is floored there.
N_MIN = 1.0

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


def _read_sshade(path: Path):
    """SSHADE export (<name>.data.txt + <name>.header.txt) -> (lam, n, lam, k) in µm, over the header's valid
    spectral ranges; None for a spectrum that is not optical constants (e.g. an absorption coefficient, no n)."""
    header = path.with_name(path.name.replace(".data.txt", ".header.txt")).read_text(errors="ignore")
    if "Spectrum type: optical constants" not in header:
        return None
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
    return lam, a, lam, b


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
    """One optical-constant file, extended to all of GRID; None if it has no n, or covers none of GRID."""
    if path.name.endswith(".data.txt"):
        name, data = path.name.removesuffix(".data.txt"), _read_sshade(path)
        if data is None:
            return None
    else:
        name, data = path.stem, (_read_ocdb if path.suffix == ".csv" else _read_rfi)(path)
    lam_n, n, lam_k, k = data
    n, k = _bin_average(lam_n, n), _bin_average(lam_k, np.clip(k, 0.0, None))  # k < 0 is baseline noise
    valid = np.nonzero(np.isfinite(n) & np.isfinite(k))[0]
    if len(valid) == 0:
        return None
    lo, hi = int(valid[0]), int(valid[-1]) + 1
    if not np.isfinite(n[lo:hi]).all() or not np.isfinite(k[lo:hi]).all():
        raise ValueError(f"{path.name}: gap inside the measured range")
    n[:lo], n[hi:] = n[lo], n[hi - 1]
    k[:lo], k[hi:] = (0.0, 0.0) if component in ICES else (k[lo], k[hi - 1])
    return OpticalConstant(name, n, k, lo, hi)


def load_library(names=COMPONENTS) -> dict[str, list[OpticalConstant]]:
    """{component: [variants]} for every component in ``names`` with at least one usable file (subfolders too)."""
    library = {}
    for name in names:
        folder = OC_DIR / name
        paths = sorted([*folder.rglob("*.csv"), *folder.rglob("*.rfi"), *folder.rglob("*.data.txt")])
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


def assign_splits(rng: np.random.Generator, spectra: list[tuple[str, ...]], components: list[str],
                  splits: dict[str, float] = SPLITS) -> list[str]:
    """One split name per spectrum of a batch. ``spectra`` holds each one's components (COMPONENTS order), all of
    the same mixture size. A random ``splits["test"]`` share of all combinations of that size is test; the other
    spectra are dealt at random into train and val, in proportion."""
    if not np.isclose(sum(splits.values()), 1.0):
        raise ValueError(f"split fractions must sum to 1, got {splits}")
    combos = list(combinations(components, len(spectra[0])))
    held_out = {combos[i] for i in rng.permutation(len(combos))[:round(splits["test"] * len(combos))]}
    labels = np.array(["test" if names in held_out else "train" for names in spectra])
    seen = rng.permutation(np.nonzero(labels == "train")[0])
    labels[seen[:round(len(seen) * splits["val"] / (splits["train"] + splits["val"]))]] = "val"
    return labels.tolist()


def generate(out_path: Path = OUT_PATH, n_per_batch: int = N_PER_BATCH, seed: int = SEED,
             splits: dict[str, float] = SPLITS) -> None:
    """Generate every batch and write them to ``out_path``."""
    rng = np.random.default_rng(seed)
    split_rng = np.random.default_rng([seed, 1])   # its own stream: SPLITS never changes the spectra
    library = load_library()
    components = [c for c in COMPONENTS if c in library]
    index = {c: i for i, c in enumerate(components)}
    print(f"Library: {', '.join(f'{c} ({len(library[c])})' for c in components)}")

    f32 = pa.list_(pa.float32())
    schema = pa.schema([
        ("id", pa.string()), ("split", pa.string()), ("synthetic", pa.bool_()), ("lams", f32), ("values", f32),
        ("target", f32), ("grains", f32), ("porosity", pa.float32()), ("oc_files", pa.list_(pa.string())),
    ]).with_metadata({
        "components": json.dumps(components),
        "generator": json.dumps({
            "n_components": N_COMPONENTS, "n_per_batch": n_per_batch, "min_proportion": MIN_PROPORTION,
            "grain_range_um": GRAIN_RANGE_UM, "porosity_range": POROSITY_RANGE, "max_redraws": MAX_REDRAWS,
            "grid_um": [LAM_MIN, LAM_MAX, LAM_STEP], "transparent_ices": ICES,
            "n_min": N_MIN, "splits": splits,
            "seed": seed,
        }),
    })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with pq.ParquetWriter(out_path, schema) as writer:
        for k in N_COMPONENTS:
            print(f"Generating {n_per_batch} spectra with {k} components ...", flush=True)
            rows = {name: [] for name in schema.names}
            spectra = []
            for _ in range(n_per_batch):
                names = sorted(rng.choice(components, size=k, replace=False), key=index.get)
                lams, values, proportions, grains, porosity, variants = draw_spectrum(rng, names, library)
                target = np.zeros(len(components), np.float32)
                grain_vec = np.full(len(components), np.nan, np.float32)
                target[[index[c] for c in names]] = proportions
                grain_vec[[index[c] for c in names]] = grains

                rows["id"].append(f"{'+'.join(names)}:{total:07d}")
                spectra.append(tuple(names))
                rows["synthetic"].append(True)
                rows["lams"].append(lams); rows["values"].append(values)
                rows["target"].append(target); rows["grains"].append(grain_vec)
                rows["porosity"].append(porosity); rows["oc_files"].append([v.file for v in variants])
                total += 1
            rows["split"] = assign_splits(split_rng, spectra, components, splits)
            writer.write_table(pa.table(rows, schema=schema))

    print(f"Wrote {total} spectra, K={len(components)} -> {out_path}")


if __name__ == "__main__":
    generate()