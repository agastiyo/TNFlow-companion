"""Audit the raw optical-constant files: wavelength range and number of data points, by component.

Reads every file in data/optical-constants/ (one folder per component, plus <component>/companion/)
as downloaded and changes nothing. Ranges and counts are the file's own: nothing is clipped,
binned, extended or filled in, unlike the generator, which does all four when it loads a variant.
n and k can sit on different wavelength grids (OCdb), so each gets its own range and count.

Run from the project root:

    python -m src.data_utils.audit_optical_constants
"""

import re
from pathlib import Path

import numpy as np

from src.data_utils.training_data_generator import COMPONENTS, OC_DIR, _read_ocdb, _read_rfi


def _read_sshade_raw(path: Path):
    """SSHADE export -> (kind, lam [µm], n_points, k_points), every row of the file.

    kind is "n, k" or "abs. coef." (absorption coefficient: no n column).
    """
    header = path.with_name(path.name.replace(".data.txt", ".header.txt")).read_text(errors="ignore")
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                rows.append(float(parts[0]))
            except ValueError:
                pass
    lam = 1e4 / np.array(rows)
    absorption = "Spectrum type: absorption coefficient" in header
    return ("abs. coef." if absorption else "n, k"), lam, (0 if absorption else len(lam)), len(lam)


def audit_file(path: Path) -> dict:
    """One file -> {file, format, n range / count, k range / count}."""
    if path.name.endswith(".data.txt"):
        kind, lam, n_pts, k_pts = _read_sshade_raw(path)
        rng = (lam.min(), lam.max())
        return dict(file=path.name.removesuffix(".data.txt"), format=f"SSHADE ({kind})",
                    n_range=rng if n_pts else None, n_points=n_pts, k_range=rng, k_points=k_pts)
    reader, fmt = (_read_ocdb, "OCdb csv") if path.suffix == ".csv" else (_read_rfi, "Cloudy rfi")
    lam_n, _, lam_k, _ = reader(path)
    return dict(file=path.stem, format=fmt,
                n_range=(lam_n.min(), lam_n.max()), n_points=len(lam_n),
                k_range=(lam_k.min(), lam_k.max()), k_points=len(lam_k))


def files_of(folder: Path):
    """The data files in one folder (SSHADE headers are read with their data file)."""
    return sorted([*folder.glob("*.csv"), *folder.glob("*.rfi"), *folder.glob("*.data.txt")])


def _fmt_range(r):
    return "—" if r is None else f"{r[0]:8.3f} – {r[1]:8.3f}"


def main():
    folders = [OC_DIR / c for c in COMPONENTS]
    folders += sorted(p for p in OC_DIR.iterdir() if p.is_dir() and p.name not in COMPONENTS)
    width = max(len(p.stem) for f in folders for p in files_of(f) + files_of(f / "companion")) + 2

    for folder in folders:
        files = [(p, "") for p in files_of(folder)] + [(p, " (companion)") for p in
                                                        files_of(folder / "companion")]
        extra = "" if folder.name in COMPONENTS else "   [not in the generator's COMPONENTS]"
        print(f"\n{folder.name}: {len(files)} file(s){extra}")
        if not files:
            continue
        print(f"  {'file':<{width}s} {'format':<24s} {'n range (µm)':>19s} {'n pts':>7s}   "
              f"{'k range (µm)':>19s} {'k pts':>7s}")
        for path, tag in files:
            try:
                r = audit_file(path)
            except Exception as e:      # report an unreadable file and keep going
                print(f"  {path.name:<{width}s} UNREADABLE: {type(e).__name__}: {e}")
                continue
            print(f"  {r['file']:<{width}s} {r['format'] + tag:<24s} {_fmt_range(r['n_range']):>19s} "
                  f"{r['n_points']:7d}   {_fmt_range(r['k_range']):>19s} {r['k_points']:7d}")


if __name__ == "__main__":
    main()
