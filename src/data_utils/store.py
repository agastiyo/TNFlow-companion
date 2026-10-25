"""Build the training corpus once: every bestfit / generated Shkuratov spectrum -> spectra.parquet.

Build:  python -m src.data_utils.store

``spectra.parquet`` holds one row per spectrum: id (``<source>:<index>``), synthetic, and the
ragged arrays lams, values, target, grains. Components absent from every spectrum are dropped, so
target and grains are [len(components)] per row; the kept names, in code order, are a JSON list in
the schema metadata under "components". ``src/dataset.py`` reads it.
"""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import DATA_DIR
from src.data_utils.components import NAMES
from src.data_utils.processing import more_shkuratov, shkuratov

SOURCES = {"shkuratov": shkuratov, "more_shkuratov": more_shkuratov}
SPECTRA_PATH = DATA_DIR / "spectra.parquet"


def write(path, ids, synthetic, lams, values, targets, grains):
    """Write the corpus to ``path``, keeping only the components present in some spectrum.

    targets, grains: [N, K] (one full-K row per spectrum, in Component code order).
    """
    targets, grains = np.asarray(targets, np.float32), np.asarray(grains, np.float32)
    keep = np.nonzero((targets > 0).any(axis=0))[0]
    components = [NAMES[i] for i in keep]

    f32 = pa.list_(pa.float32())
    table = pa.table({
        "id": ids, "synthetic": synthetic,
        "lams": pa.array(lams, f32), "values": pa.array(values, f32),
        "target": pa.array(list(targets[:, keep]), f32), "grains": pa.array(list(grains[:, keep]), f32),
    })
    pq.write_table(table.replace_schema_metadata({"components": json.dumps(components)}), path)
    print(f"Built {len(ids)} samples, K={len(components)} ({', '.join(components)}) -> {path}")


def build():
    ids, synthetic, lams, values, targets, grains = [], [], [], [], [], []
    for source, module in SOURCES.items():
        for i, s in enumerate(module.process()):
            ids.append(f"{source}:{i:06d}")
            synthetic.append(s.synthetic)
            lams.append(s.lams); values.append(s.values); targets.append(s.target); grains.append(s.grains)
    write(SPECTRA_PATH, ids, synthetic, lams, values, targets, grains)


if __name__ == "__main__":
    build()
