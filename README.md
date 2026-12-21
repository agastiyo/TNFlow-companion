# TNFlow

A transformer and conditional neural spline flow that learns to invert the Shkuratov radiative transfer model for TNO surface composition. Given a reflectance spectrum, it returns a multimodal posterior over simplex-valid compositions and per-component grain sizes.

The initial version is described in [arXiv:2609.04305](https://arxiv.org/abs/2609.04305). The code and checkpoint behind that paper are at commit `85e61c3`; this branch has moved on (new optical constants, K = 14 components), so its numbers differ from the paper's.

## Requirements

Python 3.10+. CUDA is optional; inference runs on CPU.

```
pip install -r requirements.txt
```

Every script is configured by a short block of constants at its top. Edit the block, then run the script from the project root.

## Data

**Raw data: the optical constants** in `data/optical-constants/`, one folder per component, one file per variant (sources in its README). They are read as downloaded and never modified.

**Audit them** (wavelength range and number of data points of every file, grouped by component):

```
python -m src.data_utils.audit_optical_constants
```

**The optical-constant data is severely limited.** The spectra span 0.35–5.10 µm, but lab n and k for most TNO ices exist only from ~2 µm (a few from ~1 µm). Outside a file's measured range the generator treats ices as transparent (k = 0, n held at the edge value), so 26–88% of most ice spectra is that assumption, not data (CO 63%, N2 88%). CO2, CH4, TTH and IT rest on a single file each, and some H2O and C2H2 files stop before the 3 µm band. The generator's docstring has the table per component. This is a known limitation of the model, accepted until more laboratory optical constants exist.

The generator applies the same rules to every file: only files with both n and k are used; SSHADE files keep their header's valid ranges; values are bin-averaged onto the grid; ices are transparent outside their measured range (carbon and tholins hold their edge values); and n is floored at 1 inside the Shkuratov model, whose reflection terms break below that.

**Generate the training corpus** from them:

```
python -m src.data_utils.training_data_generator
```

This writes `data/train/synthetic_spectra.parquet`: one row per spectrum, keyed by an id of its components (`H2O+CO2:0004711`). Each spectrum's split is decided here and stored in its `split` column, in the proportions set by `SPLITS` at the top of the generator (train / val / test = 80 / 10 / 10 by default, the same within every mixture size). Training and testing read these splits; nothing is re-split later.

Real spectra, used only at inference: `data/JWST_DiSCO-TNOs/` (JWST DiSCo-TNOs PRISM) and `data/other_objects/` (Pholus, Quaoar, Iapetus).

## Model

`src/model/`: `TNFlow(components, size)`, with `size` = `"small"`, `"medium"` or `"large"`. A tokenizer turns (λ, R) into per-channel tokens, a transformer pools them into a context vector, and two flows give the composition (on the simplex) and each present component's grain size. `load(path)` rebuilds a model from a checkpoint, which stores its components and size.

## Training

```
python -m src.train
```

Each epoch trains on the train split (shuffled, freshly noised), scores the val split, and steps the learning rate on the val loss. It reports the average loss and the Top-N accuracy for train and val. A run writes two files, named `<size>_<dataset>_<timestamp>`, to `checkpoints/`:

- `.pt`: the best-val weights so far and the four curves, rewritten every epoch
- `.log`: everything the run prints, verbatim

Training runs on a GPU (DAW or Colab: `colab/train_colab.ipynb`), not on a laptop.

**Top-N accuracy**: the share of spectra whose N highest-ranked components are exactly the N components present. Components are ranked by how often a posterior draw contains them (above 1%).

## Evaluation

```
python -m src.test
```

Scores every test-split spectrum (clean, 500 posterior draws each) and reports:

- Top-N accuracy (overall and by number of components present)
- PIT histograms for composition and log grain size: flat when calibrated, U-shaped when overconfident
- sharpness: the mean distance between two composition draws

It writes `results/<checkpoint>_<timestamp>/`: `metrics.json`, `queries.parquet` (one row per spectrum), `pits.parquet` (one row per scored component) and `pit_histograms.png`.

## Use

```
OMP_NUM_THREADS=1 python -m src.pipeline.inference
```

An interactive notebook (VS Code cells): pick a JWST spectrum, another object or a generated Shkuratov mixture (the `MIXTURE` block), then see the spectrum, its attention weights, the posterior modes, the marginals and the grain sizes. Keep `OMP_NUM_THREADS=1` on macOS: PyTorch and scikit-learn load two OpenMP runtimes, which can deadlock the mode fit.

## Source files

| Path | Description |
|------|-------------|
| `src/data_utils/audit_optical_constants.py` | Range and point count of every optical-constant file |
| `src/data_utils/training_data_generator.py` | Optical constants → Shkuratov spectra → the training parquet, with splits |
| `src/data_utils/processing/` | Readers for the JWST and other-object spectra |
| `src/data_utils/spectrum_sample.py` | `SpectrumSample`: one spectrum and, if known, its composition |
| `src/dataset.py` | `SpectraDataset`: the parquet's splits, in batches (with optional noise) |
| `src/model/` | `tnflow.py` (the model, its sizes, the loss, sampling, `load`), `tokenizer.py`, `transformer.py`, `cnf.py` (composition flow), `grain.py` (grain flow) |
| `src/train.py` | Training |
| `src/test.py` | Test-split scoring |
| `src/evaluation/` | `metrics.py` (Top-N, PIT, sharpness), `posterior.py` (posterior summaries, mode search), `report.py` and `plots.py` (inference output) |
| `src/pipeline/inference.py` | Interactive single-spectrum inference |
| `src/config.py` | Project paths and the seed |

## License

Code: MIT
