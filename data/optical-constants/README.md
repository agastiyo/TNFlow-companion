# Optical constants

Optical-constant files for the training generator (`src/data_utils/training_data_generator.py`), kept exactly
as downloaded; the generator does all the parsing. One folder per component. Every variant (temperature, phase,
gas ratio, resolution) is its own file, and the generator picks one at random per spectrum. These are the sets
standard in TNO/Pluto radiative-transfer modelling where they could be found (2026-10-31).

## File formats

- **OCdb `.csv`** (NASA Optical Constants Database). Converted from UTF-16 to UTF-8, content otherwise unchanged.
  Tab-separated, with a metadata header (reference, DOI, composition, temperature, annotations), then
  `x, n, [err], x, k, [err]` columns in cm⁻¹ or µm (see the units row). n and k can sit on separate grids.
  Thin-film sets have slightly negative k values (baseline error); the generator clips them to 0.
- **SSHADE** exports: `<name>.data.txt` plus `<name>.header.txt` (the header gives the spectrum type and the valid
  spectral ranges). Only the spectra in use were copied from each experiment's zip.
- **Cloudy `.rfi`** tables (Rouleau & Martin), stored as n−1.

## Contents

✓ = the standard set. ⚠ = the standard set wasn't available, so the earlier set is kept for now.

| Folder | Files | Source | Range (µm) | Variants | |
|---|---|---|---|---|---|
| H2O | 22 + 14 | Mastrapa et al. (2008, 2009), OCdb; Grundy & Schmitt (1998), SSHADE | 1.11–22 (crystalline to 15); 0.95–2.78 | crystalline Ic 20–150 K, amorphous 15–120 K; hexagonal Ih 20–150 K | ✓ |
| CO2 | 1 | Quirico & Schmitt (1997), SSHADE | 1.18–5.40 | crystalline: 179 K thick crystal + 28 K thin film for strong bands | ✓ (Hansen not public) |
| CO | 2 | Gerakines et al. (2023), OCdb | 3.33–6.67 | 25 K α-CO at two resolutions | ⚠ thin film |
| N2 | 6 | Grundy, Schmitt & Quirico (1993), SSHADE | 0.30–5.20 (see note) | α-N2 33, 35 K; β-N2 36.5, 38, 41, 43 K | ✓ |
| CH4 | 6 | Grundy, Schmitt & Quirico (2002), SSHADE | 0.70–5.00 | CH4-I 30, 40, 60, 70, 80, 90 K | ✓ |
| CH3OH | 2 | Gerakines & Hudson (2020), OCdb | 2.0–25 | 10 K amorphous, 120 K crystalline | ✓ for mid-IR (no near-IR set found) |
| C2H6 | 18 | Hudson et al. (2014), OCdb | 2.22–20 | 3 phases × 6 temperatures | ✓ |
| C2H4 | 18 | Hudson et al. (2014), OCdb | 2.0–14.3 | 3 phases × 6 temperatures | ✓ |
| C2H2 | 28 | Hudson et al. (2014), OCdb | 2.0–20 and 1.43–2.86 | 2 phases × 7 temperatures × 2 ranges | ✓ |
| NH3 | 3 | Hudson et al. (2022); Roser et al. (2021), OCdb | 1.67–15.9; 1.43–22.7 | 10 K amorphous, 100 K crystalline; 40 K amorphous | ✓ |
| AC | 2 | Rouleau & Martin (1991) ApJ 377, 526, via Cloudy | 0.001–253 (AC1), 0.001–96 (BE1) | AC1, BE1 | ✓ |
| TTH | 1 | Khare et al. (1984) Icarus 60, 127, OCdb | 0.02–920 | N2:CH4 90:10 | ✓ |
| TrT | 4 | Drant et al. (2026) A&A, OCdb | 0.27–200 | N2:CH4:CO sets, 298 and 200 K | ⚠ Khare (1994) not published as a table |
| IT | 1 | Khare et al. (1993) Icarus, OCdb | 0.06–40 | C2H6:H2O 1:6 ice tholin | ✓ |

How the generator reads the SSHADE sets (`_read_sshade`):
- **CH4:** k = α/(4πν) from Grundy's absorption coefficients. The saturated 3.3 µm band (~2975–3065 cm⁻¹) is filled
  with Gerakines & Hudson (2020) 31 K crystalline k, and n is taken from that set (held at its 2 µm value below
  2 µm). That file sits in `CH4/companion/` (set by `ABSCOEF_COMPANION`). 50 K isn't included because its valid range starts at 4.04 µm and has extra saturated gaps.
- **N2:** k is measured only in the band windows (2.06–2.20 µm, plus 3.66–4.76 µm at 36.5 K). N2 ice has no other
  bands in 0.35–5 µm, so k = 0 is **assumed** outside them (`TRANSPARENT_OUTSIDE_BANDS`), with SSHADE's constant n = 1.23. This is the
  transparent-ice assumption; check it with Cristina.
- **H2O:** only Ih at 20–150 K is included; the liquid and warmer spectra were left out.

Outside each file's measured range the generator extends it to the whole 0.35–5.10 µm grid, so every
spectrum covers the same wavelengths (see `ICES` and `MAX_RED_GAP_UM`):
- **Ices** are taken as **transparent** there: k = 0, n held at the nearest measured value. This loses any
  bands outside the measured range, notably the CO overtones at 1.58 and 2.35 µm.
- **Carbon and tholins** hold both n and k at the nearest measured value (only the Drant TrT sets, which start
  at 0.36 / 0.41 µm, need it).
- **Dropped:** files that stop more than 0.2 µm short of 5.10 µm, i.e. the Grundy & Schmitt H2O Ih set and the
  Hudson 1.43–2.86 µm C2H2 sets. They end just before the strong 3 µm bands, so calling the ice transparent beyond
  them would be wrong.

Mastrapa note: the OCdb 2009 files already include the 2008 near-IR (1.1–2.6 µm) data, which match the 2008
files. So only the 2009 files are kept: each is a complete 1.11–22 µm variant.

## Standard sets still to get

| Component | Standard set | Where | Status |
|---|---|---|---|
| CO2 | Hansen (1997) + Hansen (2005) | not found publicly | the Quirico & Schmitt set is in use; ask the author or Cristina for Hansen |
| CO | Quirico & Schmitt (1997), α-CO near-IR | not found on SSHADE | search SSHADE for it; Gerakines 2023 in use meanwhile |
| CH3OH | Brown et al. (1998), near-IR | not found | ask Cristina |
| TrT | Khare et al. (1994) / McDonald et al. (1994) | conference abstract only | ask Cristina |

