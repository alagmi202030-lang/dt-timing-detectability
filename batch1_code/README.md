# Detectability of timing attacks in urban digital twins — code and results

Code, configuration and result files for the manuscript
*On the Detectability of Timing Attacks in Urban Digital Twins: Distinguishing Benign Latency from Malicious Manipulation*
(A. Alajmi, Applied College, Shaqra University).

Everything needed to regenerate every table and figure of the paper is in this repository, except the two public
datasets, which must be downloaded separately (see *Data*).

## Contents

| Path | What it is |
|---|---|
| `dtsync.py` | Data loading, twins (ridge, richer ridge, nonlinear graph twin, external hook), impairment and attack injection (simple and realistic network models), features, detectors, thresholds and evaluation |
| `usad_np.py` | USAD baseline implemented in NumPy (CPU) |
| `run_all.py` | Scenarios S1–S7, S9–S11 (main table, ablations, robustness, realistic network, graph twin, window lengths) |
| `run_extra.py` | Autoencoder baseline, sensor-cluster bootstrap, paired tests across seeds |
| `run_usad.py` | USAD baseline on S1 and S9 |
| `run_epi.py` | Per-sensor window and episode alarm counts, impact deciles |
| `run_sens.py`, `run_sens6.py` | Sensitivity analysis S8 (seeds 42–43 and 44–46) |
| `run_importance.py`, `run_chance.py` | Permutation importance; chance level of episode detection |
| `make_tables.py`, `figs6.py` | Build every table (LaTeX) and figure (PDF) of the paper from `res/` |
| `colab/` | Notebook and PyTorch code for TranAD, GDN and the Graph WaveNet-style twin (GPU) |
| `res/` | All result files (CSV) used in the paper |

## Data

PEMS-BAY and METR-LA as distributed with the DCRNN code (Li et al., ICLR 2018): `pems-bay.h5` and `metr-la.h5`.
Put both files in one folder and set `DTSYNC_DATA=/path/to/folder`. The loader reads the HDF5 files directly
(no PyTables needed).

## Environment

Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, SciPy 1.18.1, Matplotlib (figures); CPU only.
The deep models in `colab/` need PyTorch (tested on Google Colab with a T4 GPU).

## Reproducing

```bash
export DTSYNC_DATA=/path/to/data OMP_NUM_THREADS=1
python run_all.py            # all scenarios (about 1.5 h per scenario group on one core)
python run_extra.py; python run_usad.py; python run_epi.py
python run_sens.py; python run_sens6.py
python run_importance.py; python run_chance.py
python make_tables.py; python figs6.py
```

All randomness is seeded (seeds 42–46 for five-seed scenarios, 42–51 for S2, 42–44 for S5). Each scenario writes
`res/<scenario>.csv` with one row per detector, seed and false-alarm target.

## Licence

[To be chosen by the author before publication, e.g. MIT for code and CC BY 4.0 for result files.]
