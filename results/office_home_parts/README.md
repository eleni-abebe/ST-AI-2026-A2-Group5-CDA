# Office-Home result files per session

Each file below comes from one GPU session that ran `reproduce_all.py` with the same settings
(P = 10, K = 6, 6/12/25 short/final/source epochs). `experiments/merge_runs.py` merged them into
`results/office_home/`; it refuses to merge files whose benchmark or PSO settings differ.

| File | Seeds | GPU | PyTorch | Records |
|---|---|---|---|---|
| `raw_runs_s42.json` | 42–46 | Tesla T4 (Colab) | 2.14.1+cu130 | 30 |
| `raw_runs_s47.json` | 47–51 | Tesla T4 (Kaggle) | 2.11.0+cu130 | 30 |
| `raw_runs_s52.json` | 52–56 | Tesla T4 (Kaggle) | 2.11.0+cu130 | 30 |
| `raw_runs_s57.json` | 57–61 | Tesla T4 (Colab) | 2.14.1+cu130 | 30 |
| `raw_runs_s62.json` | 62–66 | Tesla T4 (Kaggle) | 2.11.0+cu130 | 30 |
| `raw_runs_s67.json` | 67–71 | Tesla T4 (Kaggle) | 2.11.0+cu130 | 30 |
| `ablations_s42.json` | 42–46 | Tesla T4 (Colab) | 2.14.1+cu130 | 55 |
| `ablations_s57.json` | 57–61 | Tesla T4 (Colab) | 2.14.1+cu130 | 55 |

## Executed notebooks

| Notebook | Platform | Seeds | Output files |
|---|---|---|---|
| `notebooks/executed/colab_run_seeds42-46.ipynb` | Colab | 42–46 + ablations | `raw_runs_s42.json`, `ablations_s42.json` |
| `notebooks/executed/kaggle_run_seeds47-56.ipynb` | Kaggle | 47–56 | `raw_runs_s47.json`, `raw_runs_s52.json` |
| `notebooks/executed/colab_run_seeds57-61.ipynb` | Colab | 57–61 + ablations | `raw_runs_s57.json`, `ablations_s57.json` |
| `notebooks/executed/kaggle_run_seeds62-71.ipynb` | Kaggle | 62–71 | `raw_runs_s62.json`, `raw_runs_s67.json` |

The per-seed results printed in these notebooks (180 in total) match the result files above.

A few things to know when reading the logs:

- The Kaggle notebooks were run interactively, so the execution counts are not consecutive. The
  `unzip ... project.zip` error in the unzip cell happened when that cell was run again after the
  project had already been unzipped; the later cells ran normally and produced the files above.
- The Google Drive file IDs used to download the zips were replaced with `REDACTED_...`.
- The 57–61 Colab session was run before the `--seed-start` option existed, so the seeds were set by
  changing `seeds = [42 + i ...]` to `seeds = [57 + i ...]` in `run_experiments.py` and
  `run_ablations.py`. The comment in that cell still says 47, but the printed configuration and the
  results show seed 57. With the current code the same run is `reproduce_all.py --seed-start 57`.
