# SwarmCDA: Label-Free Particle Swarm Optimization for Continual Domain Adaptation

Addis Ababa University, School of Information Technology and Engineering (SITE), Department of Artificial Intelligence  
Course: ST-AI-2026, Topic 19: Continuous Domain Adaptation  
Instructor: Dr. Beakal Gizachew (beakal.gizachew@aau.edu.et)  
Group 5: Blen Nigussie, Eleni Abebe, Feven Muluken, Hayat Anmedjara, Sinsine Wono

This repository has the code, experiment logs, results and LaTeX source for our paper on SwarmCDA (`report/Group5_CDA_Paper.pdf`).

In continual domain adaptation, a model trained on a labeled source domain has to keep adapting to a sequence of unlabeled target domains. Our PRISMA 2020 review (30 studies, 2023–2026) found that no existing method combines five properties: continual adaptation, derivative-free search, label-free tuning, automatic loss weighting, and evaluation on Office-Home or DomainNet. SwarmCDA tries to cover all five. At each new domain, a particle swarm searches the weights of four loss terms (CORAL alignment, entropy, diversity and a forgetting term). Each candidate is scored with a fitness that uses no target labels. Only a small adapter on top of a frozen ResNet-50 is trained.

| Property | Where it is implemented |
|---|---|
| P1 Continual adaptation | `src/swarm_cda.py`, `src/losses.py` |
| P2 Derivative-free search (PSO, written from scratch) | `src/pso.py` |
| P3 Label-free fitness | `src/fitness.py` |
| P4 Automatic loss weighting | `src/swarm_cda.py` |
| P5 Office-Home evaluation (DomainNet loaders are included but were not run) | `src/datasets.py`, `notebooks/` |

## Results

The numbers below come from `experiments/analyze_results.py`, run on the logs in `results/`.

Office-Home (Art → Clipart → Product → Real World), 30 seeds, NVIDIA T4, P = 10, K = 6:

| Method | Online Acc. (%) | Final Avg. (%) | BWT (pp) | Latency (s/domain) | p vs. SwarmCDA |
|---|---|---|---|---|---|
| Source-Only | 57.94 ± 0.84 | 62.32 ± 0.83 | +0.00 | 0.0 | < 0.001 |
| Sequential DANN | 52.58 ± 1.89 | 58.00 ± 1.74 | −0.40 | 1.0 | < 0.001 |
| EcoTTA-Style | 7.06 ± 1.93 | 10.47 ± 1.62 | −18.26 | 1.6 | < 0.001 |
| Fixed-Weight CDA | 61.58 ± 2.02 | 63.05 ± 2.19 | −2.67 | 2.0 | < 0.001 |
| Random-Search CDA | 62.69 ± 1.38 | 63.91 ± 1.69 | −2.63 | 64.0 | 0.088 |
| SwarmCDA (ours) | 62.83 ± 1.44 | 64.14 ± 1.58 | −2.46 | 63.3 | – |

Synthetic continual-shift stream, 30 seeds, CPU, P = 8, K = 5:

| Method | Online Acc. (%) | Final Avg. (%) | BWT (pp) | p vs. SwarmCDA |
|---|---|---|---|---|
| Source-Only | 21.33 ± 3.16 | 40.98 ± 2.38 | +0.00 | < 0.001 |
| Sequential DANN | 24.17 ± 3.60 | 43.33 ± 2.67 | +0.29 | < 0.001 |
| EcoTTA-Style | 11.79 ± 5.45 | 26.06 ± 3.16 | −10.35 | < 0.001 |
| Fixed-Weight CDA | 81.15 ± 11.56 | 85.01 ± 9.81 | −1.13 | 0.158 |
| Random-Search CDA | 82.76 ± 10.90 | 85.78 ± 9.07 | −1.71 | 0.036 |
| SwarmCDA (ours) | 82.24 ± 11.25 | 85.48 ± 9.14 | −1.58 | – |

On Office-Home, SwarmCDA has the highest final accuracy. It is significantly better than fixed weights (+1.09 points, better on 25 of 30 seeds), Source-Only and DANN, but it is statistically tied with random search at the same budget (p = 0.088). The main reason is the fitness itself: inside a single search, its rank correlation with the true accuracy is only ρ = 0.46. The pooled r = 0.88 is higher mostly because the domains differ in difficulty.

In the Office-Home ablations (10 seeds), removing the entropy term costs 13.3 points and removing the diversity term costs 23.8 points. Replacing PSO with fixed weights costs 0.64 points (p = 0.034), and CORAL makes no significant difference. Two results went against our expectations. Removing the forgetting term improved accuracy by 1.42 points, and the simpler MEDM-only fitness beat the combined one by 0.98 points. A smaller swarm (P = 6, K = 4) gave the same accuracy at 42% of the time. For every seed, the "Full SwarmCDA" ablation run reproduces the main SwarmCDA result exactly.

### How the Office-Home runs were combined

The 30 seeds were run in six batches of five on Colab and Kaggle T4 GPUs, all with the same settings. Seeds were set with `--seed-start` (the 42–46 batch used the default of 42, and the 57–61 session set its seeds with an equivalent code patch; see `results/office_home_parts/README.md`). The batches were merged with (bash):

```bash
python experiments/merge_runs.py --inputs results/office_home_parts/raw_runs_s{42,47,52,57,62,67}.json --output results/office_home/raw_runs.json
python experiments/merge_runs.py --inputs results/office_home_parts/ablations_s{42,57}.json --output results/office_home/ablations.json
python experiments/analyze_results.py --results-dir results/office_home
```

The per-batch files are in `results/office_home_parts/`. The four notebooks we actually ran, with their full logs, are in `notebooks/executed/`.

## Repository layout

```text
ST-AI-2026-A2-Group5-CDA/
├── README.md
├── LICENSE                     MIT (code, logs, paper source; not the Office-Home images)
├── CITATION.cff                citation metadata (used by GitHub and Zenodo)
├── requirements.txt
├── reproduce_all.py            runs figures -> experiments -> ablations -> statistics
├── src/
│   ├── pso.py                  particle swarm optimizer
│   ├── models.py               residual adapter + classifier, DANN discriminator
│   ├── losses.py               CORAL, MEDM terms, forgetting term, source statistics
│   ├── fitness.py              label-free fitness (combined + 3 ablation variants)
│   ├── swarm_cda.py            SwarmCDA training loop and metrics (Online, Final Avg., BWT)
│   ├── baselines.py            Source-Only, DANN, EcoTTA-style, Fixed-Weight, Random-Search
│   └── datasets.py             ResNet-50 feature caching, Office-Home/DomainNet loaders, synthetic stream
├── experiments/
│   ├── extract_features.py     caches ResNet-50 features
│   ├── run_experiments.py      main multi-seed comparison
│   ├── run_ablations.py        ablation study
│   ├── merge_runs.py           merges seed batches from different sessions
│   ├── analyze_results.py      statistics, LaTeX tables and plots
│   ├── generate_prisma_diagram.py
│   └── generate_architecture_diagram.py
├── notebooks/
│   ├── Run_On_Colab_GPU.ipynb
│   ├── Run_On_Kaggle_GPU.ipynb
│   └── executed/               run logs: Colab seeds 42–46 and 57–61, Kaggle 47–56 and 62–71
├── results/
│   ├── office_home/            merged 30-seed results and 10-seed ablations
│   ├── office_home_parts/      original per-session files
│   ├── synthetic/              30-seed results and 5-seed ablations
│   └── smoke/                  small installation test
└── report/
    ├── Group5_CDA_Paper.tex / .pdf
    ├── tables/                 generated by analyze_results.py
    └── figures/
```

## Running the code

Install the requirements:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Synthetic stream on a CPU:

```bash
python reproduce_all.py --benchmark synthetic --runs 5 --particles 8 --iterations 5
```

Office-Home on a GPU. The dataset is not included in this repository. Download `OfficeHomeDataset_10072016` (65 classes, 15,588 images) from http://hemanthdv.org/OfficeHome-Dataset/ and unzip it so that `Art`, `Clipart`, `Product` and `Real World` are in the same folder. The notebooks in `notebooks/` do the same steps on Colab or Kaggle.

```bash
python experiments/extract_features.py --dataset office_home \
  --data-root /content/data/OfficeHomeDataset_10072016 --cache-dir data/cache/office_home

python reproduce_all.py --benchmark office_home --cache-dir data/cache/office_home \
  --sequence "Art,Clipart,Product,Real World" --runs 5 --particles 10 --iterations 6
```

For DomainNet-126, pass `--class-list` with the 126 class names to `extract_features.py`; otherwise all class folders are used.

To compile the paper:

```bash
cd report && pdflatex Group5_CDA_Paper.tex && pdflatex Group5_CDA_Paper.tex
```

## Notes

- PSO, the losses, the fitness, the models and all baselines are written with PyTorch and NumPy only, without metaheuristic or domain-adaptation libraries.
- The result tables in the paper are generated by `analyze_results.py` and are not edited by hand.
- Target labels are used only to stratify the train/validation/test split, to report test accuracy, and for the oracle diagnostic in RQ3. They are never used in training, in the fitness or in model selection.
- AI use: we used an AI assistant (Claude) to help review and fix the code, write the statistical analysis and figure scripts, and draft and edit parts of the paper text. The PRISMA review, running all the experiments, and checking the results were done by the group.
