# ADDIS ABABA UNIVERSITY
## College of Technology and Built Environment
### School of Information Technology and Engineering

**Course:** Selected Topics in AI | Assignment 2 Submission

**Project Title:** SwarmCDA: Label-Free Particle Swarm Optimization for Continual Visual Domain Adaptation

**Registered Metaheuristic Algorithm:** Particle Swarm Optimization (PSO)

**Selected Problem:** Continuous Domain Adaptation (CDA) using label-free loss-weight optimization

**Group Repository URL:** https://github.com/eleni-abebe/ST-AI-2026-A2-Group5-CDA

**Zenodo Archive DOI:** [10.5281/zenodo.24922036](https://doi.org/10.5281/zenodo.24922036)

[![DOI](https://zenodo.org/badge/github/1486092718.svg)](https://doi.org/10.5281/zenodo.24922036)

### Group Member Roster

| No. | Full Student Name | Student ID |
|---:|---|---|
| 1 | Hayat Ahmedjara | UGR/3885/15 |
| 2 | Blen Nigussie | UGR/3480/15 |
| 3 | Eleni Abebe | UGR/2233/15 |
| 4 | Feven Muluken | UGR/8442/15 |
| 5 | Sinsine Wono | UGR/6097/15 |

# SwarmCDA: Label-Free PSO for Continual Visual Domain Adaptation

## Overview

This project proposes **SwarmCDA**, a continual domain adaptation framework that
uses inertia-weighted Particle Swarm Optimization (PSO) to balance adaptation
loss weights for a sequence of unlabeled visual domains.

At each domain, the PSO searches four weights:

- CORAL distribution alignment
- Conditional entropy minimization
- Marginal diversity maximization
- Forgetting regularization

Candidate solutions are evaluated with a label-free fitness function. The
framework trains only a small residual adapter over a frozen ResNet-50 feature
extractor, avoiding end-to-end adaptation of the large source network.

The repository includes experiments on:

- **Office-Home:** `Art -> Clipart -> Product -> Real World`
- **Synthetic continual-shift stream:** an in-code CPU benchmark
- **DomainNet:** loaders are available, but the reported experiments use
  Office-Home and the synthetic stream

## Repository Structure

```text
ST-AI-2026-A2-Group5-CDA/
├── README.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── reproduce_all.py
├── src/
│   ├── pso.py
│   ├── swarm_cda.py
│   ├── fitness.py
│   ├── losses.py
│   ├── baselines.py
│   ├── models.py
│   └── datasets.py
├── experiments/
│   ├── run_experiments.py
│   ├── run_ablations.py
│   ├── merge_runs.py
│   ├── extract_features.py
│   ├── generate_prisma_diagram.py
│   └── generate_architecture_diagram.py
├── notebooks/
│   ├── Run_On_Colab_GPU.ipynb
│   ├── Run_On_Kaggle_GPU.ipynb
│   └── executed/
├── results/
│   ├── office_home/
│   ├── office_home_parts/
│   ├── synthetic/
│   └── smoke/
└── report/
    ├── figures/
    └── tables/
```

## Setup

Python 3.10 or later is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bash
.venv\Scripts\activate
```

## Reproduce the Experiments

### Synthetic benchmark

This benchmark runs on CPU and is the quickest way to test the complete pipeline:

```bash
python reproduce_all.py --benchmark synthetic --runs 5 --particles 8 --iterations 5
```

### Office-Home benchmark

The Office-Home images are not included in the repository. Download
`OfficeHomeDataset_10072016` and extract it so that `Art`, `Clipart`, `Product`,
and `Real World` are inside the same dataset folder.

First cache frozen ResNet-50 features:

```bash
python experiments/extract_features.py \
  --dataset office_home \
  --data-root /path/to/OfficeHomeDataset_10072016 \
  --cache-dir data/cache/office_home
```

Then run the main experiment and ablations:

```bash
python reproduce_all.py \
  --benchmark office_home \
  --cache-dir data/cache/office_home \
  --sequence "Art,Clipart,Product,Real World" \
  --runs 5 --particles 10 --iterations 6
```

The notebooks in `notebooks/` provide Colab and Kaggle workflows. The repository
also contains merged 30-seed Office-Home results and the original per-session
files in `results/office_home/` and `results/office_home_parts/`.

### Paper

The paper is submitted separately and is not included in this repository.
The figures and LaTeX tables used in the paper are provided in `report/figures/`
and `report/tables/`.

## Experimental Setup

- Random seeds: 42–71 for Office-Home; 30 seeds in the main synthetic experiment
- Main Office-Home configuration: 10 particles, 6 PSO iterations
- Synthetic configuration: 8 particles, 5 PSO iterations
- Adaptation epochs: 6 short epochs and 12 final epochs
- Source pretraining: 25 epochs
- Main hardware: NVIDIA Tesla T4 GPU sessions for Office-Home
- Synthetic benchmark: CPU
- Search: from-scratch inertia-weighted PSO with velocity clamping
- Baselines: Source-Only, Sequential DANN, EcoTTA-Style, Fixed-Weight CDA,
  and equal-budget Random-Search CDA

## Main Results

### Office-Home

Office-Home sequence: Art → Clipart → Product → Real World.

| Method | Online Accuracy | Final Average Accuracy | BWT |
|---|---:|---:|---:|
| Source-Only | 57.94% ± 0.84 | 62.32% ± 0.83 | 0.00 pp |
| Sequential DANN | 52.58% ± 1.89 | 58.00% ± 1.74 | -0.40 pp |
| EcoTTA-Style | 7.06% ± 1.93 | 10.47% ± 1.62 | -18.26 pp |
| Fixed-Weight CDA | 61.58% ± 2.02 | 63.05% ± 2.19 | -2.67 pp |
| Random-Search CDA | 62.69% ± 1.38 | 63.91% ± 1.69 | -2.63 pp |
| **SwarmCDA (ours)** | **62.83% ± 1.44** | **64.14% ± 1.58** | **-2.46 pp** |

SwarmCDA achieved the highest final average accuracy and significantly outperformed
fixed weights, source-only training, Sequential DANN, and the EcoTTA-style
baseline. It was statistically tied with equal-budget random search
(paired test, `p = 0.088`).

### Synthetic Continual-Shift Stream

| Method | Online Accuracy | Final Average Accuracy | BWT |
|---|---:|---:|---:|
| Source-Only | 21.33% ± 3.16 | 40.98% ± 2.38 | 0.00 pp |
| Sequential DANN | 24.17% ± 3.60 | 43.33% ± 2.67 | +0.29 pp |
| EcoTTA-Style | 11.79% ± 5.45 | 26.06% ± 3.16 | -10.35 pp |
| Fixed-Weight CDA | 81.15% ± 11.56 | 85.01% ± 9.81 | -1.13 pp |
| Random-Search CDA | 82.76% ± 10.90 | 85.78% ± 9.07 | -1.71 pp |
| **SwarmCDA (ours)** | **82.24% ± 11.25** | **85.48% ± 9.14** | **-1.58 pp** |

Here, accuracy values report mean ± standard deviation over 30 seeds.

## Ablation Summary

The Office-Home ablation study showed that:

- Removing entropy minimization reduced final accuracy by about 13.3 points.
- Removing diversity maximization reduced final accuracy by about 23.8 points.
- Replacing PSO with fixed weights reduced final accuracy by 0.64 points.
- CORAL removal did not produce a statistically significant change.
- Removing forgetting regularization improved final accuracy by 1.42 points.

The label-free fitness had only moderate rank correlation with true accuracy
within a single search domain (`rho = 0.46`), while pooled fitness–accuracy
correlation across domains was higher (Pearson `r = 0.88`). This fitness reliability,
rather than PSO itself, is the main limitation identified for future work.

## Metrics

- **Online Accuracy:** mean accuracy across domains as adaptation proceeds
- **Final Average Accuracy:** average accuracy over all domains after the final
  domain has been processed
- **BWT (Backward Transfer):** change from initial to final performance on
  earlier domains

## AI Use Statement

We used two AI tools in this project: **Claude** (Anthropic) and **GitHub Copilot**.

- **Claude** helped with code review and debugging, with checking the statistical
  analysis, and with drafting and editing parts of the paper and this documentation.
- **GitHub Copilot** gave code completion suggestions in the editor while we wrote
  the implementation.

The group designed, ran, and checked all experiments. We reviewed every
AI-assisted output before using it, and we take full responsibility for the
code, results, and written content.

## License

The repository code, logs, and results are released under the MIT License.
Office-Home images remain subject to their original dataset terms.
