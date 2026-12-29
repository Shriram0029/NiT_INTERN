<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/banners/hero-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/banners/hero-light.svg" />
    <img alt="NiT_INTERN — Engineering Research Atlas" src="./assets/readme/banners/hero-dark.svg" width="100%" />
  </picture>
</div>

# Nature-Inspired Augmentation Selection for Cyber Banking Data Awareness

> **Research Framework:** Adaptive NLP data augmentation powered by a **Hybrid Genetic Algorithm and Grey Wolf Optimization (GA-GWO)** pipeline, **FACI** scoring, **Semantic Validation**, **Reservoir-Sampled Replay Buffer**, and incremental **RoBERTa** classification.

---

## 📑 Table of Contents

- [01 — Repository Overview](#01--repository-overview)
- [02 — System Architecture](#02--system-architecture)
- [03 — Hybrid GA-GWO & Algorithmic Foundations](#03--hybrid-ga-gwo--algorithmic-foundations)
- [04 — Dataset & Protected Entities](#04--dataset--protected-entities)
- [05 — Experimental Results & Multi-Seed Evaluation](#05--experimental-results--multi-seed-evaluation)
- [06 — Existing Visualizations & Outputs](#06--existing-visualizations--outputs)
- [07 — Technology Ecosystem](#07--technology-ecosystem)
- [08 — Repository Structure](#08--repository-structure)
- [09 — Installation & Execution](#09--installation--execution)
- [10 — Technical Limitations & Future Work](#10--technical-limitations--future-work)

---

## 01 — Repository Overview

This repository implements an **Augmentation Selection Framework for Cyber Banking Data** (`experiment_001`). Instead of applying static text augmentation uniformly, the pipeline evaluates incoming data chunks using **FACI** (`src/faci.py`), consults **PolicyMemory** (`src/policy_memory.py`), optimizes an **8-dimensional augmentation policy** via **Hybrid GA-GWO** (`src/hybrid_optimizer.py`, `src/ga_optimizer.py`, `src/gwo_optimizer.py`), filters generated samples through **SemanticValidator** (`src/semantic_validator.py`), and incrementally trains a **RoBERTa** classifier (`src/train_classifier.py`) backed by a balanced **ReplayBuffer** (`src/replay_buffer.py`).

---

## 02 — System Architecture

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/architecture/system-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/architecture/system-architecture-light.svg" />
    <img alt="Master Pipeline Architecture" src="./assets/readme/architecture/system-architecture-dark.svg" width="100%" />
  </picture>
</div>

---

## 03 — Hybrid GA-GWO & Algorithmic Foundations

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/algorithms/ga-gwo-hybrid-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/algorithms/ga-gwo-hybrid-light.svg" />
    <img alt="Hybrid GA-GWO 8D Search Space and Fitness" src="./assets/readme/algorithms/ga-gwo-hybrid-dark.svg" width="100%" />
  </picture>
</div>

- **Genetic Algorithm (`configs/optimizer.yaml`):** `population_size: 10`, `generations: 3`, `crossover_rate: 0.8`, `mutation_rate: 0.1`, `elite_size: 2`.
- **Grey Wolf Optimization (`configs/optimizer.yaml`):** `num_wolves: 5`, `max_iter: 5`, `a_decay_start: 2.0`, `a_decay_end: 0.0`.
- **Fitness Objective:**

$$\text{Fitness} = 0.4 \cdot \Delta\text{Cls} + 0.2 \cdot \text{SemPres} + 0.2 \cdot \text{EntPres} + 0.1 \cdot \text{Div} - 0.1 \cdot \text{Cost}$$

---

## 04 — Dataset & Protected Entities

- **Dataset (`configs/dataset.yaml`):** `cfpb_cyber_banking_mock` (`5` classes).
- **Multi-Seed Corpus (`results/multi_seed/final_report.md`):** `482` total samples (`385` train, `42` validation, `97` test) across:
  1. `Credit reporting or other personal consumer reports` (`98`)
  2. `Credit reporting, credit repair services, or other personal consumer reports` (`108`)
  3. `Debt collection` (`102`)
  4. `Credit card or prepaid card` (`42`)
  5. `Mortgage` (`35`)
- **Protected Entities:** `OTP`, `CARD`, `MONEY`, `ORG`, `PERSON`, `DATE`.

---

## 05 — Experimental Results & Multi-Seed Evaluation

### Multi-Seed Baseline Comparison (`results/multi_seed/baseline_summary.csv`, 4 completed runs each)

| Architecture | Mean Macro F1 | Std | 95% CI |
| --- | --- | --- | --- |
| Synonym Replacement | `0.7771` | `0.0115` | `[0.7588, 0.7955]` |
| EDA | `0.7656` | `0.0184` | `[0.7363, 0.7949]` |
| DistilBERT Only | `0.7475` | `0.0233` | `[0.7105, 0.7845]` |
| No Augmentation | `0.7471` | `0.0120` | `[0.7280, 0.7661]` |
| **Proposed Hybrid GA-GWO** | **`0.7336`** | **`0.0132`** | **`[0.7125, 0.7546]`** |
| Back Translation | `0.7177` | `0.0325` | `[0.6660, 0.7694]` |
| RoBERTa Only | `0.7172` | `0.0301` | `[0.6693, 0.7651]` |
| Contextual Augmentation (BERT) | `0.7143` | `0.0196` | `[0.6831, 0.7454]` |

- **5-Run Aggregated Report (`results/final_report.md`):** Accuracy `0.5320 ± 0.0369`, Precision `0.5974 ± 0.0150`, Recall `0.5619 ± 0.0531`, Macro F1 `0.5655 ± 0.0285`.
- **Single-Run Test Set (`results/multi_seed/final_report.md`):** Accuracy `0.6907`, Macro F1 `0.7355`, ROC AUC `0.8966`.

---

## 06 — Existing Visualizations & Outputs

| Confusion Matrix | Macro F1 Trajectory |
| :---: | :---: |
| <img src="./visualizations/confusion_matrix.png" alt="Confusion Matrix" width="100%" /> | <img src="./visualizations/macro_f1.png" alt="Macro F1 Trajectory" width="100%" /> |

| Optimizer Convergence | FACI Distribution |
| :---: | :---: |
| <img src="./visualizations/optimizer_convergence.png" alt="Optimizer Convergence" width="100%" /> | <img src="./visualizations/faci_distribution.png" alt="FACI Distribution" width="100%" /> |

---

## 07 — Technology Ecosystem

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/technology/tech-stack-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/technology/tech-stack-light.svg" />
    <img alt="Technology Ecosystem" src="./assets/readme/technology/tech-stack-dark.svg" width="100%" />
  </picture>
</div>

---

## 08 — Repository Structure

```text
NiT_INTERN/
├── main.py                     # Master pipeline entry point (seed=42)
├── run_experiments.py          # Multi-seed & ablation runner
├── configs/                    # config.yaml, dataset.yaml, optimizer.yaml
├── src/                        # Core modules (faci, hybrid_optimizer, augmentor, semantic_validator, replay_buffer, train_classifier, etc.)
├── results/                    # Multi-seed, ablation, validator_sweep, and final reports
├── visualizations/             # Existing training, optimizer, FACI, and publication plots
├── tests/test_faci.py          # Unit tests
├── requirement.txt             # Python dependencies
├── assets/readme/              # Engineering Research Atlas theme-aware SVGs
└── scripts/generate_readme_assets.py
```

---

## 09 — Installation & Execution

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirement.txt

# Run master pipeline
python main.py

# Run multi-seed experiments
python run_experiments.py
```

*(Note: The dependency manifest in this repository is named `requirement.txt`.)*

---

## 10 — Technical Limitations & Future Work

- **Dataset Scale:** The `150`-sample / `482`-sample mock CFPB corpora constrain macro generalization; future validation should scale to full production banking complaint datasets.
- **Ablation Artifacts:** `results/multi_seed/ablation_results.csv` currently records `0.0` placeholder rows and requires re-execution to populate.
- **Unit Tests:** `python -m unittest tests/test_faci.py` discovered `0` tests; expanding automated test coverage is recommended.

---

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/readme/footer/closing-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/readme/footer/closing-banner-light.svg" />
    <img alt="NiT_INTERN Footer" src="./assets/readme/footer/closing-banner-dark.svg" width="100%" />
  </picture>
</div>
