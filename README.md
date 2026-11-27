# Neural FCA: Interpretable Neural Networks on Concept Lattices

![Python](https://img.shields.io/badge/Python-3.14.7-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![FCApy](https://img.shields.io/badge/FCApy-0.1.4.5-2C3E50)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-1A476F)
![NumPy](https://img.shields.io/badge/NumPy-2.5.5-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1.1-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11.2-11557C?logo=matplotlib&logoColor=white)
![tests](https://img.shields.io/badge/self--checks-7%2F7%20passing-success)

*Built and tested with the versions above — pinned in [`requirements.txt`](requirements.txt) / [`pyproject.toml`](pyproject.toml).*

> Course project for **Ordered Sets for Data Analysis**
> Author: **S. M. Gazzali Arafat Nishan** — Faculty of Computer Science (FCS),
> National Research University Higher School of Economics.

## Abstract

We build an interpretable neural classifier following Kuznetsov et al. (2017).
Numerical features are binarized into a formal context K = (G, M, I) with
|G| = 576 and |M| = 23 binary attributes, from which the **disjunctive**
concept lattice (monotone Galois connection) is computed as an exact k-level
diagram (k = 3, 2 016 concepts) by a direct enumerator verified
concept-for-concept against FCApy's Sofia and CbO algorithms. A greedy top-N
selection (N ≤ 30) with a coverage pass picks 30 concepts (96.4 % train
coverage); they become the hidden neurons of a sparse network
(**215 trainable parameters**, hidden layers [1, 9, 20]) initialized from
conditional probabilities, equipped with a concept-wise attention head, and
given a decision threshold tuned on a held-out validation split.

## Results

**Pima Indians Diabetes** — fixed stratified split (random_state = 42), test
n = 192, primary metric F1 on the positive class:

| Model | Accuracy | **F1** | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| kNN | 0.724 | 0.569 | 0.625 | 0.522 | 0.782 |
| Naive Bayes | 0.724 | 0.613 | 0.600 | 0.627 | 0.780 |
| Logistic Regression | 0.724 | 0.562 | 0.630 | 0.507 | 0.824 |
| SVM | 0.740 | 0.590 | 0.655 | 0.537 | 0.795 |
| Decision Tree | 0.750 | 0.631 | 0.651 | 0.612 | 0.767 |
| Random Forest | 0.745 | 0.602 | 0.661 | 0.552 | 0.810 |
| XGBoost | 0.740 | 0.615 | 0.635 | 0.597 | 0.803 |
| **Neural FCA (ours)** | **0.766** | **0.685** | 0.645 | 0.731 | 0.796 |

* 3-split stability (seeds 42 / 7 / 2026): **0.633 ± 0.053** — the best mean
  of all models (untuned: 0.594 ± 0.032).
* **Breast Cancer Wisconsin** (second dataset): **F1 0.971 / accuracy 0.979** —
  the best of all models as well.

The F1 gain over the plain argmax variant (0.594) is protocol-clean: the
decision threshold (t = 0.38) is tuned on validation data only and the test
set is evaluated once. Honest negative results are documented too
(initialization differences within noise; k = 4 and seed ensembling hurt;
validation-based choice of N picks N = 4, which generalizes worse than N = 30)
— see `outputs/metrics/sweep_improvements.csv`.

## Pipeline

1. **Dataset** — Pima Indians Diabetes (768 × 8, target `Outcome`);
   Breast Cancer Wisconsin (569 × 30) as the second dataset.
2. **EDA + binarization** — impossible zeros → NaN → train-median imputation;
   four binarization strategies compared (quantile / fixed / entropy /
   domain); adopted: quantile, 3 bins → |M| = 23 readable attributes
   (e.g. `Glucose > 129`).
3. **Formal context** — K = (G, M, I) from the binarized train split.
4. **Disjunctive lattice** — monotone Galois connection, exact k-level
   diagram, covering relation; validated against FCApy (Sofia/CbO match).
5. **Architecture** — input = binary attributes, hidden = concept neurons
   layered by the covering relation, output = classes; 185 sparse
   connections.
6. **Semantic initialization** — w(attr→C) = 1, w(Cᵢ→Cⱼ) = |Aⱼ|/|Aᵢ|,
   w(C→class) = purity (verified numerically in `tests/`).
7. **Greedy top-N selection** — F1 ranking, coverage pass, N ≤ 30.
8. **Training** — Adam, lr 10⁻², 3 000 epochs, CrossEntropy on raw logits,
   ~2 s; decision threshold tuned on validation (adopted improvement).
9. **Evaluation** — same split for all models; F1 primary, plus accuracy /
   precision / recall / ROC-AUC / confusion matrix.

## Interpretability in one example

> *"The object has Age in (25, 37], BMI > 34.7, … Glucose > 129, … It activates
> 30 of 30 concept neurons; the strongest support for class '1' comes from
> 'Age > 37 OR Glucose > 129' (+2.28), … Class probabilities: 0 = 0.46,
> 1 = 0.54; by its positive-class probability 0.54 compared with the tuned
> threshold 0.38 the network predicts '1' (true: '1')."*

Concept cards for the 5 most important neurons (intent, extent, purity,
trained weights) and per-object activation paths are saved under
`outputs/explanations/`.

## Repository layout

```text
├── data/
│   ├── raw/                  # Pima + Breast Cancer CSVs
│   └── processed/            # binarized context (generated; not committed)
├── notebooks/
│   ├── 00_main_neural_fca.ipynb   # single-file pipeline (source form)
│   ├── 01_eda_and_binarization.ipynb
│   ├── 02_baselines.ipynb
│   └── 03_neural_fca.ipynb
├── src/
│   ├── data.py               # loaders, split, imputation, EDA
│   ├── scaling.py            # binarization strategies (quantile/fixed/entropy/domain)
│   ├── context.py            # formal context + direct k-level enumerator (+ FCApy checks)
│   ├── concept_selection.py  # quality metrics + greedy top-N (+ diverse, stability)
│   ├── network_builder.py    # ConceptNetwork (semantic init, attention head)
│   ├── layers.py             # masked sparse linear + attention head
│   ├── train_eval.py         # run_pipeline, sweeps, ensembles, validation selection
│   ├── baselines.py          # 7 standard baselines (XGBoost import-order safe)
│   ├── evaluation.py         # metrics + aggregation
│   ├── interpret.py          # concept cards, activation paths, DT/LR comparison
│   ├── viz.py                # figures
│   └── experiments.py        # ONE COMMAND: reproduces every artifact
├── tests/                    # dependency-free self-checks
├── outputs/
│   ├── metrics/              # 21 CSVs + experiments.json + protocol_summary.json
│   ├── figures/              # 17 figures
│   ├── lattices/             # k-level diagram
│   └── explanations/         # concept cards + activation paths
├── reports/
│   ├── report.pdf            # 14-page course report (compiled)
│   ├── presentation.pdf      # 21 slides, 16:9
│   └── *.tex, *.pptx         # editable sources (local only, see Notes)
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Getting started

```bash
git clone <this-repository>
cd neuralFCA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m ipykernel install --user --name neural-fca --display-name "Python (neural-fca)"
```

## Reproducing every number

```bash
python -m src.experiments            # full experiment suite (~3 min)
python tests/test_scaling_and_data.py   # pipeline self-checks (7/7 pass)
jupyter lab notebooks/               # 01 EDA -> 02 baselines -> 03 Neural FCA
```

| Command / stage | Artifacts |
|---|---|
| `python -m src.experiments` | `outputs/metrics/*.csv` (21 tables), `experiments.json`, `protocol_summary.json`, `outputs/figures/*.png`, `outputs/lattices/`, `outputs/explanations/` |
| `notebooks/01` | EDA figures, binarization spec, `data/processed/` |
| `notebooks/02` | baseline table (7 models) |
| `notebooks/03` | lattice, network, training curve, concept cards, activation paths |
| `tests/test_scaling_and_data.py` | mixed-type binarization, lattice-vs-bruteforce, init formulas, N ≤ 30 guard, metrics |

Experiment stages: E0 main configuration · E0b lattice benchmark · E1/E1b
binarization strategies + grid · E2/E2b selection metrics + strategy · E3
activations · E4 initialization · E5/E5b/E5c concept budget N (+ validation) ·
E6 stability across 3 splits · E7 gating ablation · E8 second dataset · E10
improvement levers · E11 validation-based model selection.

## Fixed protocol parameters

| Stage | Parameter |
|---|---|
| Binarization | quantile, 3 bins, |M| = 23 |
| Lattice | direct enumerator, k = 3, min extent 5 → 2 016 concepts |
| Selection | F1 metric, N = 30, coverage 0.964, avg extent 338 |
| Network | sigmoid, attention head, 3 layers [1, 9, 20], 215 parameters |
| Training | Adam, lr 10⁻², 3 000 epochs, CrossEntropy, ~2 s |
| Decision rule | positive-probability threshold 0.38, tuned on validation |

## Notes

* `reports/*.tex` and `reports/*.pptx` are the editable sources and are kept
  **local only**; the compiled `report.pdf` and `presentation.pdf` are
  committed.
* `data/processed/` is generated by notebook 01 / `src.experiments` and is
  not committed.
* Course-provided reference material (`neural_lib62.py`,
  `NeuralFCA.ipynb`, `course/`) is kept locally, out of the
  repository.
* XGBoost must be imported before torch on some platforms; `src/baselines.py`
  handles this automatically (in-process or via a short-lived subprocess).

## Citation

```bibtex
@misc{neuralfca2026,
  title  = {Neural FCA: Interpretable Neural Networks on Concept Lattices},
  author = {Nishan, S. M. Gazzali Arafat},
  year   = {2026},
  note   = {Course project, Ordered Sets for Data Analysis, HSE University}
}
```

## References

1. Kuznetsov, S. O., Makhazhanov, N., Ushakov, M. *On neural network
   architecture based on concept lattices.* ISMIS 2017, Springer.
2. Kuznetsov, S. O., Makhalova, T. *On interestingness measures of formal
   concepts.* Information Sciences 442: 202–219, 2018.
3. Ganter, B., Wille, R. *Formal Concept Analysis: Mathematical Foundations.*
   Springer, 1999.
4. Dudyrev, E. *FCApy* — Python library for Formal Concept Analysis.
   <https://github.com/EgorDudyrev/FCApy>
5. Datasets: UCI / Kaggle — Pima Indians Diabetes; Breast Cancer Wisconsin
   (Diagnostic).
