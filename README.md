<div align="center">

# Neural FCA: Interpretable Neural Networks on Concept Lattices

<a href="https://github.com/neuralnishann/neuralFCA">GitHub repository</a> |
<a href="reports/report.pdf">Course report</a> |
<a href="reports/presentation.pdf">Presentation</a>

<img src="assets/badges/python.svg" alt="Python 3.14.7">&nbsp;<img src="assets/badges/pytorch.svg" alt="PyTorch 2.15.0">&nbsp;<img src="assets/badges/scikit_learn.svg" alt="scikit-learn 1.9.1">&nbsp;<img src="assets/badges/fcapy.svg" alt="FCApy 0.1.4.5">&nbsp;<img src="assets/badges/xgboost.svg" alt="XGBoost 3.4.1">&nbsp;<img src="assets/badges/numpy.svg" alt="NumPy 2.5.5">&nbsp;<img src="assets/badges/pandas.svg" alt="pandas 3.1.1">&nbsp;<img src="assets/badges/matplotlib.svg" alt="Matplotlib 3.11.2">&nbsp;<img src="assets/badges/tests.svg" alt="self-checks 10/10 passing">

**S M Gazzali Arafat Nishan**

Faculty of Computer Science (FCS) · National Research University Higher School of Economics

*Course project | Ordered Sets for Data Analysis*

*Built and tested with the versions above. Dependency versions are recorded in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml).*

</div>

## Abstract

We build an interpretable neural classifier following Kuznetsov et al. (2017).
Numerical features are binarized into a formal context K = (G, M, I) with
|G| = 576 and |M| = 23 binary attributes, from which the **disjunctive**
concept lattice (monotone Galois connection) is computed as an exact k-level
diagram (k = 3, 2 016 concepts) by a direct enumerator. Its results match
FCApy's Sofia and CbO algorithms concept-for-concept on a six-attribute
reference context; the full 23-attribute context is not compared with FCApy.
A greedy top-N selection (N ≤ 30) with a coverage pass selects 30 concepts.
Training coverage is 96.4 %, leaving 21 of 576 training objects uncovered.
The concepts become the hidden neurons of a sparse network (**215 active
parameters / 989 stored parameter entries**, hidden layers [1, 9, 20]),
initialized with semantic purity and generality weights, equipped with a
concept-wise attention head, and evaluated with a decision threshold tuned on
a held-out validation split.

## Results

**Pima Indians Diabetes**: fixed stratified split (random_state = 42), test
n = 192, primary metric F1 on the positive class:

| Model | Accuracy | **F1** | Precision | Recall | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| kNN | 0.724 | 0.569 | 0.625 | 0.522 | 0.782 |
| Naive Bayes | 0.724 | 0.613 | 0.600 | 0.627 | 0.780 |
| Logistic Regression | 0.724 | 0.562 | 0.630 | 0.507 | 0.824 |
| SVM | 0.740 | 0.590 | 0.655 | 0.537 | 0.795 |
| Decision Tree | 0.750 | 0.631 | 0.651 | 0.612 | 0.767 |
| Random Forest | 0.745 | 0.602 | 0.661 | 0.552 | 0.810 |
| XGBoost | 0.740 | 0.615 | 0.635 | 0.597 | 0.803 |
| **Neural FCA (ours)** | **0.760** | **0.671** | 0.644 | 0.701 | 0.796 |

* Three-split stability (seeds 42 / 7 / 2026, where 42 is the primary split):
  **0.625 ± 0.047** for Neural FCA and **0.622 ± 0.065** for kNN. No
  significance test was performed. Neural FCA uses validation-tuned
  thresholds; baselines use their default decisions.
* **Breast Cancer Wisconsin** (second dataset): **F1 0.971 / accuracy 0.979**,
  the highest F1 and accuracy among evaluated models. Several baselines have
  higher ROC-AUC.
* **Titanic** (mixed-type integration dataset): **Neural FCA F1 0.683 /
  accuracy 0.771**; the best baseline on this split is XGBoost (F1 0.708).
  The run includes categorical one-hot encoding and is reproduced by
  `python -m src.experiments` as `outputs/metrics/titanic_comparison.csv`.

The F1 difference from the plain argmax variant (0.594) reflects a threshold
of 0.41 selected on validation data. The Pima comparison also differs in
feature representation and decision rules: baselines use imputed raw features
and estimator-default predictions, while Neural FCA uses binarized features
and a validation-selected threshold. Earlier exploratory sweeps reused the
fixed test split, so these results are development estimates rather than an
untouched final benchmark. A fresh holdout or nested cross-validation is
needed for an independent final performance estimate.

An eight-candidate search repeated over three training-only validation splits
currently selects `purity_any + tuned threshold` (mean validation F1
0.669 ± 0.015; median threshold 0.45). The default F1/N=30 candidate scores
0.631 ± 0.056, and the threshold-tuned default scores 0.646 ± 0.040. This is
validation evidence only: the search does not evaluate the test set, and the
higher validation score is not proof of better test performance. See
`outputs/metrics/validation_selection.csv`.

## Pipeline

1. **Datasets**: Pima Indians Diabetes (768 × 8, target `Outcome`) and
    Breast Cancer Wisconsin (569 × 30) for the reported main results; Titanic
    (891 rows, mixed numeric/categorical features) exercises the same full
    pipeline on mixed data.
2. **EDA + binarization**: impossible zeros → NaN → train-median imputation;
   four binarization strategies compared (quantile / fixed / entropy /
   domain); numeric features use up to three train-fitted quantile bins while
   categorical features use train-fitted one-hot attributes. Duplicate
   Insulin cut points leave two non-empty intervals, giving Pima |M| = 23
   readable attributes (e.g. `Glucose > 129`).
3. **Formal context**: K = (G, M, I) from the binarized train split.
4. **Disjunctive lattice**: monotone Galois connection, exact k-level
   diagram, covering relation; cross-checked against FCApy on small reference
   contexts, with matching k-level diagrams.
5. **Architecture**: input = binary attributes, hidden = concept neurons
   layered by the covering relation, output = classes; 185 sparse
   connections.
6. **Semantic initialization**: w(attr→C) = 1, w(Cᵢ→Cⱼ) = |Aⱼ|/|Aᵢ|,
   w(C→class) = purity (verified numerically in `tests/`). These are
   initialization values; training may change weights into signed logit
   contributions.
7. **Greedy top-N selection**: F1 ranking, coverage pass, N ≤ 30.
8. **Training**: Adam, lr 10⁻², 3 000 epochs, CrossEntropy on raw logits,
   ~2 s; validation is separated before fitting preprocessing and concepts,
   then used to tune the threshold. Model-selection experiments use a further
   calibration split so threshold tuning does not reuse the model-selection
   validation set.
9. **Evaluation**: same split for all models; F1 primary, plus accuracy /
   precision / recall / ROC-AUC / confusion matrix.

## Interpretability in one example

> *"The object has Age in (25, 37], BMI > 34.7, … Glucose > 129, … It activates
> 30 of 30 concept neurons; the strongest support for class '1' comes from
> 'Age > 37 OR Glucose > 129' (+2.28), … Class probabilities: 0 = 0.46,
> 1 = 0.54; by its positive-class probability 0.54 compared with the tuned
> threshold 0.41 the network predicts '1' (true: '1')."*

Concept cards for the 5 most important neurons (intent, extent, purity,
trained weights) and per-object activation paths are saved under
`outputs/explanations/`.

## Repository layout

```text
├── data/
│   ├── raw/                  # Pima + Breast Cancer; Titanic downloads on demand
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
│   └── experiments.py        # ONE COMMAND: regenerates pipeline artifacts
├── tests/                    # dependency-free self-checks
├── outputs/
│   ├── metrics/              # comparison, validation, stability, and experiment CSVs/JSON
│   ├── figures/              # 18 figures
│   ├── lattices/             # k-level diagram
│   └── explanations/         # concept cards + activation paths
├── reports/
│   ├── report.pdf            # compiled course report
│   └── presentation.pdf      # compiled 16:9 slides
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Getting started

```bash
git clone https://github.com/neuralnishann/neuralFCA.git
cd neuralFCA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m ipykernel install --user --name neural-fca --display-name "Python (neural-fca)"
```

## Reproducing the current pipeline outputs

```bash
python -m src.experiments            # full experiment suite (~3 min)
python tests/test_scaling_and_data.py   # pipeline self-checks (10/10 pass)
jupyter lab notebooks/               # 01 EDA -> 02 baselines -> 03 Neural FCA
```

The suite also runs the mixed-type Titanic comparison. Its categorical
attributes are one-hot encoded for baselines and binarized as formal-context
attributes for Neural FCA. The data loader downloads and caches the public
dataset on first use.

## Leakage-resistant nested evaluation

Run the primary Pima nested cross-validation benchmark separately:

```bash
python -m src.nested_evaluation
```

The default uses 5 outer folds and 3 inner folds. Inner folds select among
four Neural FCA configurations; a separate calibration subset tunes each
candidate's F1 threshold. Only the selected configuration is evaluated on each
outer fold. Logistic Regression and Random Forest are additional matched
baselines: they use the same fold-fitted binarized features and calibration
protocol. The outer-fold scores are saved to
`outputs/metrics/nested_cv_folds.csv`, their mean and standard deviation to
`nested_cv_summary.csv`, and inner model choices to
`nested_cv_inner_selection.csv`. These fold summaries are descriptive; folds
share training data, and five folds are not enough to claim statistical
significance. The Pima fixed-split results above remain development results
because earlier experiments reused that test split.

| Command / stage | Artifacts |
| --- | --- |
| `python -m src.experiments` | `outputs/metrics/*.csv` (including `titanic_comparison.csv`), `experiments.json`, `protocol_summary.json`, figures, lattice, and explanations |
| `python -m src.nested_evaluation` | nested-CV fold scores, summary, and inner selection CSVs |
| `notebooks/01` | EDA figures, binarization spec, `data/processed/` |
| `notebooks/02` | baseline table (7 models) |
| `notebooks/03` | lattice, network, training curve, concept cards, activation paths |
| `tests/test_scaling_and_data.py` | mixed-type binarization, lattice-vs-bruteforce, init formulas, N ≤ 30 guard, nested-CV smoke test, metrics |

The report labels auxiliary ablations from an earlier experiment snapshot as
exploratory. The refreshed main comparison and validation-only selection
results are reported separately. Do not treat historical ablation scores as
current protocol results.

The checked-in `outputs/metrics/experiments.json` also predates the refreshed
main comparison. Use `main_comparison.csv` and `protocol_summary.json` for the
current fixed-split headline metrics; rerunning the full suite refreshes the
aggregate JSON and auxiliary artifacts.

## Improving model quality without test leakage

F1 is the primary objective because the positive class is a minority. The
implemented validation search fits preprocessing, concepts, and candidate
networks on training partitions; threshold candidates use an inner calibration
partition, while candidate ranking uses separate validation partitions:

```python
from src.train_eval import NFCAConfig, select_best_on_validation

selection = select_best_on_validation(
    NFCAConfig(),
    validation_repeats=3,
    evaluate_final_test=False,
)
print(selection["best_tag"])
print(selection["table"][["variant", "val_f1", "val_f1_std"]])
```

Current results do not establish that the validation winner improves final
test performance. To make a stronger accuracy claim, predefine a compact
candidate grid, compare it with repeated or nested stratified cross-validation
on the training data, and evaluate once on a newly reserved holdout. Avoid
choosing configurations or thresholds by repeatedly checking the same test
split. For this dataset, report F1 alongside accuracy, precision, recall, and
the confusion matrix so majority-class accuracy does not hide missed positive
cases.

Experiment stages: E0 main configuration · E0b lattice benchmark · E1/E1b
binarization strategies + grid · E2/E2b selection metrics + strategy · E3
activations · E4 initialization · E5/E5b/E5c concept budget N (+ validation) ·
E6 stability across 3 splits · E7 gating ablation · E8 second dataset · E8b
mixed-type Titanic · E10 improvement levers · E11 validation-based model
selection.

## Fixed protocol parameters

| Stage | Parameter |
| --- | --- |
| Binarization | quantile, up to 3 bins per numeric feature; | M | = 23 |
| Lattice | direct enumerator, k = 3, min extent 5 → 2 016 concepts |
| Selection | F1 metric, N = 30, training coverage 0.964 (21 of 576 objects uncovered), avg. extent 338 |
| Network | sigmoid, attention head, 3 layers [1, 9, 20], 215 active parameters (989 stored entries) |
| Training | Adam, lr 10⁻², 3 000 epochs, CrossEntropy, ~2 s |
| Decision rule | positive-probability threshold 0.41, tuned on isolated validation |

## Notes

* The compiled report and presentation PDFs are included under `reports/`.
  Their `.tex` and `.pptx` sources are maintained locally but excluded from
  Git by the current ignore rules, so they are not available to repository
  users who clone the project.
* `data/processed/` is generated by notebook 01 / `src.experiments` and is
  not committed.
* Threshold calibration uses a fit-only subset: validation rows are excluded
  from preprocessing, lattice construction, and concept selection. The
  repeated model-selection search uses an additional calibration partition.
  Recompile the report and presentation PDFs after changing their local
  sources.
* Course-provided reference material (`neural_lib62.py`,
  `NeuralFCA.ipynb`, `course/`) is kept locally, out of the
  repository.
* XGBoost must be imported before torch on some platforms; `src/baselines.py`
  handles this automatically (in-process or via a short-lived subprocess).

## Citation

```bibtex
@misc{neuralfca2026,
  title  = {Neural FCA: Interpretable Neural Networks on Concept Lattices},
  author = {Nishan, S M Gazzali Arafat},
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
4. Dudyrev, E. *FCApy*: Python library for Formal Concept Analysis.
   <https://github.com/EgorDudyrev/FCApy>
5. UCI Machine Learning Repository. [Pima Indians Diabetes Database,
   dataset 34](https://archive.ics.uci.edu/dataset/34/pima+indians+diabetes).
   The loader uses the public CSV mirror specified in `src/data.py`.
6. scikit-learn. [Breast Cancer Wisconsin (Diagnostic)
   dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).
7. Kaggle. [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data).
