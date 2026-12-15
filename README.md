# ISG state classifier for classical monocytes (for now)

A small, portable classifier that labels single CD14 monocytes by **interferon-stimulated gene (ISG) state**: `Low`, `ISG1`, `ISG1&2`, or `ISG2`. It uses two logistic-regression models trained on [our vaccine-response PBMC dataset](https://cellxgene.cziscience.com/collections/5912a204-1095-4ea1-9ab1-362a638fe5a2), and ships as plain JSON so you can score your own scRNA-seq data without retraining.

This repository accompanies our second blog post: [goodtothinkabout.com/posts/isg-classifier](https://goodtothinkabout.com/posts/isg-classifier/).

## Idea

Our goal is to annotate two Type I and Type II interferon stimulate cell states, **ISG1** and **ISG2**, in any scRNA-seq dataset. 
"ISG Dim" subset (mostly ISG1 signal, with a little ISG2) and the "ISG High" subset from the mRNA-vaccine data, ISG High-mRNA (mostly ISG2 signal, with some ISG1). These serve as **soft labels**, 
and state-specific gene selection separates the two signals. We:

1. **Select the most state-specific genes** using pseudobulk (donor × subset) differential expression with PyDESeq2. ISG1 genes must be higher in ISG Dim than in both ISG High and core CD14; ISG2 genes must be higher in ISG High than in both ISG Dim and core CD14. Genes shared by both subsets are excluded, so each gene set carries mainly one state's signal. This gives 15 ISG1 genes and 14 ISG2 genes (`ISG_1_genes.csv`, `ISG_2_genes.csv`); two ISG2 genes (`IFITM3`, `CALHM6`) were dropped before training as likely false positives, leaving 12.
2. **Train one binary classifier per state** (core CD14 vs. ISG Dim for ISG1, core CD14 vs. ISG High for ISG2), each on its own gene set. Each is a standardized, class-balanced logistic regression.
3. **Combine the two calls** (a cell is positive for a state when the model's decision function is > 0) into a four-level state per cell:

| ISG1 model | ISG2 model | State |
|:-:|:-:|---|
| ✗ | ✗ | `-/-` |
| ✓ | ✗ | `+/-` |
| ✓ | ✓ | `+/+` |
| ✗ | ✓ | `-/+` |



## Repository contents

| File | Description |
|---|---|
| [`Feature_selection.ipynb`](Feature_selection.ipynb) | Downloads the training data, pseudobulks by donor × subset, runs PyDESeq2, and applies fold-change / adjusted p-value thresholds to define the ISG1 and ISG2 gene sets. |
| [`ISG_state_classifier.ipynb`](ISG_state_classifier.ipynb) | Trains and evaluates the classifiers with donor-grouped cross-validation, assigns the four-level state, plots longitudinal state proportions, exports the models to JSON, and validates on held-out data (J&J vaccinees and two external cohorts). |
| [`Example_on_Soundlife.ipynb`](Example_on_Soundlife.ipynb) | Minimal example: load the JSON models and score a new dataset (SoundLife CD14 monocytes). **Start here to use the classifier.** |
| [`ISG1_model.json`](ISG1_model.json) | ISG1 model: 15 genes (`MX2`, `IFI44`, `MX1`, `OASL`, `RIGI`, `HERC5`, `IFIT1`, …), scaler mean/scale, coefficients, intercept, `C=100`. |
| [`ISG2_model.json`](ISG2_model.json) | ISG2 model: 12 genes (`GBP1`, `GBP2`, `GBP4`, `GBP5`, `ANKRD22`, `FCGR1A`, `WARS1`, …), scaler mean/scale, coefficients, intercept, `C=10`. |
| [`ISG_1_genes.csv`](ISG_1_genes.csv), [`ISG_2_genes.csv`](ISG_2_genes.csv) | Gene sets (Ensembl ID and symbol) from feature selection. The ISG2 file lists 14 genes; the model uses 12 (see above). |
| [`pseudobulk.py`](pseudobulk.py) | Helper module: `PseudobulkData` (AnnData-like pseudobulk aggregation with layers and subsetting), `normalize_total`, `log1p`. |
| [`Longitudinal.py`](Longitudinal.py) | Plotting helper: `cell_proportions_longitudinal_box_plot`, per-visit box plots of the percentage of cells in a state, with per-donor dots and optional connecting lines. |
| [`PCT_table.py`](PCT_table.py) | Helper: `calculate_pct_table`, percent of cells per annotation, per donor, per visit (missing visits are `NaN`, absent states are 0). |

> **Note on labels:** the notebooks label states by their ISG1/ISG2 calls (for example `-/-`, `+/-`, `+/+`, `-/+` or `ISG1+ISG2-`). In this README these correspond to `Low`, `ISG1`, `ISG1&2` and `ISG2`.

## Using the models on your data

Your data should be **CD14 monocytes only**, with raw counts normalized to 10,000 counts per cell and `log1p`-transformed, using **HGNC gene symbols** (the models expect `RIGI` and `WARS1`, not `DDX58` / `WARS`).

```python
import json
import numpy as np
import scanpy as sc
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def rebuild(path):
    j = json.load(open(path))
    scaler = StandardScaler()
    scaler.mean_ = np.array(j["mean"])
    scaler.scale_ = np.array(j["scale"])
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(j["genes"])
    scaler.n_samples_seen_ = 1

    lr = LogisticRegression(C=j["C"], class_weight="balanced", max_iter=1000)
    lr.classes_ = np.array([0, 1])
    lr.coef_ = np.array([j["coef"]])
    lr.intercept_ = np.array([j["intercept"]])
    lr.n_features_in_ = len(j["genes"])
    return make_pipeline(scaler, lr), j["genes"]


model_isg1, genes_isg1 = rebuild("ISG1_model.json")
model_isg2, genes_isg2 = rebuild("ISG2_model.json")

adata = sc.read_h5ad("your_cd14_monocytes.h5ad")   # raw counts in .X
sc.pp.normalize_total(adata, target_sum=10_000)
sc.pp.log1p(adata)
adata.var_names = adata.var_names.to_series().replace({"DDX58": "RIGI", "WARS": "WARS1"})

def dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)

adata.obs["ISG1_pred"] = model_isg1.decision_function(dense(adata[:, genes_isg1].X))
adata.obs["ISG2_pred"] = model_isg2.decision_function(dense(adata[:, genes_isg2].X))
adata.obs["ISG1_prob"] = expit(adata.obs["ISG1_pred"])
adata.obs["ISG2_prob"] = expit(adata.obs["ISG2_pred"])

isg1, isg2 = adata.obs["ISG1_pred"] > 0, adata.obs["ISG2_pred"] > 0
adata.obs["ISG_state"] = np.select([isg1 & isg2, isg1, isg2],
                                   ["ISG1&2", "ISG1", "ISG2"], default="Low")
```

To reproduce the notebooks you will also need `scanpy`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib` and `seaborn`, plus `pydeseq2` for `Feature_selection.ipynb`.

## Training data and validation

- **Training:** PBMC scRNA-seq from an mRNA-vaccine cohort ([CELLxGENE collection](https://cellxgene.cziscience.com/collections/5912a204-1095-4ea1-9ab1-362a638fe5a2)), with J&J recipients excluded. Subset labels `Monocyte CD14`, `Monocyte CD14 ISG Dim` (soft label, mostly ISG1) and `Monocyte CD14 ISG High` (soft label, mostly ISG2) are the training targets. Each subset is a mixture of the two states; training on state-specific genes steers each model toward its own state.
- **Cross-validation:** donor-grouped `GroupKFold`, so a donor's cells are never in both train and test folds; per-donor AUROC and average precision are reported in the notebook.
- **Held-out test:** J&J vaccinees (never used in training).
- **External cohorts:** the cohort of PMID [34252919](https://pubmed.ncbi.nlm.nih.gov/34252919/) and the [SoundLife cohort](https://apps.allenimmunology.org/aifi/insights/dynamics-imm-health-age/cohorts/). In both, state-specific gene expression is checked at the pseudobulk level and state proportions are tracked across visits.

## Citation

If you use this classifier in your work and find it useful, please cite our paper, and leave a ⭐ on your way out.

> Eryilmaz, Giray, et al. "Dose-dependent IFN programs in myeloid cells after mRNA and adenovirus COVID-19 vaccination." *JCI Insight* 11.4 (2026): e199245. https://doi.org/10.1172/jci.insight.199245

```bibtex
@article{eryilmaz2026dose,
  title={Dose-dependent IFN programs in myeloid cells after mRNA and adenovirus COVID-19 vaccination},
  author={Eryilmaz, Giray and Yazici, Yilmaz Yucehan and Marches, Radu and Mimitou, Eleni P and Kenyon-Pesce, Lisa and Handrejk, Kim and Jangra, Sonia and Schotsaert, Michael and Garc{\'\i}a-Sastre, Adolfo and Kuchel, George A and others},
  journal={JCI insight},
  volume={11},
  number={4},
  pages={e199245},
  year={2026}
}
```

## License

Released under the [MIT License](LICENSE). You are free to use, modify and redistribute this code and the model files, as long as you keep the copyright notice and give credit (see Citation above).
