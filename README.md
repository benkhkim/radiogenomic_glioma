# radiogenomic_glioma
[README.md](https://github.com/user-attachments/files/36635860/README.md)

# Reproducibility of feature-importance rankings in radiogenomic models (historically defined LGG)

Reproducible code for: *Reproducibility of feature-importance rankings in MRI-based radiogenomic models of histologically lower-grade diffuse glioma: an exploratory sample-size analysis.*



## Data

1. MRI and masks: public LGG segmentation dataset (Buda et al., 2019; TCGA-LGG from TCIA),
   Kaggle `mateuszbuda/lgg-mri-segmentation` → folder `kaggle_3m/` (110 case folders + `data.csv`).
   Copy `kaggle_3m/data.csv` to `data/clinical_genomic.csv`.
2. IDH / 1p19q status: downloaded by `src/00_fetch_molecular_labels.py` from the cBioPortal datahub study
   "Merged Cohort of LGG and GBM (TCGA, Cell 2016)" (`lgggbm_tcga_pub`), linked by patient ID.

Licences and attribution:

- The Kaggle LGG segmentation dataset is distributed under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/). The images are not redistributed here. `data/clinical_genomic.csv` and `data/radiomic_features.csv` are derived from that dataset and are shared under the same licence, with attribution to Buda M, Saha A, Mazurowski MA. Comput Biol Med 2019;109:218-225.
- The original images belong to the TCGA-LGG collection of The Cancer Imaging Archive (https://doi.org/10.7937/K9/TCIA.2016.L4LTD3TK), which is currently subject to the NIH Controlled Data Access Policy.
- Molecular data are from cBioPortal; please cite the original study and cBioPortal when reusing them.

## Environment

Python 3.13; numpy, pandas, scipy, scikit-learn 1.9.1, scikit-image 0.26.0, tifffile, shap 0.54.1, statsmodels 0.15.0, matplotlib, openpyxl.

## Run (from the project folder)

```
python src/00_fetch_molecular_labels.py .                                     # IDH/1p19q labels (cBioPortal)
python src/01_extract_features.py <kaggle_3m_dir> data/radiomic_features.csv   # 76 features / patient
python src/02_model_and_explain.py .                                          # 30x5 CV, LOSO, SHAP, univariable
python src/05_bootstrap_stability.py .                                        # bootstrap & site SHAP stability
python src/07_sample_size_stability.py .                                      # split-sample reproducibility vs n
python src/03_permutation_and_comparison.py .                                 # permutation tests, paired AUC bootstrap
python src/08_explainer_comparison.py .                                       # alternative importance measures, grouped SHAP
python src/09_sample_size_planner.py reproduce .                              # sample-size planner applied to this cohort
```

Sensitivity and validation analyses (results in `results_sensitivity/`):

```
python src/10_sensitivity_analyses.py . who data/cbioportal_lgggbm_tcga_pub_data_cna_EGFR.txt   # 2021 WHO molecular criteria (TERT, +7/-10, EGFR)
python src/10_sensitivity_analyses.py . curves                                   # alternative curve forms, leave-largest-size-out check
python src/10_sensitivity_analyses.py . sim marginal LR 50 0.88                  # simulation, calibrated to cross-validated AUC
python src/10_sensitivity_analyses.py . sim marginal RF 30 0.88
python src/10_sensitivity_analyses.py . sim top3 LR 50 0.93                      # simulation, calibrated to agreement at n = 54
python src/10_sensitivity_analyses.py . sim top3 RF 30 0.93
python src/10_sensitivity_analyses.py . labels                                   # proxy confusion matrix, prevalence-matched, label perturbation
python src/10_sensitivity_analyses.py . explainsets                              # full cohort vs common/separate held-out vs own training sample
python src/10_sensitivity_analyses.py . limits <task> <LR|RF>                    # complete sequences, spacing-independent features, feature groups
python src/10_sensitivity_analyses.py . outer <task> <LR|RF> 50                  # patient-level bootstrap of splitting and curve fitting
```

`<task>` is one of IDHwt, Codel, RNA_R2, Grade3.

## Sample-size planner

`src/09_sample_size_planner.py` estimates how many patients are needed for a feature-importance ranking to agree with that of an independent cohort of the same size (Spearman–Brown relation). Supply the median Spearman ρ between rankings from two disjoint samples of size n (one or several sizes):

```
python src/09_sample_size_planner.py estimate --n 54 --rho 0.29
python src/09_sample_size_planner.py estimate --n 20 30 40 50 --rho 0.18 0.25 0.30 0.31 --targets 0.7 0.8 0.9
```

It prints the single-patient reliability (r1), the required n per sample for each target ρ, and the expected ρ at n = 100, 200 and 500. These values are exploratory: they assume that agreement approaches 1 with increasing sample size, which cannot be verified within a small cohort and may be optimistic (see the manuscript and Supplementary Methods).

## Targets

- IDH-wildtype vs IDH-mutant (co-primary; IDH_STATUS)
- 1p/19q-codeleted vs non-codeleted, IDH-mutant only (co-primary; IDH_CODEL_SUBTYPE)
- RNA-seq cluster R2 vs others; histological (2007 WHO) grade III vs II (exploratory)
- Sensitivity: OncoSign class 3 proxy in place of measured IDH status

## Outputs

- `data/`: clinical/genomic table, molecular labels, radiomic features
All seeds are fixed; re-running `01` reproduces the feature table exactly.
