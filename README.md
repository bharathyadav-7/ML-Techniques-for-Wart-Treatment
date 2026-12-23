# Machine Learning Techniques for Wart Treatment Recommendation

Research project exploring machine-learning methods for predicting treatment outcomes in two wart-treatment datasets: cryotherapy and immunotherapy. The repository organizes the experiment scripts used during the research internship.

> **Research-use disclaimer:** This is an academic research project, not a clinically validated medical device or treatment recommendation system. Model outputs must not be used to make patient-care decisions. Clinical decisions belong to qualified healthcare professionals.

## Project scope

The source scripts cover these experiment areas:

1. Baseline model comparison
2. Random Forest baseline models
3. Random Forest versus XGBoost
4. Grid-search hyperparameter tuning
5. Randomized-search hyperparameter tuning
6. Feature engineering
7. Feature importance analysis
8. SHAP-based explainability
9. SMOTE for class imbalance
10. Stacking ensemble learning
11. Recursive Feature Elimination (RFE)
12. Stratified 10-fold cross-validation

## Repository structure

```text
ML-Techniques-for-Wart-Treatment/
├── experiments/
│   ├── 01_baseline_model/
│   ├── 02_random_forest_baseline/
│   ├── 03_random_forest_vs_xgboost/
│   ├── 04_grid_search_tuning/
│   ├── 05_randomized_search_tuning/
│   ├── 06_feature_engineering/
│   ├── 07_feature_importance/
│   ├── 08_shap_explanations/
│   ├── 09_smote/
│   ├── 10_stacking_ensemble/
│   ├── 11_recursive_feature_elimination/
│   └── 12_stratified_cross_validation/
├── inference_examples/
├── requirements.txt
├── .gitignore
└── README.md
```

## Data availability and privacy

The original Excel datasets are intentionally **not included** in this public-ready package. Before publishing any patient-level dataset, confirm the dataset's licence and redistribution terms and ensure that it contains no direct or indirect identifying information. If redistribution is not explicitly permitted, keep the data private and follow the original source's access instructions.

Several scripts expect files named `Cryotherapy.xlsx` and `Immunotherapy.xlsx` in their current working directory. Place an authorized copy of the relevant dataset alongside the script you are running, or update the file path in that script. The immunotherapy scripts commonly exclude `induration_diameter`, as implemented in the original source scripts.

Trained `.pkl` model files are also excluded. Run the corresponding training script to create model artifacts locally before running an inference example that loads them. Only publish model artifacts after checking the data licence, privacy implications, and whether the artifact could expose information about the training data.

## Environment setup

Python 3.10 or later is a reasonable starting point; exact compatibility depends on the installed versions of the scientific Python packages. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Running an experiment

For example, after placing an authorized `Cryotherapy.xlsx` file in the experiment directory, open a terminal in that directory and run the relevant script:

```bash
python train_models.py
```

The exact script names differ by experiment folder. Some scripts save trained models as `.pkl` files in the working directory. Those generated files are ignored by Git.

## Important methodological notes

- The datasets are small, so reported metrics can vary substantially with the validation split.
- Cross-validation, preprocessing, feature selection, resampling, and hyperparameter tuning should be performed without allowing information from validation folds to leak into training.
- In particular, feature ranking or feature selection performed once on the complete dataset before cross-validation can make the reported cross-validation scores optimistic. Review the RFE workflow before treating its scores as unbiased estimates.
- Compare models using the same folds and metrics. Consider reporting uncertainty intervals and both ROC-AUC and PR-AUC where appropriate, in addition to accuracy, precision, recall, and F1.
- Predictive feature importance is not evidence of causation.

## Reproducibility

The experiment scripts use fixed random seeds in several places, but results can still depend on package versions, data versions, and execution environment. Record the dataset source/version and package versions when preparing a formal report.

## Citation and acknowledgement

If you use or build on this repository, cite the repository URL and acknowledge the original dataset source(s) and relevant research publications. Add their full citations here before making the repository public.
