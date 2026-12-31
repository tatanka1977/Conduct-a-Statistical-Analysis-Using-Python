# Conduct a Statistical Analysis Using Python — Sleep Health & Lifestyle Dataset

Reproducible, model-free exploratory data analysis (EDA) and non-parametric hypothesis testing pipeline for the **Sleep Health and Lifestyle Dataset** (n = 374, 9 raw columns, 0 missing cells), configured via YAML and exported to CSV tables and PNG figures[cite: 3, 4, 7, 23].

## Repository Structure

```text
Conduct-a-Statistical-Analysis-Using-Python/
├── configs/
│   └── pipeline.yaml
├── src/
│   └── utils.py
├── reports/
│   ├── tables/
│   └── figures/
│       ├── audit_categorical_counts.png
│       ├── eda_cat_vs_num_eta.png
│       ├── eda_numeric_corr_spearman.png
│       ├── quality_vs_categorical_eta.png
│       └── sleep_quality_vs_stress_by_gender.png
├── requirements.txt
└── README.md

# Setup & Environment
Activate your Python virtual environment or conda environment from the repository root.

Install dependencies:

Bash
pip install -r requirements.txt
To freeze the full environment snapshot used during development:

Bash
python -m pip freeze > requirements.txt
