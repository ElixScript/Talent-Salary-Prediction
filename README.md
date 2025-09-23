# CV Salary Prediction

Salary range prediction (Estimate Bottom & Up) from Curriculum Vitae (CV) data using XGBoost and CatBoost with comprehensive feature engineering. This project is based on the Data Analytics Competition (DAC) 2025 dataset and includes Exploratory Data Analysis (EDA), model evaluation via 5-fold cross-validation, and interpretability using SHAP.

- **Authors**: Bagus Cipta Pratama, Rhafael Chandra, Darryl Chandra  
- **Tech Stack**: Python, pandas, scikit-learn, XGBoost, CatBoost, SHAP  
- **Dataset**: IFEST 2025 (CV data with features like experience, education, tech stack, etc.)  
- **Best Model**: XGBoost with average MAE ~1,255,702 (superior to CatBoost)  
- **Interpretability**: SHAP values highlight key factors like candidate level, working experience, Jakarta domicile, and modern tech skills.  

## Description

This repository contains the implementation of a salary range prediction system based on Curriculum Vitae (CV) data. The model estimates the bottom and upper bounds of candidate salaries using gradient boosting algorithms (XGBoost and CatBoost). The project focuses on:

- **Exploratory Data Analysis (EDA)**: Statistical summaries, missing value analysis, correlation heatmaps, word clouds for text features, and anomaly detection (e.g., duplicates).
- **Feature Engineering**: Text normalization, TF-IDF vectorization, regex-based flags for technologies (e.g., "cloud", "node_nest"), ordinal mapping for levels, parsing notice periods, and derived features like benefit mid/range.
- **Modeling**: Separate models for "Estimate Bottom" and "Estimate Up" with log1p transformation and post-prediction adjustment to ensure logical consistency (bottom ≤ up).
- **Evaluation**: 5-fold cross-validation using Mean Absolute Error (MAE), with XGBoost outperforming CatBoost (avg MAE: 1,255,702).
- **Interpretability**: SHAP analysis to explain predictions, revealing top factors like candidate seniority, experience, location (Jakarta premium), and tech skills (e.g., Docker, Redis).

This work demonstrates data-driven recruitment decision-making, aligned with HR analytics and Indonesian labor market studies (e.g., education and experience impact on wages).

## Features

- Robust preprocessing for heterogeneous CV data (numeric, categorical, text).
- Custom transformers for notice period parsing, benefit pair features, and regex flags.
- Dual-model comparison (XGBoost vs CatBoost) with full training pipeline.
- SHAP visualizations and analyses (summary plots, mean absolute SHAP, signed mean SHAP, top-20 overlap).
- Submission CSV generation for competition (e.g., `submission_xgb.csv`, `submission_cat.csv`).

## Results

- **XGBoost Performance** (5-fold CV):  
  - Avg MAE Bottom: 1,026,747 (±90,025)  
  - Avg MAE Up: 1,484,658 (±119,867)  
  - Overall Avg MAE: 1,255,703 (±104,874)  

- **CatBoost Performance** (5-fold CV):  
  - Avg MAE Bottom: 1,099,121 (±102,237)  
  - Avg MAE Up: 1,548,235 (±137,991)  
  - Overall Avg MAE: 1,323,678 (±118,563)  

XGBoost superior with lower MAE and higher stability. See notebook for full folds detail.

## SHAP Interpretability

SHAP analysis reveals key drivers:  
- Candidate level and total experience strongly increase predictions.  
- Jakarta domicile adds premium.  
- Modern tech stacks (e.g., cloud, Docker, Redis) boost upper salary estimates.  
- Education like "bachelor" & "university" positively impact, while "smk" lowers.  

See summary plots in notebook/images for details.

## References

Based on:  
- Milkovich, G., & Newman, J. (2013). *Compensation*. McGraw-Hill.  
- Hasibuan, M. (2016). *Manajemen Sumber Daya Manusia*. Bumi Aksara.  
- [DAC 2025 Competition Dataset](https://ifest.unpad.ac.id/)  
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.  
- Prokhorenkova, L., et al. (2018). CatBoost: Unbiased Boosting with Categorical Features.  

For full citations, see the associated paper: [Makalah_DAC2025_DuoChandra+1.pdf](paper/Makalah_DAC2025_DuoChandra+1.pdf).
