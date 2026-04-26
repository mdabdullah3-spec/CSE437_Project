# GitHub Copilot Instructions — CSE437 Data Science Project
# BRAC University | Spring 2026
# Project Title: Predictive Analysis of Student Academic Performance
#                Using Data Preprocessing, Feature Engineering, and Supervised Learning

---

## 🎯 Project Context

You are assisting a university student in **CSE 437: Data Science – Coding With Real World Data**
at BRAC University (Spring 2026). The project analyses a **student academic performance dataset
downloaded from Kaggle** to predict student outcomes using a full data science pipeline.

The course covers: data preprocessing, feature engineering, supervised/unsupervised learning,
statistical inference, dimensionality reduction, and model evaluation. All deliverables must
align with the course outcomes (CO1–CO4).

---

## 🧰 Tech Stack & Environment

- **Language:** Python 3.10+
- **Core Libraries:** pandas, numpy, scikit-learn, matplotlib, seaborn, scipy, statsmodels
- **Optional / Advanced:** imbalanced-learn (SMOTE), xgboost, shap, mlflow
- **Notebook Format:** Jupyter Notebook (.ipynb) — one notebook per pipeline stage
- **Dataset Source:** Kaggle (local CSV file — do NOT use Kaggle API calls in code)
- **Version Control:** Git — commit after each major pipeline stage

---

## 📁 Project Structure

```
project/
├── data/
│   ├── raw/                  # Original Kaggle CSV (do not modify)
│   └── processed/            # Cleaned and engineered datasets
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_evaluation.ipynb
├── src/
│   ├── preprocess.py
│   ├── features.py
│   ├── models.py
│   └── evaluate.py
├── outputs/
│   ├── figures/
│   └── results/
├── report/
└── requirements.txt
```

---

## 🔁 Pipeline Stages & Copilot Guidance

### Stage 1 — Exploratory Data Analysis (EDA)
- Generate `.describe()`, `.info()`, `.value_counts()` for all features
- Plot correlation heatmaps, distribution plots (histplot/kdeplot), and boxplots
- Identify class imbalance in the target variable
- Flag columns with >20% missing values
- **CO Alignment:** CO1 (statistical summaries), CO4 (problem identification)

### Stage 2 — Data Preprocessing
- Handle missing values: use median imputation for numeric, mode for categorical
- Detect and treat outliers using IQR method; log-transform skewed features
- Encode categorical variables: LabelEncoder for ordinal, OneHotEncoder for nominal
- Normalize/scale features using StandardScaler or MinMaxScaler (fit on train only)
- Split: 80% train / 20% test with `random_state=42` and `stratify=y`
- **CO Alignment:** CO2

### Stage 3 — Feature Engineering
- Apply PCA for dimensionality reduction; retain components explaining ≥95% variance
- Use RFE (Recursive Feature Elimination) with a base estimator for feature selection
- Apply mRMR if library is available; otherwise use mutual_info_classif
- Create interaction/polynomial features where domain knowledge suggests correlation
- **CO Alignment:** CO2, CO4

### Stage 4 — Supervised Learning Models
Train and tune the following classifiers (use GridSearchCV or RandomizedSearchCV):
1. Logistic Regression (baseline)
2. Decision Tree (CART)
3. Random Forest
4. AdaBoost
5. Support Vector Machine (SVM) with RBF kernel

- Handle class imbalance with `class_weight='balanced'` or SMOTE (imbalanced-learn)
- Use `StratifiedKFold(n_splits=5)` for cross-validation
- **CO Alignment:** CO3, CO4

### Stage 5 — Model Evaluation
- Report: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Plot: Confusion Matrix, ROC Curve, Precision-Recall Curve
- Use SHAP values for feature importance / model explainability
- Compare all models in a summary DataFrame and select the best performer
- **CO Alignment:** CO3, CO4

---

## ✅ Code Style Rules (Always Follow)

1. **Reproducibility:** Set `random_state=42` everywhere.
2. **No data leakage:** Fit scalers/encoders on training data only; transform test separately.
3. **Docstrings:** Every function must have a numpy-style docstring.
4. **Comments:** Add inline comments at each major step explaining *why*, not just *what*.
5. **Modularity:** Each pipeline stage must be importable as a standalone Python module.
6. **Output saving:** Save all figures to `outputs/figures/` with descriptive filenames.
7. **Progress logging:** Use `print()` statements or `tqdm` for long-running loops.
8. **No hardcoded paths:** Use `os.path.join` or `pathlib.Path` for all file paths.

---

## 💡 Copilot Behaviour Instructions

- **Prefer scikit-learn pipelines** (`sklearn.pipeline.Pipeline`) over manual step-by-step transforms.
- When suggesting code for this project, always include the relevant **import statements**.
- If asked to write a function, make it **generalizable** (accept DataFrame + target column name as params).
- Suggest **visualizations** after every major preprocessing or modeling step.
- When multiple approaches exist, **briefly comment on the trade-offs** in a `# NOTE:` block.
- Do NOT use deprecated scikit-learn APIs; target scikit-learn ≥ 1.3.
- Align variable naming with course terminology (e.g., use `X_train`, `y_train`, `X_test`, `y_test`).

---

## 📝 Report Sections to Code For

The final report must include results from:
- [ ] Dataset Description & EDA Summary
- [ ] Preprocessing steps applied (with justification)
- [ ] Feature Engineering outcomes (variance explained by PCA, selected features)
- [ ] Model comparison table (all 5 models)
- [ ] Best model analysis (confusion matrix + SHAP)
- [ ] Conclusion & recommendations

---

## ⚠️ Course-Specific Constraints

- All code must be **original student work** — use Copilot for suggestions, not copy-paste replacement.
- The project is worth **15% of the final grade** (Project & Report).
- DataCamp assignments are separate (10%) — do not mix code styles.
- Submission format: Jupyter Notebooks + PDF report + source `.py` files.
