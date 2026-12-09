# Mental Health Score Prediction

An end-to-end, leakage-free machine learning pipeline and Vercel-ready FastAPI web application that estimates an individual's **0–10 Mental Health Risk Score** and **Risk Level (`Low` / `Medium` / `High`)** from workplace environment, support resources, and work-interference survey responses.

> **Screening Aid Disclaimer:** This tool is an educational machine learning screening aid built on historical survey patterns. It is **not** a medical or clinical diagnosis and must not replace evaluation by a qualified healthcare or mental health professional.

---

## 1. Problem Statement

Mental health strain in fast-paced technical workplaces often goes unrecognized until burnout or acute impairment occurs. Early, non-invasive screening based on workplace support conditions, psychological safety, stigma perceptions, and self-reported work interference enables proactive wellness intervention and timely counseling referrals—while keeping sensitive clinical history columns completely isolated from model inputs.

---

## 2. Dataset & Version Used

- **Dataset:** **OSMI Mental Health in Tech Survey (2014)** (`data/raw/survey.csv`)
- **Raw Dimensions:** `1,259` rows × `27` columns
- **Cleaned Dimensions:** `1,246` rows × `26` columns (after removing `Timestamp`, `comments`, sparse US-only `state`, exact duplicates, and `Age` outliers outside `[18, 70]`)

### Adaptation to Available Columns (Proxy Features Note)
Because this is the **2014** edition of the OSMI survey, it **does not** contain direct `stress_level`, `sleep_hours`, or `physical_activity` columns. Rather than fabricating columns, the pipeline adapts strictly to the **actual columns present** and uses validated workplace environment, psychological safety, and work-impact proxy indicators:
- **Work-impact proxy:** `work_interfere` (`Never`, `Unknown`, `Rarely`, `Sometimes`, `Often`)
- **Workplace environment & support:** `benefits`, `care_options`, `wellness_program`, `seek_help`, `anonymity`, `leave`, `no_employees`, `remote_work`, `tech_company`
- **Stigma & interpersonal safety:** `coworkers`, `supervisor`, `phys_health_consequence`, `mental_health_interview`, `phys_health_interview`
- **Demographics:** `Age` (cleaned `18–70`), `Gender` (standardized into `Male`: 981, `Female`: 250, `Other`: 15), `Country` (top 8 countries + `Other`)

---

## 3. Target Creation & Anti-Leakage Column Split

The raw survey has no pre-existing numeric mental health score. We construct a transparent **0–10 Mental Health Risk Score** strictly from **5 clinical history and workplace-stigma outcome columns** (`SCORE_BUILDING_COLS`):

| Score-Building Column | Mapping & Weights | Domain Rationale |
|---|---|---|
| `treatment` | `No` = `0.0`, `Yes` = `3.0` | Prior/current need for clinical mental health treatment |
| `family_history` | `No` = `0.0`, `Yes` = `2.0` | Familial/genetic predisposition |
| `mental_health_consequence` | `No` = `0.0`, `Maybe` = `1.0`, `Yes` = `2.0` | Expected negative career consequences from mental health disclosure |
| `obs_consequence` | `No` = `0.0`, `Yes` = `1.5` | Observed negative workplace consequences for coworkers |
| `mental_vs_physical` | `Yes` = `0.0`, `Don't know` = `0.75`, `No` = `1.5` | Lack of perceived parity between mental and physical health |

- **Score range:** `0.0` to `10.0` (`mean = 4.098`, `std = 2.672`, `median = 3.75`)
- **3-Class Risk Level Bins:**
  - **Low:** `[0.00, 3.25]` — `531` respondents (`42.6%`)
  - **Medium:** `(3.25, 6.25]` — `413` respondents (`33.1%`)
  - **High:** `(6.25, 10.00]` — `302` respondents (`24.2%`)

### Zero-Leakage Guarantee
All 5 `SCORE_BUILDING_COLS` are **strictly excluded** from the model input matrix `X` (`validate_no_leakage()` asserts zero overlap). Input features consist exclusively of the remaining **19** demographic, workplace-environment, and work-interference columns (reduced to **16** after feature selection). As an empirical sanity check, no model approaches 100% accuracy or R² (`1.0`).

---

## 4. Preprocessing & Feature Selection

Implemented with `sklearn.compose.ColumnTransformer` and `sklearn.pipeline.Pipeline` on a **stratified 80/20 split** (`996` train / `250` test, `random_state=42`):

1. **Cleaning (`src/preprocess.py`):**
   - Drop `Timestamp`, `comments`, and sparse `state` (515 nulls, US-only).
   - Remove exact duplicates after dropping `Timestamp` and filter `Age` to `[18, 70]`.
   - Normalize 49 raw `Gender` strings into `Male`, `Female`, `Other`.
   - Impute `self_employed` with mode (`No`) and `work_interfere` nulls (`264`) with `"Unknown"`.
2. **Encoding & Scaling (`src/features.py`):**
   - **Ordinal Features (`OrdinalEncoder` + `StandardScaler`):** explicit domain ordering for `work_interfere`, `no_employees`, `leave`, `benefits`, `care_options`, `seek_help`, `anonymity`, `phys_health_consequence`, `coworkers`, `supervisor`, `mental_health_interview`, `phys_health_interview`.
   - **Nominal Features (`OneHotEncoder(handle_unknown="ignore")`):** `Gender`, `Country`, `tech_company`.
   - **Numeric Feature (`StandardScaler`):** `Age`.
3. **Feature Selection (fit strictly on the 996-row training split):**
   - Evaluated all 19 input columns using **(a) Pearson correlation & collinearity filter (`|r| < 0.85`)**, **(b) `SelectKBest` with Mutual Information (classification & regression)**, and **(c) `RandomForest` feature importance**.
   - **Kept 16 features:** `work_interfere` (composite 1.000), `leave` (0.376), `supervisor` (0.288), `phys_health_consequence` (0.283), `Country` (0.267), `Gender` (0.231), `Age` (0.230), `care_options` (0.207), `coworkers` (0.173), `benefits` (0.159), `mental_health_interview` (0.152), `no_employees` (0.147), `anonymity` (0.143), `tech_company` (0.130), `phys_health_interview` (0.114), `seek_help` (0.102).
   - **Dropped 3 features:** `remote_work` (0.086, `|r|=0.001`, MI=0.000), `wellness_program` (0.085, redundant with `seek_help`/`benefits` at `r=0.611`), and `self_employed` (0.034, `|r|=0.001`, MI=0.000).

---

## 5. Model Comparison & Final Metrics

All models were tuned via **5-fold cross-validation (`GridSearchCV`)** on the 996-row training split and evaluated on the held-out 250-row test set.

### Classification (Low / Medium / High)

| Model | CV Macro F1 | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting (Selected)** | **0.6094** | **0.6280** | **0.6075** | **0.6049** | **0.6051** | **0.7873** |
| Random Forest | 0.5955 | 0.6120 | 0.5925 | 0.5841 | 0.5861 | 0.7896 |
| Decision Tree | 0.5757 | 0.5920 | 0.6041 | 0.5667 | 0.5708 | 0.7400 |
| Logistic Regression | 0.5825 | 0.5920 | 0.5712 | 0.5681 | 0.5684 | 0.7657 |
| SVM (RBF/Linear) | 0.5966 | 0.5880 | 0.5792 | 0.5583 | 0.5615 | 0.7652 |

### Regression (0–10 Risk Score)

| Model | CV RMSE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| **Gradient Boosting Regressor (Selected)** | **1.8851** | **1.5472** | **1.9585** | **0.4475** |
| Random Forest Regressor | 1.8920 | 1.5502 | 2.0193 | 0.4127 |
| Linear Regression | 1.9704 | 1.6007 | 2.0221 | 0.4110 |

- **Saved Artifact Sizes (compressed via `joblib`):**
  - `models/classifier_pipeline.joblib`: **0.0845 MB**
  - `models/regressor_pipeline.joblib`: **0.0397 MB**
  - Total: **0.124 MB** (well below Vercel's ~50 MB target)

---

## 6. Key Plots & Visualizations

| Target Distribution | Feature Selection |
|---|---|
| ![Target Distribution](reports/figures/target_distribution.png) | ![Feature Selection](reports/figures/feature_selection.png) |

| Treatment vs Family History | Work Interference |
|---|---|
| ![Treatment vs Family History](reports/figures/treatment_vs_family_history.png) | ![Work Interference](reports/figures/work_interfere.png) |

| Company Size | Correlation Heatmap |
|---|---|
| ![Company Size](reports/figures/company_size.png) | ![Correlation Heatmap](reports/figures/correlation_heatmap.png) |

| Model Comparison | Confusion Matrix |
|---|---|
| ![Model Comparison](reports/figures/model_comparison.png) | ![Confusion Matrix](reports/figures/confusion_matrix.png) |

| OvR ROC Curves | Regression Diagnostics |
|---|---|
| ![ROC Curves](reports/figures/roc_curves.png) | ![Regression Diagnostics](reports/figures/regression_diagnostics.png) |

---

## 7. Requirements Traceability Matrix

| Project Brief Requirement | Implementation File / Section |
|---|---|
| Estimate mental health risk scores from psychological & workplace survey responses | `src/preprocess.py` (`compute_risk_score`), `src/train.py`, `src/predict.py` |
| Evaluate stress, sleep, work environment, physical activity & lifestyle (adapted to actual columns) | `src/config.py`, `src/eda.py`, `README.md` (Section 2 proxy disclosure) |
| Ordinal encoding, feature selection, and supervised multi-class / regression modeling | `src/features.py` (`OrdinalEncoder`, `ColumnTransformer`, MI + RF + corr filter), `src/train.py` |
| Assist early assessment for timely counseling & proactive wellness intervention | `src/predict.py` (`_build_wellness_suggestion`, `DISCLAIMER_TEXT`), `public/index.html`, `api/index.py` |
| EDA & cleaning (duplicates, nulls, Age 18–70, Gender, 5 figures) | `src/preprocess.py`, `src/eda.py`, `notebooks/01_eda.ipynb`, `reports/figures/` |
| Anti-leakage target split & sanity check | `src/config.py` (`SCORE_BUILDING_COLS`), `src/preprocess.py` (`validate_no_leakage`), `src/train.py` |
| Vercel-ready FastAPI web app & responsive UI | `api/index.py`, `public/index.html`, `public/styles.css`, `public/app.js`, `vercel.json`, `requirements.txt` |

---

## 8. How to Run Locally

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 2. Install full development dependencies
pip install -r requirements-dev.txt

# 3. Run preprocessing, EDA plots, training, and evaluation
python -m src.preprocess
python -m src.eda
python -m src.train
python -m src.evaluate

# 4. Run automated tests
pytest -v

# 5. Start the web app locally
uvicorn api.index:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser. Interactive API docs are available at `http://127.0.0.1:8000/docs`.

---

## 9. How to Deploy (Render Backend + Vercel Frontend)

### Option A: Backend on Render + Frontend on Vercel (Recommended)
1. **Deploy the FastAPI backend on Render:**
   - Go to [dashboard.render.com](https://dashboard.render.com/) → **New +** → **Web Service** (or **Blueprint** using `render.yaml`).
   - Connect `LovekushJ/mental-health-score-prediction-`.
   - Settings (auto-filled by `render.yaml`):
     - **Runtime:** Python 3
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `uvicorn api.index:app --host 0.0.0.0 --port $PORT`
     - **Health Check Path:** `/health`
   - Deploy and copy your Render URL (e.g., `https://mental-health-score-api.onrender.com`).
2. **Connect & deploy the frontend on Vercel:**
   - Set `window.API_BASE_URL = "https://mental-health-score-api.onrender.com";` in `public/config.js`, commit, and push to `main`.
   - Go to [vercel.com/new](https://vercel.com/new), import `LovekushJ/mental-health-score-prediction-`, set **Root Directory** to `public` and **Framework Preset** to **Other**, and click **Deploy**.

### Option B: Full-Stack Vercel Deployment
1. Ensure `requirements.txt`, `vercel.json`, `api/index.py`, `public/`, `src/`, and `models/` are pushed to GitHub.
2. Leave `window.API_BASE_URL = ""` in `public/config.js` and deploy from the project root (`vercel --prod`).

---

## 10. Limitations & Future Work

### Limitations
- **Survey & Geographic Bias:** The OSMI 2014 sample is self-selected from tech workers and heavily skewed toward the United States (~60%) and male respondents (~79%).
- **Proxy Features:** Because the 2014 dataset lacks sleep duration, physical activity, and numeric stress scales, workplace stigma and interference items serve as proxies.
- **Constructed Target:** The 0–10 score is an engineered composite of survey indicators rather than a clinically validated instrument (e.g., PHQ-9 or GAD-7).

### Future Work
- Incorporate later OSMI editions (2016–2023) or datasets containing direct sleep, stress, and workload-hour measurements.
- Apply probability calibration (isotonic/Platt scaling) and SHAP feature-level explanations per prediction in the web UI.
- Support longitudinal re-assessments to track workplace wellness trends over time.
