# 🩺 Diabetes Risk Predictor (Support Vector Classifier)

An end-to-end binary clinical classification pipeline built in Python using Scikit-Learn to predict diabetes onset based on patient diagnostic measurements from the **Pima Indians Diabetes Dataset**.

---

## 🎯 Project Goal
Build, optimize, and evaluate a machine learning pipeline capable of accurately identifying diabetes risk while handling medically invalid missing values (disguised zeros) and comparing model performance across multiple clinical evaluation metrics.

---

## 📊 Dataset Overview
The dataset contains diagnostic medical records for female patients (768 rows originally, 9 columns):

| Column | Type | Description |
| :--- | :--- | :--- |
| `Pregnancies` | `int64` | Number of times pregnant |
| `Glucose` | `int64` | Plasma glucose concentration (2-hour oral glucose tolerance test) |
| `BloodPressure` | `int64` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | `int64` | Triceps skin fold thickness (mm) |
| `Insulin` | `int64` | 2-hour serum insulin (mu U/ml) |
| `BMI` | `float64` | Body mass index ($\text{weight in kg} / (\text{height in m})^2$) |
| `DiabetesPedigreeFunction` | `float64` | Diabetes likelihood score based on family/genetic history |
| `Age` | `int64` | Age in years |
| `Outcome` | `int64` | **Target variable:** `0` = No Diabetes, `1` = Diabetes |

---

## 🛠️ Pipeline & Methodology
1. **Exploratory Data Analysis (EDA):** Visualized target class balance and numerical feature distributions.
2. **Data Cleaning:** Identified and handled medically impossible `0` values in clinical features (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`).
3. **Feature Standardization:** Scaled clinical features using `StandardScaler` to ensure optimal convergence for the SVM margin.
4. **Model Training & Tuning:** Fitted a **Support Vector Classifier (SVC)** with `GridSearchCV` hyperparameter tuning to find optimal margins.
5. **Performance Evaluation:** Evaluated both training and testing performance using Accuracy, Precision, Recall (Sensitivity), F1-Score, and a Confusion Matrix.

---

## 📈 Model Performance

| Metric | Training Set | Testing Set |
| :--- | :---: | :---: |
| **Accuracy** | `78.27%` (`0.7827`) | **`84.81%`** (`0.8481`) |
| **Precision** | `73.08%` (`0.7308`) | **`81.82%`** (`0.8182`) |
| **Recall (Sensitivity)** | `54.81%` (`0.5481`) | **`69.23%`** (`0.6923`) |
| **F1-Score** | `62.64%` (`0.6264`) | **`75.00%`** (`0.7500`) |

### Confusion Matrix (Test Set)
* **True Negatives (TN):** `49`
* **False Positives (FP):** `4`
* **False Negatives (FN):** `8`
* **True Positives (TP):** `18`

![Confusion Matrix](confusion_matrix.png)

*(Optional: you can also include your other saved plots like `outcome_countplot.png` and `numerical_cols_dist.png` if uploaded to the repo)*

---

## 💻 Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn (`SVC`, `StandardScaler`, `GridSearchCV`)

---

## 🚀 How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
   cd YOUR_REPO_NAME
