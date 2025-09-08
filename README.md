```markdown
# From Dirty to Clean: Data Preprocessing — IEEE Jordan Modelthon

![Event Poster](AI-modelthon.jpg)

Hands-on workshop led by **Mohammad Ismail** (AI Engineer; Education Workshops Leader at IEEE RAS–BAU).  
You’ll learn how to take messy, mixed-type data and build a **reproducible preprocessing + modeling pipeline** using **scikit-learn** (Pipelines & ColumnTransformer).

---

## 🧭 What’s Inside

- **Slides & Posters:** `AI-modelthon.jpg`
- **Notebooks:** `preprocessing.ipynb`, `example.ipynb`
- **Datasets:** `Data.csv`, `Students__Scores.csv`, `Students_Scores_Test.csv`
- **Diagrams:**  
  - ![ColumnTransformer](Column-Transformer.jpg)  
  - ![Pipeline vs ColumnTransformer](CT-Pipeline.jpg)  
  - ![Encoding Flow](Data-Encoding.jpg)  
  - ![End-to-End Pipeline](Pipeline.jpg)

> Tip: keep images at the repo root or move them into `/assets/` and update the links accordingly.

---

## 📂 Repository Structure

```

# Python 3.9–3.11 recommended
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib jupyter
````

Start Jupyter:

```bash
python -m jupyter notebook
```

Open **`preprocessing.ipynb`** and run cells top-to-bottom.

---

## 🧠 Concepts You’ll Practice

* **Missing values:** numerical (mean/median), categorical (most frequent or constant)
* **Categorical encoding:** One-Hot (nominal), Ordinal (ordered categories)
* **Scaling:** StandardScaler/MinMaxScaler for numeric features
* **Leakage-safe pipelines:** fit on **train**, transform **train/test** consistently
* **ColumnTransformer:** apply different transforms to different columns
* **End-to-end estimation:** preprocessing + model in a **single object**
* **Saving & loading pipelines:** `joblib.dump` / `joblib.load`

---

## 🧩 Minimal Example (copy/paste)

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib

# 1) Load
df = pd.read_csv("Data.csv")
y = df["target"]                    # change to your target column
X = df.drop(columns=["target"])

# 2) Column groups
num_cols = X.select_dtypes(include=["int64","float64"]).columns
cat_cols = X.select_dtypes(include=["object","category","bool"]).columns

# 3) Transformers
num_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
cat_tf = Pipeline([
.
├─ AI-modelthon.jpg                 # workshop poster
├─ Column-Transformer.jpg           # concept sketch
    ("imputer", SimpleImputer(strategy="most_frequent")),
├─ CT-Pipeline.jpg                  # pipeline vs column-transformer
├─ Data-Encoding.jpg                # preprocessing decisions
├─ Pipeline.jpg                     # end-to-end workflow
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

├─ Data.csv                         # mixed-type tabular data
├─ Students\_\_Scores.csv             # train split for scores example
├─ Students\_Scores\_Test.csv         # hold-out test split
# 4) ColumnTransformer + model
pre = ColumnTransformer([
    ("num", num_tf, num_cols),
├─ preprocessing.ipynb              # main tutorial notebook
└─ example.ipynb                    # minimal reproducible example

    ("cat", cat_tf, cat_cols)
])

````

---
pipe = Pipeline([

## ⚙️ Environment Setup

    ("preprocess", pre),
    ("model", LogisticRegression(max_iter=1000))

])


# 5) Train / evaluate
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pipe.fit(Xtr, ytr)
pred = pipe.predict(Xte)
print("Accuracy:", accuracy_score(yte, pred))


# 6) Save the whole pipeline
joblib.dump(pipe, "preprocess_model.joblib")
```


Use the saved pipeline for **clean, repeatable** predictions on any future dataset with the same schema:


```python
import joblib, pandas as pd
pipe = joblib.load("preprocess_model.joblib")
new_df = pd.read_csv("Students_Scores_Test.csv")   # example
y_hat = pipe.predict(new_df.drop(columns=["target"]))  # update target name if needed
```

---

## 🧪 Workshop Exercises


1. **Imputation choice:** Compare mean vs median for a skewed numeric feature.
2. **Encoder swap:** Replace One-Hot with Ordinal for an ordered categorical feature; observe effect.
3. **Metrics beyond accuracy:** Add F1/ROC-AUC for imbalanced targets.

4. **Model toggle:** Swap `LogisticRegression` with `RandomForestClassifier` inside the same pipeline.
5. **Export/Load:** Save your trained pipeline with `joblib` and verify you can load it in a fresh kernel.

---

## 📈 Students Scores Mini-Project

* Train on `Students__Scores.csv` and evaluate on `Students_Scores_Test.csv`.
* Try: numeric imputation → scaling → linear/regression model (if target is numeric) or classification model (if categorical).
* Document your pipeline steps and results in `example.ipynb`.

---

## 📜 Reproducibility Checklist

* Pin random seeds (`random_state=42`) where possible
* Keep **all steps in a single Pipeline**
* Split train/test **before** any fitting
* Save the final pipeline artifact (`*.joblib`)
* Version data & code (Git)

---

## 👤 Instructor

**Mohammad Ismail**
AI Engineer • Education Workshops Leader at **IEEE RAS — BAU**
*(Poster above includes event schedule & affiliation.)*

---

## 🔗 Useful Links

* scikit-learn Pipeline: [https://scikit-learn.org/stable/modules/compose.html#pipeline](https://scikit-learn.org/stable/modules/compose.html#pipeline)
* ColumnTransformer: [https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html)

