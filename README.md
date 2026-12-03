# 🛡️ Toxic Comment Classifier

An interactive content moderation web app that detects toxic comments across **six categories**—helping moderators and everyday users quickly spot harmful text and understand *why* it was flagged.

---

## 📸 Screenshots

| Dashboard Home | Flagged Content |
| :---: | :---: |
| ![Dashboard Home](Screenshots/01-home.png) | ![Flagged Content](Screenshots/02-flagged-content.png) |
| **Category Breakdown (Toxic)** | **Batch Results** |
| ![Category Breakdown](Screenshots/04-category-breakdown-toxic.png) | ![Batch Results](Screenshots/07-batch-results.png) |

---

## ✨ Key Features

- **Single Comment Check** — Test any comment or one-click sample and get an instant **Safe**, **Needs Review**, or **Flagged** verdict.
- **6-Category Risk Breakdown** — View individual probability scores for `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`.
- **Word-Level Explainability** — See the exact words and two-word phrases pushing the risk score up or down, plus a preview of the cleaned text.
- **Live Sensitivity Controls** — Switch between **Strict**, **Balanced**, and **Lenient** presets or fine-tune thresholds per category without re-running analysis.
- **Batch Moderation** — Paste multiple comments or upload a CSV file, filter flagged entries, and download the scored results.
- **Session History** — Review every comment checked during your session and export the log as a CSV.

---

## 🧠 High-Level Overview

- **Dataset**: Trained on `127,656` comments from the Jigsaw Toxic Comment Classification dataset.
- **Text Preprocessing**: Strips URLs, IP addresses, and punctuation, removes stopwords (NLTK), and lemmatizes words (`spaCy`).
- **Feature Extraction**: Converts cleaned text into 25,000 word and bigram frequency features (`TF-IDF`).
- **Multi-Label Classification**: Predicts independent probabilities across all six categories using `OneVsRestClassifier` with balanced `LogisticRegression`.
- **Model Performance**: Achieved **0.9790 Macro ROC-AUC** and **0.84 Macro Recall** on the holdout test set.

<details>
<summary>View per-category test metrics</summary>

- **3-Fold Cross-Validation ROC-AUC**: `0.9769`
- **Holdout Macro ROC-AUC**: `0.9790`
- **Saved Pipeline**: `models/jigsaw_toxicity_engine_v1.pkl` (~2.1 MB), trained in `notebook/toxic-comment-classification-project-2.ipynb`

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `toxic` | 0.64 | 0.86 | 0.73 | 3056 |
| `severe_toxic` | 0.25 | 0.83 | 0.39 | 321 |
| `obscene` | 0.68 | 0.89 | 0.77 | 1715 |
| `threat` | 0.16 | 0.80 | 0.26 | 74 |
| `insult` | 0.55 | 0.87 | 0.67 | 1614 |
| `identity_hate` | 0.23 | 0.77 | 0.36 | 294 |

</details>

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Machine Learning**: Scikit-Learn, Pandas, Joblib
- **NLP**: spaCy (`en_core_web_sm`), NLTK

---

## 📁 Project Structure

```text
Toxic Comment Classifier/
├── app.py                                              # Main Streamlit app & text cleaner
├── assets/
│   └── styles.css                                      # Custom UI styling
├── src/
│   ├── constants.py                                    # Labels, descriptions & sample presets
│   ├── inference.py                                    # Scoring, thresholds & word attribution
│   └── ui.py                                           # HTML/CSS dashboard components
├── models/
│   └── jigsaw_toxicity_engine_v1.pkl                   # Trained classification pipeline
├── notebook/
│   └── toxic-comment-classification-project-2.ipynb    # Training, tuning & evaluation notebook
├── Screenshots/                                        # App screenshots
├── requirements.txt                                    # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

---

## ⚠️ Limitations

- **Sarcasm & Context**: Word-frequency models can miss polite-sounding sarcasm that lacks explicit abusive terms.
- **Obfuscated Spelling**: Deliberate typos or symbol swaps (such as replacing letters with numbers or `@`) may evade word matching.
- **False Positives**: Balanced class weights maximize recall on rare categories like `threat`, which can flag borderline text at lower thresholds.
