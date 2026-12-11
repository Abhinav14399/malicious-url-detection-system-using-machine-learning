# Malicious URL Detection System Using Machine Learning

A complete machine learning mini-project for offline detection of malicious URLs (phishing, malware, and defacement) versus legitimate (benign) URLs using lexical feature extraction, multi-model evaluation, and an interactive Streamlit web application.

---

## 1. Project Abstract

Web-based cyberattacks—including phishing, drive-by malware distribution, and website defacement—commonly rely on deceptive Uniform Resource Locators (URLs) to trick users. Traditional signature-based blacklists fail to detect newly generated or zero-day malicious URLs. This project implements an offline machine learning system that analyzes 22 structural and lexical properties directly from a URL string (such as URL length, domain length, subdomain depth, IP-literal usage, suspicious keywords, percent-encoding, Shannon entropy, and high-risk TLDs) without ever opening or sending network requests to the target URL. Evaluated across 641,119 deduplicated real-world URLs from the Kaggle Malicious URLs dataset (`malicious_phish.csv`), XGBoost achieved the highest combined F1-Score (**0.9405**) and ROC-AUC (**0.9906**) and powers a responsive Streamlit web dashboard with real-time explainability, visualizations, session history, and CSV reporting.

---

## 2. Objectives

1. Collect, clean, and preprocess a large-scale public dataset containing Benign, Phishing, Malware, and Defacement URLs.
2. Engineer an offline lexical feature extraction pipeline capturing structural, obfuscation, and security-indicator features without visiting suspicious websites.
3. Train and benchmark five supervised ML algorithms—Logistic Regression, Decision Tree, Random Forest, Support Vector Machine (SVM), and XGBoost—using a leakage-free stratified split.
4. Select the best model using balanced classification metrics (F1-Score, ROC-AUC, Precision, Recall, Confusion Matrix) rather than Accuracy alone.
5. Deploy the selected model inside an interactive Streamlit application featuring prediction confidence, human-readable explanations, model comparison charts, Random Forest feature importance, and downloadable CSV reports.

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Raw Dataset<br/>(malicious_phish.csv)"] --> B["Data Preprocessing<br/>(src/data_preprocessing.py)"]
    B --> C["Stratified 80/20 Split<br/>(Train: 512,895 | Test: 128,224)"]
    C --> D["Offline Feature Extraction<br/>(22 Lexical Features)"]
    D --> E["Model Training & Scaling<br/>(LR, DT, RF, SVM, XGBoost)"]
    E --> F["Evaluation & Selection<br/>(F1, ROC-AUC, Confusion Matrix)"]
    F --> G["Saved Artifacts<br/>(models/best_model.joblib + plots)"]
    U["User URL Input"] --> V["URL Validation & Feature Extraction<br/>(src/feature_extraction.py)"]
    G --> P["Prediction Engine<br/>(src/prediction.py)"]
    V --> P
    P --> S["Streamlit Web App<br/>(app.py: Verdict, Explanation, CSV Export)"]
```

---

## 4. Folder Structure

```text
malicious_url_detection/
├── dataset/
│   ├── malicious_phish.csv          # Raw dataset (651,191 URLs)
│   └── cleaned_urls.csv             # Deduplicated & labeled dataset (641,119 URLs)
├── models/
│   ├── best_model.joblib            # Persisted best model (XGBoost)
│   ├── scaler.joblib                # StandardScaler fitted strictly on training split
│   ├── model_comparison.csv         # Evaluation table across all 5 models
│   ├── feature_importance.csv       # Random Forest feature importances
│   ├── evaluation_summary.json      # Confusion matrices, ROC curves, dataset stats
│   └── plots/
│       ├── model_comparison.png
│       ├── confusion_matrices.png
│       ├── roc_curves.png
│       └── feature_importance.png
├── notebooks/
│   └── exploratory_analysis.ipynb   # EDA & training notebook (VS Code / Colab)
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py        # Cleaning, deduplication, stratified splitting
│   ├── feature_extraction.py        # URL validation, 22 features, pattern analysis
│   ├── model_training.py            # Training, metrics, plots, model selection
│   └── prediction.py                # Real-time offline inference helper
├── app.py                           # Streamlit web interface
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

---

## 5. Dataset Collection & Preprocessing

- **Source:** Kaggle Malicious URLs Dataset (`sid321axn/malicious-urls-dataset`, file `malicious_phish.csv`).
- **Download Instructions:**
  1. Download `malicious_phish.csv` from Kaggle (`https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset`) or a verified academic mirror.
  2. Place the CSV file inside `malicious_url_detection/dataset/malicious_phish.csv`.
- **Cleaning Summary (`src/data_preprocessing.py`):**
  - Raw records loaded: **651,191**
  - Nulls dropped & whitespace stripped: **651,191** valid rows retained
  - Duplicate URLs removed: **10,072**
  - Final deduplicated dataset: **641,119** URLs
  - Category distribution:
    - `benign`: **428,080** (`label = 0`, Legitimate)
    - `defacement`: **95,308** (`label = 1`, Malicious)
    - `phishing`: **94,086** (`label = 1`, Malicious)
    - `malware`: **23,645** (`label = 1`, Malicious)
  - Binary split: **428,080** Legitimate vs. **213,039** Malicious.
  - Stratified 80/20 split (stratified on all 4 original categories): **512,895** training URLs and **128,224** test URLs.

---

## 6. Extracted URL Features (`src/feature_extraction.py`)

All 22 features are computed locally from the URL string without making any HTTP or DNS calls:

1. `url_length` — Total character length of the URL
2. `domain_length` — Length of the extracted hostname
3. `num_dots` — Number of `.` characters
4. `num_hyphens` — Number of `-` characters
5. `num_special_chars` — Count of non-alphanumeric characters
6. `num_digits` — Total numeric digits (`0–9`)
7. `has_ip_address` — Presence of an IPv4, IPv6, or hex IP host
8. `has_https` — Presence of the `https://` scheme
9. `suspicious_keyword_count` — Count of security/phishing tokens (`login`, `verify`, `paypal`, `secure`, `update`, etc.)
10. `num_subdomains` — Subdomain depth extracted from the host
11. `has_url_shortener` — Match against known URL shortening domains (`bit.ly`, `tinyurl.com`, `t.co`, etc.)
12. `has_at_symbol` — Presence of `@` (credential/host obfuscation)
13. `has_suspicious_port` — Non-standard explicit port (other than 80/443)
14. `num_slashes` — Number of `/` separators
15. `has_encoded_chars` — Presence of percent-encoded hex characters (`%xx`)
16. `path_length` — Character length of the URL path
17. `query_length` — Character length of the query string
18. `num_query_params` — Number of query parameters
19. `has_suspicious_tld` — Match against frequently abused TLDs (`.tk`, `.ml`, `.ga`, `.xyz`, `.top`, etc.)
20. `url_entropy` — Shannon entropy measuring character randomness/obfuscation
21. `digit_ratio` — Ratio of digits to URL length
22. `domain_digits` — Number of digits inside the domain name

---

## 7. Experimental Results (128,224 Stratified Test URLs)

Feature scaling (`StandardScaler`) was fitted strictly inside scikit-learn `Pipeline` objects on the training split only to prevent data leakage. For SVM at 512k training scale, `CalibratedClassifierCV(LinearSVC)` was used so probability estimates remain calibrated and tractable.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **0.9613** | **0.9601** | **0.9218** | **0.9405** | **0.9906** | 6.74 |
| Random Forest | 0.9576 | 0.9564 | 0.9139 | 0.9347 | 0.9901 | 38.29 |
| Decision Tree | 0.9494 | 0.9369 | 0.9089 | 0.9227 | 0.9723 | 3.98 |
| Logistic Regression | 0.8676 | 0.9081 | 0.6693 | 0.7706 | 0.9171 | 3.29 |
| Support Vector Machine (SVM) | 0.8602 | 0.8955 | 0.6558 | 0.7571 | 0.9107 | 26.88 |

- **Best Model Selection Rationale:** **XGBoost** achieved the strongest F1-Score (**0.9405**) and ROC-AUC (**0.9906**), capturing 39,275 of 42,608 malicious test URLs (92.18% recall) with only 1,634 false positives across 85,616 legitimate test URLs (96.01% precision).

---

## 8. How to Run Locally

1. **Install dependencies:**
   ```bash
   cd malicious_url_detection
   pip install -r requirements.txt
   ```
2. **Preprocess dataset & train models (already run; re-run anytime to regenerate artifacts):**
   ```bash
   python -m src.model_training
   ```
3. **Test CLI prediction module:**
   ```bash
   python -m src.prediction
   ```
4. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```

---

## 9. Troubleshooting Common Errors

- **`FileNotFoundError: Raw dataset not found`:** Ensure `malicious_phish.csv` is placed inside `malicious_url_detection/dataset/`.
- **`ModuleNotFoundError: No module named 'src'`:** Run scripts as modules from inside the `malicious_url_detection/` root folder (`python -m src.model_training`, `streamlit run app.py`).
- **`ValueError: Invalid IPv6 URL` during `urlparse`:** Handled automatically via `_safe_parse_url()` fallback in `src/feature_extraction.py`.
- **`XGBoost` missing:** `src/model_training.py` gracefully falls back to the remaining four scikit-learn models if `xgboost` is not installed; run `pip install xgboost` to enable it.

---

## 10. Advantages, Limitations, and Future Scope

- **Advantages:** Fast local inference (<10 ms per URL), completely safe (zero outbound connections to suspicious URLs), interpretable feature-level explanations, and scalable modular Python design.
- **Limitations:** Relies purely on lexical URL features and cannot inspect webpage DOM content, dynamic JavaScript redirects, WHOIS domain age, or SSL certificate chains. Predictions reflect patterns in `malicious_phish.csv` (where >91% of benign samples omit `https://` prefixes, meaning `https://` inputs can experience false positives) and therefore cannot guarantee a URL is safe.
- **Future Scope:** Character n-gram TF-IDF / deep learning (1D-CNN or Transformer URL encoders), passive WHOIS/DNS age features, multi-class threat attribution (distinguishing phishing vs. malware vs. defacement), and browser extension integration.

---

## 11. Viva Questions & Answers

1. **Why did you avoid visiting or fetching the URL during classification?**
   Visiting an unknown URL risks triggering drive-by downloads, IP tracking by attackers, SSRF vulnerabilities, and high network latency. Offline lexical extraction classifies URLs safely in milliseconds.
2. **How did you prevent data leakage during preprocessing and training?**
   The dataset was first deduplicated and split 80/20 using a stratified split before fitting `StandardScaler`. Scaling was encapsulated inside scikit-learn `Pipeline` objects fitted exclusively on `X_train`.
3. **Why shouldn't Accuracy alone be used to select the best model?**
   The dataset is imbalanced (~66.8% benign vs. ~33.2% malicious). In security applications, missed threats (false negatives) are costly, so Precision, Recall, F1-Score, and ROC-AUC give a much more reliable comparison.
4. **Why did tree ensembles (XGBoost, Random Forest) outperform Logistic Regression and SVM?**
   URL threat signals are highly non-linear and depend on feature interactions (e.g., short path + IP host + suspicious keyword), which gradient-boosted trees and random forests capture naturally while linear models cannot.
5. **What is Shannon entropy of a URL, and why is it useful?**
   Shannon entropy measures character randomness/unpredictability in bits. Automatically generated phishing paths, base64 payloads, and DGA domains typically exhibit higher entropy than readable human URLs.
6. **Why does `malicious_phish.csv` sometimes flag `https://` URLs as suspicious?**
   Because of dataset collection bias: in `malicious_phish.csv`, ~91.7% of benign URLs came from crawls with schemes stripped (`en.wikipedia.org/wiki/...`), whereas malicious URLs from PhishTank/URLHaus retained `http://` and `https://`. Recognizing this limitation highlights why ML predictions are probabilistic and not guarantees.
