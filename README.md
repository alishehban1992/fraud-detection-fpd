# Fraud Detection & First-Payment-Default Analytics

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Identifies **synthetic-identity-fraud** risk and **First-Payment-Default
(FPD)** trends on a synthetic loan-application dataset. Combines a heuristic
SI score with a logistic-regression FPD scorecard.

Inspired by ETL pipelines built at Brillica Services targeting synthetic
identity fraud and FPD trend detection.

## Features

- KPI strip: applications, fraud rate, FPD rate, avg request, avg FICO
- FPD & fraud rates by **channel** and **product**
- **Synthetic-Identity heuristic score** distribution (genuine vs fraud overlay)
- Logistic-regression FPD model: ROC-AUC, confusion matrix, top features
- Operational **Triage queue** with adjustable SI-score threshold

## Risk signals modelled

| Signal                       | Why it matters                                       |
| ---------------------------- | ---------------------------------------------------- |
| `device_fp_reuse_count`      | Same device fingerprint across many applications     |
| `ssn_reuse_count`            | Tax/ID number appearing on multiple apps              |
| `address_velocity_30d`       | Many apps from same address in 30 days                |
| `thin_file_flag`             | Little / no credit-bureau history                     |
| `n_inquiries_30d`            | Recent credit-shopping activity                       |
| `employment_tenure_months`   | Stability proxy                                       |

## Quick start

```bash
git clone https://github.com/alishehban1992/fraud-detection-fpd.git
cd fraud-detection-fpd
pip install -r requirements.txt
python data/generate_data.py
streamlit run app.py
```

## Structure

```
.
├── app.py
├── data/generate_data.py
├── src/model.py
├── requirements.txt
└── LICENSE
```

## License

MIT — see [LICENSE](LICENSE).

---

Built by **Shehban Ali** — Data Analytics & Risk Management Consultant.
