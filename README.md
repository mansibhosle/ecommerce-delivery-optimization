# E-Commerce Delivery Time Optimization

A reproducible machine learning portfolio demo for delivery ETA estimation, late-delivery risk classification and geographic route clustering.

**Provenance:** Reconstructed demonstration using synthetic orders, not the original resume implementation. The original reported 85% accuracy and 1.5-day MAE have not been independently reproduced.

## Architecture
```mermaid
flowchart LR
 A[Synthetic orders] --> B[Feature engineering]
 B --> C[XGBoost ETA regression]
 B --> D[XGBoost late-risk classification]
 B --> E[K-Means geographic clusters]
 C --> F[Holdout evaluation]
 D --> F
 E --> F
 F --> G[Streamlit dashboard]
```

## Run locally
```bash
pip install -r requirements.txt
python run.py
python -m unittest test_demo
streamlit run app.py
```

## Evaluation
The pipeline splits orders chronologically, trains only on earlier records, and reports holdout MAE, accuracy, F1 and ROC AUC. Clustering is fitted on training coordinates. The dashboard shows predicted versus actual delivery times, late-risk scores and geographic clusters.

## Business applications
Prioritize orders at risk of missing promised dates, estimate delivery time, and explore geographic segments for logistics planning. Clusters are exploratory and do not solve vehicle routing.

## Outputs
Generated CSV, metrics JSON and PNG charts are saved under data/ and assets/. The GitHub Actions workflow runs the demo and publishes those outputs as a workflow artifact.

## Limitations
Synthetic orders and simplified delivery assumptions; no customer information, live carrier feeds, production deployment or independently validated original benchmarks.


## Verification and dashboard
[![CI](https://github.com/mansibhosle/ecommerce-delivery-optimization/actions/workflows/demo.yml/badge.svg)](https://github.com/mansibhosle/ecommerce-delivery-optimization/actions/workflows/demo.yml)

The Streamlit app initializes synthetic outputs on first launch. For a clean local run, use `python run.py` and `python -m unittest test_demo`. Generated outputs are demonstration results, not original project evidence.

## Original academic project results (resume-reported)

Source: Mansi Bhosle's AI/Data Engineer resume, provided by the project owner. These are historical claims from the original academic work, not measurements produced by the current GitHub demo. They have not been independently reproduced or verified.

| Metric | Original resume-reported result |
|---|---:|
| Late-delivery classification accuracy | 85% |
| Delivery-time regression MAE | 1.5 days |

The original project used XGBoost classification and regression, K-Means route clustering, and Streamlit. The original dataset, split, model artifacts and evaluation logs have not been supplied for verification.
