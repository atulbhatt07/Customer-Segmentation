# Customer Segmentation for Targeted Marketing

A production-style Machine Learning analytics platform built with **Python 3.11**, **Streamlit**, **Scikit-learn**, **Plotly**, **SciPy**, and **Joblib**. It enables businesses and marketing analysts to ingest customer datasets, audit data quality, explore purchasing behavior, compare unsupervised clustering algorithms, discover behaviorally named customer segments, generate data-backed marketing playbooks, and export executive PDF/CSV reports and trained pipelines.

---

## Problem Statement

Modern retail and SaaS businesses serve diverse customer bases with sharply different incomes, purchase frequencies, basket sizes, and churn risks. Treating every customer identically with generic promotions erodes profit margins and fails to convert high-potential buyers. Without systematic behavioral segmentation, marketing teams lack quantitative clarity on which customers deserve VIP retention, wallet-share expansion, bundle promotions, or automated win-back campaigns.

## Objectives

1. **Automated Data Ingestion & Schema Flexibility**: Support any customer CSV dataset via drag-and-drop upload, automated type/quality validation, missing/duplicate handling, and interactive column mapping.
2. **Exploratory Data Analysis**: Deliver Univariate, Bivariate, and Multivariate statistical visuals with automated correlation and skewness insights.
3. **Leakage-Safe Preprocessing**: Fit `StandardScaler` / `MinMaxScaler`, imputation, IQR outlier treatment, and one-hot encoding inside a persistent `ColumnTransformer` shared between training and live individual prediction.
4. **Multi-Algorithm Clustering & Evaluation**: Train and benchmark **K-Means**, **Hierarchical Clustering**, and **DBSCAN** using Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score.
5. **Behavioral Segment Naming & Targeted Marketing**: Derive business-meaningful segment identities directly from measured cluster centroids (rather than raw cluster IDs) and separate measured purchasing behavior from inferred campaign tactics.
6. **Production Reporting & Export**: Export labeled customer CSVs, multi-section executive PDF reports, and serialized `trained_model.pkl` pipelines.

---

## Technology Stack

- **Python 3.11**
- **Streamlit** — Interactive multi-page analytics web interface
- **Pandas & NumPy** — Vectorized data manipulation and numerical processing
- **Scikit-learn** — `ColumnTransformer`, `StandardScaler`, `MinMaxScaler`, `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `PCA`, `NearestCentroid`, clustering metrics
- **SciPy** — Pearson correlation testing, skewness statistics, hierarchical linkage & dendrograms
- **Plotly, Matplotlib & Seaborn** — Interactive 2D/3D charts, scatter matrices, heatmaps, and dendrograms
- **Joblib** — Model and preprocessing pipeline serialization
- **FPDF2** — Cross-platform executive PDF report generation

---

## Machine Learning Methodology

1. **Schema & Quality Audit**: Validates row counts ($\ge 15$), numeric feature availability ($\ge 2$), duplicates, and missingness.
2. **Outlier Inspection & Treatment**: Computes IQR $1.5\times$ fences per numeric feature with optional Winsorization or row filtering.
3. **Feature Transformation**: Applies median/mean imputation, `StandardScaler` or `MinMaxScaler`, and `OneHotEncoder(handle_unknown="ignore")` inside a scikit-learn `ColumnTransformer`.
4. **Unsupervised Model Benchmarking**:
   - **K-Means**: Sweeps $K \in [2, 9]$ using Elbow Inertia and Silhouette optimization.
   - **Hierarchical Clustering**: Agglomerative clustering with Ward/Complete/Average linkage and truncated dendrogram visualization.
   - **DBSCAN**: Density-based clustering with explicit noise point (`-1`) isolation.
5. **Behavioral Labeling**: Ranks clusters using standardized z-scores across income, spending score/monetary value, purchase frequency, and recency to assign descriptive names (`Premium Customers`, `Potential Loyalists`, `Budget Customers`, `High Income Low Spenders`, `At-Risk Customers`, `Core Regulars`).
6. **Individual Inference**: Applies the exact persisted `ColumnTransformer` before calling `.predict()` (using `NearestCentroid` mapping when Hierarchical or DBSCAN is active).

---

## Project Architecture

```text
customer-segmentation/
├── app.py                        # Streamlit entry point, navigation, and bootstrap
├── requirements.txt              # Python 3.11 compatible dependencies
├── README.md                     # Documentation and macOS setup instructions
├── data/
│   ├── generate_sample_data.py   # Reproducible synthetic dataset generator (seed=42)
│   └── sample_customers.csv      # 600 synthetic customer records
├── models/
│   └── trained_model.pkl         # Generated on first run / model save via Joblib
├── modules/
│   ├── overview.py               # Executive KPIs & demographic distributions
│   ├── upload.py                 # CSV upload, validation, mapping & cleaning
│   ├── eda.py                    # Univariate, bivariate & multivariate analysis
│   ├── preprocessing.py          # Imputation, IQR outliers, encoding & scaling
│   ├── clustering.py             # K-Means, Hierarchical, DBSCAN & comparison
│   ├── segmentation.py           # Behavioral segment naming & profiling
│   ├── visualization.py          # 2D, 3D, PCA & segment drilldown charts
│   ├── marketing.py              # Data-backed targeted marketing playbooks
│   ├── customer_explorer.py      # Customer search/filter & single-customer predictor
│   └── report.py                 # CSV, PDF & .pkl artifact export
└── utils/
    ├── helpers.py                # Dark SaaS styling, KPI cards & Plotly theme
    └── validation.py             # Schema validation & flexible column mapper
```

---

## Installation & Execution (macOS)

Open Terminal in the `customer-segmentation/` directory and run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The application opens automatically at `http://localhost:8501` pre-loaded with the synthetic sample dataset (`data/sample_customers.csv`) so every analytics module works immediately.

---

## Sample Dataset Description

`data/sample_customers.csv` contains **600 synthetic customer records** generated deterministically (`seed=42`) to model five realistic retail customer archetypes. Columns include:

| Column | Type | Description |
| :--- | :--- | :--- |
| `CustomerID` | Identifier | Unique synthetic customer identifier (`CUST-1001` to `CUST-1600`) |
| `Gender` | Categorical | `Female`, `Male`, `Non-Binary` |
| `Age` | Numeric | Customer age in years (19–72) |
| `Annual Income` | Numeric | Estimated annual household income (USD) |
| `Spending Score` | Numeric | Behavioral spending propensity score (1–100) |
| `Purchase Frequency` | Numeric | Orders placed over the past 12 months |
| `Total Purchases` | Numeric | Cumulative lifetime order count |
| `Recency` | Numeric | Days elapsed since most recent purchase |
| `Monetary Value` | Numeric | Cumulative historical spend (USD) |
| `Preferred Category` | Categorical | Primary shopping department |

---

## Screenshots

- **Executive Overview**: 6 dynamic KPI cards, segment share bar chart, gender donut chart, and overlaid income/spending distributions.
- **Clustering & Evaluation**: Elbow inertia curve, Silhouette optimization curve, 3-model evaluation comparison table, and Hierarchical dendrogram.
- **Segment Visualization**: Interactive 2D/3D cluster scatter plots, PCA 2D projection with variance explained, and segment member drilldown.
- **Targeted Marketing**: Executive strategy cards separating measured behavior from campaign recommendations.

---

## Future Improvements

- Automated RFM Cohort Drift tracking across quarterly snapshots.
- Uplift modeling and A/B campaign ROI attribution connectors.
- Batch scoring REST API endpoint (FastAPI) wrapping `models/trained_model.pkl`.
- Optional K-Prototypes clustering for mixed numeric/categorical datasets at scale.
