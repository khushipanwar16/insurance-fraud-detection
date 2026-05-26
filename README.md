# 🔍 Insurance Claims Fraud Detection using PySpark

A big data analytics pipeline built with **Apache PySpark** that detects fraud patterns and anomalies in auto insurance claims data using statistical analysis and visual insights.

---

## 📌 Project Overview

Insurance fraud costs the industry billions of dollars annually. This project analyzes auto insurance claims data to uncover fraud patterns across multiple dimensions including incident type, severity, geography, time of day, vehicle make, and claim amounts — helping insurers identify high-risk claims efficiently.

---

## 🏗️ Pipeline Architecture
Raw Data (CSV)
↓
Data Ingestion (PySpark)
↓
Data Cleaning & Transformation (PySpark)
↓
Analytics & Aggregations (PySpark)
↓
Visualization (Matplotlib)
↓
Output (Charts + CSV)

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| Big Data Processing | Apache PySpark 4.x |
| Language | Python 3.13 |
| Visualization | Matplotlib |
| Data Handling | Pandas |
| Output Format | CSV |
| IDE | VS Code |

---

## 📊 Analytics Performed (10 Insights)

| # | Analysis | Description |
|---|---|---|
| 1 | Fraud vs Non-Fraud Distribution | Overall count of fraudulent vs legitimate claims |
| 2 | Fraud by Incident Type | Which incident types have the highest fraud occurrence |
| 3 | Fraud Rate by Incident Severity | How severity level correlates with fraud likelihood |
| 4 | Average Claim Amount | Comparison of avg claim amount for fraud vs non-fraud |
| 5 | Fraud Rate by Policy State | Geographic hotspots with high fraud concentration |
| 6 | Fraud Rate by Hour of Day | Time-of-day patterns in fraudulent claims |
| 7 | Fraud Rate by Vehicle Make | Which car brands appear most in fraud cases (Top 10) |
| 8 | Fraud Rate by Number of Witnesses | How witness count affects fraud probability |
| 9 | Fraud by Authorities Contacted | Correlation between authority involvement and fraud |
| 10 | Claim Breakdown by Type | Injury vs Property vs Vehicle claim split for fraud vs non-fraud |

---

## 📁 Project Structure
```
insurance-fraud-detection/
│
├── data/
│   └── insurance_claims.csv          ← raw dataset (not included in repo)
│
├── output/
│   ├── charts/
│   │   ├── 01_fraud_distribution.png
│   │   ├── 02_fraud_by_incident_type.png
│   │   ├── 03_fraud_rate_by_severity.png
│   │   ├── 04_avg_claim_amount.png
│   │   ├── 05_fraud_by_state.png
│   │   ├── 06_fraud_by_hour.png
│   │   ├── 07_fraud_by_vehicle.png
│   │   ├── 08_fraud_by_witnesses.png   
│   │   ├── 09_fraud_by_authority.png
│   │   └── 10_claim_breakdown.png
│   |
│   ├── cleaned_fraud_data.csv        ← cleaned dataset output
│   └── summary_stats.csv             ← key metrics summary
│
├── fraud_analysis.py                 ← main PySpark script
├── requirements.txt
└── README.md
```


## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/insurance-fraud-detection.git
cd insurance-fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- Source: [Kaggle — Auto Insurance Claims Data](https://www.kaggle.com/datasets/buntyshah/auto-insurance-claims-data)
- Place `insurance_claims.csv` inside the `data/` folder

### 4. Run the pipeline
```bash
python fraud_analysis.py
```

### 5. View outputs
- Charts → `output/charts/`
- Cleaned data → `output/cleaned_fraud_data.csv`
- Summary stats → `output/summary_stats.csv`

---

## 📦 Dataset

| Property | Details |
|---|---|
| Source | Kaggle |
| Name | Auto Insurance Claims Data |
| Link | https://www.kaggle.com/datasets/buntyshah/auto-insurance-claims-data |
| Size | 1000 rows, 40 columns |
| Key Column | `fraud_reported` (Y = Fraud, N = Legitimate) |

---

## 📈 Key Findings

- **24.70%** of all claims in the dataset are fraudulent
- Fraudulent claims have a significantly **higher average claim amount** than legitimate ones
- **Major Damage** severity incidents show the highest fraud rate
- Certain **policy states** show disproportionately high fraud concentration
- Claims with **fewer witnesses** tend to have higher fraud probability
- Fraud incidents peak at specific **hours of the day**

---

## 📋 Requirements
```
pyspark
matplotlib
pandas
```

---

## 👤 Author

**Khushi Panwar**
