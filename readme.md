# 📊 MLOps Drift Detection Dashboard

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28.0-red)
![Kafka](https://img.shields.io/badge/Kafka-7.3.0-orange)
![MySQL](https://img.shields.io/badge/MySQL-8.0-green)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange)

## 🎯 **Project Overview**

An end-to-end MLOps monitoring system that detects data drift and model degradation in real-time production environments. This dashboard helps ML engineers and data scientists monitor model health, detect when data distributions change, and receive alerts before model performance degrades.

### **Key Features**
- ✅ Real-time data streaming with Apache Kafka
- ✅ Automated drift detection using statistical tests (KS-test, PSI)
- ✅ Interactive dashboard built with Streamlit
- ✅ Model performance tracking over time
- ✅ Distribution comparison visualizations
- ✅ MySQL database for metrics storage
- ✅ Docker containerized infrastructure

## 🏗️ **Architecture**


┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│   Data Simulator│────▶│     Kafka    │────▶│  MySQL Storage  │
│  (produces data │     │  (streaming) │     │                 │
│   with drift)   │     │              │     │                 │
└─────────────────┘     └──────────────┘     └────────┬────────┘
                                                        │
                                                        ▼
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│   Streamlit     │◀────│    Drift     │◀────│   Predictions   │
│   Dashboard     │     │   Detector   │     │   & Actuals     │
│  (visualization)│     │  (analysis)  │     │                 │
└─────────────────┘     └──────────────┘     └─────────────────┘


## 🛠️ **Tech Stack**

| Component | Technology | Purpose |
|-----------|------------|---------|
| **ML Core** | scikit-learn, pandas, numpy | Model training & data processing |
| **Drift Detection** | SciPy, Evidently | Statistical tests for drift |
| **Streaming** | Apache Kafka | Real-time data pipeline |
| **Database** | MySQL 8.0 | Metrics storage |
| **Dashboard** | Streamlit, Plotly | Interactive visualizations |
| **Orchestration** | Docker Compose | Container management |
| **API** | FastAPI | Model serving |

## 📋 **Prerequisites**

- Python 3.12+
- Docker & Docker Compose
- pip (Python package manager)
- Git

## 🚀 **Installation & Setup**

### **1. Clone the Repository**
```bash
git clone https://github.com/yourusername/mlops-drift-detection.git
cd mlops-drift-detection

2. Create Virtual Environment
bash

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

3. Install Dependencies
bash

pip install --upgrade pip
pip install -r requirements.txt

4. Start Infrastructure with Docker
bash

cd docker
docker-compose up -d
cd ..

5. Train Baseline Model
bash

python src/model/train.py

🎮 Running the System

Open 5 terminals and run these commands in order:
Terminal 1: Start Infrastructure (if not already running)
bash

cd docker
docker-compose up -d

Terminal 2: Run Data Simulator (Producer)
bash

python src/producer/simulate_traffic.py
# Enter 5 for 5 minutes simulation

Terminal 3: Run Kafka Consumer (Logger)
bash

python src/producer/consumer.py

Terminal 4: Run Drift Detection
bash

python src/drift/detector.py

Terminal 5: Launch Dashboard
bash

streamlit run src/dashboard/app.py

Access the dashboard at: http://localhost:8501
📊 Dashboard Features
1. Key Metrics

    Current model accuracy

    Number of features with drift

    Average accuracy over period

    High severity drifts count

2. Performance Trends

    Accuracy over time with sample volume

    Alert threshold visualization

    Interactive time-series charts

3. Drift Heatmap

    Visual overview of drifting features

    Color-coded drift intensity

    Historical drift patterns

4. Detailed Analysis

    PSI (Population Stability Index) scores

    KS-test p-values

    Mean drift in standard deviations

    Severity classification (LOW/MEDIUM/HIGH)

5. Distribution Comparison

    Side-by-side histograms

    Training vs current distributions

    Statistical summaries

6. Recent Predictions

    Live prediction feed

    Churn rate statistics

    Sample size tracking

📈 Sample Output
text

📊 Running drift detection for 2026-02-28...
✅ Loaded 522 records for analysis
🔴 DRIFT - age: PSI=0.017, p-value=0.002 (LOW)
🔴 DRIFT - income: PSI=0.000, p-value=0.000 (LOW)
🔴 DRIFT - credit_score: PSI=0.004, p-value=0.000 (LOW)
🔴 DRIFT - account_tenure: PSI=0.251, p-value=0.000 (HIGH)
🔴 DRIFT - num_transactions: PSI=0.149, p-value=0.000 (MEDIUM)
🔴 DRIFT - customer_satisfaction: PSI=0.654, p-value=0.080 (HIGH)
📈 Model Accuracy: 90.38% (based on 104 samples)

🧪 Drift Detection Logic
Statistical Tests Used

    Kolmogorov-Smirnov (KS) Test

        Compares distributions of training vs current data

        p-value < 0.05 indicates significant drift

    Population Stability Index (PSI)

        Measures shift in feature distribution

        PSI < 0.1: No drift

        PSI 0.1-0.25: Minor drift (MEDIUM severity)

        PSI > 0.25: Major drift (HIGH severity)

    Mean Drift

        Measures change in mean (in standard deviations)

        Quantifies magnitude of shift

📁 Project Structure
text

drift-detection-dashboard/
├── docker/
│   └── docker-compose.yml      # Infrastructure setup
├── src/
│   ├── model/
│   │   └── train.py            # Model training script
│   ├── producer/
│   │   ├── simulate_traffic.py  # Kafka producer
│   │   └── consumer.py          # Kafka consumer
│   ├── drift/
│   │   └── detector.py          # Drift detection logic
│   └── dashboard/
│       └── app.py               # Streamlit dashboard
├── models/
│   ├── churn_model.pkl          # Trained model
│   └── reference_stats.pkl      # Training statistics
├── data/
│   └── production_logs/         # Parquet file storage
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation

🔧 Configuration
Database Configuration (MySQL)

    Host: localhost

    Port: 3306

    Database: drift_dashboard

    Username: admin

    Password: admin123

Kafka Configuration

    Bootstrap servers: localhost:9092

    Topics: prediction-logs, actual-values

🚨 Alerting Rules
Metric	Threshold	Severity
Accuracy	< 80%	CRITICAL
PSI	> 0.25	HIGH
PSI	0.1 - 0.25	MEDIUM
KS p-value	< 0.05	Drift detected
🎯 Use Cases

    Production Model Monitoring

        Track model health in real-time

        Detect silent failures before they impact business

    Data Quality Monitoring

        Identify when input data distribution changes

        Catch data pipeline issues early

    Model Retraining Triggers

        Automate retraining when drift detected

        Maintain model accuracy over time

    A/B Testing Analysis

        Compare model versions

        Monitor experimental models

📈 Performance Metrics

    Model Accuracy: ~90% on test data

    Processing Speed: 2 records/second simulation

    Drift Detection Latency: Near real-time

    Database Size: Scales with data volume