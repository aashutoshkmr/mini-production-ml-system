
# Customer Churn Prediction – Mini Production ML System

## 1. Project Overview

This project was developed as part of Graded Assignment 1 for the Machine Learning Model Engineering course at BITS Pilani.

The objective is to build an end-to-end machine learning system that identifies customers who are likely to discontinue their telecom subscription. The system covers data ingestion, leakage-free partitioning, preprocessing, model training, evaluation, artifact serialization, batch inference and performance benchmarking.

Rather than focusing only on model accuracy, the project considers class imbalance, business costs, reproducibility, inference reliability and operational monitoring.

## 2. Dataset

The project uses the Iranian Churn Dataset from the UCI Machine Learning Repository.

- Dataset: Iranian Churn
- Source: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset
- DOI: https://doi.org/10.24432/C5JW3Z
- License: CC BY 4.0
- Total records: 3,150
- Selected input features: 10
- Churn customers: 495
- Non-churn customers: 2,655
- Churn rate: 15.71%

The dataset contains customer activity collected during the first nine months and churn outcomes at month 12.

The target variable is `churn`, where:

- 0 represents a customer who did not churn.
- 1 represents a customer who churned.

### Dataset Partitioning

| Partition | Records | Churn | Non-churn | Churn Rate |
|---|---:|---:|---:|---:|
| Training | 1,894 | 299 | 1,595 | 15.79% |
| Validation | 627 | 97 | 530 | 15.47% |
| Testing | 629 | 99 | 530 | 15.74% |
| Total | 3,150 | 495 | 2,655 | 15.71% |

Grouped stratified partitioning is used because the dataset does not contain individual observation timestamps.

Identical feature vectors are assigned to the same partition to reduce the risk of data leakage. The data audit identified 324 repeated feature rows beyond their first occurrence. This safeguard does not establish customer-level deduplication because actual customer identifiers are unavailable.

All preprocessing transformations are fitted exclusively on the training dataset.

## 3. System Architecture

```mermaid
flowchart TD
    A[Raw Customer Churn Dataset] --> B[Data Validation and Leakage Audit]
    B --> C[Grouped Stratified Split]
    C --> D[Training Dataset]
    C --> E[Validation Dataset]
    C --> F[Test Dataset]
    D --> G[Preprocessing and Model Training]
    G --> H[Logistic Regression]
    G --> I[Random Forest]
    H --> J[Validation and Threshold Selection]
    I --> J
    E --> J
    J --> K[Serialized Models and Metadata]
    K --> L[Model Evaluation]
    F --> L
    K --> M[Batch Inference]
    N[Unseen Input CSV] --> M
    M --> O[Prediction CSV]
    M --> P[Performance Benchmarking]
```

## 4. Repository Structure

```text
mini-production-ml-system/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   ├── raw/
│   └── processed/
├── artifacts/
│   ├── README.md
│   ├── logistic.joblib
│   ├── random_forest.joblib
│   ├── metadata.json
│   ├── evaluation.json
│   ├── benchmark.json
│   ├── predictions.csv
│   └── pr_curve.png
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py
│   ├── train.py
│   └── evaluate.py
├── serving/
│   ├── __init__.py
│   ├── predict_batch.py
│   └── benchmark.py
└── tests/
    └── test_inference.py
```

The raw and processed datasets are excluded from version control. They can be obtained or regenerated using the instructions below.

## 5. Environment and Installation

The project was successfully executed using the following environment:

| Component | Version |
|---|---|
| Operating System | Windows 11 |
| Architecture | AMD64 |
| Python | 3.13.17 |
| Scikit-learn | 1.8.0 |
| Pandas | 2.2.3 |
| NumPy | 2.3.5 |
| Joblib | 1.5.3 |

All required dependencies are pinned in `requirements.txt`.

### Clone the Repository

```powershell
git clone https://github.com/aashutoshkmr/mini-production-ml-system.git
cd mini-production-ml-system
```

### Create a Virtual Environment

```powershell
py -3.13 -m venv .venv
```

### Activate the Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

## 6. Download the Dataset

Download the Iranian Churn Dataset from:

https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset

Create the raw data directory if it does not exist:

```powershell
New-Item -ItemType Directory -Force data/raw
```

Extract the dataset and place the CSV file at:

```text
data/raw/Customer Churn.csv
```

For reproducibility, the SHA-256 checksum of the dataset used in the experiment is recorded in `artifacts/metadata.json`.

## 7. Model Training

Execute the training pipeline:

```powershell
python -m src.train --input "data/raw/Customer Churn.csv"
```

Two models are trained:

### Logistic Regression

Logistic Regression is used as an interpretable baseline. Its classification threshold is selected using the validation dataset.

### Random Forest

Random Forest is used as the primary model because it can capture nonlinear relationships between customer activity and churn.

Model configuration:

| Parameter | Value |
|---|---|
| Number of trees | 150 |
| Maximum depth | 8 |
| Minimum samples per leaf | 5 |
| Class weight | balanced |
| Random seed | 42 |
| Number of parallel jobs | 1 |

Numerical features are processed using median imputation and standard scaling. Categorical features are processed using most-frequent imputation and one-hot encoding.

The preprocessing transformations and trained classifiers are serialized together using Joblib.

### Model Selection

The classification threshold is selected using a validation-based cost function:

```text
Business Cost = FP + 5 × FN
```

A false negative is assigned five times the cost of a false positive because failing to identify a potential churn customer may be more costly than an unnecessary retention intervention.

These are illustrative relative costs rather than measured financial values.

| Model | Selected Threshold | Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.07 | 213 |
| Random Forest | 0.44 | 100 |

Random Forest is selected based on its lower validation cost.

## 8. Model Evaluation

Execute:

```powershell
python -m src.evaluate
```

The models are evaluated on the held-out test dataset containing 629 records.

### Evaluation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| PR-AUC (Average Precision) | 0.7448 | 0.8099 |
| Recall@Precision 0.50 | 0.8283 | 0.9697 |
| Precision | 0.3983 | 0.6454 |
| Recall | 0.9697 | 0.9192 |
| F1-macro | 0.7017 | 0.8507 |
| Business Cost | 160 | 90 |

Recall@Precision 0.50 is calculated from the test precision-recall curve as a diagnostic metric. It is not the recall measured at the deployed classification threshold.

Average precision is used as the PR-AUC summary. Random Forest scores are not assumed to be calibrated probabilities.

### Precision-Recall Curve

![Precision-Recall Curve](artifacts/pr_curve.png)

### Confusion Matrix

| Outcome | Logistic Regression | Random Forest |
|---|---:|---:|
| True Negative | 385 | 480 |
| False Positive | 145 | 50 |
| False Negative | 3 | 8 |
| True Positive | 96 | 91 |

Random Forest improves precision, average precision and macro F1 compared with the Logistic Regression baseline.

Although Random Forest has slightly lower recall, it reduces false positives from 145 to 50.

The relative business cost decreases from 160 to 90 units, representing a reduction of 43.75% under the assumed cost function.

## 9. Batch Inference

The batch inference interface loads the trained model and its preprocessing pipeline independently of the training process.

Execute:

```powershell
python -m serving.predict_batch --input data/processed/unseen.csv --output artifacts/predictions.csv
```

The input CSV must contain `record_id` and the following features:

- call_failure
- subscription_length
- seconds_of_use
- frequency_of_use
- frequency_of_sms
- distinct_called_numbers
- complains
- charge_amount
- age_group
- tariff_plan

The output contains:

| Field | Description |
|---|---|
| record_id | Unique input record identifier |
| churn_score | Model-generated churn score |
| churn_prediction | Predicted class, 0 or 1 |
| model | Selected model name |

The batch inference execution successfully processed all 629 test records without their target labels.

### Input Validation and Error Handling

The inference implementation validates required columns, duplicate record IDs, numeric values and permitted category codes.

Missing feature values are handled by the fitted imputers. Valid categories that were not observed during training are handled by the fitted one-hot encoder.

Large finite nonnegative integer values are accepted but should be investigated through monitoring. Negative, nonfinite and malformed feature values are rejected.

| Exit Code | Description |
|---|---|
| 0 | Successful execution |
| 2 | Invalid input or schema |
| 3 | Model loading, scoring or output failure |

Output files are replaced atomically after successful scoring. Failed jobs do not publish new predictions.

Consumers must check the exit status and use job-specific output filenames to avoid consuming stale results.

## 10. Performance Benchmarking

Execute:

```powershell
python -m serving.benchmark --input data/processed/unseen.csv --repeats 5
```

Benchmarking was performed using five independent Python processes. Each run includes process startup, model loading, input validation, inference and output file writing.

### Benchmark Results

| Run | Records | Execution Time (seconds) |
|---|---:|---:|
| 1 | 629 | 3.6537 |
| 2 | 629 | 3.4064 |
| 3 | 629 | 3.3145 |
| 4 | 629 | 3.2349 |
| 5 | 629 | 3.2808 |

| Metric | Result |
|---|---:|
| Total records processed across runs | 3,145 |
| Successful runs | 5 |
| Failed runs | 0 |
| Median execution time | 3.3145 seconds |
| Minimum execution time | 3.2349 seconds |
| Maximum execution time | 3.6537 seconds |
| Throughput | 186.20 records/second |

Throughput is calculated as the total number of successfully processed records divided by the total elapsed time of successful runs.

These measurements represent local batch execution performance on Windows 11, not production-cluster capacity or concurrent load performance.

## 11. Testing

Execute:

```powershell
python -m pytest -q
```

Observed result:

```text
.............. [100%]
14 passed in 4.86s
```

The automated tests cover:

- Batch prediction consistency.
- Missing feature values.
- Previously unseen valid categories.
- Extreme numeric values.
- Invalid and negative numeric values.
- Missing required columns.
- Duplicate record IDs.
- Model artifact failures.
- Invalid input handling.
- Dataset partition integrity.
- End-to-end training, evaluation and inference.

The automated tests use synthetic fixtures to verify software behaviour. Model evaluation and benchmark results are obtained from the actual Iranian Churn dataset.

## 12. Operational Monitoring and Reliability

The following monitoring approach is proposed for a production deployment. Continuous monitoring and automated retraining are not deployed as part of this local implementation.

| Monitoring Area | Proposed Metric |
|---|---|
| Numerical feature drift | PSI and Kolmogorov-Smirnov test |
| Categorical feature drift | PSI and category frequency changes |
| Data quality | Missing values and invalid input rates |
| System performance | Batch execution time and throughput |
| System reliability | Failed batches and error rates |
| Model performance | PR-AUC, precision, recall and F1-macro |
| Business performance | False-positive and false-negative costs |

The initial reference distributions should be obtained from the training dataset. Production observations should be compared with these reference distributions.

Drift alerts should initiate investigation rather than immediate retraining. Once fresh labels become available, model performance and business costs should be evaluated before deciding whether to retrain.

If model scoring fails, the batch job returns an appropriate error code and does not publish new predictions. Failed records can be reviewed manually or retried after resolving the underlying issue.

Only trusted model artifacts should be loaded using Joblib.

## 13. Limitations

- The dataset does not contain individual timestamps, preventing strict chronological partitioning.
- Actual customer identifiers are unavailable.
- The business cost ratio is an illustrative assumption.
- Benchmarking was performed on a local Windows machine.
- Dedicated robustness tests use synthetic fixtures.
- Continuous monitoring and automated retraining are proposed rather than deployed.

## 14. Conclusion

The implemented system demonstrates an end-to-end machine learning workflow, including data preparation, leakage prevention, model development, artifact serialization, batch inference and operational evaluation.

Random Forest was selected over Logistic Regression based on validation business cost. On the held-out test dataset, it achieved an average precision of 0.8099, a macro F1 score of 0.8507 and a relative business cost reduction of 43.75%.

The batch inference implementation achieved a measured throughput of 186.20 records per second, and all 14 automated tests passed successfully.

## 15. Academic Information

- Institution: BITS Pilani
- Programme: M.Sc. Data Science and Artificial Intelligence
- Course: Machine Learning Model Engineering
- Assignment: Graded Assignment 1
- Student: Ashutosh Kumar
- Student ID: 2025EM1200079

Repository:

https://github.com/aashutoshkmr/mini-production-ml-system

## 16. Acknowledgements

The project uses the publicly available Iranian Churn Dataset from the UCI Machine Learning Repository and concepts covered in the Machine Learning Model Engineering course materials.

AI assistance was used during implementation and documentation preparation. The reported experimental results were generated by executing the project locally.
