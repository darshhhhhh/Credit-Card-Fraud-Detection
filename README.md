# Credit Card Fraud Detection using Machine Learning

An end-to-end machine learning project for detecting fraudulent credit card transactions using imbalanced classification techniques, model comparison, threshold tuning, and a raw transaction prediction pipeline.

## Project Overview

Credit card fraud detection is a binary classification problem where the goal is to classify each transaction as either:

* `0` — Genuine transaction
* `1` — Fraudulent transaction

The dataset used in this project is highly imbalanced, meaning genuine transactions are far more common than fraudulent ones. Because of this, accuracy alone is not a reliable evaluation metric. The project focuses on precision, recall, F1-score, ROC-AUC, PR-AUC, and confusion matrix analysis.

## Dataset

Dataset used: Credit Card Fraud Detection
Source: Kaggle — MLG-ULB Credit Card Fraud Detection

The dataset contains anonymized credit card transaction features:

* `Time`
* `V1` to `V28`
* `Amount`
* `Class`

The `V1` to `V28` features are PCA-transformed for privacy reasons.

Dataset summary:

| Class | Meaning |   Count |
| ----- | ------- | ------: |
| 0     | Genuine | 284,315 |
| 1     | Fraud   |     492 |

Total transactions: 284,807

Fraudulent transactions represent only about 0.17% of the dataset, making this a highly imbalanced classification problem.

## Project Workflow

The project follows a complete machine learning pipeline:

1. Data loading and validation
2. Exploratory data analysis
3. Class imbalance analysis
4. Feature preprocessing
5. Train-test split with stratification
6. Feature scaling using RobustScaler
7. Baseline Logistic Regression model
8. Logistic Regression with class weights
9. Random Forest model
10. Threshold tuning
11. Model comparison
12. Raw transaction prediction pipeline

## Folder Structure

```text
Credit Card Fraud Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── outputs/
│   ├── figures/
│   └── reports/
│
├── src/
│   ├── check_data.py
│   ├── eda.py
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── train_class_weight.py
│   ├── threshold_tuning.py
│   ├── train_random_forest.py
│   ├── threshold_tuning_random_forest.py
│   ├── create_sample_input.py
│   ├── compare_sample_predictions.py
│   ├── create_raw_sample_input.py
│   ├── predict.py
│   ├── predict_raw.py
│   ├── compare_raw_predictions.py
│   └── model_comparison.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn
* Matplotlib
* Joblib
* Imbalanced-learn
* XGBoost

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

For Windows PowerShell:

```bash
.venv\Scripts\activate
```

If PowerShell blocks script execution, run:

```bash
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Setup

Download the dataset from Kaggle and place the file here:

```text
data/raw/creditcard.csv
```

The dataset is not included in this repository because of file size and storage limitations.

## How to Run the Project

### 1. Check Dataset

```bash
python src/check_data.py
```

This verifies that the dataset is loaded correctly and displays the class distribution.

### 2. Run Exploratory Data Analysis

```bash
python src/eda.py
```

This generates class distribution and amount distribution outputs.

Generated files:

```text
outputs/figures/class_distribution.png
outputs/figures/amount_distribution.png
outputs/reports/class_distribution.csv
outputs/reports/amount_statistics.csv
```

### 3. Preprocess Data

```bash
python src/data_preprocessing.py
```

This performs:

* Feature-target split
* Stratified train-test split
* Scaling of `Time` and `Amount`
* Saving processed train-test files
* Saving the fitted RobustScaler

### 4. Train Baseline Logistic Regression

```bash
python src/train.py
```

### 5. Train Logistic Regression with Class Weight

```bash
python src/train_class_weight.py
```

### 6. Tune Threshold for Class-Weighted Logistic Regression

```bash
python src/threshold_tuning.py
```

### 7. Train Random Forest Model

```bash
python src/train_random_forest.py
```

### 8. Tune Threshold for Random Forest

```bash
python src/threshold_tuning_random_forest.py
```

### 9. Generate Model Comparison

```bash
python src/model_comparison.py
```

### 10. Run Raw Transaction Prediction

Create raw sample transactions:

```bash
python src/create_raw_sample_input.py
```

Run prediction on raw transactions:

```bash
python src/predict_raw.py --input data/processed/raw_sample_transactions.csv
```

Compare predictions with actual labels:

```bash
python src/compare_raw_predictions.py
```

## Model Performance

| Model                            | Threshold | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| -------------------------------- | --------: | --------: | -----: | -------: | ------: | -----: |
| Logistic Regression Baseline     |      0.50 |    0.8289 | 0.6429 |   0.7241 |  0.9572 | 0.7388 |
| Logistic Regression Class Weight |      0.50 |    0.0609 | 0.9184 |   0.1142 |  0.9720 | 0.7175 |
| Random Forest Default            |      0.50 |    0.9600 | 0.7347 |   0.8324 |  0.9529 | 0.8597 |
| Random Forest Tuned              |      0.30 |    0.9318 | 0.8367 |   0.8817 |  0.9529 | 0.8597 |

## Best Model

The best-performing model was:

```text
Random Forest with threshold tuning
```

Final selected threshold:

```text
0.30
```

Final performance:

| Metric    |  Score |
| --------- | -----: |
| Precision | 0.9318 |
| Recall    | 0.8367 |
| F1-score  | 0.8817 |
| PR-AUC    | 0.8597 |

The tuned Random Forest model caught 82 out of 98 fraud cases in the test set while producing only 6 false fraud alerts.

## Key Learnings

This project demonstrates:

* Handling highly imbalanced datasets
* Why accuracy is misleading in fraud detection
* Using stratified train-test splitting
* Applying RobustScaler correctly without data leakage
* Comparing baseline and advanced models
* Using class weights for imbalance handling
* Performing threshold tuning
* Evaluating models using precision, recall, F1-score, ROC-AUC, and PR-AUC
* Building a raw transaction prediction pipeline

## Results and Visualizations

The project generates several useful outputs:

```text
outputs/figures/class_distribution.png
outputs/figures/amount_distribution.png
outputs/figures/logistic_regression_baseline_confusion_matrix.png
outputs/figures/logistic_regression_class_weight_confusion_matrix.png
outputs/figures/random_forest_confusion_matrix.png
outputs/figures/random_forest_feature_importance.png
outputs/figures/precision_recall_curve_class_weight.png
outputs/figures/precision_recall_curve_random_forest.png
outputs/figures/model_comparison.png
```

## Final Prediction Pipeline

The final prediction pipeline works as follows:

```text
Raw transaction CSV
        ↓
Validate required columns
        ↓
Scale Time and Amount using saved RobustScaler
        ↓
Load trained Random Forest model
        ↓
Apply tuned threshold of 0.30
        ↓
Predict Genuine or Fraud
        ↓
Save prediction results
```

## Example Prediction Output

```text
prediction_label
Fraud      5
Genuine    5
```

The raw sample prediction comparison achieved:

```text
10 correct predictions out of 10 sample transactions
```

## Future Improvements

Possible future improvements include:

* Hyperparameter tuning with GridSearchCV or RandomizedSearchCV
* XGBoost or LightGBM model comparison
* SMOTE-based oversampling
* Model calibration
* Streamlit web application
* MLflow experiment tracking
* Dockerization
* Deployment using FastAPI

## Resume Highlight

Built an end-to-end Credit Card Fraud Detection system using Logistic Regression and Random Forest on a highly imbalanced transaction dataset. Applied feature scaling, class-weight handling, threshold tuning, model comparison, and raw transaction prediction pipeline, achieving 0.9318 precision, 0.8367 recall, and 0.8817 F1-score with the tuned Random Forest model.
