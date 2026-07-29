# Credit Card Fraud Detection using Machine Learning

## Overview

This project implements a machine learning pipeline to detect fraudulent credit card transactions using the Credit Card Fraud Detection dataset. Due to the highly imbalanced nature of the dataset, class weighting and ROC-AUC evaluation are used to build and assess the models effectively.

## Dataset

- **Dataset:** Credit Card Fraud Detection
- **Total Transactions:** 284,807
- **Fraudulent Transactions:** 492
- **Legitimate Transactions:** 284,315

The dataset contains anonymized features (`V1`–`V28`), along with `Time`, `Amount`, and the target variable `Class`.

- **Class 0:** Legitimate Transaction
- **Class 1:** Fraudulent Transaction

## Features

- Data preprocessing
- Data visualization
- Feature scaling using StandardScaler
- Feature normalization
- Handling class imbalance with sample weights
- Decision Tree Classifier
- Linear Support Vector Machine (SVM)
- ROC-AUC evaluation
- Confusion Matrix
- Classification Report
- 5-Fold Cross Validation

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn

## Project Workflow

1. Load the dataset
2. Explore and visualize the data
3. Analyze feature correlations
4. Standardize numerical features
5. Normalize feature values
6. Split data into training and testing sets
7. Compute balanced sample weights
8. Train Decision Tree model
9. Train Linear SVM model
10. Evaluate model performance using ROC-AUC
11. Generate Confusion Matrix and Classification Report
12. Perform 5-Fold Cross Validation

## Models

### Decision Tree Classifier

- Maximum Depth: 4
- Balanced sample weights
- Evaluated using ROC-AUC

### Linear Support Vector Machine

- Balanced class weights
- Hinge Loss
- Evaluated using ROC-AUC

## Evaluation Metrics

The following evaluation metrics are used:

- ROC-AUC Score
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report
- Cross Validation Score

## Libraries

```python
pandas
matplotlib
scikit-learn
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Usman444793/credit-card-fraud-detection.git
```

Move into the project directory:

```bash
cd credit-card-fraud-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python fraud_detection.py
```

## Results

The project compares the performance of:

- Decision Tree Classifier
- Linear Support Vector Machine (SVM)

Performance is measured using ROC-AUC and other classification metrics suitable for highly imbalanced datasets.

## Future Improvements

- Random Forest Classifier
- XGBoost
- Hyperparameter Tuning
- ROC Curve Visualization
- Feature Importance Analysis
- Model Deployment using Flask or FastAPI

## Learning Outcomes

Through this project, I learned:

- Data preprocessing techniques
- Handling imbalanced datasets
- Feature scaling and normalization
- Supervised machine learning
- Decision Tree classification
- Support Vector Machines
- Model evaluation using ROC-AUC
- Cross Validation
- Building an end-to-end machine learning pipeline

## Author

**Muhammad Usman Amjad**

- GitHub: https://github.com/Usman444793
- LinkedIn: www.linkedin.com/in/muhammad-usman-amjad
