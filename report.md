# Chronic Kidney Disease Prediction Using Machine Learning

## 1. Introduction

Chronic Kidney Disease (CKD) is a serious long-term condition that often develops silently over time. Early detection is critical because timely treatment can prevent progression to dialysis, kidney failure, and other severe complications. In clinical practice, blood and urine test values are widely available and provide useful signals for identifying CKD risk.

This project focuses on building a prediction system that evaluates a patient’s routine laboratory features and estimates the likelihood of CKD using machine learning.

## 2. Motivation

The motivation for the project is to support early diagnosis and reduce the burden of late-stage kidney disease. Many patients do not show obvious symptoms in the early stages, making screening tools valuable in primary care and hospital settings. A model that can analyze routine medical data quickly and accurately can support healthcare professionals in making earlier referrals and decisions.

## 3. Objectives

The main objectives of the project are:

- Clean and preprocess medical data with mixed values and missing entries
- Handle missing values and clinical inconsistencies
- Apply machine learning models for CKD classification
- Improve prediction reliability using an ensemble approach
- Provide a simple web interface for prediction use

## 4. Problem Statement

Clinical datasets often contain missing values, outliers, and mixed numerical and categorical variables. Traditional models may struggle when these issues are not handled correctly. Moreover, medical prediction systems need to be careful about false negatives, because missing a CKD case can delay treatment.

## 5. Methodology

The system uses the following approach:

1. Dataset loading from a CSV source
2. Target label standardization
3. Missing value handling
4. Encoding of categorical variables
5. Scaling of numerical features
6. Training multiple machine learning models
7. Combining them using a stacking ensemble
8. Evaluating model metrics and saving the final model
9. Deploying the model in a Flask application

## 6. Machine Learning Models Used

This project uses a stacking classifier composed of:

- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

The final classifier is Logistic Regression, which combines the base model predictions to produce the final CKD decision.

## 7. Advantages of the Proposed System

- Handles both numerical and categorical clinical features
- Uses a robust ensemble framework
- Improves decision support for early screening
- Works with a lightweight Flask interface
- Can be extended to hospital or clinic systems

## 8. Applications

This model can be used in:

- Primary care screening
- Hospital diagnostic support
- Telemedicine and remote health checkups
- Public health risk monitoring

## 9. Results

The project successfully trains the model and produces high classification performance on the dataset split used for evaluation. The final model achieves strong accuracy, precision, recall, and F1-score, which makes it suitable for a screening-based medical decision support system.

## 10. Conclusion

Chronic Kidney Disease prediction using machine learning provides a practical and valuable tool for early detection of kidney disease. By analyzing routine clinical information, the system can help identify high-risk cases before severe complications develop. This assignment demonstrates the value of combining clinical data preprocessing and ensemble learning techniques in a functional health prediction project.
