# CKD Prediction System Architecture

## Overview

The CKD prediction project follows a simple machine learning application workflow:

1. Load the clinical dataset
2. Clean and transform the data
3. Train an ensemble model
4. Save the trained artifact
5. Serve the model through a Flask web app
6. Accept patient values and return prediction results

## Flow Diagram

```text
Clinical Data --> Data Loader --> Feature Preprocessing --> Model Training --> Saved Model
                                                                      |
                                                                      v
                                                          Flask Application
                                                                      |
                                                                      v
                                               User Input / API Request --> Prediction Output
```

## Components

### 1. Data Loader
The data loader fetches the kidney disease dataset and stores it locally under the `data/` folder.

### 2. Model Pipeline
The model pipeline handles:

- numeric vs. categorical feature detection
- missing value imputation
- standard scaling for numeric features
- one-hot encoding for categorical features
- stacking ensemble training

### 3. Trained Model Artifact
The trained model is saved as:

```text
artifacts/ckd_model.joblib
```

### 4. Flask App
The Flask app exposes:

- `/` for the web form
- `/predict` for HTML form submission
- `/api/predict` for JSON API requests

## Benefits

- Simple structure
- Easy to understand
- Rapid deployment
- Suitable for assignments and demo projects
