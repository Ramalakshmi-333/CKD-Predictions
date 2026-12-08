# Chronic Kidney Disease (CKD) Prediction Using Machine Learning

This project implements a machine learning solution to predict Chronic Kidney Disease (CKD) using routine clinical attributes such as blood pressure, serum creatinine, hemoglobin, albumin, and other lab values.

## Project Objective

The goal is to build a fast and reliable screening system that predicts CKD risk from routine clinical data, helping clinicians flag high-risk patients for nephrology referral and early treatment.

## Key Features

- Data cleaning and preprocessing for mixed clinical features
- Missing value handling for numeric and categorical values
- Outlier-aware preprocessing strategy
- Model training with a stacking ensemble
- CKDGuard dashboard with clinical inputs grouped by patient, urine, blood, and other details
- Clinic dashboard with date-range filtering, screening and risk charts, recent patient screenings, and CSV/PDF report downloads
- Dark navy and cyan interface with model comparison charts and test-split performance indicators
- Interactive global feature-importance chart, aggregated from the Random Forest component
- Animated progress indicator while a prediction is being processed
- Phone-number and password sign-in and account creation
- CKDGuard AI Assistant for local, app-specific help with CKD terms, screening results, form fields, and account use
- API endpoint for integration into other systems

## Model Overview

The pipeline uses:

- Random Forest Classifier
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Stacking ensemble with Logistic Regression as the final estimator

This stacking approach combines several models to improve robustness and recall for CKD-positive predictions.
The dashboard compares each base estimator and the stacking ensemble using the same held-out test split. Feature importance is a global Random Forest measure, not an explanation of an individual prediction or evidence of causation.

## Dataset

The project uses a public CKD dataset from a GitHub-hosted CSV version based on the well-known UCI Chronic Kidney Disease dataset.

## Installation

1. Clone or open the project directory.
2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Training the Model

Run:

```bash
python src/train_model.py
```

This loads the dataset, trains the model, and saves the trained artifact to `artifacts/ckd_model.joblib`.

## Running the App

Set a stable, strong Flask session secret in the project's `.env` file before starting the server. To generate a 64-character hexadecimal secret in PowerShell, run this once and save the output as `FLASK_SECRET_KEY` in `.env`:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

Do not generate a new secret on every run: changing it invalidates existing browser sessions and open login forms. Then start the app from the project directory with:

```powershell
python app.py
```

For deployments, configure `FLASK_SECRET_KEY` in the environment or deployment secret manager. The app will not start if it is missing or shorter than 32 characters.

Password reset and existing-account email migration send one-time codes using Gmail SMTP. Sign-in and account creation use a phone number and password and do not require Gmail configuration. To enable email recovery, in Google Account settings enable 2-Step Verification and create an App Password for this application. Use that App Password, not your normal Gmail password. Add these values to the local `.env` file:

```dotenv
GMAIL_SMTP_USER=your-gmail-address@gmail.com
GMAIL_SMTP_APP_PASSWORD=your-16-character-gmail-app-password
```

For a local setup, copy `.env.example` to `.env`, replace the example values, and set a strong `FLASK_SECRET_KEY`. The `.env` file is ignored by Git; do not commit credentials. Restart the app after changing `.env`.

New accounts sign up and sign in using their phone number and password; an email address is optional and can be added later for recovery. Existing accounts continue to use their phone number and password. Email verification codes expire after five minutes; resend requests are rate limited.

Then visit:

- http://127.0.0.1:5000/

## Deploying on Render

The repository includes a `render.yaml` blueprint. In Render, create a new Blueprint from this repository; it installs `requirements.txt`, runs the Flask app with Gunicorn, and generates `FLASK_SECRET_KEY` for the service.

The trained model bundle in `artifacts/ckd_model.joblib` is required and is included in the repository. Local environment files and the SQLite database are excluded from new commits. Render's local filesystem is not durable by default, so configure persistent database storage before relying on saved accounts or screening records. Do not deploy real patient information or credentials in the repository.

The prediction form groups the main clinical inputs into clear sections. Numeric results use numeric fields, and common categorical values use dropdowns. Each field shows its expected unit and an indicative reference value or interval where appropriate; these are general guides, so use the units and results from the original lab report. The interface is responsive for desktop and mobile screens.

After analysis, the results page displays a probability chart comparing the model's CKD and No CKD estimates for that submitted patient report. These are screening estimates, not a clinical diagnosis.

The CKDGuard AI Assistant answers supported app-help questions locally using a curated knowledge base; chat questions are not sent to an external AI provider or stored. It is not a medical-advice or diagnostic service.

## API Usage

You can call the JSON prediction endpoint with a patient record:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 48,
    "bp": 80,
    "sg": 1.02,
    "al": 1,
    "su": 0,
    "rbc": "normal",
    "pc": "normal",
    "pcc": "notpresent",
    "ba": "notpresent",
    "bgr": 121,
    "bu": 36,
    "sc": 1.2,
    "sod": "",
    "pot": "",
    "hemo": 15.4,
    "pcv": 44,
    "wc": 7800,
    "rc": 5.2,
    "htn": "yes",
    "dm": "yes",
    "cad": "no",
    "appet": "good",
    "pe": "no",
    "ane": "no"
  }'
```

Example response:

```json
{
  "prediction": "CKD",
  "probability": 0.9481,
  "probability_percent": 94.81
}
```

## Project Structure

```text
mlproj/
├── app.py
├── README.md
├── requirements.txt
├── artifacts/
│   └── ckd_model.joblib
├── data/
│   └── kidney_disease.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model_pipeline.py
│   └── train_model.py
├── static/
├── templates/
│   ├── index.html
│   └── result.html
└── .venv/     (optional local virtual environment)
```

## Future Enhancements

- Improve UI layout and data validation
- Add model explainability with SHAP or feature importance plots
- Integrate real clinical database support
- Add Docker deployment for easier hosting
- Add patient history tracking and visualization

## Conclusion

This project demonstrates how machine learning can support early diagnosis of chronic kidney disease using routine laboratory data. By emphasizing a screening-oriented approach and combining multiple classifiers, the model is useful as a clinical decision-support tool.
