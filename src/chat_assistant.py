from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ChatIntent:
    patterns: tuple[str, ...]
    response: str


_INTENTS = (
    ChatIntent(
        (r"\b(emergency|urgent|chest pain|cannot breathe|trouble breathing|fainting)\b",),
        "I can’t assess urgent symptoms. Please contact your local emergency service or seek urgent medical care now.",
    ),
    ChatIntent(
        (
            r"\b(treatment|treat|medicine|medication|drug|cure|diagnos|symptom|what should i do|medical advice)\b",
            r"\b(should i|do i have|am i sick)\b",
        ),
        "I can explain CKDGuard and its fields, but I can’t diagnose, interpret personal symptoms, or recommend treatment or medication. Please discuss health concerns and test results with a qualified healthcare professional.",
    ),
    ChatIntent(
        (r"\b(risk|high|moderate|low)\b", r"\b(category|level|threshold|group)\b"),
        "CKDGuard labels its estimated probability Low (below 35%), Moderate (35% to below 70%), or High (70% and above). These are app categories, not clinical risk guidelines, and should not be used alone to make care decisions.",
    ),
    ChatIntent(
        (
            r"\b(form|use|enter|submit|screen|analy[sz]e|assessment)\b",
            r"\b(how|where|which)\b",
        ),
        "On CKD Prediction, enter the available clinical values, choose the listed options for categorical fields, and select Analyze. Leave unknown values blank rather than guessing. You can review saved screenings on the Dashboard.",
    ),
    ChatIntent(
        (
            r"\b(albumin|creatinine|hemoglobin|haemoglobin|specific gravity|blood pressure|bp|glucose|urea|sodium|potassium|red blood cells|white blood cells|pus cells|bacteria|urine|lab|test|parameter|field)\b",
        ),
        "The form includes routine blood and urine measurements and health-history fields. For example, serum creatinine and blood urea are blood-test measurements, while albumin and specific gravity are urine-test fields. Enter results and units as shown by your lab or clinician; don’t estimate unclear values.",
    ),
    ChatIntent(
        (
            r"\b(result|prediction|probability|score|percent|percentage)\b",
            r"\b(mean|means|interpret|understand|accurate|accuracy)\b",
        ),
        "The result is a model estimate based on the values entered, not a diagnosis or a guarantee. A clinician should interpret it with the person’s history and other tests. If information is missing or entered incorrectly, the estimate may be less useful.",
    ),
    ChatIntent(
        (r"\b(ckd|kidney disease|chronic kidney|kidneys)\b",),
        "CKD means chronic kidney disease: ongoing kidney damage or reduced kidney function. Assessment depends on clinical history and appropriate tests over time. CKDGuard is only a screening aid, not a diagnostic tool; a healthcare professional should interpret any result.",
    ),
    ChatIntent(
        (r"\b(model|machine learning|trained|feature|importance|dataset)\b",),
        "CKDGuard uses a machine-learning ensemble trained on a public CKD dataset. Its displayed metrics describe evaluation on a held-out dataset split and don’t guarantee performance for an individual or clinical setting. Feature importance summarizes the model globally; it does not explain an individual result or show causation.",
    ),
    ChatIntent(
        (r"\b(dashboard|history|saved|screenings|assessment history)\b",),
        "The Dashboard summarizes screenings saved under your signed-in account. Use CKD Prediction to submit another assessment. Avoid entering identifying information unless your organization has approved this system for that use.",
    ),
    ChatIntent(
        (r"\b(login|sign ?up|account|password|forgot|register)\b",),
        "Use your registered phone number and password to sign in. Create an account from Sign Up, or use Forgot Password to reset the password for a registered phone number.",
    ),
)

_COMPILED_INTENTS = tuple(
    (tuple(re.compile(pattern, re.IGNORECASE) for pattern in intent.patterns), intent.response)
    for intent in _INTENTS
)


def answer_question(question: str) -> str:
    """Return the closest supported CKDGuard help answer without external services."""
    normalized = re.sub(r"\s+", " ", question).strip()
    if not normalized:
        return "Please enter a question about CKDGuard or its screening information."

    scored = [
        (sum(bool(pattern.search(normalized)) for pattern in patterns), response)
        for patterns, response in _COMPILED_INTENTS
    ]
    score, response = max(scored, key=lambda item: item[0])
    if score:
        return response
    return (
        "I can help explain CKD, CKDGuard results and risk categories, the prediction form and clinical fields, "
        "the model, the Dashboard, or account access. I can’t provide diagnosis or treatment advice."
    )
