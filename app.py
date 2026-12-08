from __future__ import annotations

import datetime
import csv
import hashlib
import hmac
import io
import os
import re
import secrets
import sqlite3
import smtplib
import ssl
from email.message import EmailMessage
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from flask import Flask, abort, jsonify, make_response, redirect, render_template, request, send_file, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from src.chat_assistant import answer_question
from src.model_pipeline import load_model_bundle, predict_from_input

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "users.db"
load_dotenv(PROJECT_ROOT / ".env")

app = Flask(__name__)
secret_key = os.environ.get("FLASK_SECRET_KEY")
if not secret_key or len(secret_key) < 32:
    raise RuntimeError(
        "Set FLASK_SECRET_KEY to a randomly generated secret with at least 32 characters."
    )
app.secret_key = secret_key

IMPORTANT_FEATURES = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "rbc",
    "pc",
    "pcc",
    "ba",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wc",
    "rc",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
]

FEATURE_GROUPS = [
    {
        "key": "patient",
        "title": "Patient Details",
        "subtitle": "Basic patient information",
        "icon": "person",
        "fields": [
            ("age", "Age", "number", None),
            ("bp", "Blood Pressure", "number", None),
            ("htn", "Hypertension", "select", [("yes", "Yes"), ("no", "No")]),
            ("dm", "Diabetes Mellitus", "select", [("yes", "Yes"), ("no", "No")]),
        ],
    },
    {
        "key": "urine",
        "title": "Urine Test Parameters",
        "subtitle": "Urine analysis results",
        "icon": "drop",
        "fields": [
            (
                "sg",
                "Specific Gravity",
                "select",
                [(value, value) for value in ("1.005", "1.010", "1.015", "1.020", "1.025")],
            ),
            ("al", "Albumin", "select", [(str(value), str(value)) for value in range(6)]),
            ("su", "Sugar", "select", [(str(value), str(value)) for value in range(6)]),
            ("rbc", "Red Blood Cells", "select", [("normal", "Normal"), ("abnormal", "Abnormal")]),
            ("pc", "Pus Cells", "select", [("normal", "Normal"), ("abnormal", "Abnormal")]),
            ("pcc", "Pus Cell Clumps", "select", [("present", "Present"), ("notpresent", "Not present")]),
            ("ba", "Bacteria", "select", [("present", "Present"), ("notpresent", "Not present")]),
        ],
    },
    {
        "key": "blood",
        "title": "Blood Test Parameters",
        "subtitle": "Blood examination results",
        "icon": "blood",
        "fields": [
            ("bgr", "Blood Glucose Random", "number", None),
            ("hemo", "Hemoglobin", "number", None),
            ("bu", "Blood Urea", "number", None),
            ("pcv", "Packed Cell Volume", "number", None),
            ("sc", "Serum Creatinine", "number", None),
            ("wc", "White Blood Cells", "number", None),
            ("sod", "Sodium", "number", None),
            ("rc", "Red Blood Cells", "number", None),
            ("pot", "Potassium", "number", None),
        ],
    },
    {
        "key": "other",
        "title": "Other Clinical Information",
        "subtitle": "Additional patient details",
        "icon": "clipboard",
        "fields": [
            ("cad", "Coronary Artery Disease", "select", [("yes", "Yes"), ("no", "No")]),
            ("appet", "Appetite", "select", [("good", "Good"), ("poor", "Poor")]),
            ("pe", "Pedal Edema", "select", [("yes", "Yes"), ("no", "No")]),
            ("ane", "Anemia", "select", [("yes", "Yes"), ("no", "No")]),
        ],
    },
]

FIELD_GUIDANCE = {
    "age": ("years", "Not applicable; age is a model input."),
    "bp": ("mmHg", "Typical adult: below 120/80 mmHg; interpretation depends on systolic/diastolic."),
    "htn": ("yes/no", "Typical: No."),
    "dm": ("yes/no", "Typical: No."),
    "sg": ("unitless", "Typical: 1.005-1.030."),
    "al": ("grade (0-5)", "Typical: 0 (negative)."),
    "su": ("grade (0-5)", "Typical: 0 (negative)."),
    "rbc": ("qualitative", "Typical: Normal."),
    "pc": ("qualitative", "Typical: Normal."),
    "pcc": ("qualitative", "Typical: Not present."),
    "ba": ("qualitative", "Typical: Not present."),
    "bgr": ("mg/dL", "Typical random glucose: about 70-140 mg/dL; meal timing matters."),
    "hemo": ("g/dL", "Adults: about 12-17 g/dL; varies by sex and lab."),
    "bu": ("mg/dL", "Urea: about 15-40 mg/dL; check whether the report lists urea or BUN."),
    "pcv": ("%", "Adults: about 36-53%; varies by sex and lab."),
    "sc": ("mg/dL", "Adults: about 0.6-1.3 mg/dL; varies by sex and lab."),
    "wc": ("cells/µL", "Typical: about 4,000-11,000 cells/µL."),
    "rc": ("million cells/µL", "Adults: about 4.0-5.9 million cells/µL; varies by sex and lab."),
    "sod": ("mEq/L", "Typical: 135-145 mEq/L."),
    "pot": ("mEq/L", "Typical: 3.5-5.0 mEq/L."),
    "cad": ("yes/no", "Typical: No."),
    "appet": ("qualitative", "Typical: Good."),
    "pe": ("yes/no", "Typical: No."),
    "ane": ("yes/no", "Typical: No."),
}

RESET_CODE_TTL_SECONDS = 300
RESET_RESEND_COOLDOWN_SECONDS = 60
RESET_MAX_ATTEMPTS = 5
RESET_IP_LIMIT = 5
RESET_IP_WINDOW_SECONDS = 3600
OTP_TOKEN_TABLES = {
    "password_reset_tokens",
    "account_migration_tokens",
}


def normalize_email(value: str) -> str:
    return (value or "").strip().lower()


def valid_email(value: str) -> bool:
    return (
        len(value) <= 254
        and re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value, re.ASCII) is not None
        and not value.lower().endswith("@ckd.local")
    )


def normalize_phone_number(value: str) -> str:
    if value is None:
        return ""
    cleaned = "".join(ch for ch in str(value).strip() if ch.isdigit() or ch in "+")
    return cleaned.replace("+", "")


def reset_code_hash(email: str, code: str) -> str:
    value = f"{email}:{code}".encode("utf-8")
    return hmac.new(app.secret_key.encode("utf-8"), value, hashlib.sha256).hexdigest()


def gmail_smtp_configured() -> bool:
    username = os.environ.get("GMAIL_SMTP_USER", "").strip()
    app_password = os.environ.get("GMAIL_SMTP_APP_PASSWORD", "").strip()
    return bool(
        username
        and app_password
        and not username.lower().startswith(("your_", "your-", "replace-with"))
        and not app_password.lower().startswith(("your_", "your-", "replace-with"))
    )


def send_email_otp(email_address: str, code: str, subject: str, purpose: str) -> None:
    username = os.environ.get("GMAIL_SMTP_USER", "").strip()
    app_password = os.environ.get("GMAIL_SMTP_APP_PASSWORD", "").strip()
    if not gmail_smtp_configured():
        raise RuntimeError("Gmail SMTP settings are incomplete.")

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = username
    message["To"] = email_address
    message.set_content(
        f"Your {purpose} verification code is {code}. It expires in 5 minutes. "
        "If you did not request this, you can ignore this email."
    )

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as smtp:
        smtp.starttls(context=ssl.create_default_context())
        smtp.login(username, app_password)
        smtp.send_message(message)


def issue_email_otp(
    conn: sqlite3.Connection,
    email_address: str,
    now: int,
    subject: str,
    purpose: str,
    token_table: str = "password_reset_tokens",
) -> bool:
    if token_table not in OTP_TOKEN_TABLES:
        raise ValueError("Unsupported email OTP token table.")
    token = conn.execute(
        f"SELECT last_sent_at FROM {token_table} WHERE email = ?",
        (email_address,),
    ).fetchone()
    if token is not None and now - token["last_sent_at"] < RESET_RESEND_COOLDOWN_SECONDS:
        return False

    code = f"{secrets.randbelow(1_000_000):06d}"
    code_hash = reset_code_hash(email_address, code)
    conn.execute(
        f"""
        INSERT INTO {token_table} (email, code_hash, expires_at, attempts, last_sent_at)
        VALUES (?, ?, ?, 0, ?)
        ON CONFLICT(email) DO UPDATE SET
            code_hash = excluded.code_hash,
            expires_at = excluded.expires_at,
            attempts = 0,
            last_sent_at = excluded.last_sent_at
        """,
        (email_address, code_hash, now + RESET_CODE_TTL_SECONDS, now),
    )
    conn.commit()

    try:
        send_email_otp(email_address, code, subject, purpose)
    except (OSError, RuntimeError, smtplib.SMTPException) as exc:
        app.logger.error("Email OTP delivery failed: %s", type(exc).__name__)
        conn.execute(
            f"DELETE FROM {token_table} WHERE email = ? AND code_hash = ?",
            (email_address, code_hash),
        )
        conn.commit()
        return False
    return True


def email_otp_ip_limited(conn: sqlite3.Connection, now: int) -> bool:
    ip_hash = hmac.new(
        app.secret_key.encode("utf-8"),
        (request.remote_addr or "unknown").encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    conn.execute(
        "DELETE FROM password_reset_requests WHERE created_at <= ?",
        (now - RESET_IP_WINDOW_SECONDS,),
    )
    request_count = conn.execute(
        "SELECT COUNT(*) FROM password_reset_requests WHERE ip_hash = ?",
        (ip_hash,),
    ).fetchone()[0]
    if request_count >= RESET_IP_LIMIT:
        return True
    conn.execute(
        "INSERT INTO password_reset_requests (ip_hash, created_at) VALUES (?, ?)",
        (ip_hash, now),
    )
    return False


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_db_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            email TEXT UNIQUE,
            phone_number TEXT UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            email TEXT PRIMARY KEY,
            code_hash TEXT NOT NULL,
            expires_at INTEGER NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            last_sent_at INTEGER NOT NULL
        )
        """
    )
    token_columns = [
        row[1] for row in conn.execute("PRAGMA table_info(password_reset_tokens)").fetchall()
    ]
    if "email" not in token_columns:
        conn.execute("DROP TABLE password_reset_tokens")
        conn.execute(
            """
            CREATE TABLE password_reset_tokens (
                email TEXT PRIMARY KEY,
                code_hash TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_sent_at INTEGER NOT NULL
            )
            """
        )
    for token_table in ("account_migration_tokens",):
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {token_table} (
                email TEXT PRIMARY KEY,
                code_hash TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_sent_at INTEGER NOT NULL
            )
            """
        )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS password_reset_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ip_hash TEXT NOT NULL,
            created_at INTEGER NOT NULL
        )
        """
    )

    columns = [row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()]
    if "phone_number" not in columns:
        conn.execute(
            """
            CREATE TABLE users_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE,
                email TEXT UNIQUE,
                phone_number TEXT UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        rows = conn.execute(
            "SELECT id, username, email, password_hash, created_at FROM users"
        ).fetchall()

        for row in rows:
            legacy_phone = normalize_phone_number(row["username"]) or normalize_phone_number(row["email"]) or f"legacy{row['id']}"
            username_value = row["username"] if row["username"] else legacy_phone
            email_value = row["email"] or f"{legacy_phone}@ckd.local"
            conn.execute(
                "INSERT INTO users_new (id, username, email, phone_number, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    row["id"],
                    username_value,
                    email_value,
                    legacy_phone,
                    row["password_hash"],
                    row["created_at"],
                ),
            )

        conn.execute("DROP TABLE users")
        conn.execute("ALTER TABLE users_new RENAME TO users")

    seed_users = [
        ("9876543210", "admin123"),
        ("9876500000", "ckd2026"),
    ]

    for phone_number, password in seed_users:
        normalized_phone = normalize_phone_number(phone_number)
        conn.execute(
            "INSERT OR IGNORE INTO users (username, email, phone_number, password_hash) VALUES (?, ?, ?, ?)",
            (normalized_phone, f"{normalized_phone}@ckd.local", normalized_phone, generate_password_hash(password)),
        )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            user TEXT NOT NULL,
            age REAL,
            bp REAL,
            sg REAL,
            al REAL,
            su REAL,
            rbc TEXT,
            pc TEXT,
            pcc TEXT,
            ba TEXT,
            bgr REAL,
            bu REAL,
            sc REAL,
            sod REAL,
            pot REAL,
            hemo REAL,
            pcv REAL,
            wc REAL,
            rc REAL,
            htn TEXT,
            dm TEXT,
            cad TEXT,
            appet TEXT,
            pe TEXT,
            ane TEXT,
            result TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            probability REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    pred_count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    if pred_count == 0:
        now = datetime.datetime.now(datetime.timezone.utc)
        sample_preds = [
            ("P-1042", "9876543210", 67.0, 150.0, 1.010, 3.0, 0.0, "normal", "abnormal", "present", "notpresent", 180.0, 52.0, 2.4, 134.0, 4.8, 10.2, 32.0, 8400.0, 3.8, "yes", "yes", "no", "poor", "yes", "no", "CKD", "High", 0.942, (now - datetime.timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S")),
            ("P-1041", "9876543210", 45.0, 128.0, 1.020, 1.0, 0.0, "normal", "normal", "notpresent", "notpresent", 108.0, 28.0, 0.9, 140.0, 4.2, 14.8, 44.0, 7200.0, 5.0, "no", "no", "no", "good", "no", "no", "No CKD", "Low", 0.125, (now - datetime.timedelta(days=5)).strftime("%Y-%m-%d %H:%M:%S")),
            ("P-1040", "9876543210", 58.0, 142.0, 1.015, 2.0, 1.0, "normal", "normal", "notpresent", "notpresent", 145.0, 42.0, 1.7, 137.0, 4.4, 11.6, 36.0, 7800.0, 4.2, "yes", "no", "no", "good", "no", "no", "CKD", "Moderate", 0.584, (now - datetime.timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S")),
            ("P-1039", "9876543210", 72.0, 160.0, 1.010, 4.0, 2.0, "abnormal", "abnormal", "present", "present", 210.0, 78.0, 3.2, 131.0, 5.2, 8.9, 28.0, 9200.0, 3.2, "yes", "yes", "yes", "poor", "yes", "yes", "CKD", "High", 0.982, (now - datetime.timedelta(days=16)).strftime("%Y-%m-%d %H:%M:%S")),
            ("P-1038", "9876543210", 34.0, 118.0, 1.025, 0.0, 0.0, "normal", "normal", "notpresent", "notpresent", 95.0, 22.0, 0.8, 142.0, 4.1, 15.6, 47.0, 6800.0, 5.3, "no", "no", "no", "good", "no", "no", "No CKD", "Low", 0.078, (now - datetime.timedelta(days=23)).strftime("%Y-%m-%d %H:%M:%S")),
            ("P-1037", "9876543210", 61.0, 138.0, 1.015, 1.0, 0.0, "normal", "normal", "notpresent", "notpresent", 130.0, 38.0, 1.4, 138.0, 4.3, 12.1, 38.0, 7500.0, 4.4, "yes", "yes", "no", "good", "no", "no", "CKD", "Moderate", 0.621, (now - datetime.timedelta(days=31)).strftime("%Y-%m-%d %H:%M:%S")),
        ]
        conn.executemany(
            """
            INSERT INTO predictions (
                patient_id, user, age, bp, sg, al, su, rbc, pc, pcc, ba,
                bgr, bu, sc, sod, pot, hemo, pcv, wc, rc, htn, dm, cad,
                appet, pe, ane, result, risk_level, probability, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            sample_preds
        )

    conn.commit()
    conn.close()


init_db()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


@app.route("/signup", methods=["GET", "POST"])
def signup() -> Any:
    if "user" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        phone_number = normalize_phone_number(request.form.get("phone_number", ""))
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()

        if not phone_number or not password or not confirm_password:
            return render_template("signup.html", error="Phone number and both password fields are required.")

        if password != confirm_password:
            return render_template("signup.html", error="Passwords do not match.")

        if len(password) < 6:
            return render_template("signup.html", error="Password must be at least 6 characters long.")

        conn = get_db_connection()
        existing_user = conn.execute(
            "SELECT id FROM users WHERE phone_number = ? OR username = ?",
            (phone_number, phone_number),
        ).fetchone()

        if existing_user:
            conn.close()
            return render_template("signup.html", error="This phone number is already registered.")

        username = phone_number
        conn.execute(
            "INSERT INTO users (username, email, phone_number, password_hash) VALUES (?, ?, ?, ?)",
            (username, None, phone_number, generate_password_hash(password)),
        )
        conn.commit()
        conn.close()

        session["user"] = phone_number
        return redirect(url_for("index"))

    return render_template("signup.html")


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password() -> Any:
    if request.method == "GET":
        if request.args.get("restart") == "1":
            session.pop("password_reset_email", None)
        csrf_token = session.setdefault("password_reset_csrf", secrets.token_urlsafe(32))
        stage = "verify" if session.get("password_reset_email") else "request"
        if stage == "request" and not gmail_smtp_configured():
            stage = "unavailable"
        return render_template("forgot_password.html", stage=stage, csrf_token=csrf_token)

    csrf_token = session.get("password_reset_csrf", "")
    if not csrf_token or not hmac.compare_digest(csrf_token, request.form.get("csrf_token", "")):
        abort(400, description="The password reset form expired. Reload the page and try again.")

    now = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
    conn = get_db_connection()

    if "password_reset_email" not in session:
        email_address = normalize_email(request.form.get("email", ""))
        if not valid_email(email_address):
            conn.close()
            return render_template(
                "forgot_password.html",
                stage="request",
                csrf_token=csrf_token,
                error="Enter a valid email address.",
            )

        if not gmail_smtp_configured():
            conn.close()
            return render_template(
                "forgot_password.html",
                stage="unavailable",
                csrf_token=csrf_token,
            ), 503

        user = conn.execute(
            """
            SELECT id FROM users
            WHERE LOWER(email) = ? AND LOWER(email) NOT LIKE '%@ckd.local'
            """,
            (email_address,),
        ).fetchone()
        if email_otp_ip_limited(conn, now):
            conn.commit()
            conn.close()
            return render_template(
                "forgot_password.html",
                stage="request",
                csrf_token=csrf_token,
                error="Too many reset requests. Please try again later.",
            ), 429
        if user is not None:
            issue_email_otp(
                conn,
                email_address,
                now,
                "CKD Prediction password reset code",
                "password reset",
            )
        conn.commit()

        conn.close()
        session["password_reset_email"] = email_address
        return render_template(
            "forgot_password.html",
            stage="verify",
            csrf_token=csrf_token,
            message="If an account exists for that email, a verification code will be sent shortly.",
        )

    email_address = session["password_reset_email"]
    if request.form.get("action") == "resend":
        if not gmail_smtp_configured():
            conn.close()
            return render_template(
                "forgot_password.html",
                stage="verify",
                csrf_token=csrf_token,
                error="Email verification is temporarily unavailable. Please try again later.",
            ), 503
        if email_otp_ip_limited(conn, now):
            conn.commit()
            conn.close()
            return render_template(
                "forgot_password.html",
                stage="verify",
                csrf_token=csrf_token,
                error="Too many reset requests. Please try again later.",
            ), 429
        user = conn.execute(
            """
            SELECT id FROM users
            WHERE LOWER(email) = ? AND LOWER(email) NOT LIKE '%@ckd.local'
            """,
            (email_address,),
        ).fetchone()
        if user is not None:
            issue_email_otp(
                conn,
                email_address,
                now,
                "CKD Prediction password reset code",
                "password reset",
            )
        conn.commit()
        conn.close()
        return render_template(
            "forgot_password.html",
            stage="verify",
            csrf_token=csrf_token,
            message="If a reset code can be sent, it will arrive shortly. Resend is limited to once per minute.",
        )

    code = request.form.get("code", "").strip()
    password = request.form.get("password", "").strip()
    confirm_password = request.form.get("confirm_password", "").strip()
    if len(password) < 6:
        conn.close()
        return render_template(
            "forgot_password.html",
            stage="verify",
            csrf_token=csrf_token,
            error="Password must be at least 6 characters long.",
        )
    if password != confirm_password:
        conn.close()
        return render_template(
            "forgot_password.html",
            stage="verify",
            csrf_token=csrf_token,
            error="Passwords do not match.",
        )

    conn.execute("BEGIN IMMEDIATE")
    token = conn.execute(
        "SELECT code_hash, expires_at, attempts FROM password_reset_tokens WHERE email = ?",
        (email_address,),
    ).fetchone()
    if (
        token is None
        or token["expires_at"] <= now
        or token["attempts"] >= RESET_MAX_ATTEMPTS
        or not code.isdigit()
        or len(code) != 6
        or not hmac.compare_digest(token["code_hash"], reset_code_hash(email_address, code))
    ):
        if token is not None:
            conn.execute(
                """
                UPDATE password_reset_tokens
                SET attempts = attempts + 1
                WHERE email = ?
                """,
                (email_address,),
            )
        conn.commit()
        conn.close()
        return render_template(
            "forgot_password.html",
            stage="verify",
            csrf_token=csrf_token,
            error="The code is invalid or expired. Request a new code or contact the system administrator.",
        ), 400

    conn.execute(
        "UPDATE users SET password_hash = ? WHERE LOWER(email) = ?",
        (generate_password_hash(password), email_address),
    )
    conn.execute("DELETE FROM password_reset_tokens WHERE email = ?", (email_address,))
    conn.commit()
    conn.close()
    session.pop("password_reset_email", None)
    return redirect(url_for("login", message="Password reset successful. Please log in."))


@app.route("/account/email", methods=["GET", "POST"])
@login_required
def account_email() -> Any:
    if request.method == "GET" and request.args.get("restart") == "1":
        session.pop("pending_account_email", None)

    csrf_token = session.setdefault("account_email_csrf", secrets.token_urlsafe(32))
    conn = get_db_connection()
    user = conn.execute(
        "SELECT id, email, password_hash FROM users WHERE phone_number = ? OR username = ?",
        (session["user"], session["user"]),
    ).fetchone()
    if user is None:
        conn.close()
        abort(404)

    current_email = user["email"] if valid_email(user["email"] or "") else ""
    stage = "verify" if session.get("pending_account_email") else "request"
    if request.method == "GET":
        conn.close()
        return render_template(
            "account_email.html",
            stage=stage,
            csrf_token=csrf_token,
            current_email=current_email,
        )

    form_csrf = request.form.get("csrf_token", "")
    if not csrf_token or not hmac.compare_digest(csrf_token, form_csrf):
        conn.close()
        abort(400, description="The email form expired. Reload the page and try again.")

    now = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
    pending_email = session.get("pending_account_email")
    if pending_email and request.form.get("action") == "resend":
        if not gmail_smtp_configured():
            conn.close()
            return render_template(
                "account_email.html",
                stage="verify",
                csrf_token=csrf_token,
                current_email=current_email,
                error="Email verification is temporarily unavailable. Please try again later.",
            ), 503
        if email_otp_ip_limited(conn, now):
            conn.commit()
            conn.close()
            return render_template(
                "account_email.html",
                stage="verify",
                csrf_token=csrf_token,
                current_email=current_email,
                error="Too many verification requests. Please try again later.",
            ), 429
        issue_email_otp(
            conn,
            pending_email,
            now,
            "CKD Prediction email verification code",
            "email verification",
        )
        conn.commit()
        conn.close()
        return render_template(
            "account_email.html",
            stage="verify",
            csrf_token=csrf_token,
            current_email=current_email,
            message="If a verification code can be sent, it will arrive shortly. Resend is limited to once per minute.",
        )

    if not pending_email:
        email_address = normalize_email(request.form.get("email", ""))
        password = request.form.get("password", "").strip()
        if not valid_email(email_address):
            conn.close()
            return render_template(
                "account_email.html",
                stage="request",
                csrf_token=csrf_token,
                current_email=current_email,
                error="Enter a valid email address.",
            )
        if not check_password_hash(user["password_hash"], password):
            conn.close()
            return render_template(
                "account_email.html",
                stage="request",
                csrf_token=csrf_token,
                current_email=current_email,
                error="The current password is incorrect.",
            ), 400
        existing_email = conn.execute(
            "SELECT id FROM users WHERE LOWER(email) = ? AND id != ?",
            (email_address, user["id"]),
        ).fetchone()
        if existing_email:
            conn.close()
            return render_template(
                "account_email.html",
                stage="request",
                csrf_token=csrf_token,
                current_email=current_email,
                error="That email address is already associated with an account.",
            )
        if current_email == email_address:
            conn.close()
            return render_template(
                "account_email.html",
                stage="request",
                csrf_token=csrf_token,
                current_email=current_email,
                message="That email address is already on your account.",
            )
        if not gmail_smtp_configured():
            conn.close()
            return render_template(
                "account_email.html",
                stage="request",
                csrf_token=csrf_token,
                current_email=current_email,
                error="Email verification is not configured. Contact the system administrator.",
            ), 503
        if email_otp_ip_limited(conn, now):
            conn.commit()
            conn.close()
            return render_template(
                "account_email.html",
                stage="request",
                csrf_token=csrf_token,
                current_email=current_email,
                error="Too many verification requests. Please try again later.",
            ), 429
        issue_email_otp(
            conn,
            email_address,
            now,
            "CKD Prediction email verification code",
            "email verification",
        )
        conn.commit()
        conn.close()
        session["pending_account_email"] = email_address
        return render_template(
            "account_email.html",
            stage="verify",
            csrf_token=csrf_token,
            current_email=current_email,
            message="A verification code will be sent to the new address if delivery is available.",
        )

    code = request.form.get("code", "").strip()
    conn.execute("BEGIN IMMEDIATE")
    token = conn.execute(
        "SELECT code_hash, expires_at, attempts FROM password_reset_tokens WHERE email = ?",
        (pending_email,),
    ).fetchone()
    if (
        token is None
        or token["expires_at"] <= now
        or token["attempts"] >= RESET_MAX_ATTEMPTS
        or not code.isdigit()
        or len(code) != 6
        or not hmac.compare_digest(token["code_hash"], reset_code_hash(pending_email, code))
    ):
        if token is not None:
            conn.execute(
                "UPDATE password_reset_tokens SET attempts = attempts + 1 WHERE email = ?",
                (pending_email,),
            )
        conn.commit()
        conn.close()
        return render_template(
            "account_email.html",
            stage="verify",
            csrf_token=csrf_token,
            current_email=current_email,
            error="The code is invalid or expired. Request a new code and try again.",
        ), 400

    existing_email = conn.execute(
        "SELECT id FROM users WHERE LOWER(email) = ? AND id != ?",
        (pending_email, user["id"]),
    ).fetchone()
    if existing_email:
        conn.rollback()
        conn.close()
        session.pop("pending_account_email", None)
        return render_template(
            "account_email.html",
            stage="request",
            csrf_token=csrf_token,
            current_email=current_email,
            error="That email address is already associated with an account.",
        )

    conn.execute("UPDATE users SET email = ? WHERE id = ?", (pending_email, user["id"]))
    conn.execute("DELETE FROM password_reset_tokens WHERE email = ?", (pending_email,))
    conn.commit()
    conn.close()
    session.pop("pending_account_email", None)
    return render_template(
        "account_email.html",
        stage="request",
        csrf_token=csrf_token,
        current_email=pending_email,
        message="Your recovery email has been verified and saved.",
    )


@app.route("/login", methods=["GET", "POST"])
def login() -> Any:
    if "user" in session:
        return redirect(url_for("index"))

    if request.method == "GET":
        csrf_token = session.setdefault("login_csrf", secrets.token_urlsafe(32))
        return render_template(
            "login.html",
            csrf_token=csrf_token,
            message=request.args.get("message"),
        )

    csrf_token = session.get("login_csrf", "")
    if not csrf_token or not hmac.compare_digest(
        csrf_token,
        request.form.get("csrf_token", ""),
    ):
        return redirect(
            url_for(
                "login",
                message="Your sign-in form expired. Reload the page and try again.",
            )
        )

    phone_number = normalize_phone_number(request.form.get("phone_number", ""))
    password = request.form.get("password", "").strip()
    conn = get_db_connection()
    user = conn.execute(
        """
        SELECT phone_number, username, password_hash
        FROM users
        WHERE phone_number = ? OR username = ?
        """,
        (phone_number, phone_number),
    ).fetchone()
    conn.close()
    if not phone_number or not password or user is None or not check_password_hash(user["password_hash"], password):
        return render_template(
            "login.html",
            csrf_token=csrf_token,
            error="Invalid phone number or password.",
        ), 401

    session.clear()
    session["user"] = user["phone_number"] or user["username"]
    return redirect(url_for("index"))


@app.route("/migrate-account", methods=["GET", "POST"])
def migrate_account() -> Any:
    if "user" in session:
        return redirect(url_for("index"))

    if request.method == "GET" and request.args.get("restart") == "1":
        session.pop("pending_migration_email", None)
        session.pop("pending_migration_user_id", None)
    csrf_token = session.setdefault("migration_csrf", secrets.token_urlsafe(32))
    stage = "verify" if "pending_migration_email" in session else "request"

    if request.method == "GET":
        if stage == "request" and not gmail_smtp_configured():
            stage = "unavailable"
        return render_template(
            "migrate_account.html",
            stage=stage,
            csrf_token=csrf_token,
        )

    if not csrf_token or not hmac.compare_digest(
        csrf_token,
        request.form.get("csrf_token", ""),
    ):
        abort(400, description="The migration form expired. Reload the page and try again.")

    now = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
    conn = get_db_connection()
    if "pending_migration_email" not in session:
        phone_number = normalize_phone_number(request.form.get("phone_number", ""))
        email_address = normalize_email(request.form.get("email", ""))
        password = request.form.get("password", "").strip()
        if not phone_number or not password or not valid_email(email_address):
            conn.close()
            return render_template(
                "migrate_account.html",
                stage="request",
                csrf_token=csrf_token,
                error="Enter your existing phone number, current password, and a valid email address.",
            )
        if not gmail_smtp_configured():
            conn.close()
            return render_template(
                "migrate_account.html",
                stage="unavailable",
                csrf_token=csrf_token,
            ), 503
        user = conn.execute(
            """
            SELECT id, email, password_hash
            FROM users WHERE phone_number = ? OR username = ?
            """,
            (phone_number, phone_number),
        ).fetchone()
        if user is None or not check_password_hash(user["password_hash"], password):
            conn.close()
            return render_template(
                "migrate_account.html",
                stage="request",
                csrf_token=csrf_token,
                error="The existing account details could not be verified.",
            ), 400
        if valid_email(user["email"] or ""):
            conn.close()
            return render_template(
                "migrate_account.html",
                stage="request",
                csrf_token=csrf_token,
                error="This account already has an email. Sign in using its email address.",
            )
        existing_email = conn.execute(
            "SELECT id FROM users WHERE LOWER(email) = ? AND id != ?",
            (email_address, user["id"]),
        ).fetchone()
        if existing_email:
            conn.close()
            return render_template(
                "migrate_account.html",
                stage="request",
                csrf_token=csrf_token,
                error="That email address is already associated with another account.",
            )
        if email_otp_ip_limited(conn, now):
            conn.commit()
            conn.close()
            return render_template(
                "migrate_account.html",
                stage="request",
                csrf_token=csrf_token,
                error="Too many verification requests. Please try again later.",
            ), 429
        issue_email_otp(
            conn,
            email_address,
            now,
            "CKD Prediction account migration code",
            "account migration",
            token_table="account_migration_tokens",
        )
        conn.commit()
        conn.close()
        session["pending_migration_email"] = email_address
        session["pending_migration_user_id"] = user["id"]
        return render_template(
            "migrate_account.html",
            stage="verify",
            csrf_token=csrf_token,
            message="A verification code will be sent to the new address if delivery is available.",
        )

    email_address = session["pending_migration_email"]
    user_id = session.get("pending_migration_user_id")
    if request.form.get("action") == "resend":
        if not gmail_smtp_configured():
            conn.close()
            return render_template(
                "migrate_account.html",
                stage="verify",
                csrf_token=csrf_token,
                error="Email verification is temporarily unavailable. Please try again later.",
            ), 503
        if email_otp_ip_limited(conn, now):
            conn.commit()
            conn.close()
            return render_template(
                "migrate_account.html",
                stage="verify",
                csrf_token=csrf_token,
                error="Too many verification requests. Please try again later.",
            ), 429
        if user_id is not None:
            issue_email_otp(
                conn,
                email_address,
                now,
                "CKD Prediction account migration code",
                "account migration",
                token_table="account_migration_tokens",
            )
        conn.commit()
        conn.close()
        return render_template(
            "migrate_account.html",
            stage="verify",
            csrf_token=csrf_token,
            message="If a verification code can be sent, it will arrive shortly. Resend is limited to once per minute.",
        )

    code = request.form.get("code", "").strip()
    conn.execute("BEGIN IMMEDIATE")
    token = conn.execute(
        """
        SELECT code_hash, expires_at, attempts
        FROM account_migration_tokens WHERE email = ?
        """,
        (email_address,),
    ).fetchone()
    user = conn.execute(
        """
        SELECT id, phone_number, username, email
        FROM users WHERE id = ?
        """,
        (user_id,),
    ).fetchone() if user_id is not None else None
    if (
        token is None
        or user is None
        or token["expires_at"] <= now
        or token["attempts"] >= RESET_MAX_ATTEMPTS
        or not code.isdigit()
        or len(code) != 6
        or not hmac.compare_digest(token["code_hash"], reset_code_hash(email_address, code))
    ):
        if token is not None:
            conn.execute(
                "UPDATE account_migration_tokens SET attempts = attempts + 1 WHERE email = ?",
                (email_address,),
            )
        conn.commit()
        conn.close()
        return render_template(
            "migrate_account.html",
            stage="verify",
            csrf_token=csrf_token,
            error="The code is invalid or expired. Request a new code and try again.",
        ), 400

    existing_email = conn.execute(
        "SELECT id FROM users WHERE LOWER(email) = ? AND id != ?",
        (email_address, user["id"]),
    ).fetchone()
    if existing_email or valid_email(user["email"] or ""):
        conn.rollback()
        conn.close()
        return render_template(
            "migrate_account.html",
            stage="request",
            csrf_token=csrf_token,
            error="The account or email changed while verification was pending. Please start again.",
        ), 409

    conn.execute("UPDATE users SET email = ? WHERE id = ?", (email_address, user["id"]))
    conn.execute("DELETE FROM account_migration_tokens WHERE email = ?", (email_address,))
    conn.commit()
    conn.close()
    session.clear()
    session["user"] = user["phone_number"] or user["username"]
    return redirect(url_for("index"))


@app.route("/logout")
def logout() -> Any:
    session.clear()
    return redirect(url_for("login"))


@app.route("/favicon.ico")
def favicon() -> Any:
    return redirect(url_for("static", filename="favicon.svg"))


def get_dashboard_date_filters() -> tuple[str | None, str | None]:
    today = datetime.date.today()
    start_value = request.args.get("start_date", (today - datetime.timedelta(days=29)).isoformat()).strip()
    end_value = request.args.get("end_date", today.isoformat()).strip()

    try:
        start_date = datetime.date.fromisoformat(start_value).isoformat() if start_value else None
        end_date = datetime.date.fromisoformat(end_value).isoformat() if end_value else None
    except ValueError:
        abort(400, description="Dates must use the YYYY-MM-DD format.")

    if start_date and end_date and start_date > end_date:
        abort(400, description="The start date must be on or before the end date.")

    return start_date, end_date


def get_user_dashboard_stats(
    user: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    conn = get_db_connection()
    query = "SELECT * FROM predictions WHERE user = ?"
    query_params: list[Any] = [user]
    if start_date:
        query += " AND date(created_at) >= date(?)"
        query_params.append(start_date)
    if end_date:
        query += " AND date(created_at) <= date(?)"
        query_params.append(end_date)
    rows = conn.execute(query + " ORDER BY id DESC", query_params).fetchall()
    conn.close()

    total_screenings = len(rows)
    if total_screenings == 0:
        return {
            "total_screenings": 0,
            "ckd_likely_count": 0,
            "ckd_negative_count": 0,
            "ckd_likely_percent": 0.0,
            "high_risk_count": 0,
            "average_age": 0,
            "weeks": [["", 0, 0] for _ in range(6)],
            "risk_split": {"Low": 0, "Moderate": 0, "High": 0},
            "common_factors": [
                {"name": "Hypertension", "percent": 0},
                {"name": "Diabetes", "percent": 0},
                {"name": "Albumin in urine", "percent": 0},
                {"name": "Abnormal red cells", "percent": 0},
                {"name": "Age over 60", "percent": 0},
            ],
            "recent_assessments": [],
        }

    ckd_rows = [r for r in rows if str(r["result"]).upper() == "CKD"]
    ckd_likely_count = len(ckd_rows)
    ckd_negative_count = total_screenings - ckd_likely_count
    ckd_likely_percent = round((ckd_likely_count / total_screenings) * 100, 1)

    high_risk_count = sum(1 for r in rows if str(r["risk_level"]).capitalize() == "High")

    valid_ages = [
        float(r["age"])
        for r in rows
        if r["age"] is not None and not np.isnan(float(r["age"]))
    ]
    average_age = round(sum(valid_ages) / len(valid_ages)) if valid_ages else 0

    risk_split = {
        "Low": sum(1 for r in rows if str(r["risk_level"]).capitalize() == "Low"),
        "Moderate": sum(1 for r in rows if str(r["risk_level"]).capitalize() == "Moderate"),
        "High": sum(1 for r in rows if str(r["risk_level"]).capitalize() == "High"),
    }

    # Common factors among CKD-likely patients
    if ckd_likely_count > 0:
        htn_cnt = sum(1 for r in ckd_rows if str(r["htn"]).lower() in {"yes", "1", "true"})
        dm_cnt = sum(1 for r in ckd_rows if str(r["dm"]).lower() in {"yes", "1", "true"})
        al_cnt = sum(1 for r in ckd_rows if r["al"] is not None and float(r["al"] or 0) > 0)
        rbc_cnt = sum(1 for r in ckd_rows if str(r["rbc"]).lower() in {"abnormal", "abn"})
        age60_cnt = sum(1 for r in ckd_rows if r["age"] is not None and float(r["age"] or 0) > 60)

        common_factors = [
            {"name": "Hypertension", "percent": round((htn_cnt / ckd_likely_count) * 100)},
            {"name": "Diabetes", "percent": round((dm_cnt / ckd_likely_count) * 100)},
            {"name": "Albumin in urine", "percent": round((al_cnt / ckd_likely_count) * 100)},
            {"name": "Abnormal red cells", "percent": round((rbc_cnt / ckd_likely_count) * 100)},
            {"name": "Age over 60", "percent": round((age60_cnt / ckd_likely_count) * 100)},
        ]
    else:
        common_factors = [
            {"name": "Hypertension", "percent": 0},
            {"name": "Diabetes", "percent": 0},
            {"name": "Albumin in urine", "percent": 0},
            {"name": "Abnormal red cells", "percent": 0},
            {"name": "Age over 60", "percent": 0},
        ]

    # Split the selected period into six equal intervals for the trend chart.
    today = datetime.date.today()
    row_dates: list[datetime.date | None] = []
    for row in rows:
        try:
            row_dates.append(datetime.datetime.fromisoformat(str(row["created_at"]).replace("Z", "+00:00")).date())
        except ValueError:
            row_dates.append(None)
    observed_dates = [value for value in row_dates if value is not None]
    chart_start = (
        datetime.date.fromisoformat(start_date)
        if start_date
        else min(observed_dates, default=today - datetime.timedelta(days=35))
    )
    chart_end = (
        datetime.date.fromisoformat(end_date)
        if end_date
        else max(observed_dates, default=today)
    )
    total_days = max((chart_end - chart_start).days + 1, 1)
    weeks_data = []
    buckets = []
    bucket_count = min(6, total_days)
    for index in range(bucket_count):
        bucket_start = chart_start + datetime.timedelta(days=total_days * index // bucket_count)
        bucket_end = chart_start + datetime.timedelta(days=total_days * (index + 1) // bucket_count)
        if index == bucket_count - 1:
            bucket_end = chart_end + datetime.timedelta(days=1)
        buckets.append((bucket_start, bucket_end))
        weeks_data.append([bucket_start.strftime("%b %d"), 0, 0])

    for row, created_date in zip(rows, row_dates):
        if created_date is None:
            continue
        for index, (bucket_start, bucket_end) in enumerate(buckets):
            if bucket_start <= created_date < bucket_end:
                weeks_data[index][1] += 1
                if str(row["result"]).upper() == "CKD":
                    weeks_data[index][2] += 1
                break

    recent_assessments = []
    for r in rows[:50]:
        bp_val = f"{int(r['bp'])}" if r['bp'] is not None and not np.isnan(float(r['bp'])) else "–"
        al_val = f"{int(r['al'])}+" if r['al'] is not None and float(r['al']) > 0 else ("0" if r['al'] is not None else "–")
        age_val = int(r['age']) if r['age'] is not None and not np.isnan(float(r['age'])) else "–"
        htn_val = "Yes" if str(r['htn']).lower() in {"yes", "1", "true"} else "No"
        dm_val = "Yes" if str(r['dm']).lower() in {"yes", "1", "true"} else "No"
        recent_assessments.append({
            "id": r["id"],
            "patient_id": r["patient_id"],
            "age": age_val,
            "bp": bp_val,
            "albumin": al_val,
            "hypertension": htn_val,
            "diabetes": dm_val,
            "risk": str(r["risk_level"]).capitalize(),
            "result": r["result"],
            "probability": round(float(r["probability"]) * 100, 1),
            "created_at": r["created_at"],
        })

    return {
        "total_screenings": total_screenings,
        "ckd_likely_count": ckd_likely_count,
        "ckd_negative_count": ckd_negative_count,
        "ckd_likely_percent": ckd_likely_percent,
        "high_risk_count": high_risk_count,
        "average_age": average_age,
        "weeks": weeks_data,
        "risk_split": risk_split,
        "common_factors": common_factors,
        "recent_assessments": recent_assessments,
    }


def _render_prediction_page() -> Any:
    conn = get_db_connection()
    account_row = conn.execute(
        "SELECT phone_number, created_at FROM users WHERE phone_number = ? OR username = ?",
        (session["user"], session["user"]),
    ).fetchone()
    conn.close()

    if account_row is None:
        session.pop("user", None)
        return redirect(url_for("login"))

    bundle = load_model_bundle()
    available_features = set(bundle["feature_order"])
    groups = [
        {
            **group,
            "fields": [
                {
                    "name": name,
                    "label": label,
                    "type": field_type,
                    "options": options,
                    "unit": FIELD_GUIDANCE[name][0],
                    "reference": FIELD_GUIDANCE[name][1],
                }
                for name, label, field_type, options in group["fields"]
                if name in available_features
            ],
        }
        for group in FEATURE_GROUPS
    ]
    groups = [group for group in groups if group["fields"]]
    return render_template(
        "prediction.html",
        groups=groups,
        username=session.get("user"),
        active_page="prediction",
    )


@app.route("/", methods=["GET"])
@login_required
def index() -> Any:
    return _render_prediction_page()


@app.route("/prediction", methods=["GET"])
@login_required
def prediction_page() -> Any:
    return _render_prediction_page()


@app.route("/dashboard", methods=["GET"])
@login_required
def dashboard() -> Any:
    start_date, end_date = get_dashboard_date_filters()
    stats = get_user_dashboard_stats(session["user"], start_date, end_date)
    return render_template(
        "dashboard.html",
        stats=stats,
        username=session.get("user"),
        active_page="dashboard",
        start_date=start_date or "",
        end_date=end_date or "",
    )


def get_user_screenings_for_export(user: str, start_date: str | None, end_date: str | None) -> list[sqlite3.Row]:
    query = "SELECT * FROM predictions WHERE user = ?"
    params: list[Any] = [user]
    if start_date:
        query += " AND date(created_at) >= date(?)"
        params.append(start_date)
    if end_date:
        query += " AND date(created_at) <= date(?)"
        params.append(end_date)
    conn = get_db_connection()
    rows = conn.execute(query + " ORDER BY created_at DESC, id DESC", params).fetchall()
    conn.close()
    return rows


@app.route("/dashboard/export.csv", methods=["GET"])
@login_required
def export_dashboard_csv() -> Any:
    start_date, end_date = get_dashboard_date_filters()
    rows = get_user_screenings_for_export(session["user"], start_date, end_date)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["Patient ID", "Screened At", "Result", "Risk", "CKD Probability"])
    writer.writerows(
        [row["patient_id"], row["created_at"], row["result"], row["risk_level"], f"{float(row['probability']) * 100:.1f}%"]
        for row in rows
    )
    response = make_response(output.getvalue())
    response.headers["Content-Type"] = "text/csv; charset=utf-8"
    response.headers["Content-Disposition"] = "attachment; filename=ckdguard-screenings.csv"
    return response


def build_screenings_pdf(rows: list[sqlite3.Row], start_date: str | None, end_date: str | None) -> bytes:
    report_lines = [
        "CKDGuard - Clinic Screening Report",
        f"Date range: {start_date or 'All dates'} to {end_date or 'All dates'}",
        f"Screenings: {len(rows)} | CKD positive: {sum(str(row['result']).upper() == 'CKD' for row in rows)}",
        "",
        "Patient ID                 Screened at          Result       Risk       CKD probability",
        "-" * 92,
    ]
    report_lines.extend(
        f"{str(row['patient_id'])[:24]:24}  {str(row['created_at'])[:19]:19}  "
        f"{str(row['result'])[:11]:11}  {str(row['risk_level'])[:9]:9}  {float(row['probability']) * 100:5.1f}%"
        for row in rows
    )
    report_lines.extend(
        [
            "",
            "Screening aid only. Results are machine-learning estimates, not a diagnosis.",
            "Clinical evaluation and qualified medical advice are required.",
        ]
    )

    lines_per_page = 48
    pages = [report_lines[index:index + lines_per_page] for index in range(0, len(report_lines), lines_per_page)] or [[]]
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + b" ".join(f"{4 + 2 * index} 0 R".encode("ascii") for index in range(len(pages))) + b"] /Count " + str(len(pages)).encode("ascii") + b" >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
    ]
    for index, page_lines in enumerate(pages):
        page_object_id = 4 + 2 * index
        content_object_id = page_object_id + 1
        content = ["BT", "/F1 9 Tf", "42 756 Td", "12 TL"]
        for line in page_lines:
            safe_line = line.encode("latin-1", errors="replace").decode("latin-1")
            escaped = safe_line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            content.append(f"({escaped}) Tj")
            content.append("T*")
        content.append("ET")
        stream = "\n".join(content).encode("latin-1")
        objects.extend(
            [
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_object_id} 0 R >>".encode("ascii"),
                b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
            ]
        )

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_id, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_id} 0 obj\n".encode("ascii"))
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode("ascii")
    )
    return bytes(pdf)


@app.route("/dashboard/export.pdf", methods=["GET"])
@login_required
def export_dashboard_pdf() -> Any:
    start_date, end_date = get_dashboard_date_filters()
    rows = get_user_screenings_for_export(session["user"], start_date, end_date)
    pdf = build_screenings_pdf(rows, start_date, end_date)
    return send_file(
        io.BytesIO(pdf),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="ckdguard-screening-report.pdf",
    )


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict() -> Any:
    if request.method == "GET":
        return redirect(url_for("prediction_page"))

    payload = request.form.to_dict()
    model_bundle = load_model_bundle()
    feature_order = model_bundle["feature_order"]

    normalized_payload = {}
    capture_fields = [feature for feature in IMPORTANT_FEATURES if feature in feature_order]
    for key in feature_order:
        raw_value = payload.get(key, "")
        if raw_value is None:
            normalized_payload[key] = np.nan
        elif isinstance(raw_value, str):
            value = raw_value.strip()
            normalized_payload[key] = np.nan if value.lower() in {"", "na", "n/a", "none", "null", "nan"} else value
        else:
            normalized_payload[key] = raw_value

    for key in capture_fields:
        if key not in normalized_payload:
            normalized_payload[key] = np.nan

    prediction, probability, label, class_probabilities = predict_from_input(normalized_payload)
    ckd_prob = float(class_probabilities.get("1", probability if label == "CKD" else 1.0 - probability))

    if ckd_prob >= 0.70:
        risk_level = "High"
    elif ckd_prob >= 0.35:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    patient_id = (payload.get("patient_id") or "").strip()
    conn = get_db_connection()
    if not patient_id:
        next_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM predictions").fetchone()[0]
        patient_id = f"P-{1000 + next_id}"

    def get_num(key):
        val = normalized_payload.get(key)
        try:
            return float(val) if val is not None and not np.isnan(float(val)) else None
        except Exception:
            return None

    def get_str(key):
        val = normalized_payload.get(key)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return str(val).strip()

    conn.execute(
        """
        INSERT INTO predictions (
            patient_id, user, age, bp, sg, al, su, rbc, pc, pcc, ba,
            bgr, bu, sc, sod, pot, hemo, pcv, wc, rc, htn, dm, cad,
            appet, pe, ane, result, risk_level, probability
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            patient_id,
            session["user"],
            get_num("age"),
            get_num("bp"),
            get_num("sg"),
            get_num("al"),
            get_num("su"),
            get_str("rbc"),
            get_str("pc"),
            get_str("pcc"),
            get_str("ba"),
            get_num("bgr"),
            get_num("bu"),
            get_num("sc"),
            get_num("sod"),
            get_num("pot"),
            get_num("hemo"),
            get_num("pcv"),
            get_num("wc"),
            get_num("rc"),
            get_str("htn"),
            get_str("dm"),
            get_str("cad"),
            get_str("appet"),
            get_str("pe"),
            get_str("ane"),
            label,
            risk_level,
            round(ckd_prob, 4),
        ),
    )
    conn.commit()
    conn.close()

    result = {
        "prediction": label,
        "probability": round(float(probability), 4),
        "probability_percent": round(float(probability * 100), 2),
        "ckd_probability": round(class_probabilities.get("1", 0.0) * 100, 2),
        "no_ckd_probability": round(class_probabilities.get("0", 0.0) * 100, 2),
        "feature_count": len(feature_order),
        "risk_level": risk_level,
        "patient_id": patient_id,
    }
    return render_template("result.html", result=result, username=session.get("user"))


@app.route("/api/dashboard-stats", methods=["GET"])
@login_required
def api_dashboard_stats() -> Any:
    stats = get_user_dashboard_stats(session["user"])
    return jsonify(stats)


@app.route("/api/chat", methods=["POST"])
def api_chat() -> Any:
    if not request.is_json:
        return jsonify({"error": "A JSON request body is required."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "The request body must be a JSON object."}), 400

    question = payload.get("question")
    if not isinstance(question, str):
        return jsonify({"error": "Question must be text."}), 400

    question = question.strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400
    if len(question) > 500:
        return jsonify({"error": "Question must be 500 characters or fewer."}), 400

    return jsonify({"answer": answer_question(question)})


@app.route("/api/predict", methods=["POST"])
def api_predict() -> Any:
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    payload = request.get_json(silent=True) or {}
    if not payload:
        payload = request.form.to_dict()
    prediction, probability, label, class_probabilities = predict_from_input(payload)
    ckd_prob = float(class_probabilities.get("1", probability if label == "CKD" else 1.0 - probability))

    if ckd_prob >= 0.70:
        risk_level = "High"
    elif ckd_prob >= 0.35:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    patient_id = (payload.get("patient_id") or "").strip()
    conn = get_db_connection()
    if not patient_id:
        next_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM predictions").fetchone()[0]
        patient_id = f"P-{1000 + next_id}"

    def get_num(key):
        val = payload.get(key)
        try:
            return float(val) if val is not None and str(val).strip() != "" else None
        except Exception:
            return None

    def get_str(key):
        val = payload.get(key)
        return str(val).strip() if val is not None and str(val).strip() != "" else None

    conn.execute(
        """
        INSERT INTO predictions (
            patient_id, user, age, bp, sg, al, su, rbc, pc, pcc, ba,
            bgr, bu, sc, sod, pot, hemo, pcv, wc, rc, htn, dm, cad,
            appet, pe, ane, result, risk_level, probability
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            patient_id,
            session["user"],
            get_num("age"),
            get_num("bp"),
            get_num("sg"),
            get_num("al"),
            get_num("su"),
            get_str("rbc"),
            get_str("pc"),
            get_str("pcc"),
            get_str("ba"),
            get_num("bgr"),
            get_num("bu"),
            get_num("sc"),
            get_num("sod"),
            get_num("pot"),
            get_num("hemo"),
            get_num("pcv"),
            get_num("wc"),
            get_num("rc"),
            get_str("htn"),
            get_str("dm"),
            get_str("cad"),
            get_str("appet"),
            get_str("pe"),
            get_str("ane"),
            label,
            risk_level,
            round(ckd_prob, 4),
        ),
    )
    conn.commit()
    conn.close()

    response = {
        "patient_id": patient_id,
        "prediction": label,
        "risk_level": risk_level,
        "probability": round(float(probability), 4),
        "probability_percent": round(float(probability * 100), 2),
        "class_probabilities": {
            "ckd": round(class_probabilities.get("1", 0.0), 4),
            "no_ckd": round(class_probabilities.get("0", 0.0), 4),
        },
    }
    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
