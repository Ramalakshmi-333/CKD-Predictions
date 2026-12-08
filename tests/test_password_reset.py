import os
import re
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("FLASK_SECRET_KEY", secrets.token_hex(32))

import app as app_module
from werkzeug.security import check_password_hash


class PasswordResetTests(unittest.TestCase):
    test_email = "member@example.com"
    primary_phone = "9876543210"
    primary_password = "test-primary-password"
    legacy_phone = "9876500000"
    legacy_password = "test-legacy-password"

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path_patch = patch.object(
            app_module,
            "DB_PATH",
            Path(self.temp_dir.name) / "users.db",
        )
        self.db_path_patch.start()
        self.environment_patch = patch.dict(
            os.environ,
            {
                "GMAIL_SMTP_USER": "test@example.com",
                "GMAIL_SMTP_APP_PASSWORD": "test-app-password",
            },
        )
        self.environment_patch.start()
        app_module.init_db()
        conn = app_module.get_db_connection()
        conn.executemany(
            """
            INSERT INTO users (username, email, phone_number, password_hash)
            VALUES (?, ?, ?, ?)
            """,
            [
                (
                    self.primary_phone,
                    self.test_email,
                    self.primary_phone,
                    app_module.generate_password_hash(self.primary_password),
                ),
                (
                    self.legacy_phone,
                    f"{self.legacy_phone}@ckd.local",
                    self.legacy_phone,
                    app_module.generate_password_hash(self.legacy_password),
                ),
            ],
        )
        conn.execute(
            "UPDATE users SET email = ? WHERE phone_number = ?",
            (self.test_email, self.primary_phone),
        )
        conn.commit()
        conn.close()
        app_module.app.config.update(TESTING=True)
        self.client = app_module.app.test_client()

    def tearDown(self) -> None:
        self.environment_patch.stop()
        self.db_path_patch.stop()
        self.temp_dir.cleanup()

    def csrf_token(self) -> str:
        self.client.get("/forgot-password")
        with self.client.session_transaction() as browser_session:
            return browser_session["password_reset_csrf"]

    def login_csrf_token(self) -> str:
        self.client.get("/login")
        with self.client.session_transaction() as browser_session:
            return browser_session["login_csrf"]

    def test_database_initialization_does_not_create_demo_data(self) -> None:
        conn = app_module.get_db_connection()
        conn.execute("DELETE FROM users")
        conn.execute("DELETE FROM predictions")
        conn.commit()
        conn.close()

        app_module.init_db()

        conn = app_module.get_db_connection()
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        prediction_count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.close()
        self.assertEqual(user_count, 0)
        self.assertEqual(prediction_count, 0)

    def test_auth_pages_do_not_show_forgot_password_option(self) -> None:
        for path in ("/login", "/signup"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn(b'href="/forgot-password"', response.data)
            self.assertNotIn(b"Forgot password?", response.data)
            if path == "/login":
                self.assertIn(b'name="phone_number"', response.data)
                self.assertIn(b'name="password"', response.data)
                self.assertNotIn(b'name="email"', response.data)
                self.assertNotIn(b"Email sign-in is not configured", response.data)
                self.assertNotIn(b"Set up email for an existing account", response.data)
            else:
                self.assertNotIn(b'name="email"', response.data)

    def test_prediction_form_shows_units_and_general_reference_ranges(self) -> None:
        csrf_token = self.login_csrf_token()
        login_response = self.client.post(
            "/login",
            data={
                "csrf_token": csrf_token,
                "phone_number": self.primary_phone,
                "password": self.primary_password,
            },
        )
        self.assertEqual(login_response.status_code, 302)

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertNotIn("CKD PREDICTION ANALYTICS", page)
        self.assertNotIn("Model Insights", page)
        self.assertIn("Unit: mg/dL", page)
        self.assertIn("Reference: Typical: 135-145 mEq/L.", page)
        self.assertNotIn("Reference intervals are general examples", page)

    def request_code(self, sender_mock):
        csrf_token = self.csrf_token()
        response = self.client.post(
            "/forgot-password",
            data={"csrf_token": csrf_token, "email": self.test_email},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"If an account exists for that email", response.data)
        self.assertIsNotNone(sender_mock.call_args)
        code = sender_mock.call_args.args[1]
        self.assertRegex(code, re.compile(r"^\d{6}$"))
        self.assertNotIn(code.encode(), response.data)
        return csrf_token, code

    def test_registered_user_can_reset_password_with_email_code(self) -> None:
        with patch.object(app_module, "send_email_otp") as send_email:
            csrf_token, code = self.request_code(send_email)
            send_email.assert_called_once()
            self.assertEqual(send_email.call_args.args[0], self.test_email)
            self.assertIn("password reset", send_email.call_args.args[3])

            response = self.client.post(
                "/forgot-password",
                data={
                    "csrf_token": csrf_token,
                    "code": code,
                    "password": "newpass123",
                    "confirm_password": "newpass123",
                },
            )

        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)
        conn = app_module.get_db_connection()
        user = conn.execute(
            "SELECT password_hash FROM users WHERE email = ?",
            (self.test_email,),
        ).fetchone()
        token = conn.execute(
            "SELECT email FROM password_reset_tokens WHERE email = ?",
            (self.test_email,),
        ).fetchone()
        conn.close()
        self.assertTrue(check_password_hash(user["password_hash"], "newpass123"))
        self.assertIsNone(token)

    def test_otp_is_stored_hashed_with_five_minute_expiry(self) -> None:
        with patch.object(app_module, "send_email_otp") as send_email:
            self.request_code(send_email)
        conn = app_module.get_db_connection()
        token = conn.execute(
            "SELECT code_hash, expires_at, last_sent_at FROM password_reset_tokens WHERE email = ?",
            (self.test_email,),
        ).fetchone()
        conn.close()
        self.assertEqual(token["expires_at"] - token["last_sent_at"], 300)
        self.assertNotRegex(token["code_hash"], r"^\d{6}$")

    def test_unknown_email_receives_generic_response_without_sending(self) -> None:
        with patch.object(app_module, "send_email_otp") as send_email:
            csrf_token = self.csrf_token()
            response = self.client.post(
                "/forgot-password",
                data={"csrf_token": csrf_token, "email": "unknown@example.com"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"If an account exists for that email", response.data)
        send_email.assert_not_called()

    def test_legacy_placeholder_email_does_not_receive_otp(self) -> None:
        with patch.object(app_module, "send_email_otp") as send_email:
            csrf_token = self.csrf_token()
            response = self.client.post(
                "/forgot-password",
                data={"csrf_token": csrf_token, "email": "9876500000@ckd.local"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Enter a valid email address", response.data)
        send_email.assert_not_called()

    def test_missing_gmail_configuration_disables_reset(self) -> None:
        with patch.dict(
            os.environ,
            {"GMAIL_SMTP_USER": "", "GMAIL_SMTP_APP_PASSWORD": ""},
        ):
            response = self.client.get("/forgot-password")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Email reset is not configured", response.data)
        self.assertIn(b"GMAIL_SMTP_APP_PASSWORD", response.data)
        self.assertNotIn(b'name="email"', response.data)

    def test_reset_request_rejects_missing_csrf_token(self) -> None:
        response = self.client.post(
            "/forgot-password",
            data={"email": self.test_email},
        )

        self.assertEqual(response.status_code, 400)

    def test_resend_is_limited_by_cooldown_and_ip_rate(self) -> None:
        with patch.object(app_module, "send_email_otp") as send_email:
            csrf_token, _ = self.request_code(send_email)
            response = self.client.post(
                "/forgot-password",
                data={"csrf_token": csrf_token, "action": "resend"},
            )
            self.assertEqual(response.status_code, 200)
            send_email.assert_called_once()

            with patch.object(app_module, "RESET_IP_LIMIT", 1):
                response = self.client.post(
                    "/forgot-password",
                    data={"csrf_token": csrf_token, "action": "resend"},
                )
            self.assertEqual(response.status_code, 429)
            send_email.assert_called_once()

    def test_expired_code_cannot_reset_password(self) -> None:
        with patch.object(app_module, "send_email_otp") as send_email:
            csrf_token, code = self.request_code(send_email)

        conn = app_module.get_db_connection()
        original_hash = conn.execute(
            "SELECT password_hash FROM users WHERE email = ?",
            (self.test_email,),
        ).fetchone()["password_hash"]
        conn.execute(
            "UPDATE password_reset_tokens SET expires_at = 0 WHERE email = ?",
            (self.test_email,),
        )
        conn.commit()
        conn.close()
        response = self.client.post(
            "/forgot-password",
            data={
                "csrf_token": csrf_token,
                "code": code,
                "password": "newpass123",
                "confirm_password": "newpass123",
            },
        )

        self.assertEqual(response.status_code, 400)
        conn = app_module.get_db_connection()
        current_hash = conn.execute(
            "SELECT password_hash FROM users WHERE email = ?",
            (self.test_email,),
        ).fetchone()["password_hash"]
        conn.close()
        self.assertEqual(current_hash, original_hash)

    def test_invalid_code_attempts_are_limited(self) -> None:
        with patch.object(app_module, "send_email_otp") as send_email:
            csrf_token, actual_code = self.request_code(send_email)
        invalid_code = "999999" if actual_code != "999999" else "000001"
        data = {
            "csrf_token": csrf_token,
            "code": invalid_code,
            "password": "newpass123",
            "confirm_password": "newpass123",
        }
        for _ in range(app_module.RESET_MAX_ATTEMPTS):
            response = self.client.post("/forgot-password", data=data)
            self.assertEqual(response.status_code, 400)

        conn = app_module.get_db_connection()
        attempts = conn.execute(
            "SELECT attempts FROM password_reset_tokens WHERE email = ?",
            (self.test_email,),
        ).fetchone()["attempts"]
        conn.close()
        self.assertEqual(attempts, app_module.RESET_MAX_ATTEMPTS)

    def test_existing_user_can_migrate_to_verified_email_sign_in(self) -> None:
        page = self.client.get("/migrate-account")
        self.assertEqual(page.status_code, 200)
        with self.client.session_transaction() as browser_session:
            csrf_token = browser_session["migration_csrf"]

        new_email = "legacy@example.com"
        with patch.object(app_module, "send_email_otp") as send_email:
            response = self.client.post(
                "/migrate-account",
                data={
                    "csrf_token": csrf_token,
                    "phone_number": self.legacy_phone,
                    "email": new_email,
                    "password": self.legacy_password,
                },
            )
            self.assertEqual(response.status_code, 200)
            code = send_email.call_args.args[1]
            self.assertNotIn(code.encode(), response.data)
            response = self.client.post(
                "/migrate-account",
                data={"csrf_token": csrf_token, "code": code},
            )

        self.assertEqual(response.status_code, 302)
        with self.client.session_transaction() as browser_session:
            self.assertEqual(browser_session["user"], self.legacy_phone)
        conn = app_module.get_db_connection()
        user = conn.execute(
            "SELECT email FROM users WHERE phone_number = ?",
            (self.legacy_phone,),
        ).fetchone()
        conn.close()
        self.assertEqual(user["email"], new_email)

    def test_signup_account_can_sign_in_with_phone_and_password(self) -> None:
        response = self.client.post(
            "/signup",
            data={
                "phone_number": "9876511111",
                "password": "newpass123",
                "confirm_password": "newpass123",
            },
        )
        self.assertEqual(response.status_code, 302)

        self.client.get("/logout")
        csrf_token = self.login_csrf_token()
        response = self.client.post(
            "/login",
            data={
                "csrf_token": csrf_token,
                "phone_number": "9876511111",
                "password": "newpass123",
            },
        )
        self.assertEqual(response.status_code, 302)
        with self.client.session_transaction() as browser_session:
            self.assertEqual(browser_session["user"], "9876511111")
        conn = app_module.get_db_connection()
        user = conn.execute(
            "SELECT email FROM users WHERE phone_number = ?",
            ("9876511111",),
        ).fetchone()
        conn.close()
        self.assertIsNone(user["email"])

    def test_phone_password_login_works_without_email_configuration(self) -> None:
        with patch.dict(
            os.environ,
            {"GMAIL_SMTP_USER": "", "GMAIL_SMTP_APP_PASSWORD": ""},
        ):
            csrf_token = self.login_csrf_token()
            response = self.client.post(
                "/login",
                data={
                    "csrf_token": csrf_token,
                    "phone_number": self.primary_phone,
                    "password": self.primary_password,
                },
            )

        self.assertEqual(response.status_code, 302)
        with self.client.session_transaction() as browser_session:
            self.assertEqual(browser_session["user"], self.primary_phone)

    def test_invalid_phone_password_is_rejected(self) -> None:
        csrf_token = self.login_csrf_token()
        response = self.client.post(
            "/login",
            data={
                "csrf_token": csrf_token,
                "phone_number": self.primary_phone,
                "password": "incorrect",
            },
        )

        self.assertEqual(response.status_code, 401)
        self.assertIn(b"Invalid phone number or password", response.data)
        with self.client.session_transaction() as browser_session:
            self.assertNotIn("user", browser_session)

    def test_expired_login_form_redirects_instead_of_showing_bad_request(self) -> None:
        csrf_token = self.login_csrf_token()
        with self.client.session_transaction() as browser_session:
            browser_session.clear()

        response = self.client.post(
            "/login",
            data={
                "csrf_token": csrf_token,
                "phone_number": self.primary_phone,
                "password": self.primary_password,
            },
        )
        self.assertEqual(response.status_code, 302)
        refreshed = self.client.get(response.location)
        self.assertEqual(refreshed.status_code, 200)
        self.assertIn(b"Your sign-in form expired", refreshed.data)

    def test_email_delivery_failure_does_not_expose_secrets(self) -> None:
        with patch.object(
            app_module,
            "send_email_otp",
            side_effect=RuntimeError("OTP 123456 and app-password leaked"),
        ):
            csrf_token = self.csrf_token()
            with self.assertLogs("app", level="ERROR") as captured:
                response = self.client.post(
                    "/forgot-password",
                    data={"csrf_token": csrf_token, "email": self.test_email},
                )

        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"123456", response.data)
        self.assertNotIn("123456", "\n".join(captured.output))
        self.assertNotIn("app-password", "\n".join(captured.output))
        conn = app_module.get_db_connection()
        token = conn.execute(
            "SELECT email FROM password_reset_tokens WHERE email = ?",
            (self.test_email,),
        ).fetchone()
        conn.close()
        self.assertIsNone(token)


if __name__ == "__main__":
    unittest.main()
