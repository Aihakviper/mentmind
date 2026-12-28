"""
Email utilities - send verification and password reset emails.

Delivery priority (HTTPS APIs first so Render Free Tier works reliably, since
Render blocks outbound SMTP ports 25/465/587):
  1. Brevo HTTP API   (BREVO_API_KEY)  - 300/day free, works with any verified sender email
  2. Resend HTTP API  (RESEND_API_KEY) - 3,000/mo free, best with a verified custom domain
  3. SMTP             (EMAIL_HOST_USER + EMAIL_HOST_PASSWORD) - local dev / non-blocked hosts
"""
import html as html_lib
import json
import logging
import smtplib
import threading
import urllib.error
import urllib.request
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

from decouple import config

logger = logging.getLogger(__name__)


def _clean_env(key: str, default: str = "") -> str:
    return config(key, default=default).strip().strip('"').strip("'")


def _email_settings() -> dict:
    return {
        "debug": config("DEBUG", default=False, cast=bool),
        "brevo_api_key": _clean_env("BREVO_API_KEY"),
        "resend_api_key": _clean_env("RESEND_API_KEY"),
        "smtp_host": _clean_env("EMAIL_HOST", "smtp.gmail.com"),
        "smtp_port": config("EMAIL_PORT", default=587, cast=int),
        "smtp_user": _clean_env("EMAIL_HOST_USER"),
        "smtp_password": _clean_env("EMAIL_HOST_PASSWORD"),
        "from_email": _clean_env("DEFAULT_FROM_EMAIL", "noreply@mentminds.com"),
        "from_name": _clean_env("DEFAULT_FROM_NAME", "MentMinds"),
        "frontend_url": _clean_env("FRONTEND_URL", "http://localhost:5500").rstrip("/"),
    }


def _send_via_brevo(cfg: dict, to_email: str, subject: str, html_content: str) -> bool:
    if cfg["brevo_api_key"].startswith("xsmtpsib-"):
        logger.warning(
            "BREVO_API_KEY starts with 'xsmtpsib-' (SMTP key). "
            "Use an API v3 key ('xkeysib-...') from Brevo -> SMTP & API -> API Keys."
        )
    payload = json.dumps({
        "sender": {"name": cfg["from_name"], "email": cfg["from_email"]},
        "to": [{"email": to_email}],
        "subject": subject,
        "htmlContent": html_content,
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.brevo.com/v3/smtp/email",
        data=payload,
        headers={
            "api-key": cfg["brevo_api_key"],
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "MentMinds-API/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        logger.warning("Brevo email HTTP %s for %s: %s", e.code, to_email, err_body)
        return False
    except Exception as e:
        logger.warning("Brevo email failed for %s: %s", to_email, e)
        return False


def _send_via_resend(cfg: dict, to_email: str, subject: str, html_content: str) -> bool:
    payload = json.dumps({
        "from": f"{cfg['from_name']} <{cfg['from_email']}>",
        "to": [to_email],
        "subject": subject,
        "html": html_content,
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.resend.com/emails",
        data=payload,
        headers={
            "Authorization": f"Bearer {cfg['resend_api_key']}",
            "Content-Type": "application/json",
            "User-Agent": "MentMinds-API/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        logger.warning("Resend email HTTP %s for %s: %s", e.code, to_email, err_body)
        return False
    except Exception as e:
        logger.warning("Resend email failed for %s: %s", to_email, e)
        return False


def send_email(to_email: str, subject: str, html_content: str) -> bool:
    """
    Send an HTML email via Brevo HTTPS API, Resend HTTPS API, or SMTP fallback.
    Never leaks verification/reset tokens unless DEBUG=true.
    """
    cfg = _email_settings()

    if cfg["brevo_api_key"]:
        return _send_via_brevo(cfg, to_email, subject, html_content)

    if cfg["resend_api_key"]:
        return _send_via_resend(cfg, to_email, subject, html_content)

    if not cfg["smtp_user"] or not cfg["smtp_password"]:
        logger.info("No email provider configured; skipping delivery for %s (%s)", to_email, subject)
        return True

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = cfg["from_email"]
        msg["To"] = to_email
        msg.attach(MIMEText(html_content, "html"))

        with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=15) as server:
            server.starttls()
            server.login(cfg["smtp_user"], cfg["smtp_password"])
            server.sendmail(cfg["from_email"], to_email, msg.as_string())

        return True
    except Exception as e:
        logger.warning("SMTP email send failed for %s: %s", to_email, e)
        return False


def send_verification_email(to_email: str, full_name: str, token: str) -> bool:
    """Send email verification link."""
    cfg = _email_settings()
    verify_url = f"{cfg['frontend_url']}/verify-email.html?token={token}"
    safe_name = html_lib.escape(full_name or "there")

    if cfg["debug"]:
        logger.info("[DEBUG] Verification URL for %s: %s", to_email, verify_url)

    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif; max-width: 600px; margin: 0 auto; background: #0f172a; color: #f8fafc; padding: 36px; border-radius: 12px;">
        <h1 style="color: #38bdf8; margin-top: 0;">Welcome to MentMinds</h1>
        <p style="color: #e2e8f0;">Hi {safe_name},</p>
        <p style="color: #cbd5e1;">Thanks for registering. Please verify your email address to activate your account.</p>
        <a href="{verify_url}"
           style="display: inline-block; background: #0284c7;
                  color: #ffffff; padding: 13px 26px; border-radius: 8px; text-decoration: none;
                  font-weight: 600; margin: 20px 0;">
            Verify Email
        </a>
        <p style="color: #94a3b8; font-size: 13px;">
            This link expires in 24 hours.<br>
            If you did not create a MentMinds account, you can ignore this email.
        </p>
    </div>
    """
    return send_email(to_email, "Verify your MentMinds email", html)


def send_password_reset_email(to_email: str, full_name: str, token: str) -> bool:
    """Send password reset link."""
    cfg = _email_settings()
    reset_url = f"{cfg['frontend_url']}/reset-password.html?token={token}"
    safe_name = html_lib.escape(full_name or "there")

    if cfg["debug"]:
        logger.info("[DEBUG] Password reset URL for %s: %s", to_email, reset_url)

    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif; max-width: 600px; margin: 0 auto; background: #0f172a; color: #f8fafc; padding: 36px; border-radius: 12px;">
        <h1 style="color: #38bdf8; margin-top: 0;">Password Reset</h1>
        <p style="color: #e2e8f0;">Hi {safe_name},</p>
        <p style="color: #cbd5e1;">We received a request to reset your MentMinds password.</p>
        <a href="{reset_url}"
           style="display: inline-block; background: #0284c7;
                  color: #ffffff; padding: 13px 26px; border-radius: 8px; text-decoration: none;
                  font-weight: 600; margin: 20px 0;">
            Reset Password
        </a>
        <p style="color: #94a3b8; font-size: 13px;">
            This link expires in 1 hour.<br>
            If you did not request this, you can safely ignore this email.
        </p>
    </div>
    """
    return send_email(to_email, "Reset your MentMinds password", html)


def _has_configured_provider(cfg: dict) -> bool:
    return bool(
        cfg["brevo_api_key"]
        or cfg["resend_api_key"]
        or (cfg["smtp_user"] and cfg["smtp_password"])
    )


def send_notification_email(
    to_email: str,
    full_name: str,
    title: str,
    message: str,
    cta_path: Optional[str] = None,
    cta_label: str = "Open MentMinds",
) -> bool:
    """Send a concise transactional alert email using MentMinds brand styling."""
    cfg = _email_settings()
    if not _has_configured_provider(cfg):
        return False

    safe_name = html_lib.escape(full_name or "there")
    safe_title = html_lib.escape(title or "MentMinds Notification")
    safe_message = html_lib.escape(message or "").replace("\n", "<br>")
    safe_label = html_lib.escape(cta_label or "Open MentMinds")

    cta_html = ""
    if cta_path:
        target_url = (
            cta_path
            if cta_path.startswith(("http://", "https://"))
            else f"{cfg['frontend_url']}/{cta_path.lstrip('/')}"
        )
        safe_url = html_lib.escape(target_url, quote=True)
        cta_html = (
            f'<a href="{safe_url}" '
            'style="display: inline-block; background: #035082; color: #ffffff; '
            'padding: 12px 22px; border-radius: 8px; text-decoration: none; '
            f'font-weight: 600; margin: 18px 0;">{safe_label}</a>'
        )

    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif; max-width: 600px; margin: 0 auto; background: #f8fafc; color: #0f172a; padding: 28px; border-radius: 12px; border: 1px solid #e2e8f0;">
        <div style="font-size: 13px; font-weight: 700; color: #035082; letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 8px;">MentMinds</div>
        <h2 style="color: #0f172a; margin: 0 0 12px; font-size: 20px;">{safe_title}</h2>
        <p style="color: #334155; margin: 0 0 10px;">Hi {safe_name},</p>
        <p style="color: #334155; line-height: 1.6; margin: 0 0 12px;">{safe_message}</p>
        {cta_html}
        <p style="color: #64748b; font-size: 12px; margin-top: 20px; border-top: 1px solid #e2e8f0; padding-top: 12px;">
            You received this update from MentMinds based on your account activity.
        </p>
    </div>
    """
    return send_email(to_email, f"MentMinds: {title}", html)


def send_notification_email_async(
    to_email: str,
    full_name: str,
    title: str,
    message: str,
    cta_path: Optional[str] = None,
    cta_label: str = "Open MentMinds",
) -> None:
    """Dispatch notification email in a background daemon thread when a provider is configured."""
    cfg = _email_settings()
    if not _has_configured_provider(cfg):
        return

    t = threading.Thread(
        target=send_notification_email,
        args=(to_email, full_name, title, message, cta_path, cta_label),
        daemon=True,
    )
    t.start()
