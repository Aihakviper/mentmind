"""
Email utilities - send verification and password reset emails
"""
import html as html_lib
import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from decouple import config

logger = logging.getLogger(__name__)

DEBUG               = config("DEBUG", default=False, cast=bool)
EMAIL_HOST          = config("EMAIL_HOST", default="smtp.gmail.com")
EMAIL_PORT          = config("EMAIL_PORT", default=587, cast=int)
EMAIL_HOST_USER     = config("EMAIL_HOST_USER", default="")
EMAIL_HOST_PASSWORD = config("EMAIL_HOST_PASSWORD", default="")
DEFAULT_FROM_EMAIL  = config("DEFAULT_FROM_EMAIL", default="noreply@mentminds.com")
FRONTEND_URL        = config("FRONTEND_URL", default="http://localhost:5500").rstrip("/")


def send_email(to_email: str, subject: str, html_content: str):
    """
    Send an HTML email.
    When SMTP credentials are not configured, logs delivery status without
    leaking secrets or tokens unless DEBUG=true.
    """
    if not EMAIL_HOST_USER or not EMAIL_HOST_PASSWORD:
        logger.info("SMTP not configured; skipping email delivery for %s (%s)", to_email, subject)
        return True

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = DEFAULT_FROM_EMAIL
        msg["To"]      = to_email
        msg.attach(MIMEText(html_content, "html"))

        with smtplib.SMTP(EMAIL_HOST, EMAIL_PORT, timeout=15) as server:
            server.starttls()
            server.login(EMAIL_HOST_USER, EMAIL_HOST_PASSWORD)
            server.sendmail(DEFAULT_FROM_EMAIL, to_email, msg.as_string())

        return True
    except Exception as e:
        logger.warning("Email send failed for %s: %s", to_email, e)
        return False


def send_verification_email(to_email: str, full_name: str, token: str):
    """Send email verification link"""
    verify_url = f"{FRONTEND_URL}/verify-email.html?token={token}"
    safe_name = html_lib.escape(full_name or "there")

    if DEBUG:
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


def send_password_reset_email(to_email: str, full_name: str, token: str):
    """Send password reset link"""
    reset_url = f"{FRONTEND_URL}/reset-password.html?token={token}"
    safe_name = html_lib.escape(full_name or "there")

    if DEBUG:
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

