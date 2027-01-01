"""
Paystack NGN Payments, Mentor Earnings & Payout Requests (Phases 4 & 5)
GET   /payments/config                 - check if Paystack is configured + fee %
POST  /payments/initialize             - initialize Paystack checkout for a paid class or 1-on-1 session
POST  /payments/verify/{reference}     - server-side verify Paystack payment & fulfill access
POST  /payments/webhook                - Paystack v1 & v2 HMAC-SHA512 webhook (charge.success)
GET   /payments/me                     - mentee receipts, mentor earnings + balance, or admin revenue
GET   /payments/payout-account         - mentor bank details
PUT   /payments/payout-account         - save/update mentor bank details (NGN bank)
GET   /payments/payouts/me             - mentor payout history + withdrawable balance
POST  /payments/payouts                - mentor requests withdrawal from available 90% balance
GET   /payments/admin/payouts          - admin lists mentor payout requests
PATCH /payments/admin/payouts/{id}     - admin approves, marks paid, or rejects a payout request
"""
import asyncio
import hashlib
import hmac
import json
import logging
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from decouple import config
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Session, relationship
from sqlalchemy.sql import func

from classrooms import Course, Enrollment
from database import Base, get_db
from dependencies import get_current_user, require_role
from models import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/payments", tags=["Payments"])

PAYSTACK_API_BASE = "https://api.paystack.co"
PLATFORM_FEE_PCT = 10  # 10% MentMinds platform fee, 90% mentor payout
MIN_PAYOUT_NGN = 1000
VALID_PAYOUT_STATUSES = {"pending", "approved", "paid", "rejected"}


# ─────────────────────────────────────────────────────────────────────────────
#  DB Models
# ─────────────────────────────────────────────────────────────────────────────

class Payment(Base):
    __tablename__ = "payments"
    __table_args__ = (
        UniqueConstraint("reference", name="uq_payments_reference"),
    )

    id                = Column(Integer, primary_key=True, index=True)
    user_id           = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    mentor_user_id    = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    item_type         = Column(String(30), nullable=False, default="course")  # course | session
    item_id           = Column(Integer, nullable=False, index=True)
    item_title        = Column(String(255), nullable=True)
    amount_ngn        = Column(Integer, nullable=False)
    platform_fee_ngn  = Column(Integer, nullable=False, default=0)
    mentor_payout_ngn = Column(Integer, nullable=False, default=0)
    currency          = Column(String(10), nullable=False, default="NGN")
    provider          = Column(String(30), nullable=False, default="paystack")
    reference         = Column(String(100), nullable=False, index=True)
    status            = Column(String(20), nullable=False, default="pending")  # pending | paid | failed
    authorization_url = Column(String(500), nullable=True)
    paid_at           = Column(DateTime(timezone=True), nullable=True)
    created_at        = Column(DateTime(timezone=True), server_default=func.now())

    payer  = relationship("User", foreign_keys=[user_id])
    mentor = relationship("User", foreign_keys=[mentor_user_id])


class MentorPayoutAccount(Base):
    __tablename__ = "mentor_payout_accounts"

    id             = Column(Integer, primary_key=True, index=True)
    user_id        = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False, index=True)
    bank_name      = Column(String(120), nullable=False)
    account_number = Column(String(30), nullable=False)
    account_name   = Column(String(255), nullable=False)
    updated_at     = Column(DateTime(timezone=True), onupdate=func.now(), server_default=func.now())

    user = relationship("User", foreign_keys=[user_id])


class PayoutRequest(Base):
    __tablename__ = "payout_requests"

    id             = Column(Integer, primary_key=True, index=True)
    mentor_user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    amount_ngn     = Column(Integer, nullable=False)
    bank_name      = Column(String(120), nullable=False)
    account_number = Column(String(30), nullable=False)
    account_name   = Column(String(255), nullable=False)
    status         = Column(String(20), nullable=False, default="pending", index=True)  # pending | approved | paid | rejected
    admin_note     = Column(Text, nullable=True)
    reference      = Column(String(120), nullable=True)
    processed_by   = Column(Integer, ForeignKey("users.id"), nullable=True)
    processed_at   = Column(DateTime(timezone=True), nullable=True)
    created_at     = Column(DateTime(timezone=True), server_default=func.now())

    mentor = relationship("User", foreign_keys=[mentor_user_id])


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class PaymentInitRequest(BaseModel):
    item_type: str = Field(default="course", pattern="^(course|session)$")
    item_id: int = Field(gt=0)
    callback_url: Optional[str] = Field(default=None, max_length=500)


class PaymentOut(BaseModel):
    id: int
    reference: str
    item_type: str
    item_id: int
    item_title: Optional[str]
    amount_ngn: int
    platform_fee_ngn: int
    mentor_payout_ngn: int
    currency: str
    provider: str
    status: str
    authorization_url: Optional[str] = None
    payer_name: Optional[str] = None
    paid_at: Optional[datetime] = None
    created_at: Optional[datetime] = None


class PayoutAccountIn(BaseModel):
    bank_name: str = Field(min_length=2, max_length=120)
    account_number: str = Field(min_length=6, max_length=30)
    account_name: str = Field(min_length=2, max_length=255)


class PayoutAccountOut(BaseModel):
    bank_name: str
    account_number: str
    account_name: str
    updated_at: Optional[datetime] = None


class PayoutRequestIn(BaseModel):
    amount_ngn: int = Field(ge=MIN_PAYOUT_NGN, le=50000000)


class PayoutStatusUpdateIn(BaseModel):
    status: str = Field(pattern="^(approved|paid|rejected)$")
    admin_note: Optional[str] = Field(default=None, max_length=1000)
    reference: Optional[str] = Field(default=None, max_length=120)


class PayoutRequestOut(BaseModel):
    id: int
    mentor_user_id: int
    mentor_name: str
    mentor_email: str
    amount_ngn: int
    bank_name: str
    account_number: str
    account_name: str
    status: str
    admin_note: Optional[str] = None
    reference: Optional[str] = None
    processed_at: Optional[datetime] = None
    created_at: Optional[datetime] = None


# ─────────────────────────────────────────────────────────────────────────────
#  Config & Paystack HTTP Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _paystack_secret() -> str:
    return config("PAYSTACK_SECRET_KEY", default="").strip().strip('"').strip("'")


def _paystack_webhook_secret() -> str:
    return config("PAYSTACK_WEBHOOK_SECRET", default="").strip().strip('"').strip("'")


def is_paystack_configured() -> bool:
    return bool(_paystack_secret())


def _frontend_base() -> str:
    return config("FRONTEND_URL", default="https://mentminds.vercel.app").strip().rstrip("/")


def _compute_split(amount_ngn: int) -> tuple[int, int]:
    fee = round(amount_ngn * (PLATFORM_FEE_PCT / 100.0))
    return fee, max(0, amount_ngn - fee)


def _verify_paystack_signature(raw_body: bytes, header_sig: str) -> bool:
    """
    Verify Paystack webhook signature across both Dashboard v1 and Dashboard v2:
    - v2 sends `Paystack-Signature` signed with `PAYSTACK_WEBHOOK_SECRET` (whsec_...)
    - v1 sends `x-paystack-signature` signed with `PAYSTACK_SECRET_KEY` (sk_...)
    Accepts valid HMAC-SHA512 match against either configured secret for zero-downtime migration.
    """
    if not header_sig:
        return False
    candidate_secrets = []
    wh_secret = _paystack_webhook_secret()
    api_secret = _paystack_secret()
    if wh_secret:
        candidate_secrets.append(wh_secret)
    if api_secret and api_secret not in candidate_secrets:
        candidate_secrets.append(api_secret)

    for sec in candidate_secrets:
        expected = hmac.new(sec.encode("utf-8"), raw_body, hashlib.sha512).hexdigest()
        if hmac.compare_digest(header_sig, expected):
            return True
    return False


def _paystack_request(method: str, path: str, payload: Optional[dict] = None) -> dict:
    secret = _paystack_secret()
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Paystack payments are not configured yet. Add PAYSTACK_SECRET_KEY in backend environment variables.",
        )

    url = f"{PAYSTACK_API_BASE}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
            "User-Agent": "MentMinds-API/1.0",
        },
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", errors="replace")[:300]
        logger.warning("Paystack HTTP %s for %s: %s", e.code, path, err_text)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Payment gateway error (HTTP {e.code}). Please try again.",
        )
    except Exception as e:
        logger.warning("Paystack request error for %s: %s", path, e)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to reach Paystack right now. Please try again shortly.",
        )

    if not body.get("status"):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=body.get("message") or "Paystack rejected the transaction request.",
        )
    return body.get("data") or {}


def _serialize_payment(p: Payment) -> PaymentOut:
    return PaymentOut(
        id=p.id,
        reference=p.reference,
        item_type=p.item_type,
        item_id=p.item_id,
        item_title=p.item_title,
        amount_ngn=p.amount_ngn,
        platform_fee_ngn=p.platform_fee_ngn,
        mentor_payout_ngn=p.mentor_payout_ngn,
        currency=p.currency,
        provider=p.provider,
        status=p.status,
        authorization_url=p.authorization_url,
        payer_name=p.payer.full_name if p.payer else None,
        paid_at=p.paid_at,
        created_at=p.created_at,
    )


def _serialize_payout(pr: PayoutRequest) -> PayoutRequestOut:
    return PayoutRequestOut(
        id=pr.id,
        mentor_user_id=pr.mentor_user_id,
        mentor_name=pr.mentor.full_name if pr.mentor else "Mentor",
        mentor_email=pr.mentor.email if pr.mentor else "",
        amount_ngn=pr.amount_ngn,
        bank_name=pr.bank_name,
        account_number=pr.account_number,
        account_name=pr.account_name,
        status=pr.status,
        admin_note=pr.admin_note,
        reference=pr.reference,
        processed_at=pr.processed_at,
        created_at=pr.created_at,
    )


def _mentor_balance_summary(db: Session, mentor_user_id: int) -> dict:
    paid_rows = (
        db.query(Payment)
        .filter(Payment.mentor_user_id == mentor_user_id, Payment.status == "paid")
        .order_by(Payment.paid_at.desc(), Payment.created_at.desc())
        .all()
    )
    payout_rows = (
        db.query(PayoutRequest)
        .filter(PayoutRequest.mentor_user_id == mentor_user_id)
        .order_by(PayoutRequest.created_at.desc())
        .all()
    )

    gross = sum(r.amount_ngn for r in paid_rows)
    fees = sum(r.platform_fee_ngn for r in paid_rows)
    net = sum(r.mentor_payout_ngn for r in paid_rows)
    pending_payout = sum(p.amount_ngn for p in payout_rows if p.status in ("pending", "approved"))
    paid_out = sum(p.amount_ngn for p in payout_rows if p.status == "paid")
    available = max(0, net - pending_payout - paid_out)

    return {
        "gross_ngn": gross,
        "platform_fee_ngn": fees,
        "net_earnings_ngn": net,
        "pending_payout_ngn": pending_payout,
        "paid_out_ngn": paid_out,
        "available_balance_ngn": available,
        "paid_rows": paid_rows,
        "payout_rows": payout_rows,
    }


def _fulfill_paid_payment(payment: Payment, db: Session) -> bool:
    """Idempotently mark payment as paid and fulfill course enrollment or paid 1-on-1 session."""
    just_paid = payment.status != "paid"
    if just_paid:
        payment.status = "paid"
        payment.paid_at = datetime.now(timezone.utc)

    fulfilled_now = False
    if payment.item_type == "course":
        existing = db.query(Enrollment).filter(
            Enrollment.user_id == payment.user_id,
            Enrollment.course_id == payment.item_id,
        ).first()
        if not existing:
            db.add(Enrollment(user_id=payment.user_id, course_id=payment.item_id))
            fulfilled_now = True
    elif payment.item_type == "session":
        from sessions import MentorshipSession
        session_row = db.query(MentorshipSession).filter(MentorshipSession.id == payment.item_id).first()
        if session_row and session_row.payment_status != "paid":
            session_row.payment_status = "paid"
            fulfilled_now = True

    db.commit()
    db.refresh(payment)

    if just_paid:
        from notifications import create_notification
        target_link = (
            f"classroom_detail.html?id={payment.item_id}"
            if payment.item_type == "course"
            else "sessions.html"
        )
        create_notification(
            db,
            payment.user_id,
            "payment",
            f"Payment confirmed: {payment.item_title or 'MentMinds Purchase'}",
            f"Your payment of ₦{payment.amount_ngn:,} (Ref: {payment.reference}) was confirmed and access is now unlocked.",
            link=target_link,
            send_email_alert=True,
            cta_label="Open Access",
            commit=True,
        )
        if payment.mentor_user_id:
            payer_name = payment.payer.full_name if payment.payer else "A mentee"
            mentor_link = "classrooms.html" if payment.item_type == "course" else "sessions.html"
            create_notification(
                db,
                payment.mentor_user_id,
                "payment",
                f"New ₦{payment.mentor_payout_ngn:,} earnings credited",
                f"{payer_name} paid ₦{payment.amount_ngn:,} for '{payment.item_title}'. Your 90% share (₦{payment.mentor_payout_ngn:,}) is now in your available balance.",
                link=mentor_link,
                send_email_alert=True,
                cta_label="View Earnings",
                commit=True,
            )

    return fulfilled_now


# ─────────────────────────────────────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/config")
def payment_config():
    """Return non-secret Paystack configuration status for frontend UI."""
    return {
        "provider": "paystack",
        "currency": "NGN",
        "platform_fee_pct": PLATFORM_FEE_PCT,
        "min_payout_ngn": MIN_PAYOUT_NGN,
        "provider_ready": is_paystack_configured(),
        "webhook_secret_configured": bool(_paystack_webhook_secret() or _paystack_secret()),
        "public_key_configured": bool(config("PAYSTACK_PUBLIC_KEY", default="").strip()),
    }


@router.post("/initialize", status_code=status.HTTP_201_CREATED)
async def initialize_payment(
    payload: PaymentInitRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Initialize a Paystack NGN checkout transaction for a paid class or paid 1-on-1 session."""
    if (current_user.role or "").lower() != "mentee":
        raise HTTPException(status_code=403, detail="Only mentees can purchase classes or sessions")

    if payload.item_type == "course":
        course = db.query(Course).filter(
            Course.id == payload.item_id,
            Course.is_published == True,
        ).first()
        if not course:
            raise HTTPException(status_code=404, detail="Class not found")

        if not course.is_paid or (course.price_ngn or 0) <= 0:
            raise HTTPException(status_code=400, detail="This class is free — enroll directly without payment")

        already_enrolled = db.query(Enrollment).filter(
            Enrollment.user_id == current_user.id,
            Enrollment.course_id == course.id,
        ).first()
        if already_enrolled:
            raise HTTPException(status_code=400, detail="You are already enrolled in this class")

        if course.max_seats is not None:
            current_count = db.query(Enrollment).filter(Enrollment.course_id == course.id).count()
            if current_count >= course.max_seats:
                raise HTTPException(status_code=400, detail="This class has reached its maximum seat capacity")

        amount_ngn = int(course.price_ngn)
        mentor_user_id = course.created_by
        item_title = course.title
        reference = f"MM-{course.id}-{current_user.id}-{uuid4().hex[:10].upper()}"
        default_cb = f"{_frontend_base()}/classroom_detail.html?id={course.id}&payment_ref={reference}"
    else:
        from sessions import MentorshipSession
        session_row = db.query(MentorshipSession).filter(MentorshipSession.id == payload.item_id).first()
        if not session_row:
            raise HTTPException(status_code=404, detail="Session not found")
        if session_row.mentee_user_id != current_user.id:
            raise HTTPException(status_code=403, detail="You can only pay for your own session")
        if (session_row.fee_ngn or 0) <= 0:
            raise HTTPException(status_code=400, detail="This 1-on-1 session is free")
        if session_row.payment_status == "paid":
            raise HTTPException(status_code=400, detail="This session has already been paid for")
        if session_row.status == "cancelled":
            raise HTTPException(status_code=400, detail="Cannot pay for a cancelled session")

        amount_ngn = int(session_row.fee_ngn)
        mentor_user_id = session_row.mentor.user_id if session_row.mentor else None
        item_title = f"1-on-1 Session: {session_row.topic}"
        reference = f"MMS-{session_row.id}-{current_user.id}-{uuid4().hex[:10].upper()}"
        default_cb = f"{_frontend_base()}/sessions.html?payment_ref={reference}"

    fee_ngn, payout_ngn = _compute_split(amount_ngn)
    callback_url = (payload.callback_url or "").strip() or default_cb

    ps_data = await asyncio.to_thread(
        _paystack_request,
        "POST",
        "/transaction/initialize",
        {
            "email": current_user.email,
            "amount": amount_ngn * 100,  # Paystack expects kobo
            "currency": "NGN",
            "reference": reference,
            "callback_url": callback_url,
            "metadata": {
                "user_id": current_user.id,
                "item_type": payload.item_type,
                "item_id": payload.item_id,
                "item_title": item_title,
            },
        },
    )

    auth_url = ps_data.get("authorization_url")
    if not auth_url:
        raise HTTPException(status_code=502, detail="Paystack did not return a checkout URL")

    payment = Payment(
        user_id=current_user.id,
        mentor_user_id=mentor_user_id,
        item_type=payload.item_type,
        item_id=payload.item_id,
        item_title=item_title,
        amount_ngn=amount_ngn,
        platform_fee_ngn=fee_ngn,
        mentor_payout_ngn=payout_ngn,
        currency="NGN",
        provider="paystack",
        reference=reference,
        status="pending",
        authorization_url=auth_url,
    )
    db.add(payment)
    db.commit()
    db.refresh(payment)

    return {
        "payment": _serialize_payment(payment),
        "authorization_url": auth_url,
        "reference": reference,
    }


@router.post("/verify/{reference}")
async def verify_payment(
    reference: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Verify a Paystack transaction server-side and fulfill class enrollment or paid session."""
    payment = db.query(Payment).filter(Payment.reference == reference).first()
    if not payment:
        raise HTTPException(status_code=404, detail="Payment reference not found")

    if (current_user.role or "").lower() != "admin" and payment.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized to verify this payment")

    if payment.status == "paid":
        _fulfill_paid_payment(payment, db)
        return {
            "status": "paid",
            "enrolled": payment.item_type == "course",
            "payment": _serialize_payment(payment),
        }

    ps_data = await asyncio.to_thread(
        _paystack_request,
        "GET",
        f"/transaction/verify/{reference}",
    )

    ps_status = (ps_data.get("status") or "").lower()
    ps_amount_kobo = int(ps_data.get("amount") or 0)
    ps_currency = (ps_data.get("currency") or "NGN").upper()
    expected_kobo = payment.amount_ngn * 100

    if ps_status == "success" and ps_amount_kobo >= expected_kobo and ps_currency == "NGN":
        _fulfill_paid_payment(payment, db)
        return {
            "status": "paid",
            "enrolled": payment.item_type == "course",
            "payment": _serialize_payment(payment),
        }

    if ps_status in ("failed", "abandoned", "reversed"):
        payment.status = "failed"
        db.commit()

    raise HTTPException(
        status_code=400,
        detail=f"Payment not completed yet (gateway status: {ps_status or 'pending'}).",
    )


@router.post("/webhook")
async def paystack_webhook(
    request: Request,
    db: Session = Depends(get_db),
):
    """Receive Paystack v1 & v2 webhook events (verified via HMAC-SHA512 signature)."""
    if not (_paystack_webhook_secret() or _paystack_secret()):
        raise HTTPException(status_code=503, detail="Paystack webhook secret not configured")

    raw_body = await request.body()
    signature = (
        request.headers.get("paystack-signature")
        or request.headers.get("x-paystack-signature")
        or ""
    ).strip()
    if not _verify_paystack_signature(raw_body, signature):
        raise HTTPException(status_code=401, detail="Invalid Paystack signature")

    try:
        event_body = json.loads(raw_body.decode("utf-8"))
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid webhook JSON payload")

    event_name = (event_body.get("event") or "").lower()
    data = event_body.get("data") or {}
    reference = data.get("reference")

    if event_name == "charge.success" and reference:
        payment = db.query(Payment).filter(Payment.reference == reference).first()
        if payment:
            amount_kobo = int(data.get("amount") or 0)
            if amount_kobo >= payment.amount_ngn * 100:
                _fulfill_paid_payment(payment, db)

    return {"received": True}


@router.get("/me")
def my_payments_and_earnings(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return role-aware payment receipts (mentee), earnings & balance (mentor), or revenue (admin)."""
    role = (current_user.role or "").lower()

    if role == "mentor":
        summary = _mentor_balance_summary(db, current_user.id)
        acct = db.query(MentorPayoutAccount).filter(MentorPayoutAccount.user_id == current_user.id).first()
        return {
            "role": "mentor",
            "currency": "NGN",
            "gross_ngn": summary["gross_ngn"],
            "platform_fee_ngn": summary["platform_fee_ngn"],
            "net_earnings_ngn": summary["net_earnings_ngn"],
            "pending_payout_ngn": summary["pending_payout_ngn"],
            "paid_out_ngn": summary["paid_out_ngn"],
            "available_balance_ngn": summary["available_balance_ngn"],
            "min_payout_ngn": MIN_PAYOUT_NGN,
            "paid_transactions": len(summary["paid_rows"]),
            "payout_account": (
                PayoutAccountOut(
                    bank_name=acct.bank_name,
                    account_number=acct.account_number,
                    account_name=acct.account_name,
                    updated_at=acct.updated_at,
                )
                if acct
                else None
            ),
            "transactions": [_serialize_payment(r) for r in summary["paid_rows"][:50]],
        }

    if role == "admin":
        rows = (
            db.query(Payment)
            .filter(Payment.status == "paid")
            .order_by(Payment.paid_at.desc(), Payment.created_at.desc())
            .all()
        )
        return {
            "role": "admin",
            "currency": "NGN",
            "gross_ngn": sum(r.amount_ngn for r in rows),
            "platform_fee_ngn": sum(r.platform_fee_ngn for r in rows),
            "mentor_payout_ngn": sum(r.mentor_payout_ngn for r in rows),
            "paid_transactions": len(rows),
            "transactions": [_serialize_payment(r) for r in rows[:50]],
        }

    rows = (
        db.query(Payment)
        .filter(Payment.user_id == current_user.id)
        .order_by(Payment.created_at.desc())
        .all()
    )
    return {
        "role": "mentee",
        "currency": "NGN",
        "total_spent_ngn": sum(r.amount_ngn for r in rows if r.status == "paid"),
        "transactions": [_serialize_payment(r) for r in rows[:50]],
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Mentor Bank Account & Payout Requests
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/payout-account")
def get_payout_account(
    current_user: User = Depends(require_role("mentor", "admin")),
    db: Session = Depends(get_db),
):
    acct = db.query(MentorPayoutAccount).filter(MentorPayoutAccount.user_id == current_user.id).first()
    if not acct:
        return {"configured": False, "account": None}
    return {
        "configured": True,
        "account": PayoutAccountOut(
            bank_name=acct.bank_name,
            account_number=acct.account_number,
            account_name=acct.account_name,
            updated_at=acct.updated_at,
        ),
    }


@router.put("/payout-account", response_model=PayoutAccountOut)
def upsert_payout_account(
    payload: PayoutAccountIn,
    current_user: User = Depends(require_role("mentor", "admin")),
    db: Session = Depends(get_db),
):
    """Save or update Nigerian bank account details for mentor payouts."""
    acct_num = "".join(ch for ch in payload.account_number.strip() if ch.isdigit())
    if len(acct_num) < 10:
        raise HTTPException(status_code=400, detail="Enter a valid 10-digit Nigerian NUBAN account number")

    acct = db.query(MentorPayoutAccount).filter(MentorPayoutAccount.user_id == current_user.id).first()
    if acct:
        acct.bank_name = payload.bank_name.strip()
        acct.account_number = acct_num
        acct.account_name = payload.account_name.strip()
    else:
        acct = MentorPayoutAccount(
            user_id=current_user.id,
            bank_name=payload.bank_name.strip(),
            account_number=acct_num,
            account_name=payload.account_name.strip(),
        )
        db.add(acct)
    db.commit()
    db.refresh(acct)
    return PayoutAccountOut(
        bank_name=acct.bank_name,
        account_number=acct.account_number,
        account_name=acct.account_name,
        updated_at=acct.updated_at,
    )


@router.get("/payouts/me")
def my_payout_requests(
    current_user: User = Depends(require_role("mentor", "admin")),
    db: Session = Depends(get_db),
):
    summary = _mentor_balance_summary(db, current_user.id)
    acct = db.query(MentorPayoutAccount).filter(MentorPayoutAccount.user_id == current_user.id).first()
    return {
        "currency": "NGN",
        "min_payout_ngn": MIN_PAYOUT_NGN,
        "net_earnings_ngn": summary["net_earnings_ngn"],
        "pending_payout_ngn": summary["pending_payout_ngn"],
        "paid_out_ngn": summary["paid_out_ngn"],
        "available_balance_ngn": summary["available_balance_ngn"],
        "payout_account": (
            PayoutAccountOut(
                bank_name=acct.bank_name,
                account_number=acct.account_number,
                account_name=acct.account_name,
                updated_at=acct.updated_at,
            )
            if acct
            else None
        ),
        "payouts": [_serialize_payout(p) for p in summary["payout_rows"][:50]],
    }


@router.post("/payouts", response_model=PayoutRequestOut, status_code=status.HTTP_201_CREATED)
def request_mentor_payout(
    payload: PayoutRequestIn,
    current_user: User = Depends(require_role("mentor", "admin")),
    db: Session = Depends(get_db),
):
    """Request withdrawal of available 90% mentor earnings to saved bank account."""
    acct = db.query(MentorPayoutAccount).filter(MentorPayoutAccount.user_id == current_user.id).first()
    if not acct:
        raise HTTPException(
            status_code=400,
            detail="Please save your Nigerian bank account details before requesting a payout",
        )

    summary = _mentor_balance_summary(db, current_user.id)
    available = summary["available_balance_ngn"]
    if payload.amount_ngn > available:
        raise HTTPException(
            status_code=400,
            detail=f"Requested amount (₦{payload.amount_ngn:,}) exceeds available balance (₦{available:,})",
        )

    pr = PayoutRequest(
        mentor_user_id=current_user.id,
        amount_ngn=payload.amount_ngn,
        bank_name=acct.bank_name,
        account_number=acct.account_number,
        account_name=acct.account_name,
        status="pending",
    )
    db.add(pr)
    db.commit()
    db.refresh(pr)

    # Notify admins in-app
    from notifications import create_notification
    admins = db.query(User).filter(User.role == "admin", User.is_active == True).all()
    for admin_u in admins:
        create_notification(
            db,
            admin_u.id,
            "payout",
            f"New mentor payout request: ₦{pr.amount_ngn:,}",
            f"{current_user.full_name} requested ₦{pr.amount_ngn:,} to {pr.bank_name} ({pr.account_number}).",
            link="admin.html#payoutsPanel",
            send_email_alert=False,
        )
    if admins:
        db.commit()

    return _serialize_payout(pr)


@router.get("/admin/payouts", response_model=list[PayoutRequestOut])
def admin_list_payouts(
    status_filter: str = Query("all", alias="status", description="all | pending | approved | paid | rejected"),
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    q = db.query(PayoutRequest)
    norm = status_filter.strip().lower()
    if norm != "all":
        if norm not in VALID_PAYOUT_STATUSES:
            raise HTTPException(status_code=400, detail="Invalid payout status filter")
        q = q.filter(PayoutRequest.status == norm)
    rows = q.order_by(PayoutRequest.created_at.desc()).limit(200).all()
    return [_serialize_payout(r) for r in rows]


@router.patch("/admin/payouts/{payout_id}", response_model=PayoutRequestOut)
def admin_update_payout_status(
    payout_id: int,
    payload: PayoutStatusUpdateIn,
    current_user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
):
    pr = db.query(PayoutRequest).filter(PayoutRequest.id == payout_id).first()
    if not pr:
        raise HTTPException(status_code=404, detail="Payout request not found")

    if pr.status == "paid" and payload.status != "paid":
        raise HTTPException(status_code=400, detail="Settled payouts cannot be reverted")

    pr.status = payload.status
    if payload.admin_note is not None:
        pr.admin_note = payload.admin_note.strip() or None
    if payload.reference is not None:
        pr.reference = payload.reference.strip() or None
    pr.processed_by = current_user.id
    pr.processed_at = datetime.now(timezone.utc)
    from admin import record_admin_action
    record_admin_action(
        db,
        current_user.id,
        "payout_update",
        "payout",
        pr.id,
        f"Marked mentor payout #{pr.id} (₦{pr.amount_ngn:,} to {pr.bank_name}) as '{pr.status}'.",
    )
    db.commit()
    db.refresh(pr)

    from notifications import create_notification
    if pr.status == "paid":
        title = f"Payout sent: ₦{pr.amount_ngn:,}"
        msg = f"Your payout of ₦{pr.amount_ngn:,} to {pr.bank_name} ({pr.account_number}) has been settled."
        if pr.reference:
            msg += f" Transfer ref: {pr.reference}."
    elif pr.status == "approved":
        title = f"Payout approved: ₦{pr.amount_ngn:,}"
        msg = f"Your payout request of ₦{pr.amount_ngn:,} was approved and is queued for bank transfer."
    else:
        title = f"Payout request rejected: ₦{pr.amount_ngn:,}"
        msg = f"Your payout request of ₦{pr.amount_ngn:,} was declined and returned to your available balance."
        if pr.admin_note:
            msg += f" Note: {pr.admin_note}"

    create_notification(
        db,
        pr.mentor_user_id,
        "payout",
        title,
        msg,
        link="classrooms.html",
        send_email_alert=True,
        cta_label="View Payouts",
        commit=True,
    )

    return _serialize_payout(pr)
