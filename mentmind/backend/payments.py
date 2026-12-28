"""
Paystack NGN Payments & Mentor Earnings routes (Phase 4)
GET  /payments/config              - check if Paystack is configured + fee %
POST /payments/initialize          - initialize Paystack checkout for a paid class
POST /payments/verify/{reference}  - server-side verify Paystack payment & auto-enroll
POST /payments/webhook             - Paystack HMAC-SHA512 webhook (charge.success)
GET  /payments/me                  - mentee receipts, mentor earnings, or admin revenue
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
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Session, relationship
from sqlalchemy.sql import func

from classrooms import Course, Enrollment
from database import Base, get_db
from dependencies import get_current_user
from models import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/payments", tags=["Payments"])

PAYSTACK_API_BASE = "https://api.paystack.co"
PLATFORM_FEE_PCT = 10  # 10% MentMinds platform fee, 90% mentor payout


# ─────────────────────────────────────────────────────────────────────────────
#  DB Model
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


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class PaymentInitRequest(BaseModel):
    item_type: str = Field(default="course", pattern="^(course)$")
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


# ─────────────────────────────────────────────────────────────────────────────
#  Config & Paystack HTTP Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _paystack_secret() -> str:
    return config("PAYSTACK_SECRET_KEY", default="").strip().strip('"').strip("'")


def is_paystack_configured() -> bool:
    return bool(_paystack_secret())


def _frontend_base() -> str:
    return config("FRONTEND_URL", default="https://mentminds.vercel.app").strip().rstrip("/")


def _compute_split(amount_ngn: int) -> tuple[int, int]:
    fee = round(amount_ngn * (PLATFORM_FEE_PCT / 100.0))
    return fee, max(0, amount_ngn - fee)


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


def _fulfill_paid_payment(payment: Payment, db: Session) -> bool:
    """Idempotently mark payment as paid and enroll mentee into the purchased course."""
    if payment.status != "paid":
        payment.status = "paid"
        payment.paid_at = datetime.now(timezone.utc)

    enrolled_now = False
    if payment.item_type == "course":
        existing = db.query(Enrollment).filter(
            Enrollment.user_id == payment.user_id,
            Enrollment.course_id == payment.item_id,
        ).first()
        if not existing:
            db.add(Enrollment(user_id=payment.user_id, course_id=payment.item_id))
            enrolled_now = True

    db.commit()
    db.refresh(payment)
    return enrolled_now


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
        "provider_ready": is_paystack_configured(),
        "public_key_configured": bool(config("PAYSTACK_PUBLIC_KEY", default="").strip()),
    }


@router.post("/initialize", status_code=status.HTTP_201_CREATED)
async def initialize_payment(
    payload: PaymentInitRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Initialize a Paystack NGN checkout transaction for a paid class."""
    if (current_user.role or "").lower() != "mentee":
        raise HTTPException(status_code=403, detail="Only mentees can purchase classes")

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
    fee_ngn, payout_ngn = _compute_split(amount_ngn)
    reference = f"MM-{course.id}-{current_user.id}-{uuid4().hex[:10].upper()}"
    callback_url = (payload.callback_url or "").strip() or (
        f"{_frontend_base()}/classroom_detail.html?id={course.id}&payment_ref={reference}"
    )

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
                "item_type": "course",
                "item_id": course.id,
                "course_title": course.title,
            },
        },
    )

    auth_url = ps_data.get("authorization_url")
    if not auth_url:
        raise HTTPException(status_code=502, detail="Paystack did not return a checkout URL")

    payment = Payment(
        user_id=current_user.id,
        mentor_user_id=course.created_by,
        item_type="course",
        item_id=course.id,
        item_title=course.title,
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
    """Verify a Paystack transaction server-side and auto-enroll the mentee upon success."""
    payment = db.query(Payment).filter(Payment.reference == reference).first()
    if not payment:
        raise HTTPException(status_code=404, detail="Payment reference not found")

    if (current_user.role or "").lower() != "admin" and payment.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized to verify this payment")

    if payment.status == "paid":
        _fulfill_paid_payment(payment, db)
        return {
            "status": "paid",
            "enrolled": True,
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
            "enrolled": True,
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
    """Receive Paystack webhook events (verified via HMAC-SHA512 x-paystack-signature)."""
    secret = _paystack_secret()
    if not secret:
        raise HTTPException(status_code=503, detail="Paystack webhook secret not configured")

    raw_body = await request.body()
    signature = (request.headers.get("x-paystack-signature") or "").strip()
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha512).hexdigest()
    if not signature or not hmac.compare_digest(signature, expected):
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
    """Return role-aware payment receipts (mentee), earnings (mentor), or revenue (admin)."""
    role = (current_user.role or "").lower()

    if role == "mentor":
        rows = (
            db.query(Payment)
            .filter(Payment.mentor_user_id == current_user.id, Payment.status == "paid")
            .order_by(Payment.paid_at.desc(), Payment.created_at.desc())
            .all()
        )
        gross = sum(r.amount_ngn for r in rows)
        fees = sum(r.platform_fee_ngn for r in rows)
        net = sum(r.mentor_payout_ngn for r in rows)
        return {
            "role": "mentor",
            "currency": "NGN",
            "gross_ngn": gross,
            "platform_fee_ngn": fees,
            "net_earnings_ngn": net,
            "paid_transactions": len(rows),
            "transactions": [_serialize_payment(r) for r in rows[:50]],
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
