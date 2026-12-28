"""
In-App Notifications & Actionable Email Alerts (Phase 5)
GET   /notifications              - list notifications for current user + unread count
GET   /notifications/unread-count - unread count for navbar bell badge
PATCH /notifications/{id}/read    - mark a notification read
POST  /notifications/read-all     - mark all notifications read
"""
import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from database import Base, get_db
from dependencies import get_current_user
from email_utils import send_notification_email_async
from models import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/notifications", tags=["Notifications"])


class Notification(Base):
    __tablename__ = "notifications"

    id         = Column(Integer, primary_key=True, index=True)
    user_id    = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    type       = Column(String(40), nullable=False, default="general")
    title      = Column(String(255), nullable=False)
    message    = Column(Text, nullable=False)
    link       = Column(String(500), nullable=True)
    is_read    = Column(Boolean, nullable=False, default=False, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class NotificationOut(BaseModel):
    id: int
    type: str
    title: str
    message: str
    link: Optional[str] = None
    is_read: bool
    created_at: Optional[datetime] = None


def _serialize(n: Notification) -> NotificationOut:
    return NotificationOut(
        id=n.id,
        type=n.type or "general",
        title=n.title,
        message=n.message,
        link=n.link,
        is_read=bool(n.is_read),
        created_at=n.created_at,
    )


def create_notification(
    db: Session,
    user_id: int,
    notif_type: str,
    title: str,
    message: str,
    link: Optional[str] = None,
    *,
    send_email_alert: bool = False,
    cta_label: str = "Open MentMinds",
    commit: bool = False,
) -> Optional[Notification]:
    """Create an in-app notification and optionally dispatch a non-blocking email alert."""
    if not user_id:
        return None
    row = Notification(
        user_id=user_id,
        type=(notif_type or "general")[:40],
        title=(title or "MentMinds Update")[:255],
        message=(message or "")[:2000],
        link=(link or "").strip()[:500] or None,
        is_read=False,
    )
    db.add(row)
    if commit:
        db.commit()
        db.refresh(row)

    if send_email_alert:
        try:
            recipient = db.query(User).filter(User.id == user_id).first()
            if recipient and recipient.email and recipient.is_active:
                send_notification_email_async(
                    to_email=recipient.email,
                    full_name=recipient.full_name or "there",
                    title=row.title,
                    message=row.message,
                    cta_path=row.link,
                    cta_label=cta_label,
                )
        except Exception as exc:
            logger.warning("Failed to queue notification email for user %s: %s", user_id, exc)

    return row


@router.get("")
def list_notifications(
    limit: int = Query(25, ge=1, le=100),
    unread_only: bool = Query(False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return recent notifications and total unread count for the logged-in user."""
    unread_count = (
        db.query(Notification)
        .filter(Notification.user_id == current_user.id, Notification.is_read == False)
        .count()
    )
    q = db.query(Notification).filter(Notification.user_id == current_user.id)
    if unread_only:
        q = q.filter(Notification.is_read == False)
    rows = q.order_by(Notification.created_at.desc(), Notification.id.desc()).limit(limit).all()
    return {
        "unread_count": unread_count,
        "notifications": [_serialize(r) for r in rows],
    }


@router.get("/unread-count")
def unread_notification_count(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    count = (
        db.query(Notification)
        .filter(Notification.user_id == current_user.id, Notification.is_read == False)
        .count()
    )
    return {"unread_count": count}


@router.patch("/{notification_id}/read", response_model=NotificationOut)
def mark_notification_read(
    notification_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    row = (
        db.query(Notification)
        .filter(Notification.id == notification_id, Notification.user_id == current_user.id)
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Notification not found")
    row.is_read = True
    db.commit()
    db.refresh(row)
    return _serialize(row)


@router.post("/read-all")
def mark_all_notifications_read(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    updated = (
        db.query(Notification)
        .filter(Notification.user_id == current_user.id, Notification.is_read == False)
        .update({"is_read": True}, synchronize_session=False)
    )
    db.commit()
    return {"message": "All notifications marked as read", "updated": int(updated or 0)}
