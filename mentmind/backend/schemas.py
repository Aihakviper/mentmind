"""
Pydantic schemas - what goes IN and comes OUT of each endpoint
"""
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, EmailStr, field_validator


# ─────────────────────────────────────────────
#  Auth schemas
# ─────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str
    password: str
    confirm_password: str
    role: str = "mentee"                        # mentee | mentor | partner
    phone: Optional[str] = None
    location: Optional[str] = None
    bio: Optional[str] = None
    industry: Optional[str] = None
    areas_of_interest: Optional[List[str]] = []  # for mentee
    expertise_areas: Optional[List[str]] = []    # for mentor
    current_skills: Optional[List[str]] = []     # captured for matching/onboarding
    organization_name: Optional[str] = None      # for partner

    @field_validator("role")
    @classmethod
    def validate_role(cls, v):
        if v not in ["mentee", "mentor", "partner"]:
            raise ValueError("Role must be mentee, mentor, or partner")
        return v

    @field_validator("password")
    @classmethod
    def validate_password(cls, v):
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters")
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one number")
        return v

    @field_validator("confirm_password")
    @classmethod
    def passwords_match(cls, v, info):
        if "password" in info.data and v != info.data["password"]:
            raise ValueError("Passwords do not match")
        return v

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, v):
        if len(v.strip()) < 2:
            raise ValueError("Full name must be at least 2 characters")
        return v.strip()


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class VerifyEmailRequest(BaseModel):
    token: str


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str
    password: str
    confirm_password: str

    @field_validator("password")
    @classmethod
    def validate_password(cls, v):
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters")
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one number")
        return v

    @field_validator("confirm_password")
    @classmethod
    def passwords_match(cls, v, info):
        if "password" in info.data and v != info.data["password"]:
            raise ValueError("Passwords do not match")
        return v


class ChangePasswordRequest(BaseModel):
    old_password: str
    new_password: str
    confirm_password: str

    @field_validator("new_password")
    @classmethod
    def validate_password(cls, v):
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters")
        return v

    @field_validator("confirm_password")
    @classmethod
    def passwords_match(cls, v, info):
        if "new_password" in info.data and v != info.data["new_password"]:
            raise ValueError("Passwords do not match")
        return v


class RefreshTokenRequest(BaseModel):
    refresh_token: str


# ─────────────────────────────────────────────
#  Response schemas
# ─────────────────────────────────────────────

class MenteeProfileResponse(BaseModel):
    current_level: str = "beginner"
    areas_of_interest: List[str] = []
    current_skills: List[str] = []
    industry: Optional[str] = None
    preferred_style: Optional[str] = None
    goals: Optional[str] = None
    learning_pace: Optional[str] = "medium"
    availability_hours: int = 5
    total_points: int = 0
    learning_hours: float = 0.0
    completed_tasks: int = 0

    class Config:
        from_attributes = True


class MentorProfileResponse(BaseModel):
    current_position: Optional[str] = None
    company: Optional[str] = None
    industry: Optional[str] = None
    years_of_experience: int = 0
    expertise_areas: List[str] = []
    skills: List[str] = []
    mentorship_style: Optional[str] = None
    availability: Optional[str] = None
    availability_hours: int = 10
    languages: List[str] = []
    timezone: Optional[str] = None
    session_fee_ngn: int = 0
    verification_status: str = "pending"
    rating: float = 0.0
    total_mentees: int = 0
    total_sessions: int = 0
    acceptance_rate: float = 0.0

    class Config:
        from_attributes = True


class PartnerProfileResponse(BaseModel):
    organization_name: str
    partner_type: str = "company"
    industry: Optional[str] = None
    size: Optional[str] = None
    website: Optional[str] = None
    verification_status: str = "pending"

    class Config:
        from_attributes = True


class UserResponse(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    phone: Optional[str]
    location: Optional[str]
    bio: Optional[str]
    profile_image: Optional[str]
    linkedin_url: Optional[str]
    twitter_url: Optional[str]
    is_verified: bool
    is_active: bool
    created_at: datetime
    mentee_profile: Optional[MenteeProfileResponse] = None
    mentor_profile: Optional[MentorProfileResponse] = None
    partner_profile: Optional[PartnerProfileResponse] = None

    class Config:
        from_attributes = True


class TokensResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class LoginResponse(BaseModel):
    message: str
    tokens: TokensResponse
    user: UserResponse
    is_verified: bool


class RegisterResponse(BaseModel):
    message: str
    user: UserResponse


class MessageResponse(BaseModel):
    message: str


class UpdateProfileRequest(BaseModel):
    full_name: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    bio: Optional[str] = None
    linkedin_url: Optional[str] = None
    twitter_url: Optional[str] = None


class UpdateFullProfileRequest(UpdateProfileRequest):
    # Mentee fields
    current_level: Optional[str] = None
    areas_of_interest: Optional[List[str]] = None
    current_skills: Optional[List[str]] = None
    preferred_style: Optional[str] = None
    goals: Optional[str] = None
    learning_pace: Optional[str] = None

    # Shared matching / availability fields
    industry: Optional[str] = None
    availability_hours: Optional[int] = None

    # Mentor fields
    current_position: Optional[str] = None
    company: Optional[str] = None
    years_of_experience: Optional[int] = None
    expertise_areas: Optional[List[str]] = None
    skills: Optional[List[str]] = None
    mentorship_style: Optional[str] = None
    availability: Optional[str] = None
    languages: Optional[List[str]] = None
    timezone: Optional[str] = None
    session_fee_ngn: Optional[int] = None

    # Partner fields
    organization_name: Optional[str] = None
    partner_type: Optional[str] = None
    size: Optional[str] = None
    website: Optional[str] = None

    @field_validator("current_level")
    @classmethod
    def validate_level(cls, v):
        if v is None:
            return v
        normalized = v.strip().lower()
        if normalized not in {"beginner", "intermediate", "advanced"}:
            raise ValueError("current_level must be beginner, intermediate, or advanced")
        return normalized

    @field_validator("learning_pace")
    @classmethod
    def validate_pace(cls, v):
        if v is None:
            return v
        normalized = v.strip().lower()
        if normalized not in {"slow", "medium", "fast"}:
            raise ValueError("learning_pace must be slow, medium, or fast")
        return normalized

    @field_validator("preferred_style", "mentorship_style")
    @classmethod
    def validate_style(cls, v):
        if v is None or not str(v).strip():
            return None
        normalized = v.strip().lower()
        if normalized not in {"structured", "flexible", "hands-on", "advisory"}:
            raise ValueError("Style must be structured, flexible, hands-on, or advisory")
        return normalized

    @field_validator("availability_hours")
    @classmethod
    def validate_hours(cls, v):
        if v is None:
            return v
        if v < 1 or v > 60:
            raise ValueError("availability_hours must be between 1 and 60")
        return v

    @field_validator("years_of_experience")
    @classmethod
    def validate_experience(cls, v):
        if v is None:
            return v
        if v < 0 or v > 60:
            raise ValueError("years_of_experience must be between 0 and 60")
        return v

    @field_validator("session_fee_ngn")
    @classmethod
    def validate_session_fee(cls, v):
        if v is None:
            return v
        if v < 0 or v > 5000000:
            raise ValueError("session_fee_ngn must be between 0 and 5,000,000 NGN")
        return v
