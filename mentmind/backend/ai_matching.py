"""
ML Mentor Matching Router
Integrates the trained v2 XGBoost mentor-matching model (with TF-IDF NLP features)
into FastAPI, with automatic fallback to v1 RandomForest or rule-based scoring.

Endpoints:
  GET  /ml/status            - check if model & TF-IDF vectorizer are loaded
  POST /ml/match             - get match score for a single mentor-mentee pair
  GET  /ml/recommend/{id}    - get top-k ML-ranked mentors for a mentee
  POST /ml/recommend         - get ML recommendations (pass mentee data directly)
"""
import os
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database import get_db
from dependencies import get_current_user
from models import MenteeProfile, MentorProfile, User

router = APIRouter(prefix="/ml", tags=["ML Mentor Matching"])

# ─────────────────────────────────────────────────────────────────────────────
#  Model state (lazy-loaded once and reused)
# ─────────────────────────────────────────────────────────────────────────────

_model = None
_feature_cols = None
_scaler = None
_tfidf_vectorizer = None
_model_type = "rule_based"
_model_version = "rule_based"  # "v2" | "v1" | "rule_based"
_uses_scaler = False
_load_error: Optional[str] = None
_load_attempted = False

TREE_MODEL_NAMES = {
    "XGBClassifier",
    "RandomForestClassifier",
    "GradientBoostingClassifier",
    "ExtraTreesClassifier",
    "DecisionTreeClassifier",
    "LGBMClassifier",
}

V1_DEFAULT_FEATURES = [
    "domain_overlap",
    "skill_overlap",
    "availability_compatibility",
    "style_match",
    "industry_match",
    "mentor_experience_years",
    "mentor_rating",
    "mentor_acceptance_rate",
    "mentor_total_mentees",
    "mentee_level_numeric",
    "experience_compatibility",
    "mentor_domain_count",
    "mentee_domain_count",
    "mentor_skill_count",
]

V2_DEFAULT_FEATURES = [
    "domain_overlap",
    "skill_overlap",
    "availability_compat",
    "style_match",
    "industry_match",
    "mentor_experience_years",
    "experience_gap_score",
    "mentee_level_numeric",
    "mentor_rating",
    "mentor_acceptance_rate",
    "mentor_total_mentees",
    "mentor_domain_count",
    "mentee_domain_count",
    "mentor_skill_count",
    "mentee_skill_count",
    "bio_goal_tfidf_sim",
    "bio_goal_sbert_sim",
    "bio_domain_coverage",
    "bio_skill_coverage",
]

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_models_dir() -> Path:
    configured = Path(os.environ.get("ML_MODELS_PATH", "ai_services/model"))
    if not configured.is_absolute():
        configured = (BASE_DIR / configured).resolve()
    candidates = [
        configured,
        (BASE_DIR / "ai_services" / "model").resolve(),
        (BASE_DIR / "model").resolve(),
    ]
    for path in candidates:
        if (path / "mentor_matching_modelv2.pkl").exists() or (path / "mentor_matching_model.pkl").exists():
            return path
    return configured


ML_MODELS_DIR = _resolve_models_dir()


def load_model(force: bool = False) -> bool:
    """
    Load the v2 XGBoost model + TF-IDF vectorizer (preferred), falling back to
    the v1 RandomForest model if v2 artifacts cannot be loaded.
    Returns True if an ML model is loaded, False if using rule-based fallback.
    """
    global _model, _feature_cols, _scaler, _tfidf_vectorizer
    global _model_type, _model_version, _uses_scaler, _load_error, _load_attempted

    if _model is not None and not force:
        return True
    if _load_attempted and not force:
        return False

    _load_attempted = True
    _load_error = None

    try:
        import joblib
    except Exception as e:
        _load_error = f"joblib import failed: {e}"
        print(f"Could not import joblib: {e} - using rule-based fallback")
        return False

    v2_model = ML_MODELS_DIR / "mentor_matching_modelv2.pkl"
    v2_cols = ML_MODELS_DIR / "feature_columnsv2.pkl"
    v2_tfidf = ML_MODELS_DIR / "tfidf_vectorizerv2.pkl"

    v1_model = ML_MODELS_DIR / "mentor_matching_model.pkl"
    v1_cols = ML_MODELS_DIR / "feature_columns.pkl"
    v1_scaler = ML_MODELS_DIR / "feature_scaler.pkl"

    errors: list[str] = []

    # 1. Try v2 (XGBoost + TF-IDF, trained on UNSCALED features)
    if v2_model.exists():
        try:
            loaded_model = joblib.load(v2_model)
            loaded_cols = joblib.load(v2_cols) if v2_cols.exists() else list(V2_DEFAULT_FEATURES)
            loaded_tfidf = None
            if v2_tfidf.exists():
                try:
                    loaded_tfidf = joblib.load(v2_tfidf)
                except Exception as tfidf_err:
                    print(f"Could not load TF-IDF vectorizer: {tfidf_err} - TF-IDF similarity will be 0")

            _model = loaded_model
            _feature_cols = list(loaded_cols)
            _tfidf_vectorizer = loaded_tfidf
            _scaler = None  # v2 XGBClassifier was trained on unscaled features
            _model_type = type(_model).__name__
            _model_version = "v2"
            _uses_scaler = False
            print(
                f"ML model loaded: {_model_type} (v2, {len(_feature_cols)} features, "
                f"tfidf={'on' if _tfidf_vectorizer is not None else 'off'}, sbert=off)"
            )
            return True
        except Exception as e:
            errors.append(f"v2 load failed: {type(e).__name__}: {e}")
            print(f"Could not load v2 ML model: {e} - trying v1 fallback")

    # 2. Try v1 (RandomForest)
    if v1_model.exists():
        try:
            loaded_model = joblib.load(v1_model)
            loaded_cols = joblib.load(v1_cols) if v1_cols.exists() else list(V1_DEFAULT_FEATURES)
            model_name = type(loaded_model).__name__
            use_scaler = model_name not in TREE_MODEL_NAMES and v1_scaler.exists()
            loaded_scaler = joblib.load(v1_scaler) if use_scaler else None

            _model = loaded_model
            _feature_cols = list(loaded_cols)
            _tfidf_vectorizer = None
            _scaler = loaded_scaler
            _model_type = model_name
            _model_version = "v1"
            _uses_scaler = _scaler is not None
            print(f"ML model loaded: {_model_type} (v1, {len(_feature_cols)} features)")
            return True
        except Exception as e:
            errors.append(f"v1 load failed: {type(e).__name__}: {e}")
            print(f"Could not load v1 ML model: {e} - using rule-based fallback")

    if not errors:
        errors.append(f"No model files found in {ML_MODELS_DIR}")
    _load_error = "; ".join(errors)
    print(f"ML model unavailable ({_load_error}) - using rule-based fallback")
    return False


# ─────────────────────────────────────────────────────────────────────────────
#  Feature engineering — matches mentor_matching_ml_v2.ipynb (19 features)
#  with v1 aliases retained for fallback compatibility
# ─────────────────────────────────────────────────────────────────────────────

LEVEL_MAP = {"beginner": 1, "intermediate": 2, "advanced": 3}


def _clean_list(values) -> list[str]:
    if not values:
        return []
    return [str(v).strip() for v in values if v is not None and str(v).strip()]


def _normalize_acceptance_rate(rate) -> float:
    """Normalize acceptance rate to [0, 1] to match v2 training scale (mean ~0.80)."""
    if rate is None:
        return 0.5
    r = float(rate)
    if r > 1.0:
        r = r / 100.0
    return max(0.0, min(1.0, r))


def _domain_overlap(mentor_domains: list[str], mentee_interests: list[str]) -> float:
    if not mentor_domains or not mentee_interests:
        return 0.0
    m_set = {d.lower() for d in mentor_domains}
    e_set = {d.lower() for d in mentee_interests}
    return len(m_set & e_set) / len(e_set)


def _skill_overlap(mentor_skills: list[str], mentee_skills: list[str]) -> float:
    if not mentor_skills or not mentee_skills:
        return 0.0
    m_set = {s.lower() for s in mentor_skills}
    e_set = {s.lower() for s in mentee_skills}
    union = len(m_set | e_set)
    return len(m_set & e_set) / union if union > 0 else 0.0


def _availability_compat(mentor_hours: float, mentee_hours: float) -> float:
    diff = abs(float(mentor_hours) - float(mentee_hours))
    return max(0.0, 1.0 - diff / 30.0)


def _exact_match(a: Optional[str], b: Optional[str]) -> int:
    if not a or not b:
        return 0
    return 1 if str(a).strip().lower() == str(b).strip().lower() else 0


def _experience_gap_score(years: float, level: str) -> float:
    """Ideal mentor experience band per mentee level (matches v2 notebook)."""
    ideal = {"beginner": (8, 15), "intermediate": (5, 12), "advanced": (3, 8)}
    lo, hi = ideal.get(level, (5, 12))
    if lo <= years <= hi:
        return 1.0
    if years < lo:
        return max(0.0, years / lo)
    return max(0.4, 1.0 - (years - hi) / 20.0)


def _experience_compat_v1(years: float, level: str) -> float:
    n = LEVEL_MAP.get(level, 2)
    if n == 1 and years >= 10:
        return 1.0
    if n == 2 and years >= 7:
        return 0.8
    if n == 3 and years >= 5:
        return 0.6
    return 0.3


def _bio_term_coverage(mentor_bio: str, terms: list[str]) -> float:
    if not mentor_bio or not terms:
        return 0.0
    bio_lower = mentor_bio.lower()
    hits = sum(1 for t in terms if t.lower() in bio_lower)
    return hits / len(terms)


def _bio_goal_tfidf_sim(mentor_bio: str, mentee_goals: str) -> float:
    if _tfidf_vectorizer is None or not mentor_bio.strip() or not mentee_goals.strip():
        return 0.0
    try:
        from sklearn.metrics.pairwise import cosine_similarity

        m_vec = _tfidf_vectorizer.transform([mentor_bio])
        e_vec = _tfidf_vectorizer.transform([mentee_goals])
        return float(cosine_similarity(m_vec, e_vec)[0, 0])
    except Exception:
        return 0.0


def build_feature_vector(
    mentor: MentorProfile,
    mentee: MenteeProfile,
    *,
    mentee_skills_override: Optional[list[str]] = None,
    mentee_industry_override: Optional[str] = None,
    mentee_style_override: Optional[str] = None,
    mentee_goals_override: Optional[str] = None,
) -> dict:
    """Build the 19 v2 features (plus v1 compatibility aliases) for a mentor-mentee pair."""
    m_domains = _clean_list(mentor.expertise_areas)
    me_domains = _clean_list(mentee.areas_of_interest)

    m_skills = _clean_list(getattr(mentor, "skills", None) or m_domains)
    me_skills = _clean_list(
        mentee_skills_override
        if mentee_skills_override is not None
        else (getattr(mentee, "current_skills", None) or me_domains)
    )

    m_years = float(mentor.years_of_experience or 0)
    m_rating = float(mentor.rating) if mentor.rating is not None else 3.0
    m_rate = _normalize_acceptance_rate(mentor.acceptance_rate)
    m_mentees = float(mentor.total_mentees or 0)

    me_level = (mentee.current_level or "intermediate").strip().lower()
    me_hours = float(mentee.availability_hours if mentee.availability_hours is not None else 5)
    m_hours_raw = getattr(mentor, "availability_hours", None)
    m_hours = float(m_hours_raw if m_hours_raw is not None else 10)

    m_style = getattr(mentor, "mentorship_style", None)
    me_style = mentee_style_override if mentee_style_override is not None else getattr(mentee, "preferred_style", None)
    m_industry = getattr(mentor, "industry", None)
    me_industry = (
        mentee_industry_override if mentee_industry_override is not None else getattr(mentee, "industry", None)
    )

    mentor_user = getattr(mentor, "user", None)
    mentor_bio = str(getattr(mentor_user, "bio", None) or getattr(mentor, "bio", None) or "")
    mentee_goals = str(
        mentee_goals_override if mentee_goals_override is not None else (getattr(mentee, "goals", None) or "")
    )

    avail_compat = _availability_compat(m_hours, me_hours)
    exp_gap = _experience_gap_score(m_years, me_level)
    tfidf_sim = _bio_goal_tfidf_sim(mentor_bio, mentee_goals)
    # TF-IDF-only deployment: match notebook cell 29 fallback when SBERT is unavailable.
    sbert_sim = tfidf_sim

    return {
        "domain_overlap": _domain_overlap(m_domains, me_domains),
        "skill_overlap": _skill_overlap(m_skills, me_skills),
        "availability_compat": avail_compat,
        "availability_compatibility": avail_compat,  # v1 alias
        "style_match": _exact_match(m_style, me_style),
        "industry_match": _exact_match(m_industry, me_industry),
        "mentor_experience_years": m_years,
        "experience_gap_score": exp_gap,
        "experience_compatibility": _experience_compat_v1(m_years, me_level),  # v1 alias
        "mentee_level_numeric": LEVEL_MAP.get(me_level, 2),
        "mentor_rating": m_rating,
        "mentor_acceptance_rate": m_rate,
        "mentor_total_mentees": m_mentees,
        "mentor_domain_count": len(m_domains),
        "mentee_domain_count": len(me_domains),
        "mentor_skill_count": len(m_skills),
        "mentee_skill_count": len(me_skills),
        "bio_goal_tfidf_sim": tfidf_sim,
        "bio_goal_sbert_sim": sbert_sim,
        "bio_domain_coverage": _bio_term_coverage(mentor_bio, me_domains),
        "bio_skill_coverage": _bio_term_coverage(mentor_bio, me_skills),
    }


def _public_features(fv: dict) -> dict:
    """Return rounded features for API responses using the active feature set."""
    keys = _feature_cols if _feature_cols else V2_DEFAULT_FEATURES
    return {k: round(float(fv.get(k, 0.0)), 4) for k in keys}


def rule_based_score(mentor: MentorProfile, mentee: MenteeProfile, **overrides) -> float:
    """Fallback when ML model is not available (0-100)."""
    fv = build_feature_vector(mentor, mentee, **overrides)
    score = (
        fv["domain_overlap"] * 0.35
        + fv["skill_overlap"] * 0.15
        + fv["availability_compat"] * 0.10
        + fv["experience_gap_score"] * 0.15
        + min(fv["mentor_rating"] / 5.0, 1.0) * 0.15
        + fv["mentor_acceptance_rate"] * 0.10
    )
    return round(float(score) * 100.0, 1)


def ml_score(mentor: MentorProfile, mentee: MenteeProfile, fv: Optional[dict] = None, **overrides) -> float:
    """Use the loaded ML model to predict match probability (0-100)."""
    if fv is None:
        fv = build_feature_vector(mentor, mentee, **overrides)

    cols = _feature_cols if _feature_cols else V2_DEFAULT_FEATURES
    X = np.array([[float(fv.get(c, 0.0)) for c in cols]], dtype=np.float32)

    if _uses_scaler and _scaler is not None:
        X = _scaler.transform(X)

    proba = _model.predict_proba(X)[0][1]
    return round(float(proba) * 100.0, 1)


def get_match_score(mentor: MentorProfile, mentee: MenteeProfile, **overrides) -> float:
    if load_model() and _model is not None:
        try:
            return ml_score(mentor, mentee, **overrides)
        except Exception as e:
            print(f"ML scoring failed: {e} - using rule-based")
    return rule_based_score(mentor, mentee, **overrides)


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────

class MLMatchResult(BaseModel):
    mentor_id: int
    mentor_name: str
    position: Optional[str] = None
    company: Optional[str] = None
    bio: Optional[str] = None
    availability: Optional[str] = None
    match_score: float  # 0-100
    match_type: str  # "ml_model" | "rule_based"
    model_version: str = "rule_based"  # "v2" | "v1" | "rule_based"
    features: dict
    expertise_areas: list[str]
    rating: float
    years_of_experience: int


class ManualMatchRequest(BaseModel):
    """Pass mentee data directly — accepts both backend and matching-form field names."""
    areas_of_interest: Optional[list[str]] = None
    desired_domains: Optional[list[str]] = None
    current_skills: list[str] = Field(default_factory=list)
    current_level: str = "beginner"
    availability_hours: int = 10
    industry: Optional[str] = None
    preferred_style: Optional[str] = None
    goals: str = ""
    top_k: int = Field(default=5, ge=1, le=50)

    def resolved_domains(self) -> list[str]:
        if self.areas_of_interest is not None:
            return self.areas_of_interest
        if self.desired_domains is not None:
            return self.desired_domains
        return []


class PairMatchRequest(BaseModel):
    mentor_id: int
    mentee_user_id: int


def _score_mentor_list(
    mentors: list[MentorProfile],
    mentee: MenteeProfile,
    top_k: int,
    **overrides,
) -> list[MLMatchResult]:
    model_loaded = load_model()
    results: list[MLMatchResult] = []

    for mentor in mentors:
        fv = build_feature_vector(mentor, mentee, **overrides)
        if model_loaded and _model is not None:
            try:
                score = ml_score(mentor, mentee, fv=fv)
                match_type = "ml_model"
                model_version = _model_version
            except Exception as e:
                print(f"ML scoring failed for mentor {mentor.id}: {e} - using rule-based")
                score = rule_based_score(mentor, mentee, **overrides)
                match_type = "rule_based"
                model_version = "rule_based"
        else:
            score = rule_based_score(mentor, mentee, **overrides)
            match_type = "rule_based"
            model_version = "rule_based"

        mentor_user = getattr(mentor, "user", None)
        results.append(
            MLMatchResult(
                mentor_id=mentor.id,
                mentor_name=mentor_user.full_name if mentor_user else "Unknown Mentor",
                position=mentor.current_position,
                company=mentor.company,
                bio=mentor_user.bio if mentor_user else None,
                availability=mentor.availability,
                match_score=score,
                match_type=match_type,
                model_version=model_version,
                features=_public_features(fv),
                expertise_areas=mentor.expertise_areas or [],
                rating=float(mentor.rating or 0),
                years_of_experience=mentor.years_of_experience or 0,
            )
        )

    results.sort(key=lambda x: x.match_score, reverse=True)
    return results[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
#  GET /ml/status
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/status")
def model_status():
    """Check whether the ML model and TF-IDF vectorizer are loaded and ready."""
    loaded = load_model()
    return {
        "ml_model_loaded": loaded,
        "model_type": _model_type,
        "model_version": _model_version,
        "uses_scaler": _uses_scaler,
        "tfidf_loaded": _tfidf_vectorizer is not None,
        "sbert_enabled": False,
        "feature_count": len(_feature_cols) if _feature_cols else len(V2_DEFAULT_FEATURES),
        "features": list(_feature_cols) if _feature_cols else list(V2_DEFAULT_FEATURES),
        "models_directory": os.environ.get("ML_MODELS_PATH", "ai_services/model"),
        "scoring_method": f"ML model ({_model_version}, TF-IDF)" if loaded and _model_version == "v2" else (
            "ML model (v1)" if loaded else "Rule-based fallback"
        ),
        "load_error": _load_error,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  GET /ml/recommend/{mentee_user_id}
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/recommend/{mentee_user_id}", response_model=list[MLMatchResult])
def recommend_for_mentee(
    mentee_user_id: int,
    top_k: int = Query(5, ge=1, le=50),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get top-k mentor recommendations for a registered mentee, ranked by the ML model."""
    if current_user.role.lower() != "admin" and current_user.id != mentee_user_id:
        raise HTTPException(
            status_code=403,
            detail="You can only request recommendations for your own profile",
        )

    mentee_profile = db.query(MenteeProfile).filter(
        MenteeProfile.user_id == mentee_user_id
    ).first()

    if not mentee_profile:
        raise HTTPException(status_code=404, detail="Mentee profile not found")

    mentors = db.query(MentorProfile).join(MentorProfile.user).filter(
        MentorProfile.verification_status == "verified",
        User.is_active == True,
        User.role == "mentor",
    ).all()

    return _score_mentor_list(mentors, mentee_profile, top_k=top_k)


# ─────────────────────────────────────────────────────────────────────────────
#  POST /ml/recommend
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/recommend", response_model=list[MLMatchResult])
def recommend_direct(
    payload: ManualMatchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Score all verified mentors against mentee attributes provided directly in the request."""
    domains = payload.resolved_domains()
    if not domains and not payload.current_skills and not payload.goals.strip():
        raise HTTPException(
            status_code=400,
            detail="Provide at least one of areas_of_interest / desired_domains, current_skills, or goals.",
        )

    temp_mentee = MenteeProfile(
        user_id=0,
        areas_of_interest=domains,
        current_level=payload.current_level,
        availability_hours=payload.availability_hours,
        goals=payload.goals,
    )

    mentors = db.query(MentorProfile).join(MentorProfile.user).filter(
        MentorProfile.verification_status == "verified",
        User.is_active == True,
        User.role == "mentor",
    ).all()

    return _score_mentor_list(
        mentors,
        temp_mentee,
        top_k=payload.top_k,
        mentee_skills_override=payload.current_skills or domains,
        mentee_industry_override=payload.industry,
        mentee_style_override=payload.preferred_style,
        mentee_goals_override=payload.goals,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  POST /ml/match
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/match")
def match_pair(
    payload: PairMatchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get match score for a specific mentor-mentee pair."""
    mentor = db.query(MentorProfile).filter(MentorProfile.id == payload.mentor_id).first()
    mentee = db.query(MenteeProfile).filter(MenteeProfile.user_id == payload.mentee_user_id).first()

    if not mentor:
        raise HTTPException(status_code=404, detail="Mentor not found")
    if not mentee:
        raise HTTPException(status_code=404, detail="Mentee profile not found")

    if (
        current_user.role.lower() != "admin"
        and current_user.id != mentee.user_id
        and current_user.id != mentor.user_id
    ):
        raise HTTPException(
            status_code=403,
            detail="Not authorized to score this mentor-mentee pair",
        )

    model_loaded = load_model()
    fv = build_feature_vector(mentor, mentee)
    score = get_match_score(mentor, mentee)

    return {
        "mentor_id": mentor.id,
        "mentor_name": mentor.user.full_name,
        "mentee_id": mentee.user_id,
        "match_score": score,
        "match_type": "ml_model" if (model_loaded and _model is not None) else "rule_based",
        "model_version": _model_version if (model_loaded and _model is not None) else "rule_based",
        "features": _public_features(fv),
        "interpretation": (
            "Excellent match" if score >= 80
            else "Good match" if score >= 60
            else "Moderate match" if score >= 40
            else "Low match"
        ),
    }
