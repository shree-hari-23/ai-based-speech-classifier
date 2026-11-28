"""
Pydantic Data Validation Schemas for EmotiSound AI Speech Emotion Recognition.
Provides strict type-checking, input sanitation, custom validators, and serialization schemas
for authentication, prediction, AI explanation, audio analysis, and history querying.
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, EmailStr, Field, field_validator, ConfigDict


# ==============================================================================
# Enumerations
# ==============================================================================

class ModelName(str, Enum):
    CNN = "CNN"
    SVM = "SVM"
    MLP = "MLP"
    ALL_MODELS = "ALL_MODELS"


class EmotionClass(str, Enum):
    NEUTRAL = "neutral"
    CALM = "calm"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    FEARFUL = "fearful"
    DISGUST = "disgust"
    SURPRISED = "surprised"


class AiCapability(str, Enum):
    EMOTION_EXPLAINER = "emotion_explainer"
    VOICE_ANALYST = "voice_analyst"
    MODEL_COMPARISON = "model_comparison"
    REPORT_GENERATOR = "report_generator"


# ==============================================================================
# Authentication Schemas
# ==============================================================================

class RegisterRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    email: EmailStr = Field(..., description="Valid user email address", examples=["user@example.com"])
    password: str = Field(..., min_length=6, max_length=128, description="Password (at least 6 characters)")
    full_name: str = Field(..., min_length=1, max_length=100, description="Full name of the user")

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Full name cannot be blank or whitespace only.")
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v.strip()) < 6:
            raise ValueError("Password must be at least 6 characters.")
        return v


class LoginRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    email: EmailStr = Field(..., description="Registered user email", examples=["user@example.com"])
    password: str = Field(..., min_length=1, max_length=128, description="User password")

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip().lower()
        return v


class UserResponse(BaseModel):
    id: Any
    email: str
    full_name: str
    created_at: str
    last_login: Optional[str] = None


class AuthSuccessResponse(BaseModel):
    token: str
    token_type: str = "bearer"
    user: UserResponse


class TestEmailRequest(BaseModel):
    email: EmailStr = Field(..., description="Recipient email for test notification", examples=["recipient@example.com"])

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip().lower()
        return v


# ==============================================================================
# Prediction & Report Schemas
# ==============================================================================

class SendPredictionReportRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    email: EmailStr = Field(..., description="Destination email for diagnostic report")
    predicted_emotion: str = Field(..., min_length=1, description="Primary predicted emotion")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Model prediction confidence percentage (0-100)")
    model: str = Field(default="CNN", description="Model used for prediction (CNN, SVM, MLP, ALL_MODELS)")
    filename: Optional[str] = Field(default="recording.wav", description="Audio filename")
    report_lines: Optional[List[str]] = Field(default=None, description="Exact 6 diagnostic report lines")
    acoustic_profile: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Extracted DSP features")
    timeline: Optional[List[Dict[str, Any]]] = Field(default_factory=list, description="Chronological emotion segments")
    model_comparison: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Multi-model comparison stats")

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(float(v), 2)

    @field_validator("model")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        clean = v.strip().upper()
        if clean not in ["CNN", "SVM", "MLP", "ALL_MODELS"]:
            raise ValueError(f"Invalid model '{v}'. Allowed models: CNN, SVM, MLP, ALL_MODELS")
        return clean

    @field_validator("report_lines")
    @classmethod
    def validate_report_lines(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is not None and len(v) != 6:
            raise ValueError(f"Report must contain exactly 6 diagnostic lines (received {len(v)}).")
        return v


class AudioMetadataSchema(BaseModel):
    filename: Optional[str] = None
    file_size_bytes: int = Field(..., ge=0)
    duration_seconds: float = Field(..., ge=0.0)
    sample_rate: int = Field(default=22050, gt=0)
    channels: int = Field(default=1, gt=0)


class AcousticProfileSchema(BaseModel):
    pitch_mean_hz: float
    pitch_std_hz: float
    pitch_min_hz: float
    pitch_max_hz: float
    rms_energy: float
    rms_db: float
    spectral_centroid_hz: float
    zero_crossing_rate: float
    snr_db: float
    clipping_ratio: float
    volume_level: str
    quality_issues: List[str]
    overall_quality: str


class TimelineSegmentSchema(BaseModel):
    segment_index: int = Field(..., ge=0)
    start_time_sec: float = Field(..., ge=0.0)
    end_time_sec: float = Field(..., ge=0.0)
    dominant_emotion: str
    confidence: float = Field(..., ge=0.0, le=100.0)
    rms_db: float


class PredictionResultSchema(BaseModel):
    id: Optional[int] = None
    filename: Optional[str] = "audio.wav"
    predicted_emotion: str
    confidence: float = Field(..., ge=0.0, le=100.0)
    model: str
    probabilities: Dict[str, float]
    waveform_sample: Optional[List[float]] = None
    audio_metadata: Optional[Dict[str, Any]] = None
    acoustic_profile: Optional[Dict[str, Any]] = None
    timeline: Optional[List[Dict[str, Any]]] = None
    model_comparison: Optional[Dict[str, Any]] = None
    ai_explanation: Optional[Dict[str, Any]] = None
    six_line_report: Optional[List[str]] = None


# ==============================================================================
# AI Explainer & Chat Schemas
# ==============================================================================

class AiChatRequest(BaseModel):
    message: Optional[str] = Field(default="", max_length=2000, description="User query or question")
    capability: Optional[str] = Field(default="emotion_explainer", description="Requested AI assistant capability")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Acoustic prediction context")
    history: Optional[List[Dict[str, Any]]] = Field(default_factory=list, description="Conversation history")

    @field_validator("capability")
    @classmethod
    def validate_capability(cls, v: Optional[str]) -> str:
        if not v:
            return "emotion_explainer"
        clean = v.strip().lower()
        allowed = ["emotion_explainer", "voice_analyst", "model_comparison", "report_generator"]
        if clean not in allowed:
            raise ValueError(f"Unknown capability '{v}'. Allowed capabilities: {', '.join(allowed)}")
        return clean


class AiExplainRequest(BaseModel):
    capability: Optional[str] = Field(default="emotion_explainer", description="Requested AI explanation capability")
    message: Optional[str] = Field(default="", max_length=2000, description="Optional custom prompt")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Acoustic prediction context")

    @field_validator("capability")
    @classmethod
    def validate_capability(cls, v: Optional[str]) -> str:
        if not v:
            return "emotion_explainer"
        clean = v.strip().lower()
        allowed = ["emotion_explainer", "voice_analyst", "model_comparison", "report_generator"]
        if clean not in allowed:
            raise ValueError(f"Unknown capability '{v}'. Allowed capabilities: {', '.join(allowed)}")
        return clean


class GeminiExplanationSchema(BaseModel):
    """Validates the structured JSON output returned by Google Gemini."""
    emotion_explanation: str = Field(..., min_length=10)
    timeline_explanation: str = Field(..., min_length=10)
    model_comparison_explanation: str = Field(..., min_length=10)
    audio_quality_explanation: str = Field(..., min_length=10)
    personalized_report: str = Field(..., min_length=10)
    six_line_report: List[str] = Field(..., min_length=6, max_length=6)

    @field_validator("six_line_report")
    @classmethod
    def check_six_lines(cls, v: List[str]) -> List[str]:
        if len(v) != 6:
            raise ValueError(f"Expected exactly 6 lines, got {len(v)}")
        for idx, line in enumerate(v, 1):
            if not isinstance(line, str) or len(line.strip()) == 0:
                raise ValueError(f"Line {idx} in six_line_report is empty or invalid.")
        return [line.strip() for line in v]


# ==============================================================================
# History & Query Schemas
# ==============================================================================

class HistoryItemSchema(BaseModel):
    id: int
    filename: str
    file_size: Optional[int] = None
    duration: Optional[float] = None
    predicted_emotion: str
    confidence: float
    model_used: str
    probabilities: Dict[str, float]
    waveform_sample: Optional[List[float]] = None
    created_at: str
    user_id: Optional[int] = None


class HistoryResponseSchema(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[HistoryItemSchema]


class StatusMessageSchema(BaseModel):
    status: str
    message: str
