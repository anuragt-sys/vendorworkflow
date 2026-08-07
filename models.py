"""Data model, validation, authentication, and workflow engine for the
Vendor Onboarding Workflow system (v2).

Core ideas:
- Each vendor owns a set of StageInstance rows (its personalised pipeline),
  so several analysis channels can run in parallel and vendors only carry
  the stages that apply to them.
- Users authenticate with salted+hashed passwords and act under strict
  department RBAC: members/managers touch only their own department's
  stages; HOD, CEO, HR, and Admin are unrestricted.
- Tickets can be assigned to a department/person, can pause the stage they
  block, and are visible only to the concerned parties.
"""
from __future__ import annotations

import enum
import hashlib
import re
import secrets
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, inspect, text
from sqlalchemy import Enum as SAEnum
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

# Hosted platforms (e.g. Streamlit Community Cloud) may check the app out into
# a directory the running process can't write into; the OS temp dir is always
# writable. Data there is ephemeral on free hosting either way.
_DB_DIR = Path(tempfile.gettempdir()) / "vendor_onboarding_app"
_DB_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{_DB_DIR / 'vendor_onboarding.db'}"
engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

SCHEMA_VERSION = "2"


class Base(DeclarativeBase):
    pass


def get_session() -> Session:
    """Return a new SQLAlchemy session. Caller is responsible for closing it."""
    return SessionLocal()


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Dept(str, enum.Enum):
    VRT = "VRT"
    AMAZON = "Amazon_BulkBuy"
    WALMART = "Walmart_BulkBuy"
    INTERNATIONAL = "International_BulkBuy"
    OMNICHANNEL = "Omnichannel"
    MARKETING = "Marketing"
    FINANCE = "Finance"
    EXEC = "Executive"
    HR = "HR"
    ADMIN = "Admin"


class RoleLevel(str, enum.Enum):
    MEMBER = "Member"
    MANAGER = "Manager"
    HOD = "HOD"
    CEO = "CEO"
    HR = "HR"
    ADMIN = "Admin"


#: Role levels that bypass department restrictions entirely.
UNRESTRICTED_LEVELS = {RoleLevel.HOD, RoleLevel.CEO, RoleLevel.HR, RoleLevel.ADMIN}

#: Role levels allowed to pause/resume ticket escalation.
ESCALATION_CONTROL_LEVELS = {RoleLevel.HOD, RoleLevel.CEO, RoleLevel.ADMIN}


class StageType(str, enum.Enum):
    VRT_REVIEW = "VRT_Review"
    AMAZON_ANALYSIS = "Amazon_Analysis"
    WALMART_ANALYSIS = "Walmart_Analysis"
    INTERNATIONAL_ANALYSIS = "International_Analysis"
    OMNICHANNEL_ANALYSIS = "Omnichannel_Analysis"
    MARKETING_SETUP = "Marketing_Setup"
    TO_RELEASE = "TO_Release"
    FINANCE_COMPLIANCE = "Finance_Compliance"
    PO_RELEASE = "PO_Release"


ANALYSIS_STAGES = {
    StageType.AMAZON_ANALYSIS,
    StageType.WALMART_ANALYSIS,
    StageType.INTERNATIONAL_ANALYSIS,
    StageType.OMNICHANNEL_ANALYSIS,
}

#: Which department owns (acts on) each stage. TO/PO release sit with VRT,
#: who own the vendor relationship; Finance only clears compliance.
STAGE_DEPT = {
    StageType.VRT_REVIEW: Dept.VRT,
    StageType.AMAZON_ANALYSIS: Dept.AMAZON,
    StageType.WALMART_ANALYSIS: Dept.WALMART,
    StageType.INTERNATIONAL_ANALYSIS: Dept.INTERNATIONAL,
    StageType.OMNICHANNEL_ANALYSIS: Dept.OMNICHANNEL,
    StageType.MARKETING_SETUP: Dept.MARKETING,
    StageType.TO_RELEASE: Dept.VRT,
    StageType.FINANCE_COMPLIANCE: Dept.FINANCE,
    StageType.PO_RELEASE: Dept.VRT,
}

CHANNEL_TO_STAGE = {
    "Amazon": StageType.AMAZON_ANALYSIS,
    "Walmart": StageType.WALMART_ANALYSIS,
    "International": StageType.INTERNATIONAL_ANALYSIS,
    "Omnichannel": StageType.OMNICHANNEL_ANALYSIS,
}


class StageStatus(str, enum.Enum):
    PENDING = "Pending"
    ACTIVE = "Active"
    PAUSED = "Paused"
    COMPLETED = "Completed"


class VendorStatus(str, enum.Enum):
    ACTIVE = "Active"
    COMPLETED = "Completed"


class PaymentMethod(str, enum.Enum):
    CREDIT_CARD = "Credit_Card"
    PAYPAL = "PayPal"
    ACH = "ACH"
    WIRE = "Wire_Transfer"


class CatalogSize(str, enum.Enum):
    SMALL = "Small"
    SMALL_MEDIUM = "Small_to_Medium"
    LARGE = "Large"


class TicketStatus(str, enum.Enum):
    OPEN = "Open"
    IN_PROGRESS = "In_Progress"
    RESOLVED = "Resolved"


class MarketingBottleneck(str, enum.Enum):
    OPTIMIZATION_TOOL_DELAY = "Optimization_Tool_Delay"
    AMAZON_APPROVAL_DELAY = "Amazon_Approval_Delay"
    WALMART_APPROVAL_DELAY = "Walmart_Approval_Delay"
    OTHER = "Other"


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()


def make_credentials(password: str) -> tuple[str, str]:
    salt = secrets.token_hex(16)
    return salt, hash_password(password, salt)


# ---------------------------------------------------------------------------
# SQLAlchemy models
# ---------------------------------------------------------------------------

class AppMeta(Base):
    __tablename__ = "app_meta"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(256), nullable=False)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dept: Mapped[Dept] = mapped_column(SAEnum(Dept), nullable=False)
    managed_depts: Mapped[str] = mapped_column(String(256), default="", nullable=False)  # csv of Dept values
    role_level: Mapped[RoleLevel] = mapped_column(SAEnum(RoleLevel), nullable=False)
    password_salt: Mapped[str] = mapped_column(String(64), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    @property
    def is_unrestricted(self) -> bool:
        return self.role_level in UNRESTRICTED_LEVELS

    def managed_dept_list(self) -> List[Dept]:
        return [Dept(d) for d in self.managed_depts.split(",") if d]

    def can_act_on_dept(self, dept: Dept) -> bool:
        """Strict RBAC: own department, a managed department, or unrestricted role."""
        if self.is_unrestricted:
            return True
        return dept == self.dept or dept in self.managed_dept_list()

    def check_password(self, password: str) -> bool:
        return secrets.compare_digest(self.password_hash, hash_password(password, self.password_salt))

    def role_label(self) -> str:
        return f"{self.dept.value} · {self.role_level.value}"


class Vendor(Base):
    __tablename__ = "vendors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_name: Mapped[str] = mapped_column(String(256), nullable=False)
    status: Mapped[VendorStatus] = mapped_column(SAEnum(VendorStatus), default=VendorStatus.ACTIVE, nullable=False)
    channels: Mapped[str] = mapped_column(String(128), default="", nullable=False)  # csv of channel names
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    vrt_intake: Mapped[Optional["VRTIntake"]] = relationship(
        back_populates="vendor", uselist=False, cascade="all, delete-orphan"
    )
    finance_compliance: Mapped[Optional["FinanceCompliance"]] = relationship(
        back_populates="vendor", uselist=False, cascade="all, delete-orphan"
    )
    marketing_setup: Mapped[Optional["MarketingSetup"]] = relationship(
        back_populates="vendor", uselist=False, cascade="all, delete-orphan"
    )
    stages: Mapped[List["StageInstance"]] = relationship(
        back_populates="vendor", cascade="all, delete-orphan", order_by="StageInstance.id"
    )
    analyses: Mapped[List["AnalysisRecord"]] = relationship(
        back_populates="vendor", cascade="all, delete-orphan"
    )
    tickets: Mapped[List["Ticket"]] = relationship(
        back_populates="vendor", cascade="all, delete-orphan", order_by="Ticket.created_at"
    )
    audit_logs: Mapped[List["AuditLog"]] = relationship(
        back_populates="vendor", cascade="all, delete-orphan", order_by="AuditLog.timestamp"
    )
    progress_logs: Mapped[List["ProgressLog"]] = relationship(
        back_populates="vendor", cascade="all, delete-orphan", order_by="ProgressLog.created_at"
    )

    def channel_list(self) -> List[str]:
        return [c for c in self.channels.split(",") if c]

    def stage(self, stage_type: StageType) -> Optional["StageInstance"]:
        for s in self.stages:
            if s.stage_type == stage_type:
                return s
        return None


class StageInstance(Base):
    """One stage of one vendor's personalised pipeline."""

    __tablename__ = "stage_instances"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), nullable=False)
    stage_type: Mapped[StageType] = mapped_column(SAEnum(StageType), nullable=False)
    status: Mapped[StageStatus] = mapped_column(SAEnum(StageStatus), default=StageStatus.PENDING, nullable=False)
    entered_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    pause_reason: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)

    vendor: Mapped["Vendor"] = relationship(back_populates="stages")

    @property
    def dept(self) -> Dept:
        return STAGE_DEPT[self.stage_type]

    def duration_hours(self) -> Optional[float]:
        if self.entered_at is None:
            return None
        end = self.completed_at or datetime.utcnow()
        return round((end - self.entered_at).total_seconds() / 3600, 1)


class VRTIntake(Base):
    __tablename__ = "vrt_intake"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), unique=True, nullable=False)
    price_sheet_url: Mapped[str] = mapped_column(String(512), nullable=False)
    onboarding_form_complete: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    payment_method: Mapped[PaymentMethod] = mapped_column(SAEnum(PaymentMethod), nullable=False)
    catalog_size: Mapped[CatalogSize] = mapped_column(SAEnum(CatalogSize), nullable=False)
    new_brand_launch: Mapped[bool] = mapped_column(Boolean, nullable=False)
    submitted_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    submitted_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    vendor: Mapped["Vendor"] = relationship(back_populates="vrt_intake")


class AnalysisRecord(Base):
    """Working record for one analysis channel of one vendor (draft notes,
    first response, completion)."""

    __tablename__ = "analysis_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), nullable=False)
    stage_type: Mapped[StageType] = mapped_column(SAEnum(StageType), nullable=False)
    analyst_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    first_response_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    vendor: Mapped["Vendor"] = relationship(back_populates="analyses")


class MarketingSetup(Base):
    __tablename__ = "marketing_setup"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), unique=True, nullable=False)
    listing_status: Mapped[str] = mapped_column(String(64), default="Not_Started", nullable=False)
    bottleneck_reasons: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    bottleneck_explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    vendor: Mapped["Vendor"] = relationship(back_populates="marketing_setup")


class FinanceCompliance(Base):
    """Compliance documents. Nothing is hard-mandatory: VRT adds documents as
    they become available; Finance reviews and approves, or raises a ticket
    back to VRT to request more."""

    __tablename__ = "finance_compliance"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), unique=True, nullable=False)

    signed_agreement: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    signed_w9: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    legal_identity_doc: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ein: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    state_sales_tax_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    trade_references: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    physical_address: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    direct_finance_phone: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    dnb_number: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)

    approved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    approved_by_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)

    vendor: Mapped["Vendor"] = relationship(back_populates="finance_compliance")


class ProgressLog(Base):
    """Independent, timestamped progress/partial comments on any stage."""

    __tablename__ = "progress_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), nullable=False)
    stage_type: Mapped[StageType] = mapped_column(SAEnum(StageType), nullable=False)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    vendor: Mapped["Vendor"] = relationship(back_populates="progress_logs")
    user: Mapped["User"] = relationship(foreign_keys=[user_id])


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), nullable=False)
    stage_type: Mapped[Optional[StageType]] = mapped_column(SAEnum(StageType), nullable=True)
    raised_by_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    assigned_dept: Mapped[Dept] = mapped_column(SAEnum(Dept), nullable=False)
    assigned_user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[TicketStatus] = mapped_column(SAEnum(TicketStatus), default=TicketStatus.OPEN, nullable=False)
    blocks_stage: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_auto: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    tier: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    escalation_paused: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    sla_breach_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    last_escalated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    resolution_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    vendor: Mapped["Vendor"] = relationship(back_populates="tickets")
    raised_by: Mapped[Optional["User"]] = relationship(foreign_keys=[raised_by_id])
    assigned_user: Mapped[Optional["User"]] = relationship(foreign_keys=[assigned_user_id])

    def visible_to(self, user: User) -> bool:
        """Only concerned parties see a ticket: the raiser, the assigned
        department (incl. its managers), the assigned person, and
        unrestricted roles."""
        if user.is_unrestricted:
            return True
        if self.raised_by_id == user.id or self.assigned_user_id == user.id:
            return True
        return user.can_act_on_dept(self.assigned_dept)


class Notification(Base):
    __tablename__ = "notifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    vendor_id: Mapped[Optional[int]] = mapped_column(ForeignKey("vendors.id"), nullable=True)
    text: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    read: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    user: Mapped["User"] = relationship(foreign_keys=[user_id])


class AuditLog(Base):
    """Immutable audit trail. Rows are never updated or deleted by the app."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[Optional[int]] = mapped_column(ForeignKey("vendors.id"), nullable=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    action: Mapped[str] = mapped_column(String(128), nullable=False)
    field_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    previous_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    new_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    vendor: Mapped[Optional["Vendor"]] = relationship(back_populates="audit_logs")
    user: Mapped[Optional["User"]] = relationship(foreign_keys=[user_id])


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

EIN_REGEX = re.compile(r"^\d{2}-?\d{7}$")
PHONE_REGEX = re.compile(r"^\+?1?[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$")
DNB_REGEX = re.compile(r"^\d{9}$")
URL_OR_PATH_REGEX = re.compile(r"^(https?://\S+|[a-zA-Z]:\\\S+|/\S+)$")
PO_BOX_REGEX = re.compile(r"\bP\.?\s*O\.?\s*B(?:ox)?\b", re.IGNORECASE)


class VRTIntakeSchema(BaseModel):
    """Stage 1 hard-stop validation, now including channel selection."""

    model_config = ConfigDict(str_strip_whitespace=True)

    vendor_name: str = Field(..., min_length=2, max_length=256)
    price_sheet_url: str = Field(..., min_length=3)
    onboarding_form_complete: bool
    payment_method: PaymentMethod
    catalog_size: CatalogSize
    new_brand_launch: bool
    channels: List[str] = Field(..., min_length=1)

    @field_validator("price_sheet_url")
    @classmethod
    def validate_price_sheet(cls, v: str) -> str:
        if not URL_OR_PATH_REGEX.match(v):
            raise ValueError("Price Sheet must be a valid URL (http/https) or an absolute file path.")
        return v

    @field_validator("onboarding_form_complete")
    @classmethod
    def validate_onboarding(cls, v: bool) -> bool:
        if v is not True:
            raise ValueError("Onboarding Form Status must be Complete before submission.")
        return v

    @field_validator("channels")
    @classmethod
    def validate_channels(cls, v: List[str]) -> List[str]:
        bad = [c for c in v if c not in CHANNEL_TO_STAGE]
        if bad:
            raise ValueError(f"Unknown channel(s): {bad}")
        return v


class TicketCreateSchema(BaseModel):
    reason: str = Field(..., min_length=10, max_length=2000)


class MarketingSetupSchema(BaseModel):
    listing_status: str = Field(..., min_length=2)
    bottleneck_reasons: List[MarketingBottleneck] = Field(default_factory=list)
    bottleneck_explanation: Optional[str] = None

    @model_validator(mode="after")
    def validate_explanation(self) -> "MarketingSetupSchema":
        if self.bottleneck_reasons and not (self.bottleneck_explanation and self.bottleneck_explanation.strip()):
            raise ValueError("A written explanation is mandatory when a bottleneck reason is selected.")
        return self


class FinanceDocsSchema(BaseModel):
    """Format-only validation: every field is optional, but anything provided
    must be in a valid format. Nothing is hard-mandatory anymore."""

    model_config = ConfigDict(str_strip_whitespace=True)

    ein: Optional[str] = None
    state_sales_tax_id: Optional[str] = None
    trade_references: Optional[str] = None
    physical_address: Optional[str] = None
    direct_finance_phone: Optional[str] = None
    dnb_number: Optional[str] = None

    @field_validator("ein")
    @classmethod
    def validate_ein(cls, v: Optional[str]) -> Optional[str]:
        if v and not EIN_REGEX.match(v):
            raise ValueError("EIN must be a valid 9-digit number (formatted as XX-XXXXXXX).")
        return v or None

    @field_validator("physical_address")
    @classmethod
    def validate_address(cls, v: Optional[str]) -> Optional[str]:
        if v and PO_BOX_REGEX.search(v):
            raise ValueError("PO Box addresses are not accepted. Provide a direct physical address.")
        return v or None

    @field_validator("direct_finance_phone")
    @classmethod
    def validate_phone(cls, v: Optional[str]) -> Optional[str]:
        if v and not PHONE_REGEX.match(v):
            raise ValueError("Direct Finance Phone must be a valid phone number.")
        return v or None

    @field_validator("dnb_number")
    @classmethod
    def validate_dnb(cls, v: Optional[str]) -> Optional[str]:
        if v and not DNB_REGEX.match(v):
            raise ValueError("D&B Number must be exactly 9 digits.")
        return v or None


# ---------------------------------------------------------------------------
# Audit + notification helpers
# ---------------------------------------------------------------------------

def log_audit(
    session: Session,
    vendor_id: Optional[int],
    user_id: Optional[int],
    action: str,
    field_name: Optional[str] = None,
    previous_value: object = None,
    new_value: object = None,
) -> None:
    session.add(
        AuditLog(
            vendor_id=vendor_id,
            user_id=user_id,
            action=action,
            field_name=field_name,
            previous_value=None if previous_value is None else str(previous_value),
            new_value=None if new_value is None else str(new_value),
        )
    )


def notify_user(session: Session, user_id: int, text_msg: str, vendor_id: Optional[int] = None) -> None:
    session.add(Notification(user_id=user_id, text=text_msg, vendor_id=vendor_id))


def notify_dept(session: Session, dept: Dept, text_msg: str, vendor_id: Optional[int] = None) -> None:
    """Notify every active member and manager attached to a department."""
    users = session.query(User).filter(User.active.is_(True)).all()
    for u in users:
        if u.role_level in (RoleLevel.MEMBER, RoleLevel.MANAGER) and u.can_act_on_dept(dept):
            notify_user(session, u.id, text_msg, vendor_id)


def notify_role_level(session: Session, level: RoleLevel, text_msg: str, vendor_id: Optional[int] = None) -> None:
    for u in session.query(User).filter(User.role_level == level, User.active.is_(True)).all():
        notify_user(session, u.id, text_msg, vendor_id)


# ---------------------------------------------------------------------------
# Workflow engine
# ---------------------------------------------------------------------------

def _activate_stage(session: Session, vendor: Vendor, stage: StageInstance) -> None:
    stage.status = StageStatus.ACTIVE
    stage.entered_at = datetime.utcnow()
    notify_dept(
        session, stage.dept,
        f"'{vendor.vendor_name}' is now in your queue ({stage.stage_type.value.replace('_', ' ')}).",
        vendor.id,
    )


def build_pipeline(session: Session, vendor: Vendor, channels: List[str], new_brand: bool) -> None:
    """Create the personalised stage set for a vendor after VRT intake.

    Chosen analysis channels run in parallel; Marketing is included only for
    new brand launches; then TO Release -> Finance -> PO Release."""
    for ch in channels:
        stage = StageInstance(vendor_id=vendor.id, stage_type=CHANNEL_TO_STAGE[ch])
        session.add(stage)
        vendor.stages.append(stage)
        _activate_stage(session, vendor, stage)
        session.add(AnalysisRecord(vendor_id=vendor.id, stage_type=CHANNEL_TO_STAGE[ch]))
    if new_brand:
        session.add(StageInstance(vendor_id=vendor.id, stage_type=StageType.MARKETING_SETUP))
        session.add(MarketingSetup(vendor_id=vendor.id))
    session.add(StageInstance(vendor_id=vendor.id, stage_type=StageType.TO_RELEASE))
    session.add(StageInstance(vendor_id=vendor.id, stage_type=StageType.FINANCE_COMPLIANCE))
    session.add(StageInstance(vendor_id=vendor.id, stage_type=StageType.PO_RELEASE))
    session.add(FinanceCompliance(vendor_id=vendor.id))


#: Order of the sequential tail of the pipeline (after parallel analyses).
_SEQUENTIAL_TAIL = [
    StageType.MARKETING_SETUP,
    StageType.TO_RELEASE,
    StageType.FINANCE_COMPLIANCE,
    StageType.PO_RELEASE,
]


def advance_workflow(session: Session, vendor: Vendor, user: User) -> None:
    """Central transition logic: activate the next pending stage when all
    prerequisites are complete. Safe to call after any stage completion."""
    session.flush()
    stages = {s.stage_type: s for s in vendor.stages}

    analyses = [s for s in vendor.stages if s.stage_type in ANALYSIS_STAGES]
    analyses_done = analyses and all(s.status == StageStatus.COMPLETED for s in analyses)

    prev_done = analyses_done
    for st_type in _SEQUENTIAL_TAIL:
        stage = stages.get(st_type)
        if stage is None:
            continue  # e.g. no Marketing stage for this vendor
        if stage.status == StageStatus.COMPLETED:
            prev_done = True
            continue
        if stage.status == StageStatus.PENDING and prev_done:
            _activate_stage(session, vendor, stage)
            log_audit(session, vendor.id, user.id, "Stage Activated", "stage", None, st_type.value)
        prev_done = False
        break

    if all(s.status == StageStatus.COMPLETED for s in vendor.stages):
        vendor.status = VendorStatus.COMPLETED
        log_audit(session, vendor.id, user.id, "Vendor Completed")


def complete_stage(session: Session, vendor: Vendor, stage_type: StageType, user: User) -> None:
    stage = vendor.stage(stage_type)
    if stage is None or stage.status == StageStatus.COMPLETED:
        return
    stage.status = StageStatus.COMPLETED
    stage.completed_at = datetime.utcnow()
    log_audit(session, vendor.id, user.id, "Stage Completed", "stage", None, stage_type.value)
    advance_workflow(session, vendor, user)


def pause_stage(session: Session, vendor: Vendor, stage_type: StageType, reason: str) -> None:
    stage = vendor.stage(stage_type)
    if stage is not None and stage.status == StageStatus.ACTIVE:
        stage.status = StageStatus.PAUSED
        stage.pause_reason = reason


def unpause_stage_if_clear(session: Session, vendor: Vendor, stage_type: StageType) -> bool:
    """Reactivate a paused stage if no open blocking tickets remain on it."""
    session.flush()  # make in-session ticket updates visible to the count query below
    stage = vendor.stage(stage_type)
    if stage is None or stage.status != StageStatus.PAUSED:
        return False
    still_blocked = (
        session.query(Ticket)
        .filter(Ticket.vendor_id == vendor.id,
                Ticket.blocks_stage.is_(True),
                Ticket.stage_type == stage_type,
                Ticket.status != TicketStatus.RESOLVED)
        .count() > 0
    )
    if not still_blocked:
        stage.status = StageStatus.ACTIVE
        stage.pause_reason = None
        return True
    return False


# ---------------------------------------------------------------------------
# Init + seed
# ---------------------------------------------------------------------------

#: (username, full name, dept, managed depts csv, role level)
_TEAM = [
    ("sam", "Sam", Dept.VRT, "", RoleLevel.MANAGER),
    ("steve", "Steve", Dept.VRT, "", RoleLevel.MEMBER),
    ("simon", "Simon", Dept.VRT, "", RoleLevel.MEMBER),
    ("ray", "Ray", Dept.VRT, "", RoleLevel.MEMBER),
    ("shresti", "Shresti", Dept.AMAZON, "", RoleLevel.MEMBER),
    ("sourav", "Sourav", Dept.AMAZON,
     f"{Dept.INTERNATIONAL.value},{Dept.OMNICHANNEL.value}", RoleLevel.MANAGER),
    ("dina", "Dina", Dept.WALMART, "", RoleLevel.MEMBER),
    ("abhishek", "Abhishek", Dept.WALMART, "", RoleLevel.MANAGER),
    ("neha", "Neha", Dept.INTERNATIONAL, "", RoleLevel.MEMBER),
    ("mantu", "Mantu", Dept.OMNICHANNEL, "", RoleLevel.MEMBER),
    ("prabal", "Prabal", Dept.MARKETING, "", RoleLevel.MEMBER),
    ("dipesh", "Dipesh", Dept.MARKETING, "", RoleLevel.MANAGER),
    ("sweta", "Sweta", Dept.FINANCE, "", RoleLevel.MEMBER),
    ("pankaj", "Pankaj", Dept.FINANCE, "", RoleLevel.HOD),
    ("raj", "Raj", Dept.VRT,
     ",".join([Dept.AMAZON.value, Dept.WALMART.value, Dept.INTERNATIONAL.value,
               Dept.OMNICHANNEL.value, Dept.MARKETING.value]), RoleLevel.HOD),
    ("rupesh", "Rupesh", Dept.EXEC, "", RoleLevel.CEO),
    ("shwetha", "Shwetha", Dept.HR, "", RoleLevel.HR),
    ("admin", "System Admin", Dept.ADMIN, "", RoleLevel.ADMIN),
]


def default_password_for(username: str) -> str:
    return f"{username}@123"


def seed_users(session: Session) -> None:
    if session.query(User).count() > 0:
        return
    for username, full_name, dept, managed, level in _TEAM:
        salt, pw_hash = make_credentials(default_password_for(username))
        session.add(
            User(
                username=username, full_name=full_name, dept=dept,
                managed_depts=managed, role_level=level,
                password_salt=salt, password_hash=pw_hash,
            )
        )
    session.commit()


def init_db() -> None:
    """Create tables; if the on-disk schema is from an older version, drop and
    rebuild so a stale DB file can never crash the deployed app."""
    Base.metadata.create_all(bind=engine)
    session = get_session()
    try:
        try:
            row = session.get(AppMeta, "schema_version")
            version = row.value if row else None
        except Exception:
            version = None
        if version != SCHEMA_VERSION:
            session.close()
            Base.metadata.drop_all(bind=engine)
            Base.metadata.create_all(bind=engine)
            session = get_session()
            session.add(AppMeta(key="schema_version", value=SCHEMA_VERSION))
            session.commit()
        seed_users(session)
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
