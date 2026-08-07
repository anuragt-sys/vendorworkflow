"""SQLAlchemy ORM models and Pydantic validation schemas for the Vendor
Onboarding Workflow system.

This module is the single source of truth for data shape and integrity:
- SQLAlchemy models define persistent storage (SQLite) and relationships.
- Pydantic schemas enforce "hard stop" validation before any data is
  written by the Streamlit layer (app.py).
"""
from __future__ import annotations

import enum
import re
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy import Enum as SAEnum
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

DATABASE_URL = "sqlite:///vendor_onboarding.db"
engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    """Create all tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


def get_session() -> Session:
    """Return a new SQLAlchemy session. Caller is responsible for closing it."""
    return SessionLocal()


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class UserRole(str, enum.Enum):
    VRT_TEAM = "VRT_Team"
    BULKBUY_ANALYST = "BulkBuy_Analyst"
    BULKBUY_MANAGER = "BulkBuy_Manager"
    MARKETING_TEAM = "Marketing_Team"
    FINANCE_TEAM = "Finance_Team"
    HOD = "Head_of_Department"
    CEO_OFFICE = "CEO_Office"
    HR = "HR"
    ADMIN = "Admin"


class VendorStage(str, enum.Enum):
    INTAKE = "Intake"
    VRT_REVIEW = "VRT_Review"
    BULKBUY_ANALYSIS = "BulkBuy_Analysis"
    MARKETING_SETUP = "Marketing_Setup"
    FINANCE_COMPLIANCE = "Finance_Compliance"
    PO_READY = "PO_Ready"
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
# SQLAlchemy models
# ---------------------------------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(128), nullable=False)
    email: Mapped[str] = mapped_column(String(128), nullable=False)
    role: Mapped[UserRole] = mapped_column(SAEnum(UserRole), nullable=False)
    department: Mapped[str] = mapped_column(String(64), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Vendor(Base):
    __tablename__ = "vendors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_name: Mapped[str] = mapped_column(String(256), nullable=False)
    current_stage: Mapped[VendorStage] = mapped_column(
        SAEnum(VendorStage), default=VendorStage.INTAKE, nullable=False
    )
    status: Mapped[VendorStatus] = mapped_column(
        SAEnum(VendorStatus), default=VendorStatus.ACTIVE, nullable=False
    )
    stage_entered_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    vrt_intake: Mapped[Optional["VRTIntake"]] = relationship(
        back_populates="vendor", uselist=False, cascade="all, delete-orphan"
    )
    bulkbuy_analysis: Mapped[Optional["BulkBuyAnalysis"]] = relationship(
        back_populates="vendor", uselist=False, cascade="all, delete-orphan"
    )
    marketing_setup: Mapped[Optional["MarketingSetup"]] = relationship(
        back_populates="vendor", uselist=False, cascade="all, delete-orphan"
    )
    finance_compliance: Mapped[Optional["FinanceCompliance"]] = relationship(
        back_populates="vendor", uselist=False, cascade="all, delete-orphan"
    )
    stage_history: Mapped[List["StageHistory"]] = relationship(
        back_populates="vendor", cascade="all, delete-orphan", order_by="StageHistory.entered_at"
    )
    tickets: Mapped[List["Ticket"]] = relationship(
        back_populates="vendor", cascade="all, delete-orphan", order_by="Ticket.created_at"
    )
    audit_logs: Mapped[List["AuditLog"]] = relationship(
        back_populates="vendor", cascade="all, delete-orphan", order_by="AuditLog.timestamp"
    )


class StageHistory(Base):
    """Immutable record of every stage a vendor has passed through, used to
    render Gantt/timeline views and to compute stage-level SLA windows."""

    __tablename__ = "stage_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), nullable=False)
    stage: Mapped[VendorStage] = mapped_column(SAEnum(VendorStage), nullable=False)
    entered_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    exited_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    vendor: Mapped["Vendor"] = relationship(back_populates="stage_history")


class VRTIntake(Base):
    """Stage 1 hygiene checklist, owned by the Vendor Relations Team."""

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
    locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    vendor: Mapped["Vendor"] = relationship(back_populates="vrt_intake")


class BulkBuyAnalysis(Base):
    """Stage 2 analysis and routing decision, owned by the BulkBuy Analyst Team."""

    __tablename__ = "bulkbuy_analysis"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), unique=True, nullable=False)
    analyst_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    first_response_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    routed_to: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)  # "Marketing" | "Finance"
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    vendor: Mapped["Vendor"] = relationship(back_populates="bulkbuy_analysis")


class MarketingSetup(Base):
    """Stage 3 (conditional) listing setup, owned by the Marketing Team."""

    __tablename__ = "marketing_setup"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), unique=True, nullable=False)
    listing_status: Mapped[str] = mapped_column(String(64), default="Not_Started", nullable=False)
    bottleneck_reasons: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)  # comma-separated
    bottleneck_explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    vendor: Mapped["Vendor"] = relationship(back_populates="marketing_setup")


class FinanceCompliance(Base):
    """Stage 4 compliance checklist, owned by Finance. Fields required depend
    on the payment method captured at Stage 1 (see Pydantic schemas below)."""

    __tablename__ = "finance_compliance"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), unique=True, nullable=False)

    # Condition A: Credit Card / PayPal
    signed_agreement: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    signed_w9: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Condition B: ACH / Wire Transfer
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


class Ticket(Base):
    """Manual or auto-raised issue tied to a vendor/stage, subject to the
    tiered escalation engine in escalation.py."""

    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey("vendors.id"), nullable=False)
    stage: Mapped[VendorStage] = mapped_column(SAEnum(VendorStage), nullable=False)
    raised_by_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[TicketStatus] = mapped_column(SAEnum(TicketStatus), default=TicketStatus.OPEN, nullable=False)
    tier: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    sla_breach_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    last_escalated_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    resolution_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    vendor: Mapped["Vendor"] = relationship(back_populates="tickets")
    raised_by: Mapped[Optional["User"]] = relationship(foreign_keys=[raised_by_id])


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
# Validation regex patterns
# ---------------------------------------------------------------------------

EIN_REGEX = re.compile(r"^\d{2}-?\d{7}$")
PHONE_REGEX = re.compile(r"^\+?1?[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$")
DNB_REGEX = re.compile(r"^\d{9}$")
URL_OR_PATH_REGEX = re.compile(r"^(https?://\S+|[a-zA-Z]:\\\S+|/\S+)$")
PO_BOX_REGEX = re.compile(r"\bP\.?\s*O\.?\s*B(?:ox)?\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Pydantic validation schemas
# ---------------------------------------------------------------------------

class VRTIntakeSchema(BaseModel):
    """Stage 1 hard-stop validation. All fields are mandatory; submission is
    rejected outright if any hygiene condition is not met."""

    model_config = ConfigDict(str_strip_whitespace=True)

    vendor_name: str = Field(..., min_length=2, max_length=256)
    price_sheet_url: str = Field(..., min_length=3)
    onboarding_form_complete: bool
    payment_method: PaymentMethod
    catalog_size: CatalogSize
    new_brand_launch: bool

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


class TicketCreateSchema(BaseModel):
    """Manual ticket creation requires a substantive reason."""

    reason: str = Field(..., min_length=10, max_length=2000)


class MarketingSetupSchema(BaseModel):
    """Stage 3 validation: a bottleneck reason without an explanation is rejected."""

    listing_status: str = Field(..., min_length=2)
    bottleneck_reasons: List[MarketingBottleneck] = Field(default_factory=list)
    bottleneck_explanation: Optional[str] = None

    @model_validator(mode="after")
    def validate_explanation(self) -> "MarketingSetupSchema":
        if self.bottleneck_reasons and not (self.bottleneck_explanation and self.bottleneck_explanation.strip()):
            raise ValueError("A written explanation is mandatory when a bottleneck reason is selected.")
        return self


class FinanceComplianceCreditCardSchema(BaseModel):
    """Stage 4, Condition A: Credit Card / PayPal vendors."""

    signed_agreement: bool
    signed_w9: bool

    @model_validator(mode="after")
    def validate_all(self) -> "FinanceComplianceCreditCardSchema":
        if not (self.signed_agreement and self.signed_w9):
            raise ValueError(
                "Both Signed Agreement and Signed W-9 are required for Credit Card / PayPal vendors."
            )
        return self


class FinanceComplianceACHSchema(BaseModel):
    """Stage 4, Condition B: ACH / Wire Transfer vendors."""

    model_config = ConfigDict(str_strip_whitespace=True)

    legal_identity_doc: bool
    signed_w9: bool
    ein: str
    state_sales_tax_id: str = Field(..., min_length=3)
    trade_references: str = Field(..., min_length=20)
    physical_address: str = Field(..., min_length=10)
    direct_finance_phone: str
    dnb_number: str

    @field_validator("legal_identity_doc", "signed_w9")
    @classmethod
    def validate_required_true(cls, v: bool, info) -> bool:
        if v is not True:
            raise ValueError(f"'{info.field_name}' must be confirmed before approval.")
        return v

    @field_validator("ein")
    @classmethod
    def validate_ein(cls, v: str) -> str:
        if not EIN_REGEX.match(v):
            raise ValueError("EIN must be a valid 9-digit number (formatted as XX-XXXXXXX).")
        return v

    @field_validator("physical_address")
    @classmethod
    def validate_address(cls, v: str) -> str:
        if PO_BOX_REGEX.search(v):
            raise ValueError("PO Box addresses are not accepted. A direct physical address is required.")
        return v

    @field_validator("direct_finance_phone")
    @classmethod
    def validate_phone(cls, v: str) -> str:
        if not PHONE_REGEX.match(v):
            raise ValueError("Direct Finance Phone must be a valid phone number.")
        return v

    @field_validator("dnb_number")
    @classmethod
    def validate_dnb(cls, v: str) -> str:
        if not DNB_REGEX.match(v):
            raise ValueError("D&B Number must be exactly 9 digits.")
        return v

    @field_validator("trade_references")
    @classmethod
    def validate_refs(cls, v: str) -> str:
        entries = [line for line in re.split(r"[\n;]+", v) if line.strip()]
        if len(entries) < 3:
            raise ValueError("At least 3 trade references must be listed (one per line).")
        return v


# ---------------------------------------------------------------------------
# Seed data
# ---------------------------------------------------------------------------

_DEFAULT_USERS = [
    ("vrt_user", "Priya Nair", "priya.nair@example.com", UserRole.VRT_TEAM, "VRT"),
    ("bulkbuy_analyst", "Sam Osei", "sam.osei@example.com", UserRole.BULKBUY_ANALYST, "BulkBuy"),
    ("bulkbuy_manager", "Dana Kim", "dana.kim@example.com", UserRole.BULKBUY_MANAGER, "BulkBuy"),
    ("marketing_user", "Alex Chen", "alex.chen@example.com", UserRole.MARKETING_TEAM, "Marketing"),
    ("finance_user", "Jordan Lee", "jordan.lee@example.com", UserRole.FINANCE_TEAM, "Finance"),
    ("hod_user", "Morgan Reyes", "morgan.reyes@example.com", UserRole.HOD, "Executive"),
    ("ceo_office", "Taylor Brooks", "taylor.brooks@example.com", UserRole.CEO_OFFICE, "Executive"),
    ("hr_user", "Casey Patel", "casey.patel@example.com", UserRole.HR, "HR"),
    ("admin", "System Admin", "admin@example.com", UserRole.ADMIN, "IT"),
]


def seed_default_users() -> None:
    """Populate the users table with one default account per role, only if empty."""
    session = get_session()
    try:
        if session.query(User).count() == 0:
            for username, full_name, email, role, department in _DEFAULT_USERS:
                session.add(
                    User(
                        username=username,
                        full_name=full_name,
                        email=email,
                        role=role,
                        department=department,
                    )
                )
            session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
