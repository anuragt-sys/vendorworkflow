"""SLA calculation and multi-tier escalation engine for the Vendor
Onboarding Workflow system.

Business-day math is used for stage-level SLAs (e.g. BulkBuy analysis
turnaround), since those are explicitly specified in business days. Ticket
escalation tiers use plain elapsed calendar hours, since an unresolved
issue should keep escalating toward the CEO's Office regardless of
weekends.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from models import (
    AuditLog,
    CatalogSize,
    Ticket,
    TicketStatus,
    UserRole,
    Vendor,
    VendorStage,
)

# ---------------------------------------------------------------------------
# Business day / SLA calculation
# ---------------------------------------------------------------------------

BUSINESS_HOURS_PER_DAY = 8
WEEKEND_DAYS = {5, 6}  # Saturday, Sunday

FIRST_RESPONSE_SLA_DAYS = 1

# Upper bound of each catalog-size SLA range, in business days.
CATALOG_SLA_DAYS: Dict[CatalogSize, float] = {
    CatalogSize.SMALL: 1,
    CatalogSize.SMALL_MEDIUM: 2,
    CatalogSize.LARGE: 3,
}


def add_business_days(start: datetime, business_days: float) -> datetime:
    """Add a (possibly fractional) number of business days to `start`,
    skipping Saturdays and Sundays. Fractional days map to hours within an
    8-hour business day."""
    if business_days < 0:
        raise ValueError("business_days must be non-negative")
    whole_days = int(business_days)
    fractional = business_days - whole_days
    current = start
    added = 0
    while added < whole_days:
        current += timedelta(days=1)
        if current.weekday() not in WEEKEND_DAYS:
            added += 1
    current += timedelta(hours=fractional * BUSINESS_HOURS_PER_DAY)
    return current


def calculate_bulkbuy_sla_due(stage_entered_at: datetime, catalog_size: CatalogSize) -> datetime:
    """Completion SLA due date for the BulkBuy Analysis stage, based on catalog size."""
    days = CATALOG_SLA_DAYS.get(catalog_size, FIRST_RESPONSE_SLA_DAYS)
    return add_business_days(stage_entered_at, days)


def calculate_first_response_due(stage_entered_at: datetime) -> datetime:
    """First-response SLA due date for the BulkBuy Analysis stage (fixed at 1 business day)."""
    return add_business_days(stage_entered_at, FIRST_RESPONSE_SLA_DAYS)


def get_sla_status(due_at: Optional[datetime], now: Optional[datetime] = None) -> str:
    """Return 'green' | 'yellow' | 'red' | 'none' for SLA countdown display."""
    if due_at is None:
        return "none"
    now = now or datetime.utcnow()
    if now > due_at:
        return "red"
    remaining_hours = (due_at - now).total_seconds() / 3600
    if remaining_hours <= BUSINESS_HOURS_PER_DAY * 0.25:
        return "yellow"
    return "green"


# ---------------------------------------------------------------------------
# Escalation matrix
# ---------------------------------------------------------------------------

# Hours elapsed since a ticket's SLA breach at which it escalates to the given tier.
TIER_THRESHOLDS_HOURS: Dict[int, float] = {
    2: 24,
    3: 48,
    4: 72,
}
CHRONIC_THRESHOLD_HOURS = 96  # a single ticket open this long past breach is "severe"
CHRONIC_TICKET_COUNT = 3      # N tier-3+ tickets from the same person in the window below
CHRONIC_WINDOW_DAYS = 30

TIER_LABELS: Dict[int, str] = {
    1: "Tier 1 — Assigned User / Department Queue",
    2: "Tier 2 — Direct Manager",
    3: "Tier 3 — Head of Department",
    4: "Tier 4 — CEO's Office",
    5: "Tier 5 — HR (Process/Personnel Review)",
}

TIER_RECIPIENT_ROLE: Dict[int, UserRole] = {
    2: UserRole.BULKBUY_MANAGER,
    3: UserRole.HOD,
    4: UserRole.CEO_OFFICE,
    5: UserRole.HR,
}


def escalation_recipient_role(tier: int) -> Optional[UserRole]:
    return TIER_RECIPIENT_ROLE.get(tier)


def compute_ticket_tier(ticket: Ticket, session: Session, now: Optional[datetime] = None) -> int:
    """Compute the escalation tier a ticket should currently be at, based on
    elapsed time since its SLA breach and any chronic-pattern signal."""
    if ticket.status == TicketStatus.RESOLVED or ticket.sla_breach_at is None:
        return ticket.tier or 1

    now = now or datetime.utcnow()
    hours_since_breach = (now - ticket.sla_breach_at).total_seconds() / 3600
    if hours_since_breach < 0:
        return 1

    tier = 1
    for threshold_tier, threshold_hours in sorted(TIER_THRESHOLDS_HOURS.items()):
        if hours_since_breach >= threshold_hours:
            tier = threshold_tier

    if hours_since_breach >= CHRONIC_THRESHOLD_HOURS:
        tier = 5
    elif ticket.raised_by_id is not None:
        window_start = now - timedelta(days=CHRONIC_WINDOW_DAYS)
        pattern_count = (
            session.query(Ticket)
            .filter(Ticket.raised_by_id == ticket.raised_by_id)
            .filter(Ticket.tier >= 3)
            .filter(Ticket.created_at >= window_start)
            .count()
        )
        if pattern_count >= CHRONIC_TICKET_COUNT:
            tier = 5

    return tier


def run_escalation_scan(session: Session) -> List[Ticket]:
    """Recompute tiers for all open/in-progress tickets and log any tier
    change to the audit trail. Returns the list of tickets that escalated."""
    escalated: List[Ticket] = []
    now = datetime.utcnow()
    open_tickets = (
        session.query(Ticket)
        .filter(Ticket.status.in_([TicketStatus.OPEN, TicketStatus.IN_PROGRESS]))
        .all()
    )
    for ticket in open_tickets:
        new_tier = compute_ticket_tier(ticket, session, now)
        if new_tier != ticket.tier:
            previous_tier = ticket.tier
            ticket.tier = new_tier
            ticket.last_escalated_at = now
            session.add(
                AuditLog(
                    vendor_id=ticket.vendor_id,
                    user_id=None,
                    action="Ticket Auto-Escalated",
                    field_name="tier",
                    previous_value=str(previous_tier),
                    new_value=str(new_tier),
                    timestamp=now,
                )
            )
            escalated.append(ticket)

    if escalated:
        try:
            session.commit()
        except Exception:
            session.rollback()
            raise
    return escalated


def get_active_escalations(session: Session) -> List[Ticket]:
    """Tickets currently at tier >= 2 and unresolved, for the global red banner."""
    return (
        session.query(Ticket)
        .filter(Ticket.status.in_([TicketStatus.OPEN, TicketStatus.IN_PROGRESS]))
        .filter(Ticket.tier >= 2)
        .order_by(Ticket.tier.desc(), Ticket.created_at.asc())
        .all()
    )


def auto_generate_sla_tickets(session: Session) -> List[Ticket]:
    """Auto-raise a Tier 1 ticket for any BulkBuy_Analysis vendor whose
    completion SLA has passed and that has no open auto-SLA ticket yet.
    This is the automated half of "SLA breach triggers escalation"."""
    created: List[Ticket] = []
    now = datetime.utcnow()
    vendors = (
        session.query(Vendor)
        .filter(Vendor.current_stage == VendorStage.BULKBUY_ANALYSIS)
        .all()
    )
    for vendor in vendors:
        intake = vendor.vrt_intake
        if intake is None:
            continue
        due_at = calculate_bulkbuy_sla_due(vendor.stage_entered_at, intake.catalog_size)
        if now <= due_at:
            continue
        existing = (
            session.query(Ticket)
            .filter(Ticket.vendor_id == vendor.id)
            .filter(Ticket.reason.like("[Auto SLA Breach]%"))
            .filter(Ticket.status != TicketStatus.RESOLVED)
            .first()
        )
        if existing:
            continue
        ticket = Ticket(
            vendor_id=vendor.id,
            stage=vendor.current_stage,
            raised_by_id=None,
            reason=f"[Auto SLA Breach] BulkBuy completion SLA breached on {due_at.isoformat()}.",
            status=TicketStatus.OPEN,
            tier=1,
            sla_breach_at=due_at,
        )
        session.add(ticket)
        session.flush()
        session.add(
            AuditLog(
                vendor_id=vendor.id,
                user_id=None,
                action="Auto SLA Ticket Raised",
                field_name="tier",
                previous_value=None,
                new_value="1",
            )
        )
        created.append(ticket)

    if created:
        try:
            session.commit()
        except Exception:
            session.rollback()
            raise
    return created
