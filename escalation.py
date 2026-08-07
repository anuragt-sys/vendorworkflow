"""SLA calculation, ticketing, and multi-tier escalation engine (v2).

Escalation chain for an unresolved ticket:
    Tier 1  - assigned person / department queue
    Tier 2  - department Manager        (breach + 24h)   [auto tickets START here]
    Tier 3  - Head of Department        (breach + 48h)
    Tier 4  - CEO's Office              (breach + 72h)
    Tier 5  - HR compliance review      (breach + 120h, i.e. 48h after CEO)

HOD, CEO, and Admin can pause a ticket's escalation to prevent unnecessary
friction; paused tickets keep their tier until resumed.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from models import (
    ANALYSIS_STAGES,
    CatalogSize,
    Dept,
    RoleLevel,
    StageInstance,
    StageStatus,
    StageType,
    Ticket,
    TicketStatus,
    User,
    Vendor,
    VendorStatus,
    log_audit,
    notify_dept,
    notify_role_level,
    notify_user,
    pause_stage,
    unpause_stage_if_clear,
)

# ---------------------------------------------------------------------------
# Business-day / SLA math
# ---------------------------------------------------------------------------

BUSINESS_HOURS_PER_DAY = 8
WEEKEND_DAYS = {5, 6}

CATALOG_SLA_DAYS: Dict[CatalogSize, float] = {
    CatalogSize.SMALL: 1,
    CatalogSize.SMALL_MEDIUM: 2,
    CatalogSize.LARGE: 3,
}

#: Completion SLA (business days) for non-analysis stages.
STAGE_SLA_DAYS: Dict[StageType, float] = {
    StageType.VRT_REVIEW: 1,
    StageType.MARKETING_SETUP: 2,
    StageType.TO_RELEASE: 1,
    StageType.FINANCE_COMPLIANCE: 2,
    StageType.PO_RELEASE: 1,
}


def add_business_days(start: datetime, business_days: float) -> datetime:
    """Add (possibly fractional) business days, skipping weekends."""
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


def stage_sla_due(stage: StageInstance, catalog_size: Optional[CatalogSize]) -> Optional[datetime]:
    """SLA due datetime for a stage instance, or None if not yet active."""
    if stage.entered_at is None:
        return None
    if stage.stage_type in ANALYSIS_STAGES:
        days = CATALOG_SLA_DAYS.get(catalog_size or CatalogSize.SMALL, 1)
    else:
        days = STAGE_SLA_DAYS.get(stage.stage_type, 2)
    return add_business_days(stage.entered_at, days)


def get_sla_status(due_at: Optional[datetime], now: Optional[datetime] = None) -> str:
    """'green' (on track) | 'yellow' (at risk) | 'red' (overdue) | 'none'."""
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
# Escalation tiers
# ---------------------------------------------------------------------------

TIER_THRESHOLDS_HOURS: Dict[int, float] = {2: 24, 3: 48, 4: 72, 5: 120}

TIER_LABELS: Dict[int, str] = {
    1: "Tier 1 — Assigned Person / Dept Queue",
    2: "Tier 2 — Department Manager",
    3: "Tier 3 — Head of Department",
    4: "Tier 4 — CEO's Office",
    5: "Tier 5 — HR Compliance Review",
}


def _notify_tier(session: Session, ticket: Ticket, tier: int) -> None:
    """Send the escalation notification to the right people for a tier."""
    vendor_name = ticket.vendor.vendor_name if ticket.vendor else f"vendor #{ticket.vendor_id}"
    msg = f"Ticket #{ticket.id} on '{vendor_name}' escalated to {TIER_LABELS[tier]}."
    if tier == 2:
        managers = session.query(User).filter(
            User.role_level == RoleLevel.MANAGER, User.active.is_(True)
        ).all()
        for m in managers:
            if m.can_act_on_dept(ticket.assigned_dept):
                notify_user(session, m.id, msg, ticket.vendor_id)
    elif tier == 3:
        notify_role_level(session, RoleLevel.HOD, msg, ticket.vendor_id)
    elif tier == 4:
        notify_role_level(session, RoleLevel.CEO, msg, ticket.vendor_id)
    elif tier == 5:
        notify_role_level(session, RoleLevel.HR, msg, ticket.vendor_id)


def compute_ticket_tier(ticket: Ticket, now: Optional[datetime] = None) -> int:
    """Tier a ticket should be at from elapsed time since SLA breach."""
    if ticket.status == TicketStatus.RESOLVED or ticket.sla_breach_at is None:
        return ticket.tier or 1
    now = now or datetime.utcnow()
    hours = (now - ticket.sla_breach_at).total_seconds() / 3600
    tier = ticket.tier or 1
    for threshold_tier in sorted(TIER_THRESHOLDS_HOURS):
        if hours >= TIER_THRESHOLDS_HOURS[threshold_tier]:
            tier = max(tier, threshold_tier)
    return tier


def run_escalation_scan(session: Session) -> List[Ticket]:
    """Escalate unresolved, unpaused tickets whose thresholds have passed;
    notify the new tier's owners and audit-log each change."""
    escalated: List[Ticket] = []
    now = datetime.utcnow()
    open_tickets = (
        session.query(Ticket)
        .filter(Ticket.status.in_([TicketStatus.OPEN, TicketStatus.IN_PROGRESS]))
        .filter(Ticket.escalation_paused.is_(False))
        .all()
    )
    for ticket in open_tickets:
        new_tier = compute_ticket_tier(ticket, now)
        if new_tier > ticket.tier:
            previous = ticket.tier
            ticket.tier = new_tier
            ticket.last_escalated_at = now
            _notify_tier(session, ticket, new_tier)
            log_audit(session, ticket.vendor_id, None, "Ticket Auto-Escalated",
                      "tier", previous, new_tier)
            escalated.append(ticket)
    if escalated:
        try:
            session.commit()
        except Exception:
            session.rollback()
            raise
    return escalated


# ---------------------------------------------------------------------------
# Ticket lifecycle
# ---------------------------------------------------------------------------

def raise_ticket(
    session: Session,
    vendor: Vendor,
    stage_type: Optional[StageType],
    raised_by: Optional[User],
    assigned_dept: Dept,
    reason: str,
    assigned_user_id: Optional[int] = None,
    blocks_stage: bool = False,
    is_auto: bool = False,
    tier: int = 1,
    sla_breach_at: Optional[datetime] = None,
) -> Ticket:
    """Create a ticket, notify the assignees, and pause the blocked stage."""
    now = datetime.utcnow()
    ticket = Ticket(
        vendor_id=vendor.id,
        stage_type=stage_type,
        raised_by_id=raised_by.id if raised_by else None,
        assigned_dept=assigned_dept,
        assigned_user_id=assigned_user_id,
        reason=reason,
        blocks_stage=blocks_stage,
        is_auto=is_auto,
        tier=tier,
        sla_breach_at=sla_breach_at or now,
        created_at=now,
    )
    session.add(ticket)
    session.flush()

    raiser_name = raised_by.full_name if raised_by else "System"
    msg = f"New ticket #{ticket.id} from {raiser_name} on '{vendor.vendor_name}': {reason[:120]}"
    if assigned_user_id:
        notify_user(session, assigned_user_id, msg, vendor.id)
    notify_dept(session, assigned_dept, msg, vendor.id)
    if tier >= 2:
        _notify_tier(session, ticket, tier)

    if blocks_stage and stage_type is not None:
        pause_stage(session, vendor, stage_type,
                    f"Waiting on {assigned_dept.value} (ticket #{ticket.id})")
        log_audit(session, vendor.id, ticket.raised_by_id, "Stage Paused",
                  "stage", None, stage_type.value)

    log_audit(session, vendor.id, ticket.raised_by_id, "Ticket Raised",
              "assigned_dept", None, assigned_dept.value)
    return ticket


def resolve_ticket(session: Session, ticket: Ticket, resolver: User, notes: Optional[str]) -> None:
    """Resolve a ticket, notify the raiser, and reopen any blocked stage."""
    ticket.status = TicketStatus.RESOLVED
    ticket.resolved_at = datetime.utcnow()
    ticket.resolution_notes = notes or None
    log_audit(session, ticket.vendor_id, resolver.id, "Ticket Resolved",
              "status", "Open", "Resolved")

    vendor = ticket.vendor
    if ticket.raised_by_id:
        notify_user(
            session, ticket.raised_by_id,
            f"Your ticket #{ticket.id} on '{vendor.vendor_name}' was resolved by "
            f"{resolver.full_name}. Please proceed.",
            vendor.id,
        )
    if ticket.blocks_stage and ticket.stage_type is not None:
        if unpause_stage_if_clear(session, vendor, ticket.stage_type):
            stage_dept = vendor.stage(ticket.stage_type).dept
            notify_dept(
                session, stage_dept,
                f"'{vendor.vendor_name}' ({ticket.stage_type.value.replace('_', ' ')}) is "
                f"unblocked — ticket #{ticket.id} resolved. Please proceed.",
                vendor.id,
            )
            log_audit(session, vendor.id, resolver.id, "Stage Resumed",
                      "stage", None, ticket.stage_type.value)


def get_active_escalations(session: Session, viewer: Optional[User] = None) -> List[Ticket]:
    """Unresolved tickets at tier >= 2, filtered to what the viewer may see."""
    tickets = (
        session.query(Ticket)
        .filter(Ticket.status.in_([TicketStatus.OPEN, TicketStatus.IN_PROGRESS]))
        .filter(Ticket.tier >= 2)
        .order_by(Ticket.tier.desc(), Ticket.created_at.asc())
        .all()
    )
    if viewer is not None:
        tickets = [t for t in tickets if t.visible_to(viewer)]
    return tickets


def auto_generate_sla_tickets(session: Session) -> List[Ticket]:
    """Raise an automatic ticket (starting at Tier 2 — the manager) for any
    ACTIVE stage past its completion SLA without an open auto ticket."""
    created: List[Ticket] = []
    now = datetime.utcnow()
    vendors = session.query(Vendor).filter(Vendor.status == VendorStatus.ACTIVE).all()
    for vendor in vendors:
        catalog = vendor.vrt_intake.catalog_size if vendor.vrt_intake else None
        for stage in vendor.stages:
            if stage.status != StageStatus.ACTIVE:
                continue
            due = stage_sla_due(stage, catalog)
            if due is None or now <= due:
                continue
            existing = (
                session.query(Ticket)
                .filter(Ticket.vendor_id == vendor.id,
                        Ticket.is_auto.is_(True),
                        Ticket.stage_type == stage.stage_type,
                        Ticket.status != TicketStatus.RESOLVED)
                .first()
            )
            if existing:
                continue
            ticket = raise_ticket(
                session, vendor,
                stage_type=stage.stage_type,
                raised_by=None,
                assigned_dept=stage.dept,
                reason=(f"[Auto SLA Breach] {stage.stage_type.value.replace('_', ' ')} for "
                        f"'{vendor.vendor_name}' is overdue (due {due.strftime('%Y-%m-%d %H:%M')} UTC). "
                        f"Manager informed; will escalate to HOD, CEO, then HR if unresolved."),
                is_auto=True,
                tier=2,
                sla_breach_at=due,
            )
            created.append(ticket)
    if created:
        try:
            session.commit()
        except Exception:
            session.rollback()
            raise
    return created
