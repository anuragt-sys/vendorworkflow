"""Streamlit interface for the Vendor Onboarding Workflow system.

Routes users into role-scoped department queues, enforces hard-stop
hygiene checks via Pydantic before any stage transition, and gives every
role visibility into the Global Command Center dashboard, vendor detail
drill-downs, and the tickets/escalations center.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st
from pydantic import ValidationError
from sqlalchemy.orm import Session

from escalation import (
    TIER_LABELS,
    auto_generate_sla_tickets,
    calculate_bulkbuy_sla_due,
    escalation_recipient_role,
    get_active_escalations,
    get_sla_status,
    run_escalation_scan,
)
from models import (
    AuditLog,
    BulkBuyAnalysis,
    CatalogSize,
    FinanceCompliance,
    FinanceComplianceACHSchema,
    FinanceComplianceCreditCardSchema,
    MarketingBottleneck,
    MarketingSetup,
    MarketingSetupSchema,
    PaymentMethod,
    StageHistory,
    Ticket,
    TicketCreateSchema,
    TicketStatus,
    User,
    UserRole,
    Vendor,
    VendorStage,
    VendorStatus,
    VRTIntake,
    VRTIntakeSchema,
    get_session,
    init_db,
    seed_default_users,
)

# ---------------------------------------------------------------------------
# RBAC: which roles can see which pages
# ---------------------------------------------------------------------------

ROLE_PAGE_ACCESS = {
    "Dashboard": None,  # None = visible to every role
    "VRT Queue": {UserRole.VRT_TEAM, UserRole.ADMIN},
    "BulkBuy Queue": {UserRole.BULKBUY_ANALYST, UserRole.BULKBUY_MANAGER, UserRole.ADMIN},
    "Marketing Queue": {UserRole.MARKETING_TEAM, UserRole.ADMIN},
    "Finance Queue": {UserRole.FINANCE_TEAM, UserRole.ADMIN},
    "PO Release": {UserRole.FINANCE_TEAM, UserRole.ADMIN},
    "Vendor Detail": None,
    "Tickets & Escalations": None,
}

LISTING_STATUS_OPTIONS = ["Not_Started", "In_Progress", "Live", "Optimized"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def pydantic_errors_to_text(exc: ValidationError) -> str:
    return "\n".join(f"- {err['msg']}" for err in exc.errors())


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


def transition_stage(session: Session, vendor: Vendor, new_stage: VendorStage, user: User) -> None:
    """Close out the current StageHistory row, open a new one, and audit-log the move."""
    now = datetime.utcnow()
    current_history = (
        session.query(StageHistory)
        .filter_by(vendor_id=vendor.id, stage=vendor.current_stage, exited_at=None)
        .order_by(StageHistory.entered_at.desc())
        .first()
    )
    if current_history is not None:
        current_history.exited_at = now
    previous_stage = vendor.current_stage
    vendor.current_stage = new_stage
    vendor.stage_entered_at = now
    session.add(StageHistory(vendor_id=vendor.id, stage=new_stage, entered_at=now))
    log_audit(session, vendor.id, user.id, "Stage Transition", "current_stage", previous_stage.value, new_stage.value)


def can_resolve_ticket(user: User, ticket: Ticket) -> bool:
    if user.role == UserRole.ADMIN:
        return True
    if ticket.tier <= 1:
        return True
    required_role = escalation_recipient_role(ticket.tier)
    return required_role is not None and user.role == required_role


def raise_ticket_widget(session: Session, vendor: Vendor, user: User) -> None:
    # Streamlit re-evaluates `expanded=` at the top of each script run, before the
    # form body below even executes — so a plain st.error() inside a collapsed
    # expander is invisible until a later rerun, by which point it's gone. Persisting
    # the message in session_state and forcing an immediate st.rerun() ensures the
    # *next* run sees it and renders the expander open with the message intact.
    error_key = f"ticket_error_{vendor.id}_{vendor.current_stage.value}"
    if error_key not in st.session_state:
        st.session_state[error_key] = None

    with st.expander("Raise Ticket / Flag Issue", expanded=bool(st.session_state[error_key])):
        if st.session_state[error_key]:
            st.error(st.session_state[error_key])
        with st.form(f"ticket_form_{vendor.id}_{vendor.current_stage.value}"):
            reason = st.text_area(
                "Reason (mandatory)*",
                placeholder="e.g. Missing Vendor Info, Tool Downtime, blocked on external approval...",
            )
            submitted = st.form_submit_button("Submit Ticket")
            if submitted:
                try:
                    data = TicketCreateSchema(reason=reason)
                    now = datetime.utcnow()
                    ticket = Ticket(
                        vendor_id=vendor.id,
                        stage=vendor.current_stage,
                        raised_by_id=user.id,
                        reason=data.reason,
                        status=TicketStatus.OPEN,
                        tier=1,
                        sla_breach_at=now,
                        created_at=now,
                    )
                    session.add(ticket)
                    session.flush()
                    log_audit(session, vendor.id, user.id, "Ticket Raised", "ticket_id", None, ticket.id)
                    session.commit()
                    st.session_state[error_key] = None
                    st.success("Ticket raised.")
                    st.rerun()
                except ValidationError as exc:
                    session.rollback()
                    st.session_state[error_key] = pydantic_errors_to_text(exc)
                    st.rerun()
                except Exception as exc:  # noqa: BLE001 - surfaced to the user, not swallowed
                    session.rollback()
                    st.session_state[error_key] = f"Failed to raise ticket: {exc}"
                    st.rerun()


def build_timeline_df(history_rows) -> pd.DataFrame:
    now = datetime.utcnow()
    rows = []
    for h in history_rows:
        finish = h.exited_at or now
        if finish <= h.entered_at:
            finish = h.entered_at + timedelta(minutes=15)
        rows.append(
            {
                "Vendor": h.vendor.vendor_name,
                "Stage": h.stage.value,
                "Start": h.entered_at,
                "Finish": finish,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Escalation banner
# ---------------------------------------------------------------------------

def render_escalation_banner(session: Session) -> None:
    active = get_active_escalations(session)
    if not active:
        return
    with st.container(border=True):
        st.error(f"{len(active)} ACTIVE ESCALATION(S) — immediate attention required")
        for ticket in active:
            st.write(
                f"**#{ticket.id} — {ticket.vendor.vendor_name}** · "
                f"{TIER_LABELS.get(ticket.tier, f'Tier {ticket.tier}')} · "
                f"raised {ticket.created_at.strftime('%Y-%m-%d %H:%M UTC')}"
            )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_dashboard(session: Session, user: User) -> None:
    st.header("Global Command Center")

    total_active = session.query(Vendor).filter(Vendor.status == VendorStatus.ACTIVE).count()
    open_tickets = session.query(Ticket).filter(Ticket.status != TicketStatus.RESOLVED).count()
    active_escalations = len(get_active_escalations(session))
    completed = session.query(Vendor).filter(Vendor.status == VendorStatus.COMPLETED).count()

    cols = st.columns(4)
    cols[0].metric("Active Vendors", total_active)
    cols[1].metric("Open Tickets", open_tickets)
    cols[2].metric("Active Escalations", active_escalations)
    cols[3].metric("Completed Vendors", completed)

    st.subheader("Pipeline by Stage")
    stage_counts = {
        stage.value: session.query(Vendor)
        .filter(Vendor.current_stage == stage, Vendor.status == VendorStatus.ACTIVE)
        .count()
        for stage in VendorStage
        if stage != VendorStage.COMPLETED
    }
    st.bar_chart(pd.Series(stage_counts))

    st.subheader("Vendor Timeline")
    history = (
        session.query(StageHistory)
        .join(Vendor)
        .filter(Vendor.status == VendorStatus.ACTIVE)
        .all()
    )
    if not history:
        st.info("No active vendors yet. Start an intake from the VRT Queue.")
        return
    df = build_timeline_df(history)
    fig = px.timeline(df, x_start="Start", x_end="Finish", y="Vendor", color="Stage")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)


def page_vrt_queue(session: Session, user: User) -> None:
    st.header("VRT Queue — Vendor Relations Team")

    # See the comment in raise_ticket_widget: persist the error message and force an
    # immediate rerun so the expander actually renders open with it on the next pass.
    if "vrt_new_vendor_error" not in st.session_state:
        st.session_state.vrt_new_vendor_error = None

    with st.expander("+ Start New Vendor Intake", expanded=bool(st.session_state.vrt_new_vendor_error)):
        if st.session_state.vrt_new_vendor_error:
            st.error(st.session_state.vrt_new_vendor_error)
        with st.form("new_vendor_form"):
            vendor_name = st.text_input("Vendor Name*")
            create_submitted = st.form_submit_button("Create Vendor Record")
            if create_submitted:
                if not vendor_name or len(vendor_name.strip()) < 2:
                    st.session_state.vrt_new_vendor_error = "Vendor Name is required (minimum 2 characters)."
                    st.rerun()
                else:
                    try:
                        now = datetime.utcnow()
                        vendor = Vendor(
                            vendor_name=vendor_name.strip(),
                            current_stage=VendorStage.INTAKE,
                            stage_entered_at=now,
                        )
                        session.add(vendor)
                        session.flush()
                        session.add(StageHistory(vendor_id=vendor.id, stage=VendorStage.INTAKE, entered_at=now))
                        log_audit(session, vendor.id, user.id, "Vendor Created", "vendor_name", None, vendor.vendor_name)
                        session.commit()
                        st.session_state.vrt_new_vendor_error = None
                        st.success(f"Vendor '{vendor.vendor_name}' created (ID {vendor.id}).")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        session.rollback()
                        st.session_state.vrt_new_vendor_error = f"Failed to create vendor: {exc}"
                        st.rerun()

    vendors = (
        session.query(Vendor)
        .filter(Vendor.current_stage.in_([VendorStage.INTAKE, VendorStage.VRT_REVIEW]))
        .order_by(Vendor.created_at)
        .all()
    )
    if not vendors:
        st.info("No vendors pending VRT review.")
        return

    options = {f"#{v.id} — {v.vendor_name} ({v.current_stage.value})": v.id for v in vendors}
    choice = st.selectbox("Select vendor to process", list(options.keys()))
    vendor = session.get(Vendor, options[choice])

    if vendor.current_stage == VendorStage.INTAKE:
        try:
            transition_stage(session, vendor, VendorStage.VRT_REVIEW, user)
            session.commit()
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            st.error(f"Failed to start review: {exc}")
        st.rerun()

    st.subheader(f"Hygiene Checklist — {vendor.vendor_name}")
    with st.form(f"vrt_form_{vendor.id}"):
        price_sheet_url = st.text_input("Price Sheet URL / File Path*")
        onboarding_form_complete = st.checkbox("Onboarding Form Status = Complete")
        payment_method = st.selectbox("Payment Method*", [p.value for p in PaymentMethod])
        catalog_size = st.selectbox("Catalog Size*", [c.value for c in CatalogSize])
        new_brand_launch = st.radio("New Brand Launch?*", ["Yes", "No"], horizontal=True)
        submitted = st.form_submit_button("Submit & Hand Off to BulkBuy")

        if submitted:
            try:
                data = VRTIntakeSchema(
                    vendor_name=vendor.vendor_name,
                    price_sheet_url=price_sheet_url,
                    onboarding_form_complete=onboarding_form_complete,
                    payment_method=PaymentMethod(payment_method),
                    catalog_size=CatalogSize(catalog_size),
                    new_brand_launch=(new_brand_launch == "Yes"),
                )
                intake = VRTIntake(
                    vendor_id=vendor.id,
                    price_sheet_url=data.price_sheet_url,
                    onboarding_form_complete=data.onboarding_form_complete,
                    payment_method=data.payment_method,
                    catalog_size=data.catalog_size,
                    new_brand_launch=data.new_brand_launch,
                    submitted_by_id=user.id,
                    locked=True,
                )
                session.add(intake)
                session.add(BulkBuyAnalysis(vendor_id=vendor.id))
                transition_stage(session, vendor, VendorStage.BULKBUY_ANALYSIS, user)
                log_audit(session, vendor.id, user.id, "VRT Hygiene Checklist Submitted")
                session.commit()
                st.success("Stage 1 complete. Vendor handed off to BulkBuy Analysis.")
                st.rerun()
            except ValidationError as exc:
                session.rollback()
                st.error(pydantic_errors_to_text(exc))
            except Exception as exc:  # noqa: BLE001
                session.rollback()
                st.error(f"Submission failed: {exc}")

    raise_ticket_widget(session, vendor, user)


def page_bulkbuy_queue(session: Session, user: User) -> None:
    st.header("BulkBuy Analyst Queue")

    vendors = (
        session.query(Vendor)
        .filter(Vendor.current_stage == VendorStage.BULKBUY_ANALYSIS)
        .order_by(Vendor.stage_entered_at)
        .all()
    )
    if not vendors:
        st.info("No vendors pending BulkBuy analysis.")
        return

    rows = []
    for v in vendors:
        intake = v.vrt_intake
        due = calculate_bulkbuy_sla_due(v.stage_entered_at, intake.catalog_size) if intake else None
        rows.append(
            {
                "ID": v.id,
                "Vendor": v.vendor_name,
                "Catalog Size": intake.catalog_size.value if intake else "—",
                "SLA Due (UTC)": due.strftime("%Y-%m-%d %H:%M") if due else "—",
                "SLA Status": get_sla_status(due).upper() if due else "—",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    options = {f"#{v.id} — {v.vendor_name}": v.id for v in vendors}
    choice = st.selectbox("Select vendor", list(options.keys()))
    vendor = session.get(Vendor, options[choice])
    intake = vendor.vrt_intake
    analysis = vendor.bulkbuy_analysis

    due = calculate_bulkbuy_sla_due(vendor.stage_entered_at, intake.catalog_size)
    status = get_sla_status(due)
    badge = {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(status, "⚪")
    st.metric("SLA Countdown", f"{badge} {status.upper()}", help=f"Due {due.strftime('%Y-%m-%d %H:%M UTC')}")

    if analysis.first_response_at is None:
        if st.button("Log First Response"):
            try:
                analysis.first_response_at = datetime.utcnow()
                analysis.analyst_id = user.id
                log_audit(session, vendor.id, user.id, "BulkBuy First Response Logged")
                session.commit()
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                session.rollback()
                st.error(str(exc))
    else:
        st.caption(f"First response logged {analysis.first_response_at.strftime('%Y-%m-%d %H:%M UTC')}")

    with st.form(f"bulkbuy_form_{vendor.id}"):
        notes = st.text_area("Analysis Notes*", value=analysis.notes or "")
        submitted = st.form_submit_button("Complete Analysis & Route")
        if submitted:
            if not notes or len(notes.strip()) < 10:
                st.error("Analysis notes are required (minimum 10 characters) before routing.")
            else:
                try:
                    analysis.notes = notes.strip()
                    analysis.completed_at = datetime.utcnow()
                    analysis.locked = True
                    next_stage = (
                        VendorStage.MARKETING_SETUP if intake.new_brand_launch else VendorStage.FINANCE_COMPLIANCE
                    )
                    analysis.routed_to = "Marketing" if intake.new_brand_launch else "Finance"
                    if next_stage == VendorStage.MARKETING_SETUP:
                        session.add(MarketingSetup(vendor_id=vendor.id))
                    else:
                        session.add(FinanceCompliance(vendor_id=vendor.id))
                    transition_stage(session, vendor, next_stage, user)
                    log_audit(session, vendor.id, user.id, "BulkBuy Analysis Completed", "routed_to", None, analysis.routed_to)
                    session.commit()
                    st.success(f"Routed to {analysis.routed_to}.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    session.rollback()
                    st.error(f"Failed to complete analysis: {exc}")

    raise_ticket_widget(session, vendor, user)


def page_marketing_queue(session: Session, user: User) -> None:
    st.header("Marketing Queue")

    vendors = (
        session.query(Vendor)
        .filter(Vendor.current_stage == VendorStage.MARKETING_SETUP)
        .order_by(Vendor.stage_entered_at)
        .all()
    )
    if not vendors:
        st.info("No vendors pending marketing setup.")
        return

    options = {f"#{v.id} — {v.vendor_name}": v.id for v in vendors}
    choice = st.selectbox("Select vendor", list(options.keys()))
    vendor = session.get(Vendor, options[choice])
    marketing = vendor.marketing_setup

    default_index = (
        LISTING_STATUS_OPTIONS.index(marketing.listing_status)
        if marketing.listing_status in LISTING_STATUS_OPTIONS
        else 0
    )
    with st.form(f"marketing_form_{vendor.id}"):
        listing_status = st.selectbox("Listing Status*", LISTING_STATUS_OPTIONS, index=default_index)
        bottleneck_reasons = st.multiselect("Bottleneck Reasons (if any)", [b.value for b in MarketingBottleneck])
        bottleneck_explanation = st.text_area(
            "Explanation (mandatory if a bottleneck is selected)", value=marketing.bottleneck_explanation or ""
        )
        submitted = st.form_submit_button("Complete Marketing Setup & Route to Finance")
        if submitted:
            try:
                data = MarketingSetupSchema(
                    listing_status=listing_status,
                    bottleneck_reasons=[MarketingBottleneck(b) for b in bottleneck_reasons],
                    bottleneck_explanation=bottleneck_explanation or None,
                )
                marketing.listing_status = data.listing_status
                marketing.bottleneck_reasons = (
                    ",".join(b.value for b in data.bottleneck_reasons) if data.bottleneck_reasons else None
                )
                marketing.bottleneck_explanation = data.bottleneck_explanation
                marketing.completed_at = datetime.utcnow()
                marketing.locked = True
                session.add(FinanceCompliance(vendor_id=vendor.id))
                transition_stage(session, vendor, VendorStage.FINANCE_COMPLIANCE, user)
                log_audit(session, vendor.id, user.id, "Marketing Setup Completed")
                session.commit()
                st.success("Marketing setup complete. Routed to Finance.")
                st.rerun()
            except ValidationError as exc:
                session.rollback()
                st.error(pydantic_errors_to_text(exc))
            except Exception as exc:  # noqa: BLE001
                session.rollback()
                st.error(f"Submission failed: {exc}")

    raise_ticket_widget(session, vendor, user)


def page_finance_queue(session: Session, user: User) -> None:
    st.header("Finance Department Compliance")

    vendors = (
        session.query(Vendor)
        .filter(Vendor.current_stage == VendorStage.FINANCE_COMPLIANCE)
        .order_by(Vendor.stage_entered_at)
        .all()
    )
    if not vendors:
        st.info("No vendors pending finance compliance.")
        return

    options = {f"#{v.id} — {v.vendor_name}": v.id for v in vendors}
    choice = st.selectbox("Select vendor", list(options.keys()))
    vendor = session.get(Vendor, options[choice])
    intake = vendor.vrt_intake
    finance = vendor.finance_compliance

    st.caption(f"Payment method on file: **{intake.payment_method.value}**")

    if intake.payment_method in (PaymentMethod.CREDIT_CARD, PaymentMethod.PAYPAL):
        with st.form(f"finance_form_cc_{vendor.id}"):
            signed_agreement = st.checkbox("Signed Agreement on file", value=finance.signed_agreement)
            signed_w9 = st.checkbox("Signed W-9 Form on file", value=finance.signed_w9)
            submitted = st.form_submit_button("Approve & Release to PO")
            if submitted:
                try:
                    data = FinanceComplianceCreditCardSchema(signed_agreement=signed_agreement, signed_w9=signed_w9)
                    finance.signed_agreement = data.signed_agreement
                    finance.signed_w9 = data.signed_w9
                    finance.approved = True
                    finance.approved_at = datetime.utcnow()
                    finance.approved_by_id = user.id
                    transition_stage(session, vendor, VendorStage.PO_READY, user)
                    log_audit(session, vendor.id, user.id, "Finance Compliance Approved")
                    session.commit()
                    st.success("Finance compliance approved. Vendor is now PO Ready.")
                    st.rerun()
                except ValidationError as exc:
                    session.rollback()
                    st.error(pydantic_errors_to_text(exc))
                except Exception as exc:  # noqa: BLE001
                    session.rollback()
                    st.error(f"Approval failed: {exc}")
    else:
        with st.form(f"finance_form_ach_{vendor.id}"):
            legal_identity_doc = st.checkbox(
                "Legal Identity (Articles of Incorporation/Organization & COGS) on file",
                value=finance.legal_identity_doc,
            )
            signed_w9 = st.checkbox("Signed W-9 (with valid EIN) on file", value=finance.signed_w9)
            ein = st.text_input("EIN (9-digit, e.g. 12-3456789)*", value=finance.ein or "")
            state_sales_tax_id = st.text_input("State Sales Tax ID*", value=finance.state_sales_tax_id or "")
            trade_references = st.text_area(
                "Trade References — 3 to 5, one per line*", value=finance.trade_references or ""
            )
            physical_address = st.text_input("Physical Address (no PO Boxes)*", value=finance.physical_address or "")
            direct_finance_phone = st.text_input("Direct Finance Phone*", value=finance.direct_finance_phone or "")
            dnb_number = st.text_input("D&B Number (9-digit)*", value=finance.dnb_number or "")
            submitted = st.form_submit_button("Approve & Release to PO")
            if submitted:
                try:
                    data = FinanceComplianceACHSchema(
                        legal_identity_doc=legal_identity_doc,
                        signed_w9=signed_w9,
                        ein=ein,
                        state_sales_tax_id=state_sales_tax_id,
                        trade_references=trade_references,
                        physical_address=physical_address,
                        direct_finance_phone=direct_finance_phone,
                        dnb_number=dnb_number,
                    )
                    finance.legal_identity_doc = data.legal_identity_doc
                    finance.signed_w9 = data.signed_w9
                    finance.ein = data.ein
                    finance.state_sales_tax_id = data.state_sales_tax_id
                    finance.trade_references = data.trade_references
                    finance.physical_address = data.physical_address
                    finance.direct_finance_phone = data.direct_finance_phone
                    finance.dnb_number = data.dnb_number
                    finance.approved = True
                    finance.approved_at = datetime.utcnow()
                    finance.approved_by_id = user.id
                    transition_stage(session, vendor, VendorStage.PO_READY, user)
                    log_audit(session, vendor.id, user.id, "Finance Compliance Approved")
                    session.commit()
                    st.success("Finance compliance approved. Vendor is now PO Ready.")
                    st.rerun()
                except ValidationError as exc:
                    session.rollback()
                    st.error(pydantic_errors_to_text(exc))
                except Exception as exc:  # noqa: BLE001
                    session.rollback()
                    st.error(f"Approval failed: {exc}")

    raise_ticket_widget(session, vendor, user)


def page_po_release(session: Session, user: User) -> None:
    st.header("Final PO Release")

    vendors = (
        session.query(Vendor)
        .filter(Vendor.current_stage == VendorStage.PO_READY)
        .order_by(Vendor.stage_entered_at)
        .all()
    )
    if not vendors:
        st.info("No vendors awaiting PO release.")
        return

    options = {f"#{v.id} — {v.vendor_name}": v.id for v in vendors}
    choice = st.selectbox("Select vendor", list(options.keys()))
    vendor = session.get(Vendor, options[choice])

    checks = {
        "VRT Hygiene Check": bool(vendor.vrt_intake and vendor.vrt_intake.locked),
        "BulkBuy Analysis Complete": bool(vendor.bulkbuy_analysis and vendor.bulkbuy_analysis.locked),
        "Finance Compliance Approved": bool(vendor.finance_compliance and vendor.finance_compliance.approved),
    }
    if vendor.marketing_setup is not None:
        checks["Marketing Setup Complete"] = vendor.marketing_setup.completed_at is not None

    for label, ok in checks.items():
        st.write(("✅ " if ok else "❌ ") + label)

    all_ok = all(checks.values())
    if not all_ok:
        st.warning("All mandatory hygiene checks must pass before PO release.")

    if st.button("Release Purchase Order", disabled=not all_ok, type="primary"):
        try:
            transition_stage(session, vendor, VendorStage.COMPLETED, user)
            vendor.status = VendorStatus.COMPLETED
            log_audit(session, vendor.id, user.id, "Purchase Order Released")
            session.commit()
            st.success(f"PO released for {vendor.vendor_name}. Workflow complete.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            st.error(f"PO release failed: {exc}")


def page_vendor_detail(session: Session, user: User) -> None:
    st.header("Vendor Detail View")

    vendors = session.query(Vendor).order_by(Vendor.vendor_name).all()
    if not vendors:
        st.info("No vendors in the system yet.")
        return

    options = {f"#{v.id} — {v.vendor_name}": v.id for v in vendors}
    choice = st.selectbox("Select vendor", list(options.keys()))
    vendor = session.get(Vendor, options[choice])

    st.subheader(vendor.vendor_name)
    c1, c2, c3 = st.columns(3)
    c1.metric("Current Stage", vendor.current_stage.value)
    c2.metric("Status", vendor.status.value)
    c3.metric("Created", vendor.created_at.strftime("%Y-%m-%d"))

    st.markdown("### Timeline")
    if vendor.stage_history:
        df = build_timeline_df(vendor.stage_history)
        fig = px.timeline(df, x_start="Start", x_end="Finish", y="Stage", color="Stage")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Hygiene Checks")
    st.write("VRT Intake:", "✅ Complete" if vendor.vrt_intake and vendor.vrt_intake.locked else "⏳ Pending")
    st.write(
        "BulkBuy Analysis:",
        "✅ Complete" if vendor.bulkbuy_analysis and vendor.bulkbuy_analysis.locked else "⏳ Pending",
    )
    if vendor.marketing_setup is not None:
        st.write("Marketing Setup:", "✅ Complete" if vendor.marketing_setup.completed_at else "⏳ Pending")
    st.write(
        "Finance Compliance:",
        "✅ Approved" if vendor.finance_compliance and vendor.finance_compliance.approved else "⏳ Pending",
    )

    st.markdown("### Tickets")
    if vendor.tickets:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": t.id,
                        "Tier": t.tier,
                        "Status": t.status.value,
                        "Reason": t.reason,
                        "Created": t.created_at,
                    }
                    for t in vendor.tickets
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No tickets raised for this vendor.")

    st.markdown("### Audit Log (Immutable)")
    logs = sorted(vendor.audit_logs, key=lambda a: a.timestamp)
    if logs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Timestamp": a.timestamp,
                        "User": a.user.full_name if a.user else "System",
                        "Action": a.action,
                        "Field": a.field_name,
                        "Previous": a.previous_value,
                        "New": a.new_value,
                    }
                    for a in logs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No audit history yet.")


def page_tickets(session: Session, user: User) -> None:
    st.header("Tickets & Escalations")

    status_filter = st.multiselect(
        "Status",
        [s.value for s in TicketStatus],
        default=[TicketStatus.OPEN.value, TicketStatus.IN_PROGRESS.value],
    )
    query = session.query(Ticket)
    if status_filter:
        query = query.filter(Ticket.status.in_([TicketStatus(s) for s in status_filter]))
    tickets = query.order_by(Ticket.tier.desc(), Ticket.created_at.asc()).all()

    if not tickets:
        st.info("No tickets match the selected filters.")
        return

    for ticket in tickets:
        with st.container(border=True):
            st.markdown(
                f"**#{ticket.id} — {ticket.vendor.vendor_name}** · Stage: {ticket.stage.value} · "
                f"{TIER_LABELS.get(ticket.tier, f'Tier {ticket.tier}')}"
            )
            st.write(ticket.reason)
            raised_by_name = ticket.raised_by.full_name if ticket.raised_by else "System (auto SLA breach)"
            st.caption(
                f"Raised by {raised_by_name} on {ticket.created_at.strftime('%Y-%m-%d %H:%M UTC')} · "
                f"Status: {ticket.status.value}"
            )
            if ticket.status != TicketStatus.RESOLVED and can_resolve_ticket(user, ticket):
                with st.form(f"resolve_form_{ticket.id}"):
                    resolution_notes = st.text_input("Resolution Notes", key=f"notes_{ticket.id}")
                    resolve = st.form_submit_button("Mark Resolved")
                    if resolve:
                        try:
                            ticket.status = TicketStatus.RESOLVED
                            ticket.resolved_at = datetime.utcnow()
                            ticket.resolution_notes = resolution_notes or None
                            log_audit(
                                session, ticket.vendor_id, user.id, "Ticket Resolved", "status", "Open", "Resolved"
                            )
                            session.commit()
                            st.success("Ticket resolved.")
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            session.rollback()
                            st.error(str(exc))


# ---------------------------------------------------------------------------
# App shell
# ---------------------------------------------------------------------------

def sidebar_login(session: Session) -> User:
    st.sidebar.title("Vendor Onboarding")
    users = session.query(User).filter(User.active.is_(True)).order_by(User.role).all()
    if not users:
        st.sidebar.error("No users found. The database could not be seeded.")
        st.stop()

    labels = {f"{u.full_name} — {u.role.value}": u.id for u in users}
    label_list = list(labels.keys())
    if "current_user_label" not in st.session_state or st.session_state.current_user_label not in labels:
        st.session_state.current_user_label = label_list[0]

    label = st.sidebar.selectbox("Logged in as", label_list, index=label_list.index(st.session_state.current_user_label))
    st.session_state.current_user_label = label
    return session.get(User, labels[label])


def main() -> None:
    st.set_page_config(page_title="Vendor Onboarding Command Center", layout="wide")
    init_db()
    seed_default_users()

    session = get_session()
    try:
        try:
            run_escalation_scan(session)
            auto_generate_sla_tickets(session)
        except Exception as exc:  # noqa: BLE001
            st.sidebar.warning(f"Escalation engine error: {exc}")

        user = sidebar_login(session)

        available_pages = [page for page, roles in ROLE_PAGE_ACCESS.items() if roles is None or user.role in roles]
        page = st.sidebar.radio("Navigate", available_pages)

        render_escalation_banner(session)

        if page == "Dashboard":
            page_dashboard(session, user)
        elif page == "VRT Queue":
            page_vrt_queue(session, user)
        elif page == "BulkBuy Queue":
            page_bulkbuy_queue(session, user)
        elif page == "Marketing Queue":
            page_marketing_queue(session, user)
        elif page == "Finance Queue":
            page_finance_queue(session, user)
        elif page == "PO Release":
            page_po_release(session, user)
        elif page == "Vendor Detail":
            page_vendor_detail(session, user)
        elif page == "Tickets & Escalations":
            page_tickets(session, user)
    finally:
        session.close()


if __name__ == "__main__":
    main()
