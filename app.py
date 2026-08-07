"""Streamlit interface for the Vendor Onboarding Workflow system (v2).

Password-protected, department-scoped CRM: each user signs in, sees only the
queues their department owns, and can only act on their own department's
stages. HOD / CEO / HR / Admin roles are unrestricted.
"""
from __future__ import annotations

import io
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError
from sqlalchemy.orm import Session

from escalation import (
    TIER_LABELS,
    auto_generate_sla_tickets,
    get_active_escalations,
    get_sla_status,
    raise_ticket,
    resolve_ticket,
    run_escalation_scan,
    stage_sla_due,
)
from models import (
    ANALYSIS_STAGES,
    CHANNEL_TO_STAGE,
    ESCALATION_CONTROL_LEVELS,
    STAGE_DEPT,
    AnalysisRecord,
    CatalogSize,
    Dept,
    FinanceDocsSchema,
    MarketingBottleneck,
    MarketingSetupSchema,
    Notification,
    PaymentMethod,
    ProgressLog,
    RoleLevel,
    StageInstance,
    StageStatus,
    StageType,
    Ticket,
    TicketCreateSchema,
    TicketStatus,
    User,
    Vendor,
    VendorStatus,
    VRTIntake,
    VRTIntakeSchema,
    build_pipeline,
    complete_stage,
    default_password_for,
    get_session,
    hash_password,
    init_db,
    log_audit,
    make_credentials,
    notify_user,
)

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

BRAND_CSS = """
<style>
:root {
  --brand: #1d4ed8; --brand-dark: #1e3a8a; --brand-light: #dbeafe;
  --ok: #16a34a; --warn: #d97706; --bad: #dc2626;
  --ink: #0f172a; --ink-soft: #475569; --line: #e2e8f0; --panel: #f8fafc;
}
.stApp { background: #ffffff; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e3a8a 0%, #1d4ed8 100%); }
[data-testid="stSidebar"] * { color: #eef2ff !important; }
[data-testid="stSidebar"] .stButton>button {
  background: rgba(255,255,255,0.12); color: #fff !important;
  border: 1px solid rgba(255,255,255,0.25); border-radius: 8px; width: 100%;
}
[data-testid="stSidebar"] input { color: #0f172a !important; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }
.stButton>button[kind="primary"], .stFormSubmitButton>button {
  background: var(--brand); color: #fff; border: none; border-radius: 8px;
  font-weight: 600;
}
.stFormSubmitButton>button:hover { background: var(--brand-dark); }
div[data-testid="stMetric"] {
  background: var(--panel); border: 1px solid var(--line); border-left: 4px solid var(--brand);
  border-radius: 10px; padding: 14px 16px;
}
.vi-chip { display:inline-block; padding:2px 10px; border-radius:999px; font-size:12.5px;
  font-weight:600; letter-spacing:0.02em; }
.vi-green { background:#dcfce7; color:#166534; }
.vi-yellow { background:#fef3c7; color:#92400e; }
.vi-red { background:#fee2e2; color:#991b1b; }
.vi-blue { background:var(--brand-light); color:var(--brand-dark); }
.vi-grey { background:#e2e8f0; color:#334155; }
.vi-card { background:var(--panel); border:1px solid var(--line); border-radius:10px;
  padding:14px 16px; margin-bottom:10px; }
.vi-banner { background:#fee2e2; border:1px solid #fecaca; border-left:5px solid var(--bad);
  border-radius:10px; padding:12px 16px; margin-bottom:14px; color:#7f1d1d; }
.vi-note { background:var(--brand-light); border-left:4px solid var(--brand); border-radius:0 8px 8px 0;
  padding:10px 14px; color:var(--brand-dark); font-size:14px; margin:8px 0; }
</style>
"""

PLOTLY_BLUES = ["#1d4ed8", "#3b82f6", "#60a5fa", "#93c5fd", "#1e3a8a", "#0ea5e9", "#38bdf8"]

STATUS_CHIP = {
    StageStatus.PENDING: '<span class="vi-chip vi-grey">PENDING</span>',
    StageStatus.ACTIVE: '<span class="vi-chip vi-blue">IN PROGRESS</span>',
    StageStatus.PAUSED: '<span class="vi-chip vi-yellow">PAUSED</span>',
    StageStatus.COMPLETED: '<span class="vi-chip vi-green">COMPLETED</span>',
}
SLA_CHIP = {
    "green": '<span class="vi-chip vi-green">ON TRACK</span>',
    "yellow": '<span class="vi-chip vi-yellow">AT RISK</span>',
    "red": '<span class="vi-chip vi-red">OVERDUE</span>',
    "none": '<span class="vi-chip vi-grey">—</span>',
}

LISTING_STATUS_OPTIONS = ["Not_Started", "In_Progress", "Live", "Optimized"]

STAGE_LABEL = {
    StageType.VRT_REVIEW: "VRT Review",
    StageType.AMAZON_ANALYSIS: "Amazon Analysis",
    StageType.WALMART_ANALYSIS: "Walmart Analysis",
    StageType.INTERNATIONAL_ANALYSIS: "International Analysis",
    StageType.OMNICHANNEL_ANALYSIS: "Omnichannel Analysis",
    StageType.MARKETING_SETUP: "Marketing Setup",
    StageType.TO_RELEASE: "TO Release (Tentative Order)",
    StageType.FINANCE_COMPLIANCE: "Finance Compliance",
    StageType.PO_RELEASE: "PO Release",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def pyd_errors(exc: ValidationError) -> str:
    return "\n".join(f"- {err['msg']}" for err in exc.errors())


def persistent_error(key: str) -> None:
    """Render + clear a validation error stored across the last st.rerun()."""
    if st.session_state.get(key):
        st.error(st.session_state[key])
        st.session_state[key] = None


def fail_rerun(key: str, message: str) -> None:
    st.session_state[key] = message
    st.rerun()


def vendor_selector(vendors: List[Vendor], label: str = "Select vendor") -> Optional[Vendor]:
    if not vendors:
        return None
    options = {f"#{v.id} — {v.vendor_name}": v for v in vendors}
    choice = st.selectbox(label, list(options.keys()))
    return options[choice]


def progress_log_panel(session: Session, vendor: Vendor, stage_type: StageType,
                       user: User, editable: bool) -> None:
    """Independent progress/partial-comment log for a stage."""
    st.markdown("##### Progress Log")
    logs = [l for l in vendor.progress_logs if l.stage_type == stage_type]
    if logs:
        for l in logs:
            st.markdown(
                f'<div class="vi-card"><b>{l.user.full_name}</b> '
                f'<span style="color:#64748b;font-size:12px">{l.created_at.strftime("%Y-%m-%d %H:%M UTC")}</span>'
                f'<br>{l.text}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("No progress entries yet.")
    if editable:
        with st.form(f"plog_{vendor.id}_{stage_type.value}", clear_on_submit=True):
            entry = st.text_area("Add a progress note", placeholder="Partial update, blocker, interim finding...")
            if st.form_submit_button("Save Log Entry"):
                if entry and entry.strip():
                    try:
                        session.add(ProgressLog(vendor_id=vendor.id, stage_type=stage_type,
                                                user_id=user.id, text=entry.strip()))
                        log_audit(session, vendor.id, user.id, "Progress Log Added",
                                  "stage", None, stage_type.value)
                        session.commit()
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        session.rollback()
                        st.error(f"Could not save log entry: {exc}")
                else:
                    st.error("Log entry cannot be empty.")


def ticket_widget(session: Session, vendor: Vendor, stage_type: Optional[StageType], user: User) -> None:
    """Raise a ticket and assign it to a department / person; optionally
    pause the current stage until it's resolved."""
    err_key = f"ticket_err_{vendor.id}_{stage_type.value if stage_type else 'any'}"
    with st.expander("🎫 Raise Ticket", expanded=bool(st.session_state.get(err_key))):
        persistent_error(err_key)
        assignable = [d for d in Dept if d not in (Dept.ADMIN, Dept.EXEC, Dept.HR)]
        users = session.query(User).filter(User.active.is_(True)).all()
        with st.form(f"tk_{vendor.id}_{stage_type.value if stage_type else 'any'}"):
            reason = st.text_area("Issue / Reason (mandatory)*",
                                  placeholder="e.g. Price file has no UPC codes — need an updated file from VRT.")
            dept_choice = st.selectbox("Assign to department*", [d.value for d in assignable])
            poc_pool = [u for u in users if u.can_act_on_dept(Dept(dept_choice)) and not u.is_unrestricted]
            poc_labels = ["— Whole department —"] + [f"{u.full_name} ({u.role_label()})" for u in poc_pool]
            poc_choice = st.selectbox("Assign to a specific person (optional)", poc_labels)
            blocking = False
            if stage_type is not None:
                blocking = st.checkbox(
                    "Pause this stage until the ticket is resolved "
                    "(waiting for additional data / clarification)", value=True)
            if st.form_submit_button("Submit Ticket"):
                try:
                    data = TicketCreateSchema(reason=reason)
                    poc_id = None
                    if poc_choice != "— Whole department —":
                        poc_id = poc_pool[poc_labels.index(poc_choice) - 1].id
                    raise_ticket(session, vendor, stage_type, user, Dept(dept_choice),
                                 data.reason, assigned_user_id=poc_id, blocks_stage=blocking)
                    session.commit()
                    st.session_state[err_key] = None
                    st.rerun()
                except ValidationError as exc:
                    session.rollback()
                    fail_rerun(err_key, pyd_errors(exc))
                except Exception as exc:  # noqa: BLE001
                    session.rollback()
                    fail_rerun(err_key, f"Failed to raise ticket: {exc}")


def stage_header(vendor: Vendor, stage: StageInstance) -> None:
    catalog = vendor.vrt_intake.catalog_size if vendor.vrt_intake else None
    due = stage_sla_due(stage, catalog)
    sla = get_sla_status(due)
    cols = st.columns([2, 1, 1, 1])
    cols[0].markdown(f"### {vendor.vendor_name}")
    cols[1].markdown(STATUS_CHIP[stage.status], unsafe_allow_html=True)
    cols[2].markdown(SLA_CHIP[sla], unsafe_allow_html=True)
    hrs = stage.duration_hours()
    cols[3].markdown(f'<span class="vi-chip vi-blue">⏱ {hrs} h</span>' if hrs is not None else "",
                     unsafe_allow_html=True)
    if due:
        st.caption(f"SLA due {due.strftime('%Y-%m-%d %H:%M UTC')}")
    if stage.status == StageStatus.PAUSED:
        st.markdown(f'<div class="vi-note">⏸ {stage.pause_reason or "Paused pending ticket resolution."}</div>',
                    unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def login_page(session: Session) -> None:
    st.markdown(BRAND_CSS, unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("<h1 style='text-align:center'>Vi · Vendor Onboarding</h1>", unsafe_allow_html=True)
        st.markdown('<div class="vi-note">Sign in with your team username. '
                    'First-time password is <b>yourusername@123</b> — change it after signing in.</div>',
                    unsafe_allow_html=True)
        persistent_error("login_err")
        with st.form("login"):
            username = st.text_input("Username").strip().lower()
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign In", use_container_width=True):
                user = session.query(User).filter(
                    User.username == username, User.active.is_(True)).first()
                if user and user.check_password(password):
                    st.session_state.auth_user_id = user.id
                    st.session_state.login_err = None
                    st.rerun()
                else:
                    fail_rerun("login_err", "Invalid username or password.")


def sidebar(session: Session, user: User) -> str:
    unread = session.query(Notification).filter(
        Notification.user_id == user.id, Notification.read.is_(False)).count()
    st.sidebar.markdown(f"## Vi · Command Center")
    st.sidebar.markdown(f"**{user.full_name}**  \n{user.role_label()}")
    st.sidebar.markdown(f"🔔 **{unread}** unread notification{'s' if unread != 1 else ''}")
    st.sidebar.divider()

    pages: List[str] = ["Dashboard"]
    if user.can_act_on_dept(Dept.VRT):
        pages.append("VRT Queue")
    for label, dept in [("Amazon Queue", Dept.AMAZON), ("Walmart Queue", Dept.WALMART),
                        ("International Queue", Dept.INTERNATIONAL), ("Omnichannel Queue", Dept.OMNICHANNEL)]:
        if user.can_act_on_dept(dept):
            pages.append(label)
    if user.can_act_on_dept(Dept.MARKETING):
        pages.append("Marketing Queue")
    if user.can_act_on_dept(Dept.VRT):
        pages.append("TO Release")
    if user.can_act_on_dept(Dept.FINANCE):
        pages.append("Finance Queue")
    if user.can_act_on_dept(Dept.VRT):
        pages.append("PO Release")
    pages += ["Vendor Detail", "Tickets & Escalations"]

    page = st.sidebar.radio("Navigate", pages)
    st.sidebar.divider()
    with st.sidebar.expander("Change password"):
        with st.form("pw_change"):
            current = st.text_input("Current password", type="password")
            new = st.text_input("New password (min 8 chars)", type="password")
            if st.form_submit_button("Update"):
                if not user.check_password(current):
                    st.error("Current password is incorrect.")
                elif len(new) < 8:
                    st.error("New password must be at least 8 characters.")
                else:
                    try:
                        salt, pw_hash = make_credentials(new)
                        user.password_salt, user.password_hash = salt, pw_hash
                        log_audit(session, None, user.id, "Password Changed")
                        session.commit()
                        st.success("Password updated.")
                    except Exception as exc:  # noqa: BLE001
                        session.rollback()
                        st.error(f"Could not update password: {exc}")
    if st.sidebar.button("Log out"):
        st.session_state.pop("auth_user_id", None)
        st.rerun()
    return page


# ---------------------------------------------------------------------------
# Escalation banner
# ---------------------------------------------------------------------------

def escalation_banner(session: Session, user: User) -> None:
    active = get_active_escalations(session, viewer=user)
    if not active:
        return
    items = "".join(
        f"<div>#{t.id} · <b>{t.vendor.vendor_name}</b> · {TIER_LABELS.get(t.tier)} · "
        f"assigned to {t.assigned_dept.value}</div>"
        for t in active[:6]
    )
    st.markdown(
        f'<div class="vi-banner"><b>⚠ {len(active)} ACTIVE ESCALATION(S)</b>{items}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def page_dashboard(session: Session, user: User) -> None:
    st.header("Global Command Center")

    vendors = session.query(Vendor).all()
    active_v = [v for v in vendors if v.status == VendorStatus.ACTIVE]
    completed_v = [v for v in vendors if v.status == VendorStatus.COMPLETED]
    tickets = session.query(Ticket).all()
    open_t = [t for t in tickets if t.status != TicketStatus.RESOLVED]
    resolved_t = [t for t in tickets if t.status == TicketStatus.RESOLVED]

    c = st.columns(5)
    c[0].metric("Vendors In Pipeline", len(active_v))
    c[1].metric("Vendors Completed", len(completed_v))
    c[2].metric("Open Tickets", len(open_t))
    c[3].metric("Resolved Tickets", len(resolved_t))
    c[4].metric("Active Escalations", len(get_active_escalations(session, viewer=user)))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Pipeline by Stage")
        counts: Dict[str, int] = {}
        for v in active_v:
            for s in v.stages:
                if s.status in (StageStatus.ACTIVE, StageStatus.PAUSED):
                    counts[STAGE_LABEL[s.stage_type]] = counts.get(STAGE_LABEL[s.stage_type], 0) + 1
        if counts:
            fig = px.bar(x=list(counts.keys()), y=list(counts.values()),
                         color=list(counts.keys()), color_discrete_sequence=PLOTLY_BLUES)
            fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Vendors",
                              height=340, margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No vendors currently in flight.")
    with col2:
        st.subheader("Tickets")
        if tickets:
            fig = go.Figure(go.Pie(
                labels=["Open", "Resolved"], values=[len(open_t), len(resolved_t)],
                hole=0.55, marker=dict(colors=["#dc2626", "#16a34a"])))
            fig.update_layout(height=340, margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No tickets raised yet.")

    st.subheader("Average Stage Duration (completed stages)")
    dur: Dict[str, List[float]] = {}
    for v in vendors:
        for s in v.stages:
            hours = s.duration_hours()
            # skip instantaneous stages (e.g. VRT Review completed at intake)
            if s.status == StageStatus.COMPLETED and hours is not None and hours > 0.1:
                dur.setdefault(STAGE_LABEL[s.stage_type], []).append(hours)
    if dur:
        avg = {k: round(sum(vs) / len(vs), 1) for k, vs in dur.items()}
        fig = px.bar(x=list(avg.values()), y=list(avg.keys()), orientation="h",
                     color_discrete_sequence=["#3b82f6"])
        fig.update_layout(xaxis_title="Hours", yaxis_title=None, height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("Durations will appear as stages complete.")

    st.subheader("🔔 Your Notifications")
    notes = (session.query(Notification)
             .filter(Notification.user_id == user.id)
             .order_by(Notification.read.asc(), Notification.created_at.desc())
             .limit(25).all())
    if not notes:
        st.caption("Nothing yet — you'll see handoffs, tickets, and escalations here.")
    unread_ids = [n.id for n in notes if not n.read]
    for n in notes:
        marker = "🔵" if not n.read else "⚪"
        st.markdown(f"{marker} {n.text}  \n"
                    f"<span style='color:#64748b;font-size:12px'>{n.created_at.strftime('%Y-%m-%d %H:%M UTC')}</span>",
                    unsafe_allow_html=True)
    if unread_ids and st.button("Mark all as read"):
        try:
            for n in notes:
                n.read = True
            session.commit()
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            st.error(str(exc))


# ---------------------------------------------------------------------------
# VRT queue
# ---------------------------------------------------------------------------

def page_vrt_queue(session: Session, user: User) -> None:
    st.header("VRT Queue — Vendor Relations Team")
    persistent_error("vrt_intake_err")

    with st.expander("＋ New Vendor Intake", expanded=bool(st.session_state.get("vrt_intake_err_open"))):
        with st.form("vrt_intake", clear_on_submit=False):
            name = st.text_input("Vendor Name*")
            price_url = st.text_input("Price Sheet URL / File Path*")
            onboarding = st.checkbox("Onboarding Form Status = Complete*")
            pay = st.selectbox("Payment Method*", [p.value for p in PaymentMethod])
            size = st.selectbox("Catalog Size*", [c.value for c in CatalogSize])
            brand = st.radio("New Brand Launch?*", ["Yes", "No"], horizontal=True)
            channels = st.multiselect(
                "Route analysis to which channel team(s)?* (any combination)",
                list(CHANNEL_TO_STAGE.keys()))
            if st.form_submit_button("Submit Intake & Open Analysis Queues"):
                try:
                    data = VRTIntakeSchema(
                        vendor_name=name, price_sheet_url=price_url,
                        onboarding_form_complete=onboarding,
                        payment_method=PaymentMethod(pay), catalog_size=CatalogSize(size),
                        new_brand_launch=(brand == "Yes"), channels=channels)
                    now = datetime.utcnow()
                    vendor = Vendor(vendor_name=data.vendor_name, channels=",".join(data.channels))
                    session.add(vendor)
                    session.flush()
                    vrt_stage = StageInstance(vendor_id=vendor.id, stage_type=StageType.VRT_REVIEW,
                                              status=StageStatus.COMPLETED, entered_at=now, completed_at=now)
                    session.add(vrt_stage)
                    session.add(VRTIntake(
                        vendor_id=vendor.id, price_sheet_url=data.price_sheet_url,
                        onboarding_form_complete=True, payment_method=data.payment_method,
                        catalog_size=data.catalog_size, new_brand_launch=data.new_brand_launch,
                        submitted_by_id=user.id))
                    session.flush()
                    session.refresh(vendor)
                    build_pipeline(session, vendor, data.channels, data.new_brand_launch)
                    log_audit(session, vendor.id, user.id, "VRT Intake Submitted",
                              "channels", None, ",".join(data.channels))
                    session.commit()
                    st.session_state["vrt_intake_err"] = None
                    st.session_state["vrt_intake_err_open"] = False
                    st.rerun()
                except ValidationError as exc:
                    session.rollback()
                    st.session_state["vrt_intake_err_open"] = True
                    fail_rerun("vrt_intake_err", pyd_errors(exc))
                except Exception as exc:  # noqa: BLE001
                    session.rollback()
                    st.session_state["vrt_intake_err_open"] = True
                    fail_rerun("vrt_intake_err", f"Intake failed: {exc}")

    st.subheader("Open VRT Tickets (action needed from VRT)")
    vrt_tickets = (session.query(Ticket)
                   .filter(Ticket.assigned_dept == Dept.VRT,
                           Ticket.status != TicketStatus.RESOLVED).all())
    if not vrt_tickets:
        st.caption("No open tickets assigned to VRT.")
    for t in vrt_tickets:
        with st.container(border=True):
            st.markdown(f"**#{t.id} · {t.vendor.vendor_name}** — {TIER_LABELS.get(t.tier)}")
            st.write(t.reason)
            with st.form(f"vrt_fix_{t.id}"):
                st.caption("Fix the issue (e.g. paste an updated price sheet URL), then resolve.")
                new_url = st.text_input("Updated Price Sheet URL (optional)",
                                        value=t.vendor.vrt_intake.price_sheet_url if t.vendor.vrt_intake else "")
                notes = st.text_input("Resolution notes*")
                if st.form_submit_button("Resolve Ticket"):
                    if not notes.strip():
                        st.error("Resolution notes are required.")
                    else:
                        try:
                            if new_url.strip() and t.vendor.vrt_intake:
                                old = t.vendor.vrt_intake.price_sheet_url
                                t.vendor.vrt_intake.price_sheet_url = new_url.strip()
                                log_audit(session, t.vendor_id, user.id, "Price Sheet Updated",
                                          "price_sheet_url", old, new_url.strip())
                            resolve_ticket(session, t, user, notes.strip())
                            session.commit()
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            session.rollback()
                            st.error(str(exc))

    st.subheader("All Active Vendors (VRT can raise a ticket at any stage)")
    active = session.query(Vendor).filter(Vendor.status == VendorStatus.ACTIVE).all()
    vendor = vendor_selector(active)
    if vendor:
        stage_opts = {STAGE_LABEL[s.stage_type]: s.stage_type for s in vendor.stages
                      if s.status in (StageStatus.ACTIVE, StageStatus.PAUSED)}
        if stage_opts:
            target = st.selectbox("Stage the issue concerns", list(stage_opts.keys()))
            ticket_widget(session, vendor, stage_opts[target], user)
        else:
            st.caption("No in-flight stages for this vendor.")


# ---------------------------------------------------------------------------
# Analysis queues (one per channel)
# ---------------------------------------------------------------------------

def page_analysis_queue(session: Session, user: User, stage_type: StageType, title: str) -> None:
    st.header(title)
    dept = STAGE_DEPT[stage_type]
    if not user.can_act_on_dept(dept):
        st.error("You do not have access to this department's queue.")
        return

    rows = (session.query(StageInstance).join(Vendor)
            .filter(StageInstance.stage_type == stage_type,
                    StageInstance.status.in_([StageStatus.ACTIVE, StageStatus.PAUSED]),
                    Vendor.status == VendorStatus.ACTIVE).all())
    if not rows:
        st.info("No vendors in this queue.")
        return

    table = []
    for s in rows:
        catalog = s.vendor.vrt_intake.catalog_size if s.vendor.vrt_intake else None
        due = stage_sla_due(s, catalog)
        table.append({"ID": s.vendor.id, "Vendor": s.vendor.vendor_name,
                      "Status": s.status.value,
                      "SLA Due (UTC)": due.strftime("%Y-%m-%d %H:%M") if due else "—",
                      "SLA": get_sla_status(due).upper()})
    st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)

    vendor = vendor_selector([s.vendor for s in rows])
    if vendor is None:
        return
    stage = vendor.stage(stage_type)
    stage_header(vendor, stage)

    if vendor.vrt_intake:
        st.caption(f"Price sheet: {vendor.vrt_intake.price_sheet_url} · "
                   f"Catalog: {vendor.vrt_intake.catalog_size.value} · "
                   f"New brand: {'Yes' if vendor.vrt_intake.new_brand_launch else 'No'}")

    record = next((a for a in vendor.analyses if a.stage_type == stage_type), None)
    if record is None:
        record = AnalysisRecord(vendor_id=vendor.id, stage_type=stage_type)
        session.add(record)
        session.commit()

    if record.first_response_at is None and stage.status == StageStatus.ACTIVE:
        if st.button("Log First Response"):
            try:
                record.first_response_at = datetime.utcnow()
                record.analyst_id = user.id
                log_audit(session, vendor.id, user.id, "Analysis First Response")
                session.commit()
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                session.rollback()
                st.error(str(exc))
    elif record.first_response_at:
        st.caption(f"First response {record.first_response_at.strftime('%Y-%m-%d %H:%M UTC')}")

    err_key = f"an_err_{vendor.id}_{stage_type.value}"
    persistent_error(err_key)
    with st.form(f"an_{vendor.id}_{stage_type.value}"):
        notes = st.text_area("Analysis Notes (draft — kept on Save Progress)",
                             value=record.notes or "", height=140)
        c1, c2 = st.columns(2)
        save = c1.form_submit_button("💾 Save Progress")
        submit = c2.form_submit_button("✅ Submit & Complete Analysis", type="primary")
        if save:
            try:
                record.notes = notes
                log_audit(session, vendor.id, user.id, "Analysis Progress Saved",
                          "stage", None, stage_type.value)
                session.commit()
                st.session_state[err_key] = None
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                session.rollback()
                fail_rerun(err_key, f"Save failed: {exc}")
        if submit:
            if stage.status == StageStatus.PAUSED:
                fail_rerun(err_key, "This stage is paused pending an open ticket. "
                                    "It reopens automatically when the ticket is resolved.")
            elif not notes or len(notes.strip()) < 10:
                fail_rerun(err_key, "Analysis notes are required (minimum 10 characters) before submission.")
            else:
                try:
                    record.notes = notes.strip()
                    record.completed_at = datetime.utcnow()
                    record.analyst_id = record.analyst_id or user.id
                    complete_stage(session, vendor, stage_type, user)
                    session.commit()
                    st.session_state[err_key] = None
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    session.rollback()
                    fail_rerun(err_key, f"Submission failed: {exc}")

    progress_log_panel(session, vendor, stage_type, user, editable=True)
    ticket_widget(session, vendor, stage_type, user)


# ---------------------------------------------------------------------------
# Marketing queue
# ---------------------------------------------------------------------------

def page_marketing_queue(session: Session, user: User) -> None:
    st.header("Marketing Queue")
    rows = (session.query(StageInstance).join(Vendor)
            .filter(StageInstance.stage_type == StageType.MARKETING_SETUP,
                    StageInstance.status.in_([StageStatus.ACTIVE, StageStatus.PAUSED]),
                    Vendor.status == VendorStatus.ACTIVE).all())
    if not rows:
        st.info("No vendors pending marketing setup.")
        return
    vendor = vendor_selector([s.vendor for s in rows])
    if vendor is None:
        return
    stage = vendor.stage(StageType.MARKETING_SETUP)
    stage_header(vendor, stage)
    mk = vendor.marketing_setup

    err_key = f"mk_err_{vendor.id}"
    persistent_error(err_key)
    idx = LISTING_STATUS_OPTIONS.index(mk.listing_status) if mk.listing_status in LISTING_STATUS_OPTIONS else 0
    with st.form(f"mk_{vendor.id}"):
        listing = st.selectbox("Listing Status*", LISTING_STATUS_OPTIONS, index=idx)
        reasons = st.multiselect("Bottleneck Reasons (if any)", [b.value for b in MarketingBottleneck])
        expl = st.text_area("Explanation (mandatory if a bottleneck is selected)",
                            value=mk.bottleneck_explanation or "")
        c1, c2 = st.columns(2)
        save = c1.form_submit_button("💾 Save Progress")
        submit = c2.form_submit_button("✅ Complete Marketing Setup", type="primary")
        if save or submit:
            try:
                data = MarketingSetupSchema(
                    listing_status=listing,
                    bottleneck_reasons=[MarketingBottleneck(r) for r in reasons],
                    bottleneck_explanation=expl or None)
                mk.listing_status = data.listing_status
                mk.bottleneck_reasons = ",".join(b.value for b in data.bottleneck_reasons) or None
                mk.bottleneck_explanation = data.bottleneck_explanation
                if submit:
                    if stage.status == StageStatus.PAUSED:
                        raise RuntimeError("Stage is paused pending an open ticket.")
                    mk.completed_at = datetime.utcnow()
                    complete_stage(session, vendor, StageType.MARKETING_SETUP, user)
                log_audit(session, vendor.id, user.id,
                          "Marketing Completed" if submit else "Marketing Progress Saved")
                session.commit()
                st.session_state[err_key] = None
                st.rerun()
            except ValidationError as exc:
                session.rollback()
                fail_rerun(err_key, pyd_errors(exc))
            except Exception as exc:  # noqa: BLE001
                session.rollback()
                fail_rerun(err_key, str(exc))

    progress_log_panel(session, vendor, StageType.MARKETING_SETUP, user, editable=True)
    ticket_widget(session, vendor, StageType.MARKETING_SETUP, user)


# ---------------------------------------------------------------------------
# TO Release / PO Release
# ---------------------------------------------------------------------------

def _release_page(session: Session, user: User, stage_type: StageType,
                  title: str, button_label: str) -> None:
    st.header(title)
    rows = (session.query(StageInstance).join(Vendor)
            .filter(StageInstance.stage_type == stage_type,
                    StageInstance.status.in_([StageStatus.ACTIVE, StageStatus.PAUSED]),
                    Vendor.status == VendorStatus.ACTIVE).all())
    if not rows:
        st.info("No vendors in this queue.")
        return
    vendor = vendor_selector([s.vendor for s in rows])
    if vendor is None:
        return
    stage = vendor.stage(stage_type)
    stage_header(vendor, stage)

    if stage_type == StageType.PO_RELEASE:
        st.markdown("##### Pre-release checks")
        ok = True
        for s in vendor.stages:
            if s.stage_type == StageType.PO_RELEASE:
                continue
            done = s.status == StageStatus.COMPLETED
            ok = ok and done
            st.write(("✅ " if done else "❌ ") + STAGE_LABEL[s.stage_type])
        fin = vendor.finance_compliance
        fin_ok = bool(fin and fin.approved)
        st.write(("✅ " if fin_ok else "❌ ") + "Finance approval recorded")
        ok = ok and fin_ok
    else:
        ok = stage.status == StageStatus.ACTIVE

    if st.button(button_label, type="primary", disabled=not ok or stage.status == StageStatus.PAUSED):
        try:
            complete_stage(session, vendor, stage_type, user)
            log_audit(session, vendor.id, user.id, f"{stage_type.value} Released")
            session.commit()
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            st.error(str(exc))
    if stage.status == StageStatus.PAUSED:
        st.warning("This stage is paused pending an open ticket.")

    progress_log_panel(session, vendor, stage_type, user, editable=True)
    ticket_widget(session, vendor, stage_type, user)


# ---------------------------------------------------------------------------
# Finance queue
# ---------------------------------------------------------------------------

def page_finance_queue(session: Session, user: User) -> None:
    st.header("Finance Compliance Queue")
    rows = (session.query(StageInstance).join(Vendor)
            .filter(StageInstance.stage_type == StageType.FINANCE_COMPLIANCE,
                    StageInstance.status.in_([StageStatus.ACTIVE, StageStatus.PAUSED]),
                    Vendor.status == VendorStatus.ACTIVE).all())
    if not rows:
        st.info("No vendors pending finance compliance.")
        return
    vendor = vendor_selector([s.vendor for s in rows])
    if vendor is None:
        return
    stage = vendor.stage(StageType.FINANCE_COMPLIANCE)
    stage_header(vendor, stage)

    intake = vendor.vrt_intake
    fin = vendor.finance_compliance
    if intake:
        st.caption(f"Payment method on file: **{intake.payment_method.value}** — "
                   + ("Agreement + W-9 typically sufficient."
                      if intake.payment_method in (PaymentMethod.CREDIT_CARD, PaymentMethod.PAYPAL)
                      else "Full document set typically expected for ACH/Wire."))
    st.markdown('<div class="vi-note">Documents are added by VRT as they become available — '
                'nothing is hard-mandatory here. If something is missing, raise a ticket to VRT '
                'below; this stage will pause and reopen when they resolve it.</div>',
                unsafe_allow_html=True)

    st.markdown("##### Documents currently on file")
    docs = {
        "Signed Agreement": fin.signed_agreement, "Signed W-9": fin.signed_w9,
        "Legal Identity (Articles/COGS)": fin.legal_identity_doc,
        "EIN": fin.ein, "State Sales Tax ID": fin.state_sales_tax_id,
        "Trade References": fin.trade_references, "Physical Address": fin.physical_address,
        "Direct Finance Phone": fin.direct_finance_phone, "D&B Number": fin.dnb_number,
    }
    for label, val in docs.items():
        present = bool(val)
        st.write(("✅ " if present else "▫️ ") + label + (f" — {val}" if present and not isinstance(val, bool) else ""))

    err_key = f"fin_err_{vendor.id}"
    persistent_error(err_key)
    if st.button("✅ Approve Compliance & Send Onward", type="primary",
                 disabled=stage.status == StageStatus.PAUSED):
        try:
            fin.approved = True
            fin.approved_at = datetime.utcnow()
            fin.approved_by_id = user.id
            complete_stage(session, vendor, StageType.FINANCE_COMPLIANCE, user)
            log_audit(session, vendor.id, user.id, "Finance Compliance Approved")
            session.commit()
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            fail_rerun(err_key, f"Approval failed: {exc}")
    if stage.status == StageStatus.PAUSED:
        st.warning("Paused — waiting on the assigned department to resolve the open ticket.")

    progress_log_panel(session, vendor, StageType.FINANCE_COMPLIANCE, user, editable=True)
    ticket_widget(session, vendor, StageType.FINANCE_COMPLIANCE, user)


# ---------------------------------------------------------------------------
# Vendor detail
# ---------------------------------------------------------------------------

def page_vendor_detail(session: Session, user: User) -> None:
    st.header("Vendor Detail")
    vendors = session.query(Vendor).order_by(Vendor.vendor_name).all()
    if not vendors:
        st.info("No vendors yet.")
        return
    vendor = vendor_selector(vendors)
    if vendor is None:
        return

    c = st.columns(4)
    c[0].metric("Status", vendor.status.value)
    c[1].metric("Channels", ", ".join(vendor.channel_list()) or "—")
    c[2].metric("Created", vendor.created_at.strftime("%Y-%m-%d"))
    open_count = sum(1 for t in vendor.tickets if t.status != TicketStatus.RESOLVED and t.visible_to(user))
    c[3].metric("Open Tickets (visible to you)", open_count)

    st.subheader("Pipeline & Stage Timings")
    timeline_rows = []
    for s in vendor.stages:
        catalog = vendor.vrt_intake.catalog_size if vendor.vrt_intake else None
        due = stage_sla_due(s, catalog)
        timeline_rows.append({
            "Stage": STAGE_LABEL[s.stage_type], "Status": s.status.value,
            "Entered (UTC)": s.entered_at.strftime("%Y-%m-%d %H:%M") if s.entered_at else "—",
            "Completed (UTC)": s.completed_at.strftime("%Y-%m-%d %H:%M") if s.completed_at else "—",
            "Duration (h)": s.duration_hours() if s.duration_hours() is not None else "—",
            "SLA": get_sla_status(due).upper() if s.status in (StageStatus.ACTIVE, StageStatus.PAUSED) else "—",
        })
    df = pd.DataFrame(timeline_rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button("⬇ Download Timeline (CSV)", csv_buf.getvalue(),
                       file_name=f"{vendor.vendor_name.replace(' ', '_')}_timeline.csv",
                       mime="text/csv")

    gantt_rows = [
        {"Stage": STAGE_LABEL[s.stage_type], "Start": s.entered_at,
         "Finish": s.completed_at or datetime.utcnow()}
        for s in vendor.stages if s.entered_at is not None
    ]
    if gantt_rows:
        fig = px.timeline(pd.DataFrame(gantt_rows), x_start="Start", x_end="Finish",
                          y="Stage", color="Stage", color_discrete_sequence=PLOTLY_BLUES)
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=320, showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    if user.can_act_on_dept(Dept.VRT):
        st.subheader("Compliance Documents (VRT editable)")
        fin = vendor.finance_compliance
        if fin:
            err_key = f"docs_err_{vendor.id}"
            persistent_error(err_key)
            with st.form(f"docs_{vendor.id}"):
                agreement = st.checkbox("Signed Agreement on file", value=fin.signed_agreement)
                w9 = st.checkbox("Signed W-9 on file", value=fin.signed_w9)
                legal = st.checkbox("Legal Identity docs on file", value=fin.legal_identity_doc)
                ein = st.text_input("EIN", value=fin.ein or "")
                tax = st.text_input("State Sales Tax ID", value=fin.state_sales_tax_id or "")
                refs = st.text_area("Trade References (one per line)", value=fin.trade_references or "")
                addr = st.text_input("Physical Address (no PO Boxes)", value=fin.physical_address or "")
                phone = st.text_input("Direct Finance Phone", value=fin.direct_finance_phone or "")
                dnb = st.text_input("D&B Number", value=fin.dnb_number or "")
                if st.form_submit_button("💾 Save Documents"):
                    try:
                        data = FinanceDocsSchema(
                            ein=ein or None, state_sales_tax_id=tax or None,
                            trade_references=refs or None, physical_address=addr or None,
                            direct_finance_phone=phone or None, dnb_number=dnb or None)
                        fin.signed_agreement, fin.signed_w9, fin.legal_identity_doc = agreement, w9, legal
                        fin.ein, fin.state_sales_tax_id = data.ein, data.state_sales_tax_id
                        fin.trade_references, fin.physical_address = data.trade_references, data.physical_address
                        fin.direct_finance_phone, fin.dnb_number = data.direct_finance_phone, data.dnb_number
                        log_audit(session, vendor.id, user.id, "Compliance Documents Updated")
                        session.commit()
                        st.session_state[err_key] = None
                        st.rerun()
                    except ValidationError as exc:
                        session.rollback()
                        fail_rerun(err_key, pyd_errors(exc))
                    except Exception as exc:  # noqa: BLE001
                        session.rollback()
                        fail_rerun(err_key, str(exc))

    st.subheader("Tickets (visible to you)")
    visible = [t for t in vendor.tickets if t.visible_to(user)]
    if visible:
        st.dataframe(pd.DataFrame([
            {"ID": t.id, "Stage": STAGE_LABEL.get(t.stage_type, "—") if t.stage_type else "—",
             "Assigned To": t.assigned_dept.value, "Tier": t.tier, "Status": t.status.value,
             "Reason": t.reason[:80]}
            for t in visible]), use_container_width=True, hide_index=True)
    else:
        st.caption("No tickets you can view on this vendor.")

    st.subheader("Audit Log (immutable)")
    logs = sorted(vendor.audit_logs, key=lambda a: a.timestamp)
    if logs:
        st.dataframe(pd.DataFrame([
            {"Timestamp": a.timestamp, "User": a.user.full_name if a.user else "System",
             "Action": a.action, "Field": a.field_name,
             "Previous": a.previous_value, "New": a.new_value}
            for a in logs]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tickets page
# ---------------------------------------------------------------------------

def page_tickets(session: Session, user: User) -> None:
    st.header("Tickets & Escalations")
    status_filter = st.multiselect("Status", [s.value for s in TicketStatus],
                                   default=[TicketStatus.OPEN.value, TicketStatus.IN_PROGRESS.value])
    query = session.query(Ticket)
    if status_filter:
        query = query.filter(Ticket.status.in_([TicketStatus(s) for s in status_filter]))
    tickets = [t for t in query.order_by(Ticket.tier.desc(), Ticket.created_at.asc()).all()
               if t.visible_to(user)]
    if not tickets:
        st.info("No tickets visible to you match the filters.")
        return

    for t in tickets:
        with st.container(border=True):
            head = st.columns([3, 1, 1])
            head[0].markdown(
                f"**#{t.id} · {t.vendor.vendor_name}** · "
                f"{STAGE_LABEL.get(t.stage_type, 'General') if t.stage_type else 'General'}")
            tier_cls = "vi-red" if t.tier >= 3 else ("vi-yellow" if t.tier == 2 else "vi-blue")
            head[1].markdown(f'<span class="vi-chip {tier_cls}">TIER {t.tier}</span>',
                             unsafe_allow_html=True)
            head[2].markdown(
                f'<span class="vi-chip {"vi-green" if t.status == TicketStatus.RESOLVED else "vi-red"}">'
                f'{t.status.value.upper()}</span>', unsafe_allow_html=True)
            st.write(t.reason)
            assignee = t.assigned_user.full_name if t.assigned_user else "whole department"
            raiser = t.raised_by.full_name if t.raised_by else "System (auto)"
            st.caption(f"Raised by {raiser} on {t.created_at.strftime('%Y-%m-%d %H:%M UTC')} · "
                       f"Assigned to {t.assigned_dept.value} ({assignee})"
                       + (" · blocks its stage" if t.blocks_stage else "")
                       + (" · ⏸ escalation paused" if t.escalation_paused else ""))
            if t.status != TicketStatus.RESOLVED:
                cols = st.columns([2, 1])
                can_resolve = user.is_unrestricted or user.can_act_on_dept(t.assigned_dept) \
                    or t.raised_by_id == user.id or t.assigned_user_id == user.id
                if can_resolve:
                    with cols[0].form(f"res_{t.id}"):
                        notes = st.text_input("Resolution notes", key=f"rn_{t.id}")
                        if st.form_submit_button("Mark Resolved"):
                            try:
                                resolve_ticket(session, t, user, notes)
                                session.commit()
                                st.rerun()
                            except Exception as exc:  # noqa: BLE001
                                session.rollback()
                                st.error(str(exc))
                if user.role_level in ESCALATION_CONTROL_LEVELS:
                    label = "▶ Resume Escalation" if t.escalation_paused else "⏸ Pause Escalation"
                    if cols[1].button(label, key=f"esc_{t.id}"):
                        try:
                            t.escalation_paused = not t.escalation_paused
                            log_audit(session, t.vendor_id, user.id,
                                      "Escalation Paused" if t.escalation_paused else "Escalation Resumed",
                                      "ticket_id", None, t.id)
                            session.commit()
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            session.rollback()
                            st.error(str(exc))


# ---------------------------------------------------------------------------
# App shell
# ---------------------------------------------------------------------------

PAGE_RENDERERS = {
    "Dashboard": page_dashboard,
    "VRT Queue": page_vrt_queue,
    "Marketing Queue": page_marketing_queue,
    "Finance Queue": page_finance_queue,
    "Vendor Detail": page_vendor_detail,
    "Tickets & Escalations": page_tickets,
}

ANALYSIS_PAGES = {
    "Amazon Queue": (StageType.AMAZON_ANALYSIS, "Amazon BulkBuy Analysis Queue"),
    "Walmart Queue": (StageType.WALMART_ANALYSIS, "Walmart BulkBuy Analysis Queue"),
    "International Queue": (StageType.INTERNATIONAL_ANALYSIS, "International BulkBuy Analysis Queue"),
    "Omnichannel Queue": (StageType.OMNICHANNEL_ANALYSIS, "Omnichannel Analysis Queue"),
}


def main() -> None:
    st.set_page_config(page_title="Vi · Vendor Onboarding", layout="wide", page_icon="📦")
    init_db()
    st.markdown(BRAND_CSS, unsafe_allow_html=True)

    session = get_session()
    try:
        user = None
        if st.session_state.get("auth_user_id"):
            user = session.get(User, st.session_state["auth_user_id"])
        if user is None or not user.active:
            login_page(session)
            return

        try:
            run_escalation_scan(session)
            auto_generate_sla_tickets(session)
        except Exception as exc:  # noqa: BLE001
            st.sidebar.warning(f"Escalation engine error: {exc}")

        page = sidebar(session, user)
        escalation_banner(session, user)

        if page in ANALYSIS_PAGES:
            stage_type, title = ANALYSIS_PAGES[page]
            page_analysis_queue(session, user, stage_type, title)
        elif page == "TO Release":
            _release_page(session, user, StageType.TO_RELEASE,
                          "TO Release — Tentative Order", "🟦 Release Tentative Order")
        elif page == "PO Release":
            _release_page(session, user, StageType.PO_RELEASE,
                          "PO Release — Final Purchase Order", "🟩 Release Purchase Order")
        else:
            PAGE_RENDERERS[page](session, user)
    finally:
        session.close()


if __name__ == "__main__":
    main()
