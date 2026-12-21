"""Review queue (home): complaints waiting for a person, risk-flagged first, then by due date."""
import pandas as pd
import streamlit as st

import ui

st.title("Review queue")
ui.show_flash()

api = ui.client()
stats = ui.call(api.stats)
queue = ui.call(api.queue)

overdue = stats["overdue"]
st.markdown(
    f"**{ui.plural(stats['pending_review'], 'complaint')} waiting for review** · "
    + (f":red[**{overdue} overdue**]" if overdue else "none overdue")
    + f" · {stats['auto_route_share']:.0%} of all complaints auto-routed"
)

if not queue:
    st.info("No complaints waiting for review. Complaints that need a person will appear here as they arrive.")
    st.page_link(ui.ROUTE_PAGE, label="Route a complaint")
    st.stop()

RISK_OPTIONS = ["All complaints", "Any risk flag", *ui.FLAG_LABELS.values(), "No risk flag"]
c1, c2, c3 = st.columns([1, 2, 1], vertical_alignment="bottom")
risk = c1.selectbox("Risk flag", RISK_OPTIONS)
products = c2.multiselect("Product", sorted({q["product"] for q in queue}), placeholder="All products")
overdue_only = c3.toggle("Overdue only")


def keep(q: dict) -> bool:
    flags = [ui.flag_label(f) for f in q["risk_flags"]]
    if risk == "Any risk flag" and not flags:
        return False
    if risk == "No risk flag" and flags:
        return False
    if risk in ui.FLAG_LABELS.values() and risk not in flags:
        return False
    if products and q["product"] not in products:
        return False
    return not (overdue_only and (q["days_left"] is None or q["days_left"] >= 0))


rows = [q for q in queue if keep(q)]  # the API already sorts: risk-flagged first, then earliest due date
if not rows:
    st.info("No complaints match these filters. Clear a filter to see more.")
    st.stop()


table = pd.DataFrame({
    "Complaint": [q["complaint_id"] for q in rows],
    "Due": [f"{ui.due_text(q['days_left'])} · {ui.short_date(q['due_date'])}" for q in rows],
    "Risk flags": [ui.flags_text(q["risk_flags"]) for q in rows],
    "Predicted product": [q["product"] for q in rows],
    "Confidence": [q["confidence"] for q in rows],
    "Why it's here": [ui.upper_first("; ".join(ui.reason_text(r) for r in q["reasons"])) for q in rows],
})

st.caption(f"Showing {len(rows)} of {len(queue)}. Select a row to open it.")
event = st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    on_select="rerun",
    selection_mode="single-row",
    key="queue_table",
    height=min(36 * len(rows) + 40, 680),
    column_config={
        "Complaint": st.column_config.TextColumn(width=90),
        "Due": st.column_config.TextColumn(width=190, help="Response due 15 days after the complaint is received"),
        "Risk flags": st.column_config.TextColumn(width=190, help="Risk-flagged complaints are listed first"),
        "Predicted product": st.column_config.TextColumn(width="medium"),
        "Confidence": st.column_config.NumberColumn(format="%.2f", width=95,
                                                    help="Model confidence; below 0.60 goes to review"),
        "Why it's here": st.column_config.TextColumn(width="large"),
    },
)
selected = event.selection.rows if event and event.selection else []
if selected:
    ui.open_decision(rows[selected[0]]["id"])
