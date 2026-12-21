"""Route a complaint: paste one in and see what the service decides, and why."""
import json
import uuid
from pathlib import Path

import streamlit as st

import ui

EXAMPLES = json.loads((Path(__file__).resolve().parents[1] / "examples.json").read_text())

st.title("Route a complaint")
st.caption("Paste a complaint to see where the service sends it. It goes through the same API as live traffic, "
           "so it is logged and, if it needs review, joins the queue.")


def use_example(example: dict) -> None:
    st.session_state["route_text"] = example["text"]
    st.session_state["route_id"] = ""
    st.session_state.pop("route_result", None)


st.markdown("**Try an example from the test set**")
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    col.button(ex["label"], on_click=use_example, args=(ex,), width="stretch", key=f"example_{ex['kind']}",
               help=ex["hint"])

with st.form("route_form"):
    text = st.text_area("Complaint text", key="route_text", height=220,
                        placeholder="Paste the consumer's complaint here (at least 20 characters).")
    c1, c2 = st.columns([2, 1])
    complaint_id = c1.text_input("Complaint ID (optional)", key="route_id", placeholder="Leave blank to generate one")
    received = c2.date_input("Date received (optional)", value=None, key="route_date", format="YYYY-MM-DD",
                             help="Sets the 15-day due date. Leave blank to use today.")
    submitted = st.form_submit_button("Route complaint", type="primary")

if submitted:
    if len(text.strip()) < 20:
        st.error("The complaint needs at least 20 characters of text.")
    else:
        cid = complaint_id.strip() or f"DESK-{uuid.uuid4().hex[:8].upper()}"
        st.session_state["route_result"] = ui.call(ui.client().route, cid, text.strip(), received)

result = st.session_state.get("route_result")
if result:
    st.divider()
    if result.get("duplicate"):
        st.info(f"Complaint {result['complaint_id']} was already routed. Showing its existing decision.")
    if result["action"] == "auto_route":
        st.success(f"Auto-routed to **{result['product']}**.")
    else:
        st.warning(f"{ui.decision_summary(result)}.")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"**Predicted product**  \n{result['product']}")
    c2.markdown(f"**Confidence**  \n{result['confidence']:.2f}")
    c3.markdown(f"**Risk flags**  \n{ui.flags_text(result['risk_flags'])}")
    c4.markdown(f"**Response due**  \n{ui.short_date(result['due_date'])}")
    if st.button("Open decision details"):
        ui.open_decision(result["decision_id"])
