"""Decision details: read the complaint, confirm or correct the product, see the audit history."""
import streamlit as st

import ui

decision_id = st.session_state.get("decision_id")
if decision_id is None:
    st.title("Decision details")
    st.info("Pick a complaint from the review queue to see its details.")
    st.page_link(ui.QUEUE_PAGE, label="Go to the review queue")
    st.stop()

api = ui.client()
d = ui.call(api.decision, decision_id)

st.title(f"Complaint {d['complaint_id']}")
received = f"Received {ui.short_date(d['date_received'])}" if d.get("date_received") else "Date received not given"
st.caption(f"{ui.STATUS_LABELS.get(d['status'], d['status'])} · {received} · decision #{d['id']}")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Complaint", anchor=False)
    with st.container(border=True):
        st.write(d.get("text") or "_The complaint text was not stored for this decision._")

with right:
    st.subheader("Model decision", anchor=False)
    st.markdown(f"**Predicted product**  \n{d['product']}")
    st.markdown(f"**Confidence**  \n{d['confidence']:.2f}")
    st.markdown(f"**Risk flags**  \n{ui.flags_text(d['risk_flags'])}")
    st.markdown(f"**Routing**  \n{ui.decision_summary(d)}")
    due = ui.due_text(d["days_left"])
    due_line = f":red[**{due}**]" if (d["days_left"] or 0) < 0 else due
    st.markdown(f"**Response due**  \n{ui.short_date(d['due_date'])} · {due_line}")

st.divider()
if d["status"] == "pending_review":
    st.subheader("Review", anchor=False)
    products = ui.call(api.products)
    with st.form("review_form", border=False):
        c1, c2 = st.columns([1, 2])
        reviewer = c1.text_input("Your name", value=st.session_state.get("reviewer_name", ""), key="reviewer")
        product = c2.selectbox("Product", products,
                               index=products.index(d["product"]) if d["product"] in products else 0, key="product")
        note = st.text_area("Note (optional)", key="note", height=80)
        b1, b2, _ = st.columns([1, 1, 3])
        confirm = b1.form_submit_button("Confirm product", type="primary", width="stretch")
        correct = b2.form_submit_button("Correct product", width="stretch")

    if confirm or correct:
        if not reviewer.strip():
            st.error("Enter your name so the review is attributed to you.")
        elif correct and product == d["product"]:
            st.error("Choose a different product in the list to correct it, or use Confirm product.")
        else:
            final = d["product"] if confirm else product
            ui.call(api.review, d["id"], reviewer.strip(), final, note.strip() or None)
            st.session_state["reviewer_name"] = reviewer.strip()
            st.session_state.pop("decision_id", None)
            verb = "confirmed as" if final == d["product"] else "corrected to"
            ui.flash(f"Review saved. Complaint {d['complaint_id']} {verb} {final}.")
            st.switch_page(ui.QUEUE_PAGE)
elif d["status"] == "reviewed":
    st.success(f"Reviewed by {d.get('reviewer') or 'unknown'} on {ui.short_date(d.get('reviewed_at'))}: "
               f"{ui.review_outcome(d)}.")
else:
    st.info(f"Auto-routed to {d['product']}. No review needed.")

st.subheader("History", anchor=False)
events = [(d["created_at"], f"Routed by {d['model']}: {ui.lower_first(ui.decision_summary(d))}. "
                            f"Predicted {d['product']} ({d['confidence']:.2f}).")]
for r in d["reviews"]:
    outcome = "confirmed the product" if r["final_product"] == d["product"] else f"changed the product to {r['final_product']}"
    events.append((r["reviewed_at"], f"Reviewed by {r['reviewer']}: {outcome}." + (f" Note: {r['note']}" if r["note"] else "")))
for when, what in events:
    st.markdown(f"`{when[:16].replace('T', ' ')} UTC` &nbsp; {what}")
