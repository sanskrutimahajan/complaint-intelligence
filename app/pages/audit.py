"""Audit log: every decision and review, filterable, downloadable, with a corrections summary."""
import pandas as pd
import streamlit as st

import ui

LIMIT = 500

st.title("Audit log")
api = ui.client()
rows = ui.call(api.audit, LIMIT)
stats = ui.call(api.stats)

if not rows:
    st.info("Nothing logged yet. Route a complaint, or load demo data with `make seed`.")
    st.page_link(ui.ROUTE_PAGE, label="Route a complaint")
    st.stop()

c1, c2, c3 = st.columns([1, 1, 2])
action = c1.selectbox("Action", ["All", *ui.ACTION_LABELS.values()])
status = c2.selectbox("Status", ["All", *ui.STATUS_LABELS.values()])
products = c3.multiselect("Predicted product", sorted({r["product"] for r in rows}), placeholder="All products")

shown = [r for r in rows
         if (action == "All" or ui.ACTION_LABELS[r["action"]] == action)
         and (status == "All" or ui.STATUS_LABELS[r["status"]] == status)
         and (not products or r["product"] in products)]

table = pd.DataFrame({
    "Decision": [r["id"] for r in shown],
    "Complaint": [r["complaint_id"] for r in shown],
    "Logged (UTC)": [r["created_at"][:16].replace("T", " ") for r in shown],
    "Predicted product": [r["product"] for r in shown],
    "Confidence": [r["confidence"] for r in shown],
    "Risk flags": [ui.flags_text(r["risk_flags"]) for r in shown],
    "Action": [ui.ACTION_LABELS[r["action"]] for r in shown],
    "Status": [ui.STATUS_LABELS[r["status"]] for r in shown],
    "Reviewer": [r.get("reviewer") or "" for r in shown],
    "Final product": [r.get("final_product") or "" for r in shown],
    "Model corrected": [{True: "Yes", False: "No"}.get(r.get("corrected"), "") for r in shown],
    "Model": [r["model"] for r in shown],
})

st.caption(f"{len(shown)} of the latest {len(rows)} decisions"
           + (f" (the log keeps every decision; this view shows the latest {LIMIT})" if len(rows) == LIMIT else ""))
st.dataframe(table, hide_index=True, width="stretch",
             column_config={"Confidence": st.column_config.NumberColumn(format="%.2f")})
st.download_button("Download CSV", table.to_csv(index=False).encode(), "audit_log.csv", "text/csv",
                   disabled=table.empty)

st.subheader("Corrections", anchor=False)
corr = stats["corrections_by_product"]
if not corr:
    st.info("No reviews yet. Corrections appear here once reviewers confirm or change products.")
else:
    reviewed = sum(c["reviewed"] for c in corr)
    corrected = sum(c["corrected"] for c in corr)
    st.markdown(f"Reviewers changed the model's product in **{corrected} of {reviewed}** reviews "
                f"({corrected / reviewed:.0%}). By the product the model predicted:")
    st.dataframe(
        pd.DataFrame({
            "Predicted product": [c["product"] for c in corr],
            "Reviewed": [c["reviewed"] for c in corr],
            "Changed by reviewer": [c["corrected"] for c in corr],
            "Correction rate": [100 * c["correction_rate"] for c in corr],
        }),
        hide_index=True, width="stretch",
        column_config={"Correction rate": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)},
    )
