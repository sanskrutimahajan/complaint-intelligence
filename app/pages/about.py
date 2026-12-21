"""About this model: what the service runs, how it compares, and the routing rules."""
import pandas as pd
import streamlit as st

import ui

st.title("About this model")
m = ui.call(ui.client().model)
rules = m["routing_rules"]

st.subheader("In use", anchor=False)
f1 = f"{m['test_macro_f1']:.3f}" if m.get("test_macro_f1") is not None else "not recorded"
acc = f" · accuracy {m['test_accuracy']:.1%}" if m.get("test_accuracy") is not None else ""
st.markdown(f"**{m['name']}** · version `{m['version']}` · trained {ui.short_date(m['trained_at'])}  \n"
            f"Test-set macro-F1 {f1}{acc} (newest complaints, never used for training or tuning)")

st.subheader("Routing rules", anchor=False)
targets = ", ".join(f"{ui.flag_label(k)} {v:.0%}" for k, v in rules["target_recall"].items())
st.markdown(
    f"- **Auto-route** only when the model's confidence is at least **{rules['min_confidence']:.2f}** "
    "and no risk flag fires. Everything else goes to the review queue.\n"
    f"- **Risk flags** are tuned to catch a set share of true cases (recall): {targets}. "
    "In production the bank's own records would set these, with the text model as a fallback.\n"
    f"- **Response due** {rules['response_days']} days after the complaint is received, in line with the CFPB's "
    "expectation for a first response."
)

st.subheader("Model comparison", anchor=False)
cmp = m.get("comparison")
if not cmp:
    st.info("No comparison yet. Run `make compare` on the API machine to fill this table.")
else:
    rows = cmp["rows"]

    def fmt(v, f):
        return "" if v is None else format(v, f)

    st.dataframe(
        pd.DataFrame({
            "Model": [r["name"] for r in rows],
            "Macro-F1": [fmt(r["macro_f1"], ".3f") or "Pending" for r in rows],
            "95% range": [f"{r['f1_ci'][0]:.3f}–{r['f1_ci'][1]:.3f}" if r.get("f1_ci") else "" for r in rows],
            "Accuracy": [fmt(r["accuracy"], ".1%") for r in rows],
            "p95 latency": [f"{r['p95_ms']:.1f} ms" if r.get("p95_ms") is not None else "" for r in rows],
            "Measured on": [r.get("measured_on") or "" for r in rows],
            "Within budget": ["" if r["status"] != "done" else "Yes" if r["eligible"] else f"No: {r['why_not']}"
                              for r in rows],
        }),
        hide_index=True, width="stretch",
    )
    b = cmp["budget"]
    pick = next((r["name"] for r in rows if r["key"] == cmp["decision"].get("model")), "none yet")
    st.markdown(f"**Chosen for production:** {pick}. {ui.upper_first(cmp['decision']['reason'])}.")
    st.caption(f"Scored on the same 2,000 test complaints. Budget: p95 latency {b['max_p95_ms']:.0f} ms, "
               f"${b['max_cost_per_1k_usd']:.2f} per 1,000 complaints at paid prices, at most "
               f"{b['max_unparseable_rate']:.0%} unparseable answers. Models over budget are excluded for speed or "
               "cost on the hardware shown, not for quality.")

st.markdown(f"Every design choice is written up with its alternatives in the [decision records]({ui.ADR_URL}).")
