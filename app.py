"""Interactive visual-analytics workspace (Step 12).  Run:  streamlit run app.py
Needs results/artifacts_seed0.joblib (created by run_pipeline.py)."""
import json, time, os, joblib, numpy as np, pandas as pd, streamlit as st, plotly.graph_objects as go
from plotly.subplots import make_subplots
from telecom_rca import explainer as ex
from telecom_rca.config import KPIS, W

st.set_page_config(page_title="Telecom incident diagnosis workspace", layout="wide")
ART = os.environ.get("RCA_ARTIFACTS", "results/artifacts_seed0.joblib"); AUDIT = "results/audit_log.jsonl"


@st.cache_resource
def load(): A = joblib.load(ART); return A["models"]["Proposed (full)"], A["topos"], A["test"]
model, topos, test = load(); T = {t.tid: t for t in topos}

@st.cache_data
def predict_all():
    out = {}
    for w in test: p = model.predict(w); out[w.wid] = (int(p["top"]), bool(p["abstain"]), float(p["conf"]), bool(p["detected"]))
    return out
P = predict_all()

def status(w):
    top, ab, conf, det = P[w.wid]
    if not w.is_incident: return "normal window" + (" (false alarm)" if det else "")
    return "abstained" if ab else ("correct" if top == w.root else "wrong (confident)")

with st.sidebar:
    st.header("Incident selector")
    kind = st.selectbox("Show", ["all incidents", "correct", "abstained", "wrong (confident)", "normal window", "normal window (false alarm)"])
    topo_f = st.selectbox("Split", ["all", "test_chrono", "test_topo"]); backend = st.selectbox("Explanation backend", ["template", "ollama", "anthropic"], help="LLM only receives the structured evidence packet; output is verified.")
    reveal = st.checkbox("Reveal simulator ground truth", False)
    pool = [w for w in test if (kind == "all incidents" and w.is_incident or kind != "all incidents" and status(w) == kind) and (topo_f == "all" or w.split == topo_f)]
    st.caption(f"{len(pool)} windows match")
    w = st.selectbox("Window", pool, format_func=lambda w: f"#{w.wid} | topo {w.tid} | {w.split} | {status(w)}") if pool else None
if w is None: st.warning("No windows match."); st.stop()

topo = T[w.tid]; p = model.predict(w); ev = ex.build_evidence(topo, w, p, model.fx); wf = model.fx.featurize(w)
st.title("Explainable & causal incident diagnosis")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Detection prob.", f"{p['det_prob']:.2f}", "ALERT" if p["detected"] else "no alert"); c2.metric("Top-1 candidate", f"{topo.names[p['top']]}", f"conf {p['conf']:.2f}")
c3.metric("Decision", "ESCALATE (abstain)" if p["abstain"] else "Auto-diagnose", f"tau={model.tau:.2f}, margin {p['margin']:.2f}"); c4.metric("Predicted fault type", p["fault"].replace("_", " "))

left, right = st.columns([1.05, 1])
with left:   # (a) synchronized KPI + alarm timeline
    st.subheader("(a) Synchronized KPI & alarm timeline")
    cand = [int(n) for n in np.argsort(-p["probs"])[:3]]; nodes = st.multiselect("Nodes", range(topo.n), default=cand, format_func=lambda n: topo.names[n])
    fig = make_subplots(rows=len(KPIS), cols=1, shared_xaxes=True, vertical_spacing=.03, subplot_titles=[f"{k} (z-score vs. pre-window baseline)" for k in KPIS])
    for n in nodes:
        for k in range(len(KPIS)): fig.add_trace(go.Scatter(y=wf.z[n, k], mode="lines", name=topo.names[n], legendgroup=str(n), showlegend=(k == 0)), row=k + 1, col=1)
        for nn, t, txt in w.logs:
            if nn == n: fig.add_vline(x=t, line_dash="dot", line_color="gray", opacity=.5); fig.add_annotation(x=t, y=1, yref="y domain", text="!", showarrow=False, hovertext=f"{topo.names[nn]} t={t}: {txt}", row=1, col=1)
    fig.update_layout(height=560, margin=dict(t=30, b=10)); st.plotly_chart(fig, width="stretch")
with right:  # (b) topology: observed edges vs inferred causal edges
    st.subheader("(b) Topology: observed vs inferred causal paths")
    xs = [topo.pos[i][0] for i in range(topo.n)]; ys = [topo.pos[i][1] for i in range(topo.n)]; fig = go.Figure()
    for u, v in zip(*np.where(np.triu(topo.adj))): fig.add_trace(go.Scatter(x=[xs[u], xs[v]], y=[ys[u], ys[v]], mode="lines", line=dict(color="#bbb", width=2), hoverinfo="skip", showlegend=False))
    thr = st.slider("Causal edge threshold", .1, .95, .5)
    for u, v in zip(*np.where(p["Wc"] > thr)):
        fig.add_annotation(x=xs[v], y=ys[v], ax=xs[u], ay=ys[u], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2.5, arrowcolor="crimson", opacity=.9)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=[n[1:] for n in topo.names], marker=dict(size=26, color=p["anomaly"], colorscale="YlOrRd", cmin=0, cmax=1, line=dict(width=2, color=["royalblue" if i == p["top"] else "black" for i in range(topo.n)]),
        colorbar=dict(title="anomaly")), hovertext=[f"{topo.names[i]}<br>root prob {p['probs'][i]:.2f}<br>anomaly {p['anomaly'][i]:.2f}" for i in range(topo.n)], showlegend=False))
    if reveal and w.is_incident: fig.add_trace(go.Scatter(x=[xs[w.root]], y=[ys[w.root]], mode="markers", marker=dict(size=44, symbol="circle-open", line=dict(color="green", width=3)), name="true root"))
    fig.update_layout(height=520, xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(t=10, b=10)); st.plotly_chart(fig, width="stretch")
    st.caption("Grey = observed physical links | red arrows = inferred (hypothesised) causal dependencies, restricted to the topology | blue ring = model top-1.")

st.subheader("(c) Confidence, counter-evidence, abstention")
a, b = st.columns([1, 1.3])
with a:
    rank = pd.DataFrame({"node": topo.names, "root prob.": p["probs"].round(3), "anomaly": p["anomaly"].round(2)}).sort_values("root prob.", ascending=False).head(6); st.dataframe(rank, hide_index=True)
with b:
    st.progress(min(1., p["conf"]), text=f"Calibrated confidence {p['conf']:.2f} (abstain below {model.tau:.2f} or margin < 0.05)")
    st.markdown("**Counter-evidence**" + ("" if ev["counter_evidence"] else ": none found")); [st.markdown(f"- {c}") for c in ev["counter_evidence"]]
    if p["abstain"]: st.error("Evidence weak/contradictory -> escalate to an engineer.")

st.subheader("(d) Evidence-linked explanation + audit trail")
text, audit = ex.grounded_explain(ev, backend); st.info(text)
if audit["llm_rejected"]: st.warning(f"LLM output failed grounding verification ({audit['verifier']}); deterministic template shown.")
with st.expander("Audit trail: evidence packet sent to the explainer"): st.json(ev); st.json(audit)
if reveal and w.is_incident: st.success(f"Ground truth: root {topo.names[w.root]}, fault {w.fault}, affected {[topo.names[i] for i in np.flatnonzero(w.affected)]}")
fb = st.radio("Operator feedback", ["-", "diagnosis useful", "wrong node", "explanation unsupported"], horizontal=True)
if fb != "-" and st.button("Submit feedback"):
    os.makedirs("results", exist_ok=True); open(AUDIT, "a").write(json.dumps(dict(ts=time.time(), window=w.wid, top=topo.names[p["top"]], conf=p["conf"], abstain=p["abstain"], evidence_sha=audit["evidence_sha256"], feedback=fb)) + "\n"); st.success("Logged.")
