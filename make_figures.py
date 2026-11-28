"""Publication-ready figures (300 dpi) from results/. Usage: python make_figures.py --out results"""
import argparse, os, joblib, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, networkx as nx
from sklearn.metrics import confusion_matrix
from telecom_rca.config import FAULTS, KPIS, W
from telecom_rca import explainer as ex
from telecom_rca.evaluate import risk_coverage
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15); DPI = 300
BASE_ORDER = ["B-a1 Rule/threshold", "B-a2 Random Forest", "B-b Temporal-only", "B-c Graph, no causal", "Proposed (full)"]
ABL = ["B-c Graph, no causal", "Abl: no topology constr.", "Abl: no log semantics", "Abl: log IDs (no semantics)", "Abl: no calibration"]
LAB = {"B-a1 Rule/threshold": "Rule", "B-a2 Random Forest": "RF", "B-b Temporal-only": "Temporal-only", "B-c Graph, no causal": "Graph (no causal)\n= ablation: no causal",
       "Proposed (full)": "Proposed", "Abl: no topology constr.": "No topology\nconstraint", "Abl: no log semantics": "No log\nsemantics", "Abl: log IDs (no semantics)": "Log IDs only", "Abl: no calibration": "No calibration"}


def savefig(fig, out, name): fig.savefig(f"{out}/{name}.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)


def fig_baselines(m, out):
    mets = ["F1", "PR_AUC", "Top1", "Top3", "MRR"]; fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, t in zip(axs, ["test_chrono", "test_topo"]):
        d = m[m.test == t]; g = d.groupby("model")[mets].agg(["mean", "std"]); w = .16
        for i, b in enumerate(BASE_ORDER):
            ax.bar(np.arange(5) + (i - 2) * w, [g.loc[b, (k, "mean")] for k in mets], w, yerr=[g.loc[b, (k, "std")] for k in mets], capsize=2, label=b.split(" ", 1)[1] if b.startswith("B-") else b)
        ax.set_xticks(range(5)); ax.set_xticklabels(["F1", "PR-AUC", "Top-1", "Top-3", "MRR"]); ax.set_title({"test_chrono": "Chronological test (seen topologies)", "test_topo": "Topology-disjoint test (unseen topologies)"}[t]); ax.set_ylim(0, 1.05)
    axs[0].set_ylabel("score (mean +/- sd over seeds)"); axs[1].legend(loc="lower right", fontsize=8); savefig(fig, out, "fig1_baseline_comparison")


def fig_ablation(m, out):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (k, lab) in zip(axs, [("Top1", "Delta Top-1 (pp)"), ("MRR", "Delta MRR (x100)"), ("F1", "Delta detection F1 (pp)")]):
        rows = []
        for t in ["test_chrono", "test_topo"]:
            d = m[m.test == t].pivot(index="seed", columns="model", values=k)
            for a in ABL: rows.append(dict(test=t, abl=LAB[a], delta=((d[a] - d["Proposed (full)"]) * 100).mean(), sd=((d[a] - d["Proposed (full)"]) * 100).std()))
        r = pd.DataFrame(rows); sns.barplot(data=r, y="abl", x="delta", hue="test", ax=ax, palette="Set2"); ax.axvline(0, c="k", lw=.8); ax.set_xlabel(lab); ax.set_ylabel("")
        if ax is not axs[0]: ax.set_yticklabels([])
        if ax is not axs[2]: ax.get_legend().remove()
    fig.suptitle("Ablation: change relative to the full proposed model (negative = component helps)", y=1.02); savefig(fig, out, "fig2_ablation_drops")


def fig_confusion(pw, out):
    d = pw[(pw.model == "Proposed (full)") & pw.is_inc]; fig, ax = plt.subplots(figsize=(5.6, 4.6))
    cm = confusion_matrix(d.fault_true, d.fault_pred, labels=FAULTS, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=[f.replace("_", "\n") for f in FAULTS], yticklabels=[f.replace("_", " ") for f in FAULTS], ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("predicted fault type (at top-1 node)"); ax.set_ylabel("true fault type"); ax.set_title("Fault-type confusion (row-normalised, seed 0, all test)"); savefig(fig, out, "fig3_confusion_matrix")


def fig_calibration(pw, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, c in [("Proposed (full)", "C0"), ("Abl: no calibration", "C3")]:
        d = pw[(pw.model == name) & pw.is_inc]; ok = (d["rank"] == 1).astype(float).values; bins = np.linspace(0, 1, 9); idx = np.digitize(d.conf.values, bins) - 1
        xs, ys = zip(*[(d.conf.values[idx == b].mean(), ok[idx == b].mean()) for b in range(8) if (idx == b).sum() >= 8])
        axs[0].plot(xs, ys, "o-", c=c, label=name)
        cov, acc = risk_coverage(d); axs[1].plot(cov, acc, c=c, label=name)
    axs[0].plot([0, 1], [0, 1], "k--", lw=.8); axs[0].set_xlabel("confidence (top-1 prob.)"); axs[0].set_ylabel("empirical top-1 accuracy"); axs[0].set_title("Reliability diagram (bins with >=8 incidents)"); axs[0].legend()
    axs[1].set_xlabel("coverage (fraction answered, ranked by confidence)"); axs[1].set_ylabel("selective top-1 accuracy"); axs[1].set_title("Risk-coverage"); axs[1].set_ylim(.5, 1.01); savefig(fig, out, "fig4_calibration_abstention")


def fig_robust(r, out):
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True); titles = {"kpi_noise": "extra KPI noise (sigma)", "kpi_missing": "KPI samples missing", "log_drop": "log events dropped", "node_outage": "nodes with KPI outage"}
    for ax, (k, d) in zip(axs, r.groupby("kind", sort=False)):
        for mname, dd in d.groupby("model"): ax.plot(dd.level, dd.Top1, "o-", label=mname)
        ax.set_xlabel(titles[k]); ax.set_title(k.replace("_", " "))
    axs[0].set_ylabel("Top-1 accuracy"); axs[0].legend(fontsize=8); savefig(fig, out, "fig5_robustness")


def fig_latency(m, out):
    g = m.groupby("model").Latency_ms.mean().reindex(BASE_ORDER + ABL[1:]); fig, ax = plt.subplots(figsize=(8, 3.8)); g.plot.barh(ax=ax, color="C0"); ax.set_xlabel("median inference latency per window (ms, incl. feature extraction)"); ax.set_ylabel(""); savefig(fig, out, "fig6_latency")


def case_figure(model, topos, w, out, name, title):
    T = {t.tid: t for t in topos}[w.tid]; p = model.predict(w); ev = ex.build_evidence(T, w, p, model.fx); text, _ = ex.grounded_explain(ev)
    G = nx.from_numpy_array(T.adj.astype(int)); fig = plt.figure(figsize=(14, 6.2)); ax = fig.add_axes([.01, .08, .42, .8])
    nx.draw_networkx_edges(G, T.pos, ax=ax, edge_color="#bbb", width=1.5); nodes = nx.draw_networkx_nodes(G, T.pos, node_color=p["anomaly"], cmap="YlOrRd", vmin=0, vmax=1, node_size=520, ax=ax, edgecolors="k")
    for u, v in zip(*np.where(p["Wc"] > .5)): ax.annotate("", xy=T.pos[v], xytext=T.pos[u], arrowprops=dict(arrowstyle="-|>", color="crimson", lw=2.2, shrinkA=14, shrinkB=14))
    nx.draw_networkx_labels(G, T.pos, {i: n[1:] for i, n in enumerate(T.names)}, font_size=8, ax=ax)
    ax.scatter(*T.pos[p["top"]], s=1100, facecolors="none", edgecolors="royalblue", linewidths=3, label="model top-1"); 
    if w.is_incident: ax.scatter(*T.pos[w.root], s=1700, facecolors="none", edgecolors="green", linewidths=2.5, linestyle="--", label="true root")
    ax.set_title("Observed topology (grey) vs inferred causal edges (red, w>0.5); colour = anomaly prob.\nblue ring = model top-1, green dashed = simulator true root", fontsize=9); ax.axis("off")
    axk = fig.add_axes([.5, .52, .48, .36]); cands = [int(n) for n in np.argsort(-p["probs"])[:2]] + ([w.root] if w.root not in np.argsort(-p["probs"])[:2] and w.is_incident else [])
    wf = model.fx.featurize(w)
    for n in cands:
        k = int(np.abs(wf.z[n, :, -10:].mean(-1)).argmax()); axk.plot(wf.zs[n, k], label=f"{T.names[n]} {KPIS[k]}" + (" (true root)" if n == w.root else "") + (" (top-1)" if n == p["top"] else ""))
    for n, t, txt in w.logs:
        if n in cands: axk.axvline(t, c="grey", alpha=.3, lw=.8)
    axk.set_xlabel("minute in window (grey lines = alarms on shown nodes)"); axk.set_ylabel("smoothed z"); axk.legend(fontsize=7); axk.set_title("Synchronized KPI + alarm timeline", fontsize=9)
    import textwrap; fig.text(.5, .02, textwrap.fill(f"{text}   [conf={p['conf']:.2f}, abstain={p['abstain']}]", 120), fontsize=8, va="bottom", wrap=True)
    fig.suptitle(title, fontweight="bold"); savefig(fig, out, name); return ev, text


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args(); os.makedirs(f"{a.out}/figures", exist_ok=True); o = f"{a.out}/figures"
    m = pd.read_csv(f"{a.out}/metrics_all_seeds.csv"); pw = pd.read_csv(f"{a.out}/per_window_seed0.csv"); r = pd.read_csv(f"{a.out}/robustness_seed0.csv")
    fig_baselines(m, o); fig_ablation(m, o); fig_confusion(pw[pw.test.notna()], o); fig_calibration(pw, o); fig_robust(r, o); fig_latency(m, o)
    A = joblib.load(f"{a.out}/artifacts_seed0.joblib"); model = A["models"]["Proposed (full)"]; test = A["test"]; cases = {}
    inc = [w for w in test if w.is_incident]; preds = {w.wid: model.predict(w) for w in inc}
    tp = next(w for w in inc if preds[w.wid]["top"] == w.root and not preds[w.wid]["abstain"] and preds[w.wid]["conf"] > .8 and len(preds[w.wid]["Wc"].nonzero()[0]) > 0)
    ab = next((w for w in inc if preds[w.wid]["abstain"] and preds[w.wid]["top"] != w.root), None)
    wr = next((w for w in inc if preds[w.wid]["top"] != w.root and not preds[w.wid]["abstain"] and preds[w.wid]["conf"] > .6), None)
    for nm, w, t in [("case1_true_positive", tp, "Case 1 - true positive: confident, correct root cause"), ("case2_abstention", ab, "Case 2 - abstention: weak/contradictory evidence, escalated"), ("case3_overconfident_error", wr, "Case 3 - failure: confident but wrong")]:
        if w is not None: cases[nm] = dict(window=int(w.wid), evidence=case_figure(model, A["topos"], w, o, nm, t)[0])
    import json; json.dump(cases, open(f"{a.out}/case_studies.json", "w"), indent=1, default=str)


if __name__ == "__main__": main()
