"""Steps 8-11: incident-level evaluation, baselines, ablations, robustness."""
import time, numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
from scipy.special import softmax
from .features import perturb_window
from .config import FAULTS


def ece(conf, ok, bins=10):
    e = 0.; edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return float(e)


def run_model(model, windows, perturb=None, rng=None, use_cache=True):
    rows = []
    for w in windows:
        ww = perturb_window(w, *perturb, rng) if perturb else w
        p = model.predict(ww, model.fx.featurize(ww, use_cache=use_cache and not perturb)) if hasattr(model, "fx") else model.predict(ww)
        rank = int(np.where(np.argsort(-p["probs"]) == w.root)[0][0]) + 1 if w.is_incident else 0
        rows.append(dict(wid=w.wid, split=w.split, is_inc=w.is_incident, det=p["det_prob"], detected=bool(p["detected"]), rank=rank,
                         top=p["top"], conf=p["conf"], abstain=bool(p["abstain"]), fault_true=w.fault, fault_pred=p.get("fault", "")))
    return pd.DataFrame(rows)


def summarize(df):
    y = df.is_inc.values; pr, rc, f1, _ = precision_recall_fscore_support(y, df.detected.values, average="binary", zero_division=0)
    inc = df[df.is_inc]; ok = (inc["rank"] == 1).values
    kept = ~inc.abstain.values
    return dict(Precision=pr, Recall=rc, F1=f1, PR_AUC=average_precision_score(y, df.det.values),
                FPR=float(((~y) & df.detected.values).sum() / max((~y).sum(), 1)),
                Top1=ok.mean(), Top3=(inc["rank"] <= 3).mean(), MRR=(1. / inc["rank"]).mean(),
                E2E_Top1=float((ok & inc.detected.values).mean()), Coverage=kept.mean(),
                Sel_Top1=ok[kept].mean() if kept.any() else np.nan, ECE=ece(inc.conf.values, ok.astype(float)), n_inc=len(inc), n=len(df))


def latency(model, windows, n=80):
    ts = []
    for w in windows[:n]:
        t = time.perf_counter(); model.predict(w, model.fx.featurize(w, use_cache=False)) if hasattr(model, "fx") else model.predict(w); ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


def evaluate_all(models, test_sets, with_latency=True):
    rows, dfs = [], {}
    for name, m in models.items():
        for sname, ws in test_sets.items():
            df = run_model(m, ws); dfs[(name, sname)] = df; r = summarize(df); r.update(model=name, test=sname)
            r["Latency_ms"] = latency(m, [w for w in ws if w.is_incident]) if with_latency else np.nan; rows.append(r)
    return pd.DataFrame(rows), dfs


def robustness(models, windows, seed=0, n=300):
    rng0 = np.random.default_rng(seed); sub = [windows[i] for i in rng0.permutation(len(windows))[:n]]; rows = []
    grid = {"kpi_noise": [0, .5, 1., 2.], "kpi_missing": [0, .1, .3, .5], "log_drop": [0, .3, .6, 1.], "node_outage": [0, .1, .25, .4]}
    for kind, levels in grid.items():
        for lv in levels:
            for name, m in models.items():
                df = run_model(m, sub, perturb=(kind, lv) if lv else None, rng=np.random.default_rng(seed + 1)); s = summarize(df)
                rows.append(dict(kind=kind, level=lv, model=name, F1=s["F1"], Top1=s["Top1"], MRR=s["MRR"], Coverage=s["Coverage"], Sel_Top1=s["Sel_Top1"]))
    return pd.DataFrame(rows)


def risk_coverage(df):
    inc = df[df.is_inc].sort_values("conf", ascending=False); ok = (inc["rank"] == 1).values
    cov = np.arange(1, len(ok) + 1) / len(ok); return cov, np.cumsum(ok) / np.arange(1, len(ok) + 1)
