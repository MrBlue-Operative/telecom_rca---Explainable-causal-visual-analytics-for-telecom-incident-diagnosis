"""End-to-end reproducible run:  python run_pipeline.py --seeds 3 --out results
Seed 0 additionally produces robustness, explanation evaluation, figures and dashboard artifacts."""
import argparse, os, json, joblib, numpy as np, pandas as pd, warnings
from telecom_rca.simulator import build_dataset
from telecom_rca.features import FeatureExtractor
from telecom_rca.models import Diagnoser, VARIANTS, RuleBaseline, RFBaseline
from telecom_rca.evaluate import evaluate_all, robustness
from telecom_rca import explainer as ex
warnings.filterwarnings("ignore")


def explanation_eval(model, topos, windows, backend, n=60):
    T = {t.tid: t for t in topos}; rows = []
    inc = [w for w in windows if w.is_incident][:n]
    for w in inc:
        p = model.predict(w); ev = ex.build_evidence(T[w.tid], w, p, model.fx); g, audit = ex.grounded_explain(ev, backend)
        raw = ex.raw_log_proxy(w, T[w.tid], "proxy" if backend == "template" else backend)
        for kind, txt in (("grounded", g), ("raw-log", raw)):
            r_ok, ne, ng, hall = ex.explanation_claims_vs_truth(txt, w, T[w.tid])
            import re; m = re.search(r"Most likely root cause:\s*(N\d{2})", txt)
            rows.append(dict(kind=kind, root_correct=r_ok, edge_claims=ne, edge_correct=ng, unaffected_nodes_mentioned=hall,
                             differs_from_model_top1=(not m) or m.group(1) != T[w.tid].names[p["top"]], llm_rejected=audit["llm_rejected"] if kind == "grounded" else False))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--out", default="results")
    ap.add_argument("--llm", default="template", choices=["template", "ollama", "anthropic"]); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); all_rows = []
    for seed in range(a.seeds):
        topos, wins = build_dataset(seed); sp = {s: [w for w in wins if w.split == s] for s in ("train", "val", "test_chrono", "test_topo")}
        fx = FeatureExtractor().fit(sp["train"]); models = {}
        for n, v in VARIANTS.items(): models[n] = Diagnoser(v, fx, seed).fit(sp["train"], sp["val"], topos)
        models["B-a1 Rule/threshold"] = RuleBaseline(fx).fit(sp["train"], sp["val"], topos); models["B-a2 Random Forest"] = RFBaseline(fx, seed).fit(sp["train"], sp["val"], topos)
        tests = {"test_chrono": sp["test_chrono"], "test_topo": sp["test_topo"]}
        res, dfs = evaluate_all(models, tests, with_latency=True); res["seed"] = seed; all_rows.append(res)
        print(f"seed {seed} done", flush=True)
        if seed == 0:
            manifest = pd.DataFrame([dict(wid=w.wid, topology=w.tid, t_start_min=round(w.t_start, 1), split=w.split, incident=w.is_incident, fault=w.fault) for w in wins])
            manifest.to_csv(f"{a.out}/split_manifest_seed0.csv", index=False)
            pd.concat([d.assign(model=k[0], test=k[1]) for k, d in dfs.items()]).to_csv(f"{a.out}/per_window_seed0.csv", index=False)
            allt = sp["test_chrono"] + sp["test_topo"]
            rob = robustness({k: models[k] for k in ["Proposed (full)", "B-b Temporal-only", "B-c Graph, no causal"]}, allt); rob.to_csv(f"{a.out}/robustness_seed0.csv", index=False)
            exd = explanation_eval(models["Proposed (full)"], topos, sp["test_topo"] + sp["test_chrono"], a.llm); exd.to_csv(f"{a.out}/explanation_eval_seed0.csv", index=False)
            joblib.dump(dict(models={"Proposed (full)": models["Proposed (full)"]}, fx=fx, topos=topos, test=allt, val=sp["val"]), f"{a.out}/artifacts_seed0.joblib", compress=3)
            json.dump(dict(T=models["Proposed (full)"].T, tau=models["Proposed (full)"].tau, det_thr=models["Proposed (full)"].det_thr,
                           counts={s: len(v) for s, v in sp.items()}, incidents={s: int(sum(w.is_incident for w in v)) for s, v in sp.items()}, llm_backend=a.llm), open(f"{a.out}/run_config_seed0.json", "w"), indent=1)
            joblib.dump(dict(dfs=dfs, models=models, sp=sp), f"{a.out}/_seed0_full.joblib", compress=3)
    pd.concat(all_rows).to_csv(f"{a.out}/metrics_all_seeds.csv", index=False)


if __name__ == "__main__": main()
