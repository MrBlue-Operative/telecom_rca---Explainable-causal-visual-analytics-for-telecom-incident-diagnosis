"""Step 6-7: proposed diagnoser (temporal anomaly -> topology-constrained causal ranking -> calibration/abstention)
and baselines. All variants share one interface: predict(w, wf=None) -> dict."""
from dataclasses import dataclass
import time, numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
from .config import FAULTS
from .features import pair_feats


@dataclass(frozen=True)
class Variant:
    name: str; logs: str = "sem"; topo: bool = True; causal: bool = True; cand: str = "topo"; calibrate: bool = True

VARIANTS = {
    "Proposed (full)":           Variant("Proposed (full)"),
    "B-b Temporal-only":         Variant("B-b Temporal-only", topo=False, causal=False),
    "B-c Graph, no causal":      Variant("B-c Graph, no causal", causal=False),
    "Abl: no topology constr.":  Variant("Abl: no topology constr.", topo=False, cand="full"),
    "Abl: no log semantics":     Variant("Abl: no log semantics", logs="none"),
    "Abl: log IDs (no semantics)": Variant("Abl: log IDs (no semantics)", logs="id"),
    "Abl: no calibration":       Variant("Abl: no calibration", calibrate=False),
}


def _best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s); f = 2 * p * r / np.maximum(p + r, 1e-9)
    return float(t[int(np.nanargmax(f[:-1]))]) if len(t) else .5


class Diagnoser:
    """Proposed method (and its ablations)."""
    TARGET_SEL_ACC = .90
    def __init__(self, variant, fx, seed=0): self.v, self.fx, self.seed, self.T, self.tau = variant, fx, seed, 1., .5

    # ---- representation -------------------------------------------------
    def _local(self, wf):
        parts = [wf.temporal]
        if self.v.logs == "sem": parts.append(wf.logsem)
        elif self.v.logs == "id": parts.append(wf.logid)
        return np.hstack(parts)

    def _anom(self, wf): return self.anom.predict_proba(self.sc.transform(self._local(wf)))[:, 1]

    def causal_matrix(self, wf, w, a):
        """Wc[u, v] = P(u causes v) among anomalous nodes, candidates constrained by topology (or complete graph)."""
        N = len(a); Wc = np.zeros((N, N)); idx = np.flatnonzero(a > .2); rows, pairs = [], []
        if not self.v.causal: return Wc
        adj = self._adj(w)
        for i in idx:
            for j in idx:
                if i == j or (self.v.cand == "topo" and not adj[i, j]): continue
                rows.append(np.r_[pair_feats(wf, i, j), a[i], a[j], a[i] * a[j]]); pairs.append((i, j))
        if rows:
            p = self.edge.predict_proba(np.array(rows))[:, 1]
            for (i, j), pij in zip(pairs, p): Wc[i, j] = pij
        return Wc

    def _adj(self, w): return self.topos[w.tid].adj

    def node_matrix(self, wf, w, a):
        X = [self.sc.transform(self._local(wf)), a[:, None]]; N = len(a)
        if self.v.topo:
            A = self._adj(w).astype(float); deg = A.sum(1); A2 = ((A @ A) > 0) & ~self._adj(w) & ~np.eye(N, dtype=bool)
            nm = (A * a[None, :]).max(1)
            X.append(np.column_stack([deg, A @ a / np.maximum(deg, 1), nm, (A2 * a[None, :]).max(1), a - nm]))
        Wc = None
        if self.v.causal:
            Wc = self.causal_matrix(wf, w, a); d1 = Wc @ a; up = (Wc * a[:, None]).max(0)
            X.append(np.column_stack([d1, up, Wc @ d1, d1 - up, (Wc > .5).sum(1)]))
        return np.hstack(X), Wc

    def det_feats(self, wf, w, a, Wc):
        s = np.sort(a)[::-1]; f = [s[0], s[:3].mean(), (a > .5).sum(), np.log1p(wf.n_logs.sum())]
        if self.v.topo or self.v.cand == "full":
            m = a > .5; adj = self._adj(w)
            ncc = connected_components(adj[np.ix_(m, m)])[1] if m.sum() else np.array([0])
            f += [np.bincount(ncc).max() if m.sum() else 0, (adj[np.ix_(m, m)].any(1)).mean() if m.sum() else 0]
        if self.v.causal: f += [Wc.max(), Wc[np.ix_(a > .5, a > .5)].sum()]
        return np.array(f, float)

    # ---- training -------------------------------------------------------
    def fit(self, train, val, topos):
        self.topos = {t.tid: t for t in topos}; fx = self.fx
        wfs = [fx.featurize(w) for w in train]
        X = np.vstack([self._local(wf) for wf in wfs]); y = np.concatenate([w.affected for w in train])
        g = np.concatenate([[i] * len(w.affected) for i, w in enumerate(train)])
        self.sc = StandardScaler().fit(X); Xs = self.sc.transform(X)
        self.anom = LogisticRegression(C=1., max_iter=1000)
        oof = cross_val_predict(self.anom, Xs, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
        self.anom.fit(Xs, y); a_tr = np.split(oof, np.cumsum([len(w.affected) for w in train])[:-1])
        if self.v.causal:   # causal edge model: trained on anomalous candidate pairs, label = true direct propagation edge
            R, L = [], []
            for w, wf, a in zip(train, wfs, a_tr):
                if not w.is_incident: continue
                adj = self._adj(w); idx = np.flatnonzero(a > .2)
                for i in idx:
                    for j in idx:
                        if i == j or (self.v.cand == "topo" and not adj[i, j]): continue
                        R.append(np.r_[pair_feats(wf, i, j), a[i], a[j], a[i] * a[j]]); L.append(w.parent[j] == i)
            self.edge = LogisticRegression(C=1., max_iter=1000, class_weight="balanced").fit(np.array(R), np.array(L))
        inc = [(w, wf, a) for w, wf, a in zip(train, wfs, a_tr) if w.is_incident]
        Xn, yn = [], []
        for w, wf, a in inc:
            M, _ = self.node_matrix(wf, w, a); Xn.append(M); yn.append(np.arange(len(a)) == w.root)
        self.rank = HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, max_depth=4, random_state=self.seed)
        self.rank.fit(np.vstack(Xn), np.concatenate(yn))
        # fault-type classifier on the true root node
        Xf = np.vstack([self._local(wf)[w.root] for w, wf, a in inc]); self.fault_clf = LogisticRegression(max_iter=2000).fit(self.sc.transform(Xf), [w.fault for w, _, _ in inc])
        # detection head (window level)
        D = [];  
        for w, wf, a in zip(train, wfs, a_tr): D.append(self.det_feats(wf, w, a, self.causal_matrix(wf, w, a) if self.v.causal else None))
        self.dsc = StandardScaler().fit(np.array(D)); self.det = LogisticRegression(C=1., max_iter=1000).fit(self.dsc.transform(np.array(D)), [w.is_incident for w in train])
        # validation: threshold, temperature, abstention
        vp = [self.predict(w) for w in val]; yv = np.array([w.is_incident for w in val])
        self.det_thr = _best_f1_threshold(yv, np.array([p["det_prob"] for p in vp]))
        vi = [(p, w) for p, w in zip(vp, val) if w.is_incident]
        if self.v.calibrate:
            L = [(p["logits"], w.root) for p, w in vi]; grid = np.linspace(.3, 6, 80)
            nll = [-np.mean([np.log(softmax(l / T)[r] + 1e-9) for l, r in L]) for T in grid]; self.T = float(grid[int(np.argmin(nll))])
        conf = np.array([softmax(p["logits"] / self.T).max() for p, _ in vi]); ok = np.array([p["top"] == w.root for p, w in vi])
        best = None
        for tau in np.sort(np.unique(conf)):
            m = conf >= tau
            if m.sum() >= 10 and ok[m].mean() >= self.TARGET_SEL_ACC: best = tau; break
        self.tau = float(best) if best is not None else .6
        return self

    # ---- inference ------------------------------------------------------
    def predict(self, w, wf=None):
        t0 = time.perf_counter(); wf = wf or self.fx.featurize(w); a = self._anom(wf)
        M, Wc = self.node_matrix(wf, w, a); logits = self.rank.decision_function(M)
        det = float(self.det.predict_proba(self.dsc.transform(self.det_feats(wf, w, a, Wc)[None]))[0, 1])
        pr = softmax(logits / self.T); order = np.argsort(-pr); top = int(order[0]); margin = float(pr[order[0]] - pr[order[1]])
        fault = self.fault_clf.predict(self.sc.transform(self._local(wf)[top:top + 1]))[0]
        return dict(det_prob=det, detected=det >= getattr(self, "det_thr", .5), logits=logits, probs=pr, top=top, conf=float(pr[top]),
                    margin=margin, abstain=bool(pr[top] < self.tau or margin < .05), anomaly=a, Wc=Wc, fault=fault,
                    latency_ms=(time.perf_counter() - t0) * 1e3)


class RuleBaseline:
    """B-a1: expert-style threshold rule: node score = largest |baseline-normalised KPI shift|."""
    name = "B-a1 Rule/threshold"
    def __init__(self, fx): self.fx = fx
    def fit(self, train, val, topos):
        s = [self.predict(w)["det_prob"] for w in val]; self.det_thr = _best_f1_threshold(np.array([w.is_incident for w in val]), np.array(s)); return self
    def predict(self, w, wf=None):
        wf = wf or self.fx.featurize(w); sc = np.abs(wf.temporal[:, :4]).max(1); p = softmax(sc)
        return dict(det_prob=float(sc.max()), detected=sc.max() >= getattr(self, "det_thr", 4.), probs=p, top=int(sc.argmax()), conf=float(p.max()),
                    margin=0., abstain=False, fault="")


class RFBaseline:
    """B-a2: Random Forest on flat per-node window statistics (no temporal-onset, topology, or log features)."""
    name = "B-a2 Random Forest"
    def __init__(self, fx, seed=0): self.fx, self.seed = fx, seed
    def fit(self, train, val, topos):
        wfs = [self.fx.featurize(w) for w in train]; X = np.vstack([wf.flat for wf in wfs])
        self.aff = RandomForestClassifier(200, class_weight="balanced", random_state=self.seed, n_jobs=-1).fit(X, np.concatenate([w.affected for w in train]))
        inc = [(w, wf) for w, wf in zip(train, wfs) if w.is_incident]
        self.root = RandomForestClassifier(200, class_weight="balanced", random_state=self.seed, n_jobs=-1).fit(
            np.vstack([wf.flat for _, wf in inc]), np.concatenate([np.arange(len(w.affected)) == w.root for w, _ in inc]))
        s = [self.predict(w)["det_prob"] for w in val]; self.det_thr = _best_f1_threshold(np.array([w.is_incident for w in val]), np.array(s)); return self
    def predict(self, w, wf=None):
        wf = wf or self.fx.featurize(w); d = self.aff.predict_proba(wf.flat)[:, 1]; r = self.root.predict_proba(wf.flat)[:, 1]; p = r / max(r.sum(), 1e-9)
        return dict(det_prob=float(d.max()), detected=d.max() >= getattr(self, "det_thr", .5), probs=p, top=int(r.argmax()), conf=float(p.max()), margin=0., abstain=False, fault="")
