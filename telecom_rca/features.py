"""Steps 4-5: preprocessing + representation. Everything learned here is fit on TRAIN windows only."""
import re, dataclasses
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from .config import K, W, BASE, ONSET_THR

_NUM = re.compile(r"\d+(\.\d+)?")
def mask(text): return _NUM.sub("<*>", text)          # Drain-style template parsing (numeric masking)


def _ffill(x):
    """Forward/back fill NaNs using only past values first (no future leakage except leading gaps)."""
    if not np.isnan(x).any(): return x
    i = np.where(~np.isnan(x), np.arange(x.shape[-1]), 0); np.maximum.accumulate(i, axis=-1, out=i)
    out = np.take_along_axis(x, i, -1)
    if np.isnan(out).any():
        r = out[..., ::-1]; i = np.where(~np.isnan(r), np.arange(r.shape[-1]), 0); np.maximum.accumulate(i, axis=-1, out=i)
        out = np.take_along_axis(r, i, -1)[..., ::-1]
    return np.nan_to_num(out)


def _smooth(z):
    p = np.pad(z, [(0, 0)] * (z.ndim - 1) + [(1, 1)], mode="edge")
    return (p[..., :-2] + p[..., 1:-1] + p[..., 2:]) / 3.


@dataclasses.dataclass
class WF:
    """Per-window features. rows = nodes."""
    z: np.ndarray; zs: np.ndarray; s: np.ndarray; onset: np.ndarray
    temporal: np.ndarray; logsem: np.ndarray; logid: np.ndarray; flat: np.ndarray; n_logs: np.ndarray
    pair_cache: dict = dataclasses.field(default_factory=dict)


class FeatureExtractor:
    N_SVD = 5
    def __init__(self): self.cache = {}; self._emb = {}

    def fit(self, train):
        r = np.concatenate([w.kpi[:, :, :BASE] - w.kpi[:, :, :BASE].mean(-1, keepdims=True) for w in train])
        self.sigma = r.std(axis=(0, 2)) * np.sqrt(BASE / (BASE - 1))
        raw = np.concatenate([w.kpi for w in train]); self.raw_mu = raw.mean(axis=(0, 2)); self.raw_sd = raw.std(axis=(0, 2))
        tpl = sorted({mask(t) for w in train for _, _, t in w.logs}); self.templates = tpl
        self.tfidf = TfidfVectorizer(token_pattern=r"[A-Za-z]+", lowercase=True)
        self.svd = TruncatedSVD(self.N_SVD, random_state=0).fit(self.tfidf.fit_transform(tpl))
        self.tpl_index = {t: i for i, t in enumerate(tpl)}
        self.cache.clear(); self._emb.clear(); return self

    def embed(self, tpl):   # semantic embedding: also defined for unseen wording (shares vocabulary)
        if tpl not in self._emb: self._emb[tpl] = self.svd.transform(self.tfidf.transform([tpl]))[0]
        return self._emb[tpl]

    def featurize(self, w, use_cache=True):
        if use_cache and w.wid >= 0 and w.wid in self.cache: return self.cache[w.wid]
        x = _ffill(w.kpi.astype(float)); N = x.shape[0]
        z = (x - x[:, :, :BASE].mean(-1, keepdims=True)) / self.sigma[None, :, None]
        zs = _smooth(z); am = np.abs(zs).max(1); am[:, :BASE] = 0; cr = am > ONSET_THR
        onset = np.where(cr.any(1), cr.argmax(1), W)
        shift = z[:, :, -10:].mean(-1)
        peak = np.take_along_axis(zs, np.abs(zs).argmax(-1)[..., None], -1)[..., 0]
        flag = onset < W; first = onset[flag].min() if flag.any() else W
        temporal = np.column_stack([shift, peak, np.where(flag, 1 - onset / W, 0.), np.where(flag, (onset - first) / 10., 0.), flag])
        logsem = np.zeros((N, self.N_SVD + 1)); logid = np.zeros((N, len(self.templates) + 1)); nl = np.zeros(N)
        for n, t, txt in w.logs:
            tp = mask(txt); logsem[n, :self.N_SVD] += self.embed(tp); logsem[n, -1] += 1
            logid[n, self.tpl_index.get(tp, len(self.templates))] += 1; nl[n] += 1
        logsem[:, -1] = np.log1p(logsem[:, -1])
        xs = (x - self.raw_mu[None, :, None]) / self.raw_sd[None, :, None]
        flat = np.concatenate([xs.mean(-1), xs.std(-1), xs.min(-1), xs.max(-1)], 1)
        wf = WF(z, zs, np.linalg.norm(zs, axis=1), onset, temporal, logsem, logid, flat, nl)
        if use_cache and w.wid >= 0: self.cache[w.wid] = wf
        return wf


def pair_feats(wf, u, v):
    """Directional evidence for u->v from onset lag, amplitude ratio, lagged cross-correlation and
    a Granger-style prediction gain on the node severity series (computed once per unordered pair)."""
    a, b = (u, v) if u < v else (v, u)
    if (a, b) not in wf.pair_cache:
        sa, sb = wf.s[a], wf.s[b]
        lag = np.clip((wf.onset[b] - wf.onset[a]) / 5., -6, 6)
        ratio = np.log((np.abs(wf.zs[a]).max() + 1) / (np.abs(wf.zs[b]).max() + 1))
        def cc(x, y, l):
            x, y = x[:-l] - x[:-l].mean(), y[l:] - y[l:].mean(); d = np.sqrt((x * x).sum() * (y * y).sum())
            return float((x * y).sum() / d) if d > 1e-9 else 0.
        xc = max(cc(sa, sb, l) for l in (1, 2, 3, 4)) - max(cc(sb, sa, l) for l in (1, 2, 3, 4))
        def gain(x, y):   # does x help predict y beyond y's own history?
            Y = y[2:]; R = np.column_stack([np.ones(W - 2), y[1:-1], y[:-2]]); F = np.column_stack([R, x[1:-1], x[:-2]])
            rr = ((Y - R @ np.linalg.lstsq(R, Y, rcond=None)[0]) ** 2).sum(); rf = ((Y - F @ np.linalg.lstsq(F, Y, rcond=None)[0]) ** 2).sum()
            return 1 - rf / rr if rr > 1e-9 else 0.
        wf.pair_cache[(a, b)] = np.array([lag, ratio, xc, gain(sa, sb) - gain(sb, sa)])
    f = wf.pair_cache[(a, b)]
    return f if u < v else -f


def perturb_window(w, kind, level, rng):
    """Stress tests (Step 11): applied to TEST windows only, at inference time."""
    kpi, logs = w.kpi.copy(), list(w.logs)
    if kind == "kpi_noise": kpi = kpi + rng.normal(0, level, kpi.shape)
    elif kind == "kpi_missing": kpi[rng.random(kpi.shape) < level] = np.nan
    elif kind == "log_drop": logs = [l for l in logs if rng.random() >= level]
    elif kind == "node_outage": kpi[rng.random(kpi.shape[0]) < level] = np.nan
    return dataclasses.replace(w, kpi=kpi, logs=logs, wid=-1)
