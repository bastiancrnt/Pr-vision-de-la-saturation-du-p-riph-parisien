"""Outils statistiques de la campagne (numpy / pandas uniquement : ni scipy ni statsmodels dans l'environnement).

- résumés descriptifs (effectif, moyenne, médiane, dispersion, quantiles, asymétrie) ;
- corrélations de Pearson et Spearman sur observations communes, avec effectifs ;
- incertitude : bootstrap par blocs temporels (série ordonnée sur une grille hebdomadaire complète) et bootstrap
  en grappes de blocs de semaines (les unités observées une même semaine sont rééchantillonnées ensemble) ;
- autocorrélations aux véritables décalages calendaires (paires de semaines séparées exactement de k semaines),
  autocorrélation partielle (Durbin-Levinson), statistique de Ljung-Box et loi du khi-deux ;
- comparaisons multiples (Benjamini-Hochberg) ;
- classification hiérarchique (lien moyen), silhouette, indice de Rand ajusté ;
- bases de Fourier et de splines cubiques cycliques ; détection de ruptures de moyenne (segmentation binaire).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

WEEK = pd.Timedelta(days=7)


# =========================================================================== descriptif
def describe(x, quantiles=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)) -> dict:
    v = np.asarray(x, dtype="float64")
    v = v[np.isfinite(v)]
    out = {"n": int(len(v))}
    if not len(v):
        return out
    out.update(mean=float(v.mean()), median=float(np.median(v)),
               std=float(v.std(ddof=1)) if len(v) > 1 else np.nan, min=float(v.min()), max=float(v.max()),
               iqr=float(np.quantile(v, 0.75) - np.quantile(v, 0.25)), skew=skewness(v))
    for q in quantiles:
        out[f"q{int(round(q * 100)):02d}"] = float(np.quantile(v, q))
    return out


def describe_by(df: pd.DataFrame, by: list[str], col: str, quantiles=(0.1, 0.25, 0.5, 0.75, 0.9)) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, observed=True, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **describe(g[col], quantiles)})
    return pd.DataFrame(rows)


def skewness(v) -> float:
    v = np.asarray(v, dtype="float64")
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 3:
        return np.nan
    m = v.mean()
    s = v.std(ddof=0)
    if s == 0:
        return 0.0
    g1 = ((v - m) ** 3).mean() / s ** 3
    return float(g1 * math.sqrt(n * (n - 1)) / (n - 2))


def error_metrics(err) -> dict:
    e = np.asarray(err, dtype="float64")
    e = e[np.isfinite(e)]
    if not len(e):
        return {"n": 0}
    a = np.abs(e)
    return {"n": int(len(e)), "mean_error": float(e.mean()), "mae": float(a.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "median_ae": float(np.median(a)), "std": float(e.std(ddof=1)) if len(e) > 1 else np.nan,
            "skew": skewness(e), "q05": float(np.quantile(e, 0.05)), "q25": float(np.quantile(e, 0.25)),
            "q50": float(np.quantile(e, 0.5)), "q75": float(np.quantile(e, 0.75)), "q95": float(np.quantile(e, 0.95)),
            "p90_ae": float(np.quantile(a, 0.9))}


def metrics_by(df: pd.DataFrame, by: list[str], err: str = "err") -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, observed=True, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **error_metrics(g[err])})
    return pd.DataFrame(rows)


# =========================================================================== corrélations
def pair_corr(a, b, method: str = "pearson") -> tuple[float, int]:
    """Corrélation sur les observations communes (NaN exclus) et effectif."""
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3:
        return np.nan, n
    x, y = a[ok], b[ok]
    if method == "spearman":
        x = pd.Series(x).rank().to_numpy()
        y = pd.Series(y).rank().to_numpy()
    if x.std() == 0 or y.std() == 0:
        return np.nan, n
    return float(np.corrcoef(x, y)[0, 1]), n


def corr_matrix(wide: pd.DataFrame, method: str = "pearson", min_periods: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matrice de corrélation par paires (observations communes) et matrice des effectifs communs."""
    ok = wide.notna().astype("float64")
    n = pd.DataFrame(ok.T.to_numpy() @ ok.to_numpy(), index=wide.columns, columns=wide.columns)
    c = wide.corr(method=method, min_periods=max(min_periods, 3))
    return c, n


def upper(m: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(m.shape[0], 1)
    return m[i, j]


# =========================================================================== incertitude
def week_blocks(week_start, block_weeks: int) -> np.ndarray:
    """Identifiant de bloc de `block_weeks` semaines consécutives (calendrier réel, toutes unités confondues)."""
    w = pd.DatetimeIndex(pd.to_datetime(week_start))
    idx = ((w - pd.Timestamp("2000-01-03")) // WEEK).astype(np.int64)
    return np.asarray(idx // max(int(block_weeks), 1))


def cluster_bootstrap(values, clusters, stat: str = "mean", n_boot: int = 500, seed: int = 0,
                      level: float = 0.95) -> tuple[float, float, float]:
    """IC (et p bilatéral approché de H0 : statistique nulle) par bootstrap en grappes ; grappes = blocs de semaines."""
    v = np.asarray(values, dtype="float64")
    ok = np.isfinite(v)
    v, c = v[ok], np.asarray(clusters)[ok]
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    codes, uniq = pd.factorize(c)
    nc = len(uniq)
    if nc < 2:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    w = rng.multinomial(nc, np.full(nc, 1 / nc), size=n_boot).astype("float64")
    if stat == "mean":
        s = np.bincount(codes, v, minlength=nc)
        n = np.bincount(codes, minlength=nc).astype("float64")
        est = (w @ s) / np.maximum(w @ n, 1e-12)
    else:                                         # médiane : rééchantillonnage explicite (plus lent)
        groups = [v[codes == i] for i in range(nc)]
        est = np.empty(n_boot)
        for b in range(n_boot):
            draw = rng.integers(0, nc, nc)
            est[b] = np.median(np.concatenate([groups[i] for i in draw]))
    a = (1 - level) / 2
    p = 2 * min((est <= 0).mean(), (est >= 0).mean())
    return float(np.quantile(est, a)), float(np.quantile(est, 1 - a)), float(min(1.0, max(p, 1 / n_boot)))


def block_indices(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """Indices de bootstrap par blocs mobiles (n_boot x n) sur une grille régulière de longueur n."""
    block = max(1, min(int(block), n))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]


def ols_slope(t: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(t[ok]) == 0:
        return np.nan
    tc = t[ok] - t[ok].mean()
    return float((tc * (y[ok] - y[ok].mean())).sum() / (tc ** 2).sum())


def block_bootstrap(x, block: int, func=np.nanmean, n_boot: int = 500, seed: int = 0,
                    level: float = 0.95) -> tuple[float, float]:
    """IC par bootstrap par blocs mobiles sur une série ordonnée (grille hebdomadaire complète, NaN conservés)."""
    x = np.asarray(x, dtype="float64")
    n = len(x)
    if np.isfinite(x).sum() < 4 or n < 2 * block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    est = np.array([func(x[i]) for i in idx])
    est = est[np.isfinite(est)]
    if not len(est):
        return np.nan, np.nan
    a = (1 - level) / 2
    return float(np.quantile(est, a)), float(np.quantile(est, 1 - a))


def bh_fdr(p) -> np.ndarray:
    """q-valeurs de Benjamini-Hochberg (NaN conservés)."""
    p = np.asarray(p, dtype="float64")
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


# =========================================================================== autocorrélations
def regular_series(dates, values) -> pd.Series:
    """Série sur une grille hebdomadaire complète (semaines manquantes = NaN, jamais 0)."""
    s = pd.Series(np.asarray(values, dtype="float64"), index=pd.DatetimeIndex(pd.to_datetime(dates))).sort_index()
    s = s[~s.index.duplicated()]
    if s.empty:
        return s
    grid = pd.date_range(s.index.min(), s.index.max(), freq="7D")
    return s.reindex(grid)


def acf(x, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """ACF aux décalages exacts 1..max_lag (paires présentes uniquement) et nombre de paires par décalage."""
    x = np.asarray(x, dtype="float64")
    ok = np.isfinite(x)
    r = np.full(max_lag, np.nan)
    npairs = np.zeros(max_lag, dtype=int)
    if ok.sum() < 4:
        return r, npairs
    m = x[ok].mean()
    var = ((x[ok] - m) ** 2).mean()
    if var <= 0:
        return r, npairs
    for k in range(1, max_lag + 1):
        if k >= len(x):
            break
        a, b = x[:-k], x[k:]
        both = np.isfinite(a) & np.isfinite(b)
        npairs[k - 1] = int(both.sum())
        if both.sum() >= 3:
            r[k - 1] = float(((a[both] - m) * (b[both] - m)).mean() / var)
    return r, npairs


def pacf_from_acf(r: np.ndarray) -> np.ndarray:
    """Autocorrélation partielle par récurrence de Durbin-Levinson (NaN dès qu'un ACF manque)."""
    p = len(r)
    out = np.full(p, np.nan)
    phi_prev = np.zeros(0)
    for k in range(1, p + 1):
        if not np.isfinite(r[:k]).all():
            break
        if k == 1:
            phi_kk = r[0]
            phi = np.array([phi_kk])
        else:
            num = r[k - 1] - np.dot(phi_prev, r[k - 2::-1][:k - 1])
            den = 1 - np.dot(phi_prev, r[:k - 1])
            if abs(den) < 1e-12:
                break
            phi_kk = num / den
            phi = np.r_[phi_prev - phi_kk * phi_prev[::-1], phi_kk]
        out[k - 1] = phi_kk
        phi_prev = phi
    return out


def ljung_box(r: np.ndarray, npairs: np.ndarray, n: int) -> tuple[float, float, int]:
    """Q de Ljung-Box sur les décalages disponibles et p-valeur (khi-deux à h degrés de liberté)."""
    ok = np.isfinite(r) & (npairs > 0)
    h = int(ok.sum())
    if h == 0 or n < 5:
        return np.nan, np.nan, 0
    k = np.arange(1, len(r) + 1)[ok]
    q = float(n * (n + 2) * np.sum(r[ok] ** 2 / np.maximum(n - k, 1)))
    return q, chi2_sf(q, h), h


def chi2_sf(x: float, k: int) -> float:
    """P(X > x), X ~ khi-deux(k) : fonction gamma incomplète régularisée supérieure."""
    if not np.isfinite(x) or x < 0:
        return np.nan
    a, z = k / 2.0, x / 2.0
    if z == 0:
        return 1.0
    if z < a + 1:                     # série
        term = total = 1.0 / a
        ap = a
        for _ in range(500):
            ap += 1
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return float(max(0.0, 1 - p_lower))
    b = z + 1 - a                      # fraction continue
    c = 1 / 1e-300
    d = 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return float(math.exp(-z + a * math.log(z) - math.lgamma(a)) * h)


# =========================================================================== bases saisonnières
def fourier_basis(x, harmonics: int) -> np.ndarray:
    x = np.asarray(x, dtype="float64")
    cols = [np.ones_like(x)]
    for k in range(1, int(harmonics) + 1):
        cols += [np.sin(2 * np.pi * k * x), np.cos(2 * np.pi * k * x)]
    return np.column_stack(cols)


def cyclic_spline_basis(x, n_knots: int) -> np.ndarray:
    """B-splines cubiques cardinales périodiques (période 1, `n_knots` noeuds équidistants) : partition de l'unité."""
    x = np.asarray(x, dtype="float64") % 1.0
    k = int(n_knots)
    t = x[:, None] * k - np.arange(k)[None, :]
    t = (t + k / 2) % k - k / 2
    a = np.abs(t)
    return np.where(a < 1, (4 - 6 * a ** 2 + 3 * a ** 3) / 6, np.where(a < 2, (2 - a) ** 3 / 6, 0.0))


def lstsq_fit(X: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y = X[ok], y[ok]
    if ridge > 0:
        X = np.vstack([X, np.sqrt(ridge) * np.eye(X.shape[1])])
        y = np.r_[y, np.zeros(X.shape[1])]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def cyclic_moving_average(profile: np.ndarray, window: int) -> np.ndarray:
    """Moyenne mobile centrée cyclique (valeurs manquantes ignorées)."""
    p = np.asarray(profile, dtype="float64")
    n = len(p)
    h = int(window) // 2
    out = np.full(n, np.nan)
    for i in range(n):
        idx = [(i + j) % n for j in range(-h, h + 1)]
        v = p[idx]
        if np.isfinite(v).any():
            out[i] = np.nanmean(v)
    return out


def cyclic_kernel(profile: np.ndarray, bandwidth: float) -> np.ndarray:
    p = np.asarray(profile, dtype="float64")
    n = len(p)
    d = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    d = np.minimum(d, n - d)
    w = np.exp(-0.5 * (d / float(bandwidth)) ** 2)
    ok = np.isfinite(p)
    w = w * ok[None, :]
    return (w @ np.where(ok, p, 0.0)) / np.maximum(w.sum(axis=1), 1e-12)


def cyclic_week_distance(a, b, n: int = 52) -> np.ndarray:
    d = np.abs(np.asarray(a) - np.asarray(b))
    return np.minimum(d, n - d)


# =========================================================================== ruptures
def binary_segmentation(y: np.ndarray, min_size: int, max_breaks: int, penalty_factor: float = 1.0) -> list[int]:
    """Ruptures de moyenne : segmentation binaire, pénalité BIC (2 log n x variance résiduelle) x facteur.

    `y` : valeurs ordonnées dans le temps sans NaN. Renvoie les indices de début des nouveaux segments.
    """
    y = np.asarray(y, dtype="float64")
    n = len(y)
    if n < 2 * min_size:
        return []
    sigma2 = np.median(np.diff(y) ** 2) / 2 if n > 2 else np.var(y)   # variance robuste (différences premières)
    pen = penalty_factor * 2 * math.log(n) * max(sigma2, 1e-12)
    breaks: list[int] = []

    def best_split(lo: int, hi: int):
        seg = y[lo:hi]
        m = len(seg)
        if m < 2 * min_size:
            return None
        cs = np.cumsum(seg)
        tot = cs[-1]
        best, pos = -np.inf, None
        for k in range(min_size, m - min_size + 1):
            gain = cs[k - 1] ** 2 / k + (tot - cs[k - 1]) ** 2 / (m - k) - tot ** 2 / m
            if gain > best:
                best, pos = gain, k
        return (best, lo + pos) if pos is not None else None

    segments = [(0, n)]
    while len(breaks) < max_breaks:
        cands = [(s, best_split(*s)) for s in segments]
        cands = [(s, c) for s, c in cands if c is not None]
        if not cands:
            break
        s, (gain, pos) = max(cands, key=lambda t: t[1][0])
        if gain <= pen:
            break
        breaks.append(pos)
        segments.remove(s)
        segments += [(s[0], pos), (pos, s[1])]
    return sorted(breaks)


# =========================================================================== classification
def average_linkage(D: np.ndarray, ks: list[int]) -> dict[int, np.ndarray]:
    """Classification hiérarchique ascendante (lien moyen) sur une matrice de distances ; étiquettes par k."""
    n = D.shape[0]
    clusters = {i: [i] for i in range(n)}
    dist = D.astype("float64").copy()
    np.fill_diagonal(dist, np.inf)
    active = list(range(n))
    out: dict[int, np.ndarray] = {}
    sizes = {i: 1 for i in range(n)}
    want = set(int(k) for k in ks if 1 <= k <= n)

    def labels() -> np.ndarray:
        lab = np.empty(n, dtype=int)
        for c, (_, members) in enumerate(sorted(clusters.items(), key=lambda t: min(t[1]))):
            lab[members] = c
        return lab

    if n in want:
        out[n] = labels()
    while len(active) > 1:
        sub = dist[np.ix_(active, active)]
        i, j = np.unravel_index(np.argmin(sub), sub.shape)
        a, b = active[i], active[j]
        if not np.isfinite(sub[i, j]):
            break
        na, nb = sizes[a], sizes[b]
        for c in active:
            if c not in (a, b):
                d = (na * dist[a, c] + nb * dist[b, c]) / (na + nb)
                dist[a, c] = dist[c, a] = d
        dist[b, :] = dist[:, b] = np.inf
        clusters[a] = clusters[a] + clusters.pop(b)
        sizes[a] = na + nb
        active.remove(b)
        if len(active) in want:
            out[len(active)] = labels()
    return out


def silhouette(D: np.ndarray, labels: np.ndarray) -> float:
    labs = np.unique(labels)
    if len(labs) < 2:
        return np.nan
    s = []
    for i in range(len(labels)):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s.append(0.0)
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == l].mean() for l in labs if l != labels[i])
        s.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(s))


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    a = pd.factorize(np.asarray(a))[0]
    b = pd.factorize(np.asarray(b))[0]
    n = len(a)
    if n < 2:
        return np.nan
    cont = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(cont, (a, b), 1)
    comb = lambda x: x * (x - 1) / 2  # noqa: E731
    s_ij = comb(cont).sum()
    s_a = comb(cont.sum(axis=1)).sum()
    s_b = comb(cont.sum(axis=0)).sum()
    exp = s_a * s_b / comb(n)
    mx = (s_a + s_b) / 2
    return float((s_ij - exp) / (mx - exp)) if mx != exp else 1.0


def corr_distance(wide: pd.DataFrame, min_periods: int) -> np.ndarray:
    """Distance 1 - corrélation de Pearson entre colonnes (paires insuffisantes : distance maximale observée)."""
    c = wide.corr(min_periods=max(min_periods, 3)).to_numpy()
    d = 1 - c
    finite = d[np.isfinite(d)]
    d = np.where(np.isfinite(d), d, finite.max() if len(finite) else 1.0)
    np.fill_diagonal(d, 0.0)
    return (d + d.T) / 2
