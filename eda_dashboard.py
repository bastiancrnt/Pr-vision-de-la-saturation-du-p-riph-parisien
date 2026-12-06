"""Explorateur interactif (Gradio + Plotly) des données horaires du périphérique 2020-2025.

Fonctionne comme un tableau croisé dynamique : filtres, variable, agrégation, dimension X,
dimension secondaire, type de graphique. Lecture seule du Parquet ; aucun nettoyage,
aucune imputation, aucune déduplication ; les valeurs manquantes ne sont jamais remplacées.

Usage : python eda_dashboard.py [--parquet data/periph_2020_2025.parquet] [--port 7860]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PARQUET = Path("data/periph_2020_2025.parquet")
LOAD_COLS = ["iu_ac", "libelle", "t_1h", "q", "k", "etat_trafic", "etat_barre"]
SEED = 42
MAX_SERIES = 60

DOW = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
MONTHS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août",
          "Septembre", "Octobre", "Novembre", "Décembre"]
DOC_BARRE = {"0": "inconnu", "1": "ouvert", "2": "barré", "3": "invalide"}
DOC_TRAFIC = {"0": "inconnu", "1": "fluide", "2": "pré-saturé", "3": "saturé", "4": "bloqué"}

DIMS = ["Heure de la journée", "Jour de la semaine", "Semaine ISO de l'année", "Mois de l'année",
        "Année", "Date et heure chronologiques", "Date journalière", "Semaine chronologique",
        "Mois chronologique", "Sens PI/PE", "Tronçon", "Semaine/week-end", "État de l'arc",
        "État du trafic", "Jour férié", "Type de semaine (vacances)"]
NO_DIM = "(aucune)"
CAL_PATH = Path("data/calendrier_jour.csv")
OUT_CAL = "(hors calendrier)"
DUP_CAL = "(date dupliquée dans le calendrier)"
VAC_ORDER = ["normale", "pre_vacances", "vacances_debut", "vacances", "vacances_fin", "rentree"]
CAL: dict = {"ferie": {}, "vac": {}, "dups": set(), "msg": "calendrier non chargé"}
METRICS = ["Taux d'occupation k (%)", "Débit q (véh/h)", "Nombre d'observations",
           "Mesures disponibles k", "Mesures disponibles q", "Valeurs manquantes k",
           "Valeurs manquantes q", "% valeurs manquantes k", "% valeurs manquantes q",
           "% trafic saturé ou bloqué", "Répartition des états de l'arc",
           "Répartition des états du trafic"]
NUM_METRIC = {"Taux d'occupation k (%)": "k", "Débit q (véh/h)": "q"}
AGGS = ["Moyenne", "Médiane", "Minimum", "Maximum", "Somme", "Écart-type",
        "P10", "P25", "P75", "P90", "P95"]
CHARTS = ["Courbes", "Barres", "Histogramme", "Boxplot", "Heatmap", "Nuage de points q = f(k)"]


# =========================================================================== chargement
def numeric_from_strings(arr: pa.ChunkedArray) -> tuple[np.ndarray, int]:
    """Convertit une colonne texte en float32 via son dictionnaire (vide/non numérique -> NaN)."""
    d = pc.dictionary_encode(arr.combine_chunks())
    cats = pd.to_numeric(pd.Series(d.dictionary.to_pylist(), dtype="object"), errors="coerce")
    cats = cats.to_numpy(dtype="float64")
    idx = pc.fill_null(d.indices, -1).to_numpy(zero_copy_only=False)
    out = np.full(len(idx), np.nan, dtype="float32")
    ok = idx >= 0
    out[ok] = cats[idx[ok]]
    non_num = int((ok & np.isnan(out)).sum())
    return out, non_num


def label_state(code: str, doc: dict[str, str]) -> str:
    """Libellé d'une modalité d'état (modalité non documentée affichée telle quelle)."""
    return f"{code} — {doc[code]}" if code in doc else f"{code} — (non documentée)"


def load(path: Path) -> tuple[pd.DataFrame, dict]:
    """Charge les colonnes utiles une seule fois et prépare les dimensions (mémoire compacte)."""
    t0 = time.perf_counter()
    tab = pq.read_table(path, columns=LOAD_COLS)
    info = {"lignes": tab.num_rows}
    ts = pc.strptime(tab.column("t_1h"), format="%Y-%m-%d %H:%M:%S", unit="s", error_is_null=True)
    info["t_1h non parsables"] = int(ts.null_count - tab.column("t_1h").null_count)
    df = pd.DataFrame(index=pd.RangeIndex(tab.num_rows))
    for c in ("iu_ac", "libelle", "etat_trafic", "etat_barre"):
        df[c] = pc.dictionary_encode(tab.column(c).combine_chunks()).to_pandas().astype("category")
    for c in ("q", "k"):
        df[c], info[f"{c} non numériques"] = numeric_from_strings(tab.column(c))
    end = pd.Series(ts.to_pandas()).astype("datetime64[s]")
    del tab
    # t_1h = fin de l'heure de comptage ; regroupements sur l'heure de début (t_1h - 1 h), heure murale
    start = end - pd.Timedelta(hours=1)
    df["start"] = start.to_numpy()
    df["hour"] = start.dt.hour.astype("Int8")
    df["dow"] = start.dt.day_of_week.astype("Int8")
    df["isoweek"] = start.dt.isocalendar().week.astype("Int8").to_numpy()
    df["month"] = start.dt.month.astype("Int8")
    df["year"] = start.dt.year.astype("Int16")
    df["day"] = start.dt.normalize().to_numpy()
    lib = df["libelle"].astype("object").fillna("")
    df["sens"] = pd.Categorical(np.where(lib.str.startswith("PI_"), "PI",
                                         np.where(lib.str.startswith("PE_"), "PE", "autre")))
    pairs = df[["iu_ac", "libelle"]].drop_duplicates().astype(str)
    lab = pairs.groupby("iu_ac")["libelle"].agg(lambda s: " / ".join(sorted(set(s))))
    info["troncon_label"] = {i: f"{i} — {l}" for i, l in lab.items()}
    ps = df[["iu_ac", "sens"]].drop_duplicates().astype(str)
    info["troncon_sens"] = dict(zip(ps["iu_ac"], ps["sens"]))
    info["load_s"] = time.perf_counter() - t0
    return df, info


# =========================================================================== calendrier
def load_calendar(path: Path) -> dict:
    """Charge le calendrier journalier ; contrôle l'unicité des dates (dates dupliquées non utilisées)."""
    if not path.exists():
        return {"ferie": {}, "vac": {}, "dups": set(), "msg": f"calendrier introuvable : {path}"}
    cal = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    d = pd.to_datetime(cal["date"].str.strip(), format="%d/%m/%Y", errors="coerce")
    dup = d.duplicated(keep=False) & d.notna()
    ok = d.notna() & ~dup
    keys = d[ok].dt.strftime("%Y-%m-%d")
    return {"ferie": dict(zip(keys, cal.loc[ok, "ferie"].str.strip())),
            "vac": dict(zip(keys, cal.loc[ok, "type_sem_vacances"].str.strip())),
            "dups": set(d[dup].dt.strftime("%Y-%m-%d")),
            "msg": (f"calendrier : {len(cal):,} lignes | dates non lisibles : {int(d.isna().sum())} | "
                    f"dates dupliquées (non utilisées) : {len(set(d[dup]))}")}


def cal_categories(which: str, present: set) -> list[str]:
    """Ordre naturel des modalités calendaires."""
    special = [s for s in (OUT_CAL, DUP_CAL) if s in present]
    base = VAC_ORDER if which == "vac" else ["False", "True"]
    first = [o for o in base if o in present]
    return first + sorted(present - set(first) - set(special)) + special


def cal_lookup(days: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Jointure gauche jour -> (ferie, type_sem_vacances) ; date absente = « hors calendrier », jamais « normale »."""
    codes, uniq = pd.factorize(pd.Series(np.asarray(days)))
    keys = pd.DatetimeIndex(uniq).strftime("%Y-%m-%d") if len(uniq) else []
    out = []
    for which in ("ferie", "vac"):
        m = CAL[which]
        vals = np.array([m.get(k, DUP_CAL if k in CAL["dups"] else OUT_CAL) for k in keys], dtype=object)
        full = vals[np.maximum(codes, 0)] if len(vals) else np.full(len(codes), None, dtype=object)
        full = np.where(codes >= 0, full, None)
        cats = cal_categories(which, set(vals))
        out.append(pd.Series(pd.Categorical(full, categories=cats, ordered=True)))
    return out[0], out[1]


# =========================================================================== état global
ARGS = argparse.Namespace(parquet=PARQUET, port=7860)
DF: pd.DataFrame
INFO: dict


def defaults() -> dict:
    """Valeurs par défaut des filtres (déterminées dynamiquement depuis les données)."""
    return {
        "date_start": str(DF["day"].min().date()), "date_end": str(DF["day"].max().date()),
        "years": [str(y) for y in sorted(DF["year"].dropna().unique())], "months": MONTHS,
        "dows": DOW, "h_min": 0, "h_max": 23, "sens": ["PI", "PE"], "troncons": [],
        "barre": [c for c in barre_choices() if c.startswith("1 —")] or barre_choices(),
        "trafic": trafic_choices(),
        "ferie": list(DF["ferie"].cat.categories), "vac": list(DF["vac"].cat.categories),
    }


def barre_choices() -> list[str]:
    return [label_state(c, DOC_BARRE) for c in sorted(map(str, DF["etat_barre"].cat.categories))] + ["(manquant)"]


def trafic_choices() -> list[str]:
    return [label_state(c, DOC_TRAFIC) for c in sorted(map(str, DF["etat_trafic"].cat.categories))] + ["(manquant)"]


def troncon_choices() -> list[str]:
    lab = INFO["troncon_label"]
    return [lab[i] for i in sorted(lab, key=lambda x: (len(x), x))]


# =========================================================================== filtres
def state_mask(col: pd.Series, chosen: list[str]) -> np.ndarray:
    """Masque sur une colonne d'état à partir des libellés choisis."""
    codes = [c.split(" — ")[0] for c in chosen if c != "(manquant)"]
    m = col.isin(codes).to_numpy().copy()
    if "(manquant)" in chosen:
        m |= col.isna().to_numpy()
    return m


def apply_filters(date_start, date_end, years, months, dows, h_min, h_max, sens, troncons,
                  barre, trafic, ferie=None, vac=None, display: bool = True) -> tuple[pd.DataFrame | None, str]:
    """Sélection (vue filtrée) ; renvoie un message en cas de sélection impossible.

    display=False : filtres d'affichage (mois, jours, heures, férié, type de semaine) non appliqués,
    pour calculer les dénominateurs des profils normalisés sur des périodes de référence complètes.
    """
    try:
        d0, d1 = pd.Timestamp(str(date_start).strip()), pd.Timestamp(str(date_end).strip())
    except ValueError:
        return None, "Dates invalides : format attendu AAAA-MM-JJ."
    if d0 > d1:
        return None, "La date de début est postérieure à la date de fin."
    if h_min > h_max:
        return None, "Heure minimale supérieure à l'heure maximale."
    for name, v in (("années", years), ("mois", months), ("jours", dows), ("sens", sens),
                    ("états de l'arc", barre), ("états du trafic", trafic)):
        if not v:
            return None, f"Aucune valeur sélectionnée pour : {name}."
    df = DF
    m = ((df["day"] >= d0) & (df["day"] <= d1)).to_numpy().copy()  # copie modifiable (pandas 3 : vues en lecture seule)
    m &= df["year"].isin([int(y) for y in years]).to_numpy(dtype=bool, na_value=False)
    if display:
        m &= df["month"].isin([MONTHS.index(x) + 1 for x in months]).to_numpy(dtype=bool, na_value=False)
        m &= df["dow"].isin([DOW.index(x) for x in dows]).to_numpy(dtype=bool, na_value=False)
        m &= df["hour"].between(int(h_min), int(h_max)).to_numpy(dtype=bool, na_value=False)
        if ferie is not None:
            m &= df["ferie"].isin(ferie).to_numpy(dtype=bool, na_value=False)
        if vac is not None:
            m &= df["vac"].isin(vac).to_numpy(dtype=bool, na_value=False)
    m &= df["sens"].isin(sens).to_numpy()
    if troncons:
        ids = [t.split(" — ")[0] for t in troncons]
        m &= df["iu_ac"].isin(ids).to_numpy()
    m &= state_mask(df["etat_barre"], barre)
    m &= state_mask(df["etat_trafic"], trafic)
    sel = df[m]
    if sel.empty:
        return None, "La sélection est vide."
    return sel, ""


# =========================================================================== dimensions
def dim(sel: pd.DataFrame, name: str) -> pd.Series:
    """Série de regroupement avec ordre naturel."""
    if name == "Heure de la journée":
        s = sel["hour"]
    elif name == "Jour de la semaine":
        s = pd.Series(pd.Categorical.from_codes(sel["dow"].fillna(-1).astype(int), DOW, ordered=True),
                      index=sel.index)
    elif name == "Semaine ISO de l'année":
        s = sel["isoweek"]
    elif name == "Mois de l'année":
        s = pd.Series(pd.Categorical.from_codes(sel["month"].fillna(0).astype(int) - 1, MONTHS, ordered=True),
                      index=sel.index)
    elif name == "Année":
        s = sel["year"]
    elif name == "Date et heure chronologiques":
        s = sel["start"]
    elif name == "Date journalière":
        s = sel["day"]
    elif name == "Semaine chronologique":
        s = sel["day"] - pd.to_timedelta(sel["dow"].astype("float64"), unit="D")
    elif name == "Mois chronologique":
        s = sel["start"].dt.to_period("M").dt.to_timestamp()
    elif name == "Sens PI/PE":
        s = sel["sens"]
    elif name == "Tronçon":
        s = sel["iu_ac"].astype(str).map(INFO["troncon_label"])
    elif name == "Semaine/week-end":
        s = pd.Series(pd.Categorical(np.where(sel["dow"].fillna(-1).to_numpy() >= 5, "Week-end", "Semaine"),
                                     ["Semaine", "Week-end"], ordered=True), index=sel.index)
    elif name == "État de l'arc":
        s = sel["etat_barre"].astype("object").map(lambda c: label_state(str(c), DOC_BARRE), na_action="ignore")
    elif name == "État du trafic":
        s = sel["etat_trafic"].astype("object").map(lambda c: label_state(str(c), DOC_TRAFIC), na_action="ignore")
    elif name == "Jour férié":
        s = sel["ferie"]
    elif name == "Type de semaine (vacances)":
        s = sel["vac"]
    else:
        raise ValueError(name)
    return s.rename(name)


def agg_values(gv, agg: str) -> pd.Series:
    """Agrégation d'une série groupée (NaN ignorés, jamais remplacés par 0)."""
    q = {"P10": 0.10, "P25": 0.25, "P75": 0.75, "P90": 0.90, "P95": 0.95}
    if agg in q:
        return gv.quantile(q[agg])
    return {"Moyenne": gv.mean, "Médiane": gv.median, "Minimum": gv.min, "Maximum": gv.max,
            "Écart-type": lambda: gv.std(ddof=1), "Somme": lambda: gv.sum(min_count=1)}[agg]()


def aggregate(sel: pd.DataFrame, metric: str, agg: str, x: str, s: str | None) -> pd.DataFrame:
    """Tableau agrégé exact (toutes les lignes sélectionnées) avec effectifs."""
    if metric.startswith("Répartition"):
        state = "État de l'arc" if "arc" in metric else "État du trafic"
        keys = [dim(sel, x), dim(sel, state).fillna("(manquant)")]
        n = sel.groupby(keys, observed=True).size().rename("effectif")
        den = n.groupby(level=0, observed=True).transform("sum").rename("dénominateur (lignes du groupe X)")
        out = pd.concat([(100 * n / den).rename("valeur (%)"), n, den], axis=1)
        return out
    keys = [dim(sel, x)] + ([dim(sel, s)] if s else [])
    size = sel.groupby(keys, observed=True).size().rename("lignes")
    if metric in NUM_METRIC:
        var = NUM_METRIC[metric]
        gv = sel[var].astype("float64").groupby(keys, observed=True)
        val = agg_values(gv, agg).rename(f"{agg} de {var}")
        cnt = gv.count().rename(f"{var} valides")
        out = pd.concat([val, size, cnt], axis=1)
        out[f"{var} manquants"] = out["lignes"] - out[f"{var} valides"]
        return out
    if metric == "Nombre d'observations":
        return size.to_frame()
    if metric.startswith("Mesures disponibles") or metric.startswith("Valeurs manquantes") or metric.startswith("% valeurs"):
        var = metric[-1]
        cnt = sel[var].groupby(keys, observed=True).count().rename(f"{var} valides")
        out = pd.concat([size, cnt], axis=1)
        out[f"{var} manquants"] = out["lignes"] - out[f"{var} valides"]
        col = {"Mesures disponibles": f"{var} valides", "Valeurs manquantes": f"{var} manquants"}
        if metric.startswith("%"):
            out.insert(0, f"% {var} manquants (dénominateur : lignes)", 100 * out[f"{var} manquants"] / out["lignes"])
        else:
            out.insert(0, "valeur", out[col[metric.rsplit(' ', 1)[0]]])
        return out
    if metric == "% trafic saturé ou bloqué":
        sat = sel["etat_trafic"].isin(["3", "4"]).groupby(keys, observed=True).sum().rename("lignes saturé/bloqué")
        out = pd.concat([sat, size], axis=1)
        out.insert(0, "% saturé ou bloqué (dénominateur : lignes)", 100 * out["lignes saturé/bloqué"] / out["lignes"])
        return out
    raise ValueError(metric)


# =========================================================================== graphiques
def tidy(out: pd.DataFrame) -> pd.DataFrame:
    """Index -> colonnes ; la première colonne de valeurs devient 'valeur'."""
    t = out.reset_index()
    return t


def plot_aggregated(out: pd.DataFrame, chart: str, x: str, s: str | None, ylab: str) -> go.Figure:
    """Courbes, barres ou heatmap à partir du tableau agrégé."""
    t = tidy(out)
    color = t.columns[1] if len(out.index.names) > 1 else None
    if color and t[color].nunique() > MAX_SERIES and chart != "Heatmap":
        raise ValueError(f"{t[color].nunique()} séries : réduire la dimension secondaire (max {MAX_SERIES}).")
    if chart == "Heatmap":
        if not color:
            raise ValueError("La heatmap nécessite une dimension secondaire.")
        z = out[ylab].unstack(level=1)
        fig = go.Figure(go.Heatmap(z=z.T.to_numpy(), x=[str(v) for v in z.index], y=[str(v) for v in z.columns],
                                   colorbar_title=ylab, hovertemplate="X=%{x}<br>Série=%{y}<br>valeur=%{z}<extra></extra>"))
        fig.update_layout(xaxis_title=x, yaxis_title=color)
        return fig
    if color:
        t[color] = t[color].astype(str)
    orders = {c: [str(v) for v in pd.unique(t[c])] for c in ([color] if color else [])}
    if chart == "Courbes":
        fig = px.line(t, x=x, y=ylab, color=color, markers=len(t) < 400, category_orders=orders,
                      hover_data=[c for c in t.columns if c not in (x, ylab, color)])
    else:
        fig = px.bar(t, x=x, y=ylab, color=color, barmode="group", category_orders=orders,
                     hover_data=[c for c in t.columns if c not in (x, ylab, color)])
    if not pd.api.types.is_datetime64_any_dtype(t[x]) and not pd.api.types.is_numeric_dtype(t[x]):
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=[str(v) for v in pd.unique(t[x])])
    return fig


def box_table(sel: pd.DataFrame, var: str, x: str, s: str | None) -> pd.DataFrame:
    """Statistiques exactes de boîte par groupe (aucun échantillonnage)."""
    keys = [dim(sel, x)] + ([dim(sel, s)] if s else [])
    gv = sel[var].astype("float64").groupby(keys, observed=True)
    out = pd.concat([gv.min().rename("min"), gv.quantile(0.25).rename("P25"), gv.median().rename("médiane"),
                     gv.quantile(0.75).rename("P75"), gv.max().rename("max"), gv.mean().rename("moyenne"),
                     gv.size().rename("lignes"), gv.count().rename(f"{var} valides")], axis=1)
    return out


def plot_box(out: pd.DataFrame, x: str, var: str) -> go.Figure:
    """Boxplot construit à partir de quantiles exacts (moustaches = min / max)."""
    fig = go.Figure()
    t = out.dropna(subset=["médiane"]).reset_index()
    series = [(None, t)] if len(out.index.names) == 1 else list(t.groupby(t.columns[1], observed=True, sort=False))
    if len(series) > MAX_SERIES:
        raise ValueError(f"{len(series)} séries : réduire la dimension secondaire (max {MAX_SERIES}).")
    for name, g in series:
        fig.add_trace(go.Box(x=[str(v) for v in g[x]], q1=g["P25"], median=g["médiane"], q3=g["P75"],
                             lowerfence=g["min"], upperfence=g["max"], mean=g["moyenne"],
                             name=str(name) if name is not None else var, boxpoints=False))
    fig.update_layout(boxmode="group", xaxis_title=x, yaxis_title=var)
    return fig


def histogram(sel: pd.DataFrame, var: str, s: str | None, bins: int) -> tuple[go.Figure, pd.DataFrame]:
    """Histogramme exact (np.histogram sur toutes les valeurs valides), une série par modalité secondaire."""
    v = sel[var].to_numpy(dtype="float64")
    fin = np.isfinite(v)
    if not fin.any():
        raise ValueError(f"Aucune valeur valide de {var} dans la sélection.")
    edges = np.histogram_bin_edges(v[fin], bins=int(bins))
    if s:
        ds = dim(sel, s)
        dss = ds.astype(str).to_numpy()
        groups = [(str(k), dss == str(k)) for k in pd.unique(ds.dropna())]
    else:
        groups = [("tous", np.ones(len(sel), bool))]
    if len(groups) > MAX_SERIES:
        raise ValueError(f"{len(groups)} séries : réduire la dimension secondaire (max {MAX_SERIES}).")
    fig = go.Figure()
    rows = []
    centers = (edges[:-1] + edges[1:]) / 2
    for name, m in groups:
        cnt, _ = np.histogram(v[m & fin], bins=edges)
        fig.add_trace(go.Bar(x=centers, y=cnt, width=np.diff(edges), name=name, opacity=0.6))
        rows.append(pd.DataFrame({"série": name, "borne inf": edges[:-1], "borne sup": edges[1:], "effectif": cnt,
                                  "valeurs valides de la série": int((m & fin).sum())}))
    fig.update_layout(barmode="overlay", xaxis_title=var, yaxis_title="effectif")
    return fig, pd.concat(rows, ignore_index=True)


def scatter(sel: pd.DataFrame, s: str | None, max_points: int) -> tuple[go.Figure, pd.DataFrame, str]:
    """Nuage q = f(k) : échantillon aléatoire reproductible pour l'affichage uniquement."""
    both = sel[np.isfinite(sel["k"]) & np.isfinite(sel["q"])]
    n = len(both)
    if n == 0:
        raise ValueError("Aucune ligne avec k et q valides simultanément.")
    shown = both.sample(n=int(max_points), random_state=SEED) if n > max_points else both
    color = dim(shown, s).astype(str) if s else None
    fig = px.scatter(x=shown["k"], y=shown["q"], color=color, opacity=0.35,
                     labels={"x": "k (%)", "y": "q (véh/h)", "color": s or ""}, render_mode="webgl")
    fig.update_traces(marker_size=3)
    note = (f"Affichage : {len(shown):,} points sur {n:,} lignes avec k et q valides "
            f"({'échantillon aléatoire, graine ' + str(SEED) if n > max_points else 'tous les points'}).")
    keys = [dim(both, s)] if s else [pd.Series("tous", index=both.index, name="série")]
    tab = both.groupby(keys, observed=True).size().rename("lignes k et q valides").to_frame()
    tab["points affichés"] = (shown.groupby([dim(shown, s)] if s else
                                            [pd.Series("tous", index=shown.index, name="série")], observed=True).size())
    return fig, tab, note


# =========================================================================== callback
def run(date_start, date_end, years, months, dows, h_min, h_max, sens, troncons, barre, trafic, ferie, vac,
        metric, agg, chart, x, s, bins, max_points):
    """Calcul déclenché uniquement par le bouton."""
    t0 = time.perf_counter()
    empty = go.Figure()
    sel, err = apply_filters(date_start, date_end, years, months, dows, h_min, h_max, sens, troncons, barre, trafic,
                             ferie, vac)
    if sel is None:
        return empty, f"**{err}**", pd.DataFrame(), None
    s = None if s == NO_DIM else s
    if s == x:
        return empty, "**Dimension secondaire identique à la dimension X.**", pd.DataFrame(), None
    note = ""
    try:
        if chart == "Histogramme":
            var = NUM_METRIC.get(metric)
            if not var:
                raise ValueError("L'histogramme nécessite k ou q.")
            fig, table = histogram(sel, var, s, bins)
            note = "Histogramme exact sur toutes les valeurs valides (dimension X non utilisée)."
        elif chart == "Nuage de points q = f(k)":
            fig, table, note = scatter(sel, s, max_points)
        elif chart == "Boxplot":
            var = NUM_METRIC.get(metric)
            if not var:
                raise ValueError("Le boxplot nécessite k ou q.")
            table = box_table(sel, var, x, s)
            fig = plot_box(table, x, var)
            note = "Boîtes construites à partir des quantiles exacts ; moustaches = minimum et maximum."
        else:
            if metric.startswith("Répartition"):
                note = "Répartition : la dimension secondaire est remplacée par l'état ; % calculé par groupe X."
            table = aggregate(sel, metric, agg, x, s)
            ylab = table.columns[0]
            fig = plot_aggregated(table, chart, x, s, ylab)
    except ValueError as e:
        return empty, f"**Combinaison impossible : {e}**", pd.DataFrame(), None
    title = f"{metric}" + (f" — {agg}" if metric in NUM_METRIC and chart in ("Courbes", "Barres", "Heatmap") else "")
    fig.update_layout(title=title, height=650, legend_title_text=s or "", hovermode="closest")
    n = len(sel)
    kv, qv = int(np.isfinite(sel["k"]).sum()), int(np.isfinite(sel["q"]).sum())
    summary = (
        f"**Lignes sélectionnées** : {n:,} | **Tronçons** : {sel['iu_ac'].nunique():,}  \n"
        f"**k** valides : {kv:,} | manquants : {n - kv:,} ({100 * (n - kv) / n:.2f} %)  \n"
        f"**q** valides : {qv:,} | manquants : {n - qv:,} ({100 * (n - qv) / n:.2f} %)  \n"
        f"Agrégats calculés sur la totalité des lignes sélectionnées. {note}  \n"
        f"Temps de calcul : {time.perf_counter() - t0:.2f} s"
    )
    table = table.reset_index()
    for c in table.columns:
        if pd.api.types.is_datetime64_any_dtype(table[c]):
            table[c] = table[c].astype(str)
    path = Path(tempfile.gettempdir()) / "eda_periph_agregats.csv"
    table.to_csv(path, index=False, sep=";", encoding="utf-8-sig")
    return fig, summary, table, str(path)


def chart_visibility(chart: str):
    """Adapte les paramètres visibles au type de graphique."""
    agg_ok = chart in ("Courbes", "Barres", "Heatmap")
    x_ok = chart not in ("Histogramme", "Nuage de points q = f(k)")
    return (gr.update(visible=agg_ok), gr.update(visible=x_ok), gr.update(visible=chart == "Histogramme"),
            gr.update(visible=chart == "Nuage de points q = f(k)"))


# =========================================================================== dispersion / préagrégation
GRAINS = ["heure", "jour", "semaine", "mois"]
SPATIAL = {"Tronçon": "troncon", "Sens PI/PE": "sens", "Périphérique entier": "periph"}
MAILLES = (["Mesure brute : tronçon × heure"]
           + [f"Tronçon × {g}" for g in GRAINS[1:]]
           + [f"{sp} × {g}" for sp in ("Sens PI/PE", "Périphérique entier") for g in GRAINS])
NORMS = {"Aucune": None,
         "Profil horaire relatif au jour": ("heure", "jour"),
         "Profil journalier relatif à la semaine": ("jour", "semaine ISO"),
         "Profil hebdomadaire relatif à l'année ISO": ("semaine", "année ISO"),
         "Profil mensuel relatif à l'année civile": ("mois", "année civile")}
# Maille temporelle la plus grossière à laquelle chaque dimension existe encore
DIM_MAX = {"Heure de la journée": 0, "Date et heure chronologiques": 0, "Jour de la semaine": 1,
           "Date journalière": 1, "Semaine/week-end": 1, "Jour férié": 1, "Type de semaine (vacances)": 2,
           "Semaine ISO de l'année": 2, "Semaine chronologique": 2, "Mois de l'année": 3,
           "Mois chronologique": 3, "Année": 3}
STATE_DIMS = {"État de l'arc", "État du trafic"}
QS = [("P5", 0.05), ("P10", 0.10), ("P25", 0.25), ("P50", 0.50), ("P75", 0.75), ("P90", 0.90), ("P95", 0.95)]
STAT_COLS = {"Moyenne": "moyenne", "Médiane": "médiane", "Variance": "variance", "Écart-type": "écart-type",
             "Coefficient de variation": "CV", "Minimum": "min", "Maximum": "max",
             **{n: n for n, _ in QS}, "Intervalle interquartile (P75−P25)": "IQR",
             "Mesures disponibles": "mesures brutes valides", "Mesures manquantes": "mesures brutes manquantes",
             "% mesures manquantes": "% mesures brutes manquantes"}
STAT_CHARTS = ["Dispersion (courbe centrale + bandes)", "Courbes des statistiques", "Barres", "Heatmap", "Boxplot"]
BANDS = [("Min–Max", "min", "max", 0.07), ("P5–P95", "P5", "P95", 0.11), ("P10–P90", "P10", "P90", 0.16),
         ("Moyenne ± écart-type", None, None, 0.20), ("P25–P75", "P25", "P75", 0.28)]
HOVER_COLS = [("moyenne", ".4g"), ("médiane", ".4g"), ("écart-type", ".4g"), ("CV", ".3f"), ("P5", ".4g"),
              ("P25", ".4g"), ("P75", ".4g"), ("P95", ".4g"), ("min", ".4g"), ("max", ".4g"),
              ("obs avec valeur", ",.0f"), ("lignes brutes", ",.0f"), ("couverture mesures (%)", ".1f")]
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
MAX_FACETS = 16


def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """Division sans infini : dénominateur nul ou manquant -> NaN."""
    b = b.astype("float64")
    r = a.astype("float64").div(b.where(b != 0))
    return r.replace([np.inf, -np.inf], np.nan)


def context(maille: str, norm: str, nspace: str) -> tuple[str, int, bool]:
    """(niveau spatial, indice de maille temporelle, maille brute ?)."""
    if norm != "Aucune":
        return SPATIAL[nspace], GRAINS.index(NORMS[norm][0]), False
    if maille.startswith("Mesure brute"):
        return "troncon", 0, True
    sp, g = maille.split(" × ")
    return SPATIAL[sp], GRAINS.index(g), False


def check_dims(dims: list[str], sp: str, gi: int, brute: bool) -> str:
    """Message d'incompatibilité entre dimensions demandées et maille ('' si compatible)."""
    for d in dims:
        if d in STATE_DIMS and not brute:
            return f"« {d} » n'existe qu'à la maille brute (tronçon × heure)."
        if d in DIM_MAX and gi > DIM_MAX[d]:
            return f"« {d} » disparaît à la maille temporelle « {GRAINS[gi]} »."
        if d == "Tronçon" and sp != "troncon":
            return "« Tronçon » disparaît lorsque la maille spatiale n'est pas le tronçon."
        if d == "Sens PI/PE" and sp == "periph":
            return "« Sens PI/PE » disparaît à la maille « Périphérique entier »."
    return ""


def time_key(src: pd.DataFrame, grain: str) -> pd.Series:
    """Début de la période (heure, jour, lundi ISO, 1er du mois) de chaque ligne."""
    if grain == "heure":
        return src["start"]
    if grain == "jour":
        return src["day"]
    if grain == "semaine":
        return src["day"] - pd.to_timedelta(src["dow"].astype("float64"), unit="D")
    return src["day"] - pd.to_timedelta(src["day"].dt.day - 1, unit="D")


def attrs_from_time(t, gi: int) -> pd.DataFrame:
    """Attributs temporels d'observations préagrégées (semaine : lundi ISO ; mois : 1er du mois)."""
    t = pd.Series(pd.to_datetime(np.asarray(t)))
    day = t.dt.normalize()
    iso = day.dt.isocalendar()
    out = pd.DataFrame({"start": t, "day": day, "hour": t.dt.hour, "dow": day.dt.day_of_week,
                        "isoweek": iso["week"].astype("int64").to_numpy(), "month": day.dt.month,
                        "year": iso["year"].astype("int64").to_numpy() if gi == 2 else day.dt.year})
    if gi <= 2:
        out["ferie"], out["vac"] = cal_lookup(day)
    return out


def build_obs(src: pd.DataFrame, var: str, sp: str, grain: str, brute: bool) -> pd.DataFrame:
    """Observations à la maille demandée : moyenne des mesures disponibles + effectifs."""
    if brute:
        cols = ["start", "day", "hour", "dow", "isoweek", "month", "year", "sens", "iu_ac", "ferie", "vac",
                "etat_barre", "etat_trafic"]
        obs = src[cols].copy()
        v = src[var].astype("float64")
        obs["value"] = v
        obs["n_raw"] = 1
        obs["n_valid"] = np.isfinite(v.to_numpy()).astype("int64")
        obs["coverage"] = obs["n_valid"].astype("float64")
        obs["sp"] = src["iu_ac"]
        obs["t"] = src["start"]
        return obs
    n = len(src)
    if sp == "troncon":
        spk = src["iu_ac"].array
    elif sp == "sens":
        spk = src["sens"].array
    else:
        spk = pd.Categorical.from_codes(np.zeros(n, dtype="int8"), ["Périphérique entier"])
    tmp = pd.DataFrame({"sp": spk, "t": time_key(src, grain).to_numpy(), "v": src[var].to_numpy(dtype="float64")})
    res = tmp.groupby(["sp", "t"], observed=True, sort=False)["v"].agg(["mean", "count", "size"]).reset_index()
    obs = attrs_from_time(res["t"], GRAINS.index(grain))
    obs["sp"] = res["sp"].array
    obs["t"] = res["t"].to_numpy()
    obs["value"] = res["mean"].to_numpy()
    obs["n_valid"] = res["count"].to_numpy()
    obs["n_raw"] = res["size"].to_numpy()
    obs["coverage"] = obs["n_valid"] / obs["n_raw"]
    if sp == "troncon":
        obs["iu_ac"] = res["sp"].astype(str).to_numpy()
        obs["sens"] = obs["iu_ac"].map(INFO["troncon_sens"])
    elif sp == "sens":
        obs["sens"] = res["sp"].astype(str).to_numpy()
    return obs


def roll(lower: pd.DataFrame, key) -> pd.DataFrame:
    """Niveau supérieur : moyenne des valeurs du niveau inférieur, nombre de sous-périodes avec valeur."""
    tmp = pd.DataFrame({"sp": lower["sp"].array, "k": np.asarray(key), "value": lower["value"].to_numpy(),
                        "n_raw": lower["n_raw"].to_numpy(), "n_valid": lower["n_valid"].to_numpy()})
    out = tmp.groupby(["sp", "k"], observed=True, sort=False).agg(
        value=("value", "mean"), n_sub=("value", "count"), n_raw=("n_raw", "sum"),
        n_valid=("n_valid", "sum")).reset_index()
    return out.rename(columns={"k": "t"})


def week_start(t: pd.Series) -> pd.Series:
    return t - pd.to_timedelta(t.dt.day_of_week, unit="D")


def month_start(t: pd.Series) -> pd.Series:
    return t - pd.to_timedelta(t.dt.day - 1, unit="D")


def build_norm(base: pd.DataFrame, var: str, sp: str, norm: str, thr: float) -> tuple[pd.DataFrame, dict]:
    """Coefficients calculés période réelle par période réelle, dénominateur sur la période de référence."""
    num_lvl = NORMS[norm][0]
    H = build_obs(base, var, sp, "heure", brute=False)
    n_h0 = len(H)
    if thr > 0:
        H = H[H["coverage"] >= thr].reset_index(drop=True)
    D = roll(H, H["t"].dt.normalize())
    if num_lvl == "heure":
        N, pk = H[["sp", "t", "value", "n_raw", "n_valid"]], H["t"].dt.normalize()
        P = D.copy()
        P["expected"] = 24
    elif num_lvl == "jour":
        N, pk = D, week_start(D["t"])
        P = roll(D, pk)
        P["expected"] = 7
    elif num_lvl == "semaine":
        W = roll(D, week_start(D["t"]))
        N, pk = W, W["t"].dt.isocalendar()["year"].astype("int64").to_numpy()
        P = roll(W, pk)
        P["expected"] = P["t"].map(lambda y: pd.Timestamp(int(y), 12, 28).isocalendar()[1])
    else:
        M = roll(D, month_start(D["t"]))
        N, pk = M, M["t"].dt.year.to_numpy()
        P = roll(M, pk)
        P["expected"] = 12
    P = P.rename(columns={"t": "pk", "value": "den", "n_sub": "n_sub_ref"})
    N = N.assign(pk=np.asarray(pk))
    J = N.merge(P[["sp", "pk", "den", "n_sub_ref", "expected"]], on=["sp", "pk"], how="left",
                validate="many_to_one")
    den = J["den"].astype("float64")
    ok = np.isfinite(den) & (den != 0)
    obs = attrs_from_time(J["t"], GRAINS.index(num_lvl))
    obs["value"] = safe_div(J["value"], den.where(ok)).to_numpy()
    obs["valeur non normalisée"] = J["value"].to_numpy()
    obs["dénominateur"] = den.to_numpy()
    obs["sp"] = J["sp"].array
    obs["n_raw"] = J["n_raw"].to_numpy()
    obs["n_valid"] = J["n_valid"].to_numpy()
    obs["coverage"] = safe_div(obs["n_valid"], obs["n_raw"]).to_numpy()
    obs["complete"] = (J["n_sub_ref"] == J["expected"]).to_numpy()
    if sp == "troncon":
        obs["iu_ac"] = J["sp"].astype(str).to_numpy()
        obs["sens"] = obs["iu_ac"].map(INFO["troncon_sens"])
    elif sp == "sens":
        obs["sens"] = J["sp"].astype(str).to_numpy()
    info = {"périodes de référence": len(P), "périodes incomplètes": int((P["n_sub_ref"] != P["expected"]).sum()),
            "obs dans une période incomplète": int((~obs["complete"]).sum()),
            "coefficients non calculés (dénominateur nul ou manquant)": int((~ok).sum()),
            "obs horaires retirées par le seuil de couverture": n_h0 - len(H),
            "référence": NORMS[norm][1]}
    return obs, info


def display_filter(obs: pd.DataFrame, gi: int, months, dows, h_min, h_max, ferie, vac):
    """Filtres d'affichage appliqués aux coefficients (après calcul des dénominateurs)."""
    m = obs["month"].isin([MONTHS.index(x) + 1 for x in months]).to_numpy().copy()
    applied = ["mois" + (" (mois du lundi)" if gi == 2 else "")]
    ignored = []
    if gi == 0:
        m &= obs["hour"].between(int(h_min), int(h_max)).to_numpy()
        applied.append("heures")
    else:
        ignored.append("heures")
    if gi <= 1:
        m &= obs["dow"].isin([DOW.index(x) for x in dows]).to_numpy()
        m &= obs["ferie"].isin(ferie).to_numpy(dtype=bool, na_value=False)
        m &= obs["vac"].isin(vac).to_numpy(dtype=bool, na_value=False)
        applied += ["jours", "férié", "type de semaine"]
    elif gi == 2:
        m &= obs["vac"].isin(vac).to_numpy(dtype=bool, na_value=False)
        applied.append("type de semaine (lundi)")
        ignored += ["jours", "férié"]
    else:
        ignored += ["jours", "férié", "type de semaine"]
    return obs[m], applied, ignored


def group_stats(obs: pd.DataFrame, keys: list[pd.Series]) -> pd.DataFrame:
    """Statistiques exactes par combinaison de dimensions, sur les observations (préagrégées ou non)."""
    v = obs["value"].astype("float64")
    gv = v.groupby(keys, observed=True, sort=True)
    out = pd.DataFrame({"obs préagrégées": gv.size(), "obs avec valeur": gv.count()})
    out["obs sans valeur"] = out["obs préagrégées"] - out["obs avec valeur"]
    out["lignes brutes"] = obs["n_raw"].groupby(keys, observed=True, sort=True).sum()
    out["mesures brutes valides"] = obs["n_valid"].groupby(keys, observed=True, sort=True).sum()
    out["mesures brutes manquantes"] = out["lignes brutes"] - out["mesures brutes valides"]
    out["% mesures brutes manquantes"] = 100 * safe_div(out["mesures brutes manquantes"], out["lignes brutes"])
    out["couverture mesures (%)"] = 100 * safe_div(out["mesures brutes valides"], out["lignes brutes"])
    out["moyenne"] = gv.mean()
    out["médiane"] = gv.median()
    out["variance"] = gv.var(ddof=1)
    out["écart-type"] = gv.std(ddof=1)
    out["CV"] = safe_div(out["écart-type"], out["moyenne"])
    out["min"] = gv.min()
    out["max"] = gv.max()
    q = gv.quantile([p for _, p in QS]).unstack(level=-1)
    q.columns = [n for n, _ in QS]
    out = out.join(q)
    out["IQR"] = out["P75"] - out["P25"]
    return out


def rgba(color: str, a: float) -> str:
    """'#RRGGBB' -> 'rgba(r,g,b,a)'."""
    h = color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def plot_stats(table: pd.DataFrame, x: str, s1: str | None, s2: str | None, chart: str, center: str,
               bands: list[str], stats: list[str], layout: str, max_mod: int, normalized: bool):
    """Graphique à partir du tableau statistique (aucun recalcul)."""
    t = table.reset_index()
    notes = []
    for d in (s1, s2):
        if d:
            n_all = t[d].nunique()
            if n_all > max_mod:
                top = t.groupby(d, observed=True)["obs avec valeur"].sum().nlargest(int(max_mod)).index
                t = t[t[d].isin(top)]
                notes.append(f"« {d} » : {int(max_mod)} modalités affichées sur {n_all} (les plus fournies) ; "
                             "tableau complet.")
    if t.empty:
        raise ValueError("Rien à afficher.")
    xcat = not (pd.api.types.is_numeric_dtype(t[x]) or pd.api.types.is_datetime64_any_dtype(t[x]))
    xorder = [str(v) for v in pd.unique(t[x])]
    if xcat:
        t[x] = t[x].astype(str)
    series_dims = [d for d in (s1, s2) if d]
    facet = None
    if layout == "Sous-graphiques" and series_dims and chart != "Heatmap":
        facet, series_dims = series_dims[-1], series_dims[:-1]
    t["_serie"] = t[series_dims].astype(str).agg(" | ".join, axis=1) if series_dims else "ensemble"
    t["_facet"] = t[facet].astype(str) if facet else ""
    series = list(pd.unique(t["_serie"]))
    facets = list(pd.unique(t["_facet"]))
    if len(series) > MAX_SERIES:
        raise ValueError(f"{len(series)} séries : réduire les modalités (max {MAX_SERIES}).")
    if len(facets) > MAX_FACETS:
        raise ValueError(f"{len(facets)} sous-graphiques : réduire les modalités (max {MAX_FACETS}).")
    if not stats and chart in ("Courbes des statistiques", "Barres", "Heatmap"):
        raise ValueError("Sélectionner au moins une statistique.")
    if chart == "Heatmap":
        if not series_dims:
            raise ValueError("La heatmap nécessite au moins une dimension secondaire.")
        col = STAT_COLS[stats[0]]
        z = t.set_index(["_serie", x])[col].unstack(x)
        if xcat:
            z = z.reindex(columns=[c for c in xorder if c in z.columns])
        z = z.reindex(index=series)
        fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=[str(c) for c in z.columns], y=list(z.index),
                                   colorbar_title=stats[0],
                                   hovertemplate="X=%{x}<br>série=%{y}<br>valeur=%{z:.4g}<extra></extra>"))
        if normalized:
            notes.append("Profil normalisé : valeur de référence = 1.")
        return fig, notes
    palette = px.colors.qualitative.Plotly + px.colors.qualitative.D3
    color = {sv: palette[i % len(palette)] for i, sv in enumerate(series)}
    fig = make_subplots(rows=len(facets), cols=1, shared_xaxes=True,
                        subplot_titles=[f"{facet} = {f}" for f in facets] if facet else None,
                        vertical_spacing=min(0.06, 0.5 / max(len(facets), 1)))
    hover = ("<b>%{fullData.name}</b><br>X = %{x}<br>"
             + "<br>".join(f"{c} = %{{customdata[{i}]:{f}}}" for i, (c, f) in enumerate(HOVER_COLS))
             + "<extra></extra>")
    hcols = [c for c, _ in HOVER_COLS]
    for fi, fv in enumerate(facets, 1):
        for sv in series:
            g = t[(t["_facet"] == fv) & (t["_serie"] == sv)]
            if g.empty:
                continue
            c = color[sv]
            cd = g[hcols].to_numpy()
            show = fi == 1
            if chart.startswith("Dispersion"):
                for bname, lo_c, hi_c, a in BANDS:
                    if bname not in bands:
                        continue
                    if lo_c is None:
                        lo, hi = g["moyenne"] - g["écart-type"], g["moyenne"] + g["écart-type"]
                    else:
                        lo, hi = g[lo_c], g[hi_c]
                    fig.add_trace(go.Scatter(x=g[x], y=hi, mode="lines", line=dict(width=0, color=c),
                                             showlegend=False, legendgroup=sv, hoverinfo="skip"), row=fi, col=1)
                    fig.add_trace(go.Scatter(x=g[x], y=lo, mode="lines", line=dict(width=0, color=c),
                                             fill="tonexty", fillcolor=rgba(c, a), name=f"{sv} — {bname}",
                                             showlegend=False, legendgroup=sv, hoverinfo="skip"), row=fi, col=1)
                ccol = "moyenne" if center == "Moyenne" else "médiane"
                fig.add_trace(go.Scatter(x=g[x], y=g[ccol], mode="lines+markers" if len(g) < 200 else "lines",
                                         line=dict(color=c, width=2), name=sv, legendgroup=sv, showlegend=show,
                                         customdata=cd, hovertemplate=hover), row=fi, col=1)
            elif chart == "Courbes des statistiques":
                for j, st in enumerate(stats):
                    fig.add_trace(go.Scatter(x=g[x], y=g[STAT_COLS[st]], mode="lines",
                                             line=dict(color=c, dash=DASHES[j % len(DASHES)]),
                                             name=f"{sv} — {st}", legendgroup=f"{sv} — {st}", showlegend=show,
                                             customdata=cd, hovertemplate=hover), row=fi, col=1)
            elif chart == "Barres":
                fig.add_trace(go.Bar(x=g[x], y=g[STAT_COLS[stats[0]]], marker_color=c, name=sv, offsetgroup=sv,
                                     legendgroup=sv, showlegend=show, customdata=cd, hovertemplate=hover),
                              row=fi, col=1)
            else:  # Boxplot à partir des quantiles exacts
                fig.add_trace(go.Box(x=g[x], q1=g["P25"], median=g["médiane"], q3=g["P75"], lowerfence=g["min"],
                                     upperfence=g["max"], mean=g["moyenne"], name=sv, marker_color=c,
                                     offsetgroup=sv, legendgroup=sv, showlegend=show, boxpoints=False),
                              row=fi, col=1)
    if xcat:
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=xorder)
    fig.update_layout(barmode="group", boxmode="group")
    if normalized:
        fig.add_hline(y=1, line_dash="dot", line_color="grey", row="all", col=1)
    return fig, notes


def run_stats(date_start, date_end, years, months, dows, h_min, h_max, sens, troncons, barre, trafic, ferie, vac,
              var_label, maille, cov_min, norm, nspace, excl_incomplete, x, s1, s2, max_mod, stats, chart, center,
              bands, layout):
    """Onglet « Dispersion et profils » : calcul déclenché uniquement par le bouton."""
    t0 = time.perf_counter()
    empty = go.Figure()
    var = NUM_METRIC[var_label]
    s1 = None if s1 == NO_DIM else s1
    s2 = None if s2 == NO_DIM else s2
    if s2 and not s1:
        s1, s2 = s2, None
    dims = [d for d in (x, s1, s2) if d]
    lines = []
    try:
        if len(set(dims)) < len(dims):
            raise ValueError("Une même dimension est sélectionnée plusieurs fois.")
        sp, gi, brute = context(maille, norm, nspace)
        err = check_dims(dims, sp, gi, brute)
        if err:
            raise ValueError(err)
        normalized = norm != "Aucune"
        if not normalized:
            src, e = apply_filters(date_start, date_end, years, months, dows, h_min, h_max, sens, troncons,
                                   barre, trafic, ferie, vac, display=True)
            if src is None:
                raise ValueError(e)
            obs = build_obs(src, var, sp, GRAINS[gi], brute)
            n0 = len(obs)
            if cov_min > 0:
                obs = obs[obs["coverage"] >= cov_min]
            lines.append(f"**Maille** : {maille} | obs préagrégées : {n0:,} | retirées par le seuil de "
                         f"couverture ({cov_min:.2f}) : {n0 - len(obs):,}")
        else:
            src, e = apply_filters(date_start, date_end, years, months, dows, h_min, h_max, sens, troncons,
                                   barre, trafic, display=False)
            if src is None:
                raise ValueError(e)
            obs, ninfo = build_norm(src, var, sp, norm, cov_min)
            n0 = len(obs)
            obs, applied, ignored = display_filter(obs, gi, months, dows, h_min, h_max, ferie, vac)
            n_disp = len(obs)
            n_inc = int((~obs["complete"]).sum())
            if excl_incomplete:
                obs = obs[obs["complete"]]
            lines.append(f"**{norm}** ({nspace}) | dénominateur : moyenne de la {ninfo['référence']} réelle, "
                         "calculée avant les filtres d'affichage (maille d'observation ignorée).")
            lines.append(" | ".join(f"{k} : {v:,}" for k, v in ninfo.items() if k != "référence"))
            lines.append(f"Coefficients calculés : {n0:,} | après filtres d'affichage : {n_disp:,} | "
                         f"dans une période de référence incomplète : {n_inc:,} "
                         f"({'exclus' if excl_incomplete else 'conservés'})")
            lines.append(f"Filtres d'affichage appliqués : {', '.join(applied)} ; sans objet à cette maille : "
                         f"{', '.join(ignored) or 'aucun'}")
        if obs.empty:
            raise ValueError("Aucune observation après préagrégation et filtres.")
        keys = [dim(obs, d) for d in dims]
        table = group_stats(obs, keys)
        fig, notes = plot_stats(table, x, s1, s2, chart, center, bands or [], stats or [], layout, int(max_mod),
                                normalized)
    except ValueError as err_:
        return empty, f"**Combinaison impossible : {err_}**", pd.DataFrame(), None
    title = f"{'Coefficient ' if normalized else ''}{var_label} — {chart}"
    n_sub = len(fig.layout.annotations or []) if layout == "Sous-graphiques" else 0
    fig.update_layout(title=title, height=max(650, 260 * n_sub),
                      hovermode="closest", legend_title_text=" | ".join(d for d in (s1, s2) if d))
    kv = int(np.isfinite(src[var].to_numpy(dtype="float64")).sum())
    head = (f"**Lignes brutes sélectionnées** : {len(src):,} | **Tronçons** : {src['iu_ac'].nunique():,} | "
            f"**{var} valides** : {kv:,} | manquants : {len(src) - kv:,} ({100 * (len(src) - kv) / len(src):.2f} %)")
    lines = [head] + lines + [f"Observations utilisées : {len(obs):,} | avec valeur : "
                              f"{int(np.isfinite(obs['value'].to_numpy(dtype='float64')).sum()):,}"] + notes
    lines.append("Statistiques exactes sur toutes les observations retenues (aucun échantillonnage). "
                 f"Temps de calcul : {time.perf_counter() - t0:.2f} s")
    out = table.reset_index()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].astype(str)
    path = Path(tempfile.gettempdir()) / "eda_periph_statistiques.csv"
    out.to_csv(path, index=False, sep=";", encoding="utf-8-sig")
    return fig, "  \n".join(lines), out, str(path)


def update_dims(maille, norm, nspace, x, s1, s2):
    """Ne propose que les dimensions qui existent encore à la maille choisie."""
    sp, gi, brute = context(maille, norm, nspace)
    ok = [d for d in DIMS if not check_dims([d], sp, gi, brute)]
    return (gr.update(choices=ok, value=x if x in ok else ok[0]),
            gr.update(choices=[NO_DIM] + ok, value=s1 if (s1 in ok or s1 == NO_DIM) else NO_DIM),
            gr.update(choices=[NO_DIM] + ok, value=s2 if (s2 in ok or s2 == NO_DIM) else NO_DIM))


# =========================================================================== interface
def build_ui() -> gr.Blocks:
    """Construit l'interface Gradio."""
    d = defaults()
    with gr.Blocks(title="Explorateur — périphérique parisien") as app:
        gr.Markdown(
            f"## Explorateur des comptages horaires du périphérique\n"
            f"{INFO['lignes']:,} lignes chargées en {INFO['load_s']:.1f} s | "
            f"t_1h non parsables : {INFO['t_1h non parsables']:,} | q non numériques : {INFO['q non numériques']:,} | "
            f"k non numériques : {INFO['k non numériques']:,}  \n"
            "Regroupements temporels sur l'heure de **début** de comptage (t_1h − 1 h), heure murale sans fuseau.  \n"
            f"{CAL['msg']} | lignes de trafic hors calendrier : {int((DF['vac'] == OUT_CAL).sum()):,}")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                gr.Markdown("### Filtres")
                with gr.Accordion("Période", open=True):
                    date_start = gr.Textbox(d["date_start"], label="Date de début (AAAA-MM-JJ, heure de début)")
                    date_end = gr.Textbox(d["date_end"], label="Date de fin (AAAA-MM-JJ, incluse)")
                    years = gr.CheckboxGroup(d["years"], value=d["years"], label="Années")
                    months = gr.CheckboxGroup(MONTHS, value=d["months"], label="Mois")
                    dows = gr.CheckboxGroup(DOW, value=d["dows"], label="Jours de la semaine")
                    h_min = gr.Slider(0, 23, value=0, step=1, label="Heure de début minimale")
                    h_max = gr.Slider(0, 23, value=23, step=1, label="Heure de début maximale")
                with gr.Accordion("Réseau", open=True):
                    sens = gr.CheckboxGroup(["PI", "PE"], value=d["sens"], label="Sens")
                    troncons = gr.Dropdown(troncon_choices(), value=[], multiselect=True,
                                           label="Tronçons (vide = tous)")
                with gr.Accordion("États", open=True):
                    barre = gr.CheckboxGroup(barre_choices(), value=d["barre"], label="États de l'arc")
                    trafic = gr.CheckboxGroup(trafic_choices(), value=d["trafic"], label="États du trafic")
                with gr.Accordion("Calendrier", open=True):
                    ferie = gr.CheckboxGroup(d["ferie"], value=d["ferie"], label="Jour férié")
                    vac = gr.CheckboxGroup(d["vac"], value=d["vac"], label="Type de semaine (vacances)")
                reset = gr.Button("Réinitialiser les filtres")
            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab("Explorateur"):
                        with gr.Row():
                            metric = gr.Dropdown(METRICS, value=METRICS[0], label="Variable")
                            agg = gr.Dropdown(AGGS, value="Moyenne", label="Agrégation")
                            chart = gr.Dropdown(CHARTS, value="Courbes", label="Graphique")
                        with gr.Row():
                            x = gr.Dropdown(DIMS, value="Heure de la journée", label="Dimension X")
                            s = gr.Dropdown([NO_DIM] + DIMS, value=NO_DIM, label="Dimension secondaire (séries)")
                            bins = gr.Slider(10, 300, value=100, step=10, label="Nombre de classes", visible=False)
                            max_points = gr.Slider(5_000, 300_000, value=50_000, step=5_000,
                                                   label="Points affichés max (échantillon reproductible)",
                                                   visible=False)
                        go_btn = gr.Button("Générer le graphique", variant="primary")
                        plot = gr.Plot(label="Graphique")
                        summary = gr.Markdown()
                        table = gr.Dataframe(label="Résultats agrégés", wrap=True)
                        csv = gr.File(label="Export CSV du tableau agrégé")
                    with gr.Tab("Dispersion et profils"):
                        with gr.Row():
                            with gr.Accordion("Maille d'observation", open=True):
                                st_maille = gr.Dropdown(MAILLES, value=MAILLES[0], label="Maille d'observation")
                                st_cov = gr.Slider(0, 1, value=0, step=0.05,
                                                   label="Couverture minimale d'une observation (0 = aucun seuil)")
                            with gr.Accordion("Normalisation", open=True):
                                st_norm = gr.Dropdown(list(NORMS), value="Aucune", label="Profil normalisé")
                                st_nspace = gr.Radio(list(SPATIAL), value="Périphérique entier",
                                                     label="Niveau spatial des coefficients")
                                st_excl = gr.Checkbox(False, label="Exclure les périodes de référence incomplètes")
                        with gr.Row():
                            with gr.Accordion("Dimensions de regroupement", open=True):
                                st_x = gr.Dropdown(DIMS, value="Heure de la journée", label="Dimension X")
                                st_s1 = gr.Dropdown([NO_DIM] + DIMS, value=NO_DIM, label="Dimension secondaire 1")
                                st_s2 = gr.Dropdown([NO_DIM] + DIMS, value=NO_DIM, label="Dimension secondaire 2")
                                st_mod = gr.Slider(1, MAX_SERIES, value=12, step=1,
                                                   label="Modalités affichées max par dimension secondaire")
                            with gr.Accordion("Statistiques", open=True):
                                st_var = gr.Radio(list(NUM_METRIC), value=list(NUM_METRIC)[0], label="Variable")
                                st_stats = gr.CheckboxGroup(list(STAT_COLS), value=["Moyenne", "Médiane"],
                                                            label="Statistiques (courbes, barres, heatmap)")
                        with gr.Accordion("Visualisation", open=True):
                            with gr.Row():
                                st_chart = gr.Dropdown(STAT_CHARTS, value=STAT_CHARTS[0], label="Graphique")
                                st_center = gr.Radio(["Moyenne", "Médiane"], value="Médiane", label="Courbe centrale")
                                st_layout = gr.Radio(["Superposé", "Sous-graphiques"], value="Superposé",
                                                     label="Disposition (sous-graphiques selon la dernière dimension "
                                                           "secondaire)")
                            st_bands = gr.CheckboxGroup([b[0] for b in BANDS], value=["P25–P75", "P10–P90"],
                                                        label="Bandes de dispersion")
                        st_btn = gr.Button("Générer le graphique", variant="primary")
                        st_plot = gr.Plot(label="Graphique")
                        st_summary = gr.Markdown()
                        st_table = gr.Dataframe(label="Tableau statistique", wrap=True)
                        st_csv = gr.File(label="Export CSV du tableau statistique")
        filters = [date_start, date_end, years, months, dows, h_min, h_max, sens, troncons, barre, trafic, ferie, vac]
        inputs = filters + [metric, agg, chart, x, s, bins, max_points]
        go_btn.click(run, inputs=inputs, outputs=[plot, summary, table, csv])
        chart.change(chart_visibility, inputs=chart, outputs=[agg, x, bins, max_points])
        st_inputs = filters + [st_var, st_maille, st_cov, st_norm, st_nspace, st_excl, st_x, st_s1, st_s2, st_mod,
                               st_stats, st_chart, st_center, st_bands, st_layout]
        st_btn.click(run_stats, inputs=st_inputs, outputs=[st_plot, st_summary, st_table, st_csv])
        for comp in (st_maille, st_norm, st_nspace):
            comp.change(update_dims, inputs=[st_maille, st_norm, st_nspace, st_x, st_s1, st_s2],
                        outputs=[st_x, st_s1, st_s2])
        reset.click(lambda: (d["date_start"], d["date_end"], d["years"], d["months"], d["dows"], 0, 23,
                             d["sens"], [], d["barre"], d["trafic"], d["ferie"], d["vac"]),
                    outputs=filters)
    return app


def main() -> int:
    global DF, INFO, CAL
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parquet", type=Path, default=PARQUET)
    parser.add_argument("--calendrier", type=Path, default=CAL_PATH)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not args.parquet.exists():
        print(f"Fichier introuvable : {args.parquet}")
        return 1
    print(f"Chargement de {args.parquet} ...")
    DF, INFO = load(args.parquet)
    print(f"{len(DF):,} lignes chargées en {INFO['load_s']:.1f} s")
    CAL = load_calendar(args.calendrier)
    n_before = len(DF)
    DF["ferie"], DF["vac"] = cal_lookup(DF["day"])  # jointure gauche par date (une valeur par ligne)
    assert len(DF) == n_before
    print(CAL["msg"])
    print(f"Lignes de trafic hors calendrier : {int((DF['vac'] == OUT_CAL).sum()):,}")
    build_ui().launch(server_name="127.0.0.1", server_port=args.port, share=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
