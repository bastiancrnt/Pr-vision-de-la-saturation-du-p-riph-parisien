"""Bloc 3 — Influence du calendrier (vacances, fériés, ponts, interactions, similarité calendaire).

Question : quelles caractéristiques calendaires apportent une information supplémentaire par rapport à la
saisonnalité annuelle ?

Références de mesure d'un effet (une valeur par unité-semaine) :
- R0 brut : niveau y (points de k), sans contrôle ;
- R1 normalisé par année : y / L_sa - 1 (contient encore la saisonnalité) ;
- R2 écart à la saisonnalité lisse des autres années : y / (L x S_lisse) - 1, S_lisse = Fourier (K faible) ajusté
  sans l'année de la semaine ; une harmonique faible ne suit pas les ruptures brèves (fériés, débuts de vacances) ;
- R3 écart aux semaines ordinaires voisines de la même période : y / moyenne(y des semaines ordinaires à +/- h
  semaines) - 1 (ordinaire : catégorie « normale », sans férié ni pont) ;
- R4 contraste entre années à semaine ISO égale : z(année avec la caractéristique) - z(année sans), pour les
  caractéristiques binaires dont la présence varie d'une année à l'autre à la même semaine ISO (fériés mobiles ou
  tombant en week-end, ponts, vacances décalées).
Les effets sont des associations descriptives : aucune relation causale n'est établie.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.weekly_stats import profiles as P
from periph.weekly_stats import tools as T
from periph.weekly_stats import viz as V
from periph.weekly_stats.b1_structure import prepared
from periph.weekly_stats.data import VACATION_PHASES, VACATION_TYPES

REF_LABEL = {"R0": "brut (points de k)", "R1": "normalisé par année", "R2": "écart à la saisonnalité lisse",
             "R3": "écart aux semaines ordinaires voisines", "R4": "contraste entre années (même semaine ISO)"}
TYPE_COLORS = dict(zip(VACATION_TYPES, ["#1f5fbf", "#13868f", "#1a9e5c", "#e8731a", "#8f5a00", "#7f7f7f"]))
REF_MARKER = {"R2": ("o", "#1f5fbf"), "R3": ("s", "#e8731a"), "R4": ("^", "#1a9e5c")}


# =========================================================================== références
def with_references(panel, approach: str) -> pd.DataFrame:
    cfg = panel.cfg
    c = cfg.calendar
    z, _, _ = prepared(panel, approach)
    z = z[np.isfinite(z["y"])].copy()
    z["R0"] = z["y"]
    z["R1"] = z["z"] - 1 if cfg.normalization.main == "multiplicative" else z["z"] / z["L"]
    loyo = P.loyo_reference(z, cfg.profile_years(), c.reference_fourier_harmonics)
    z = z.merge(loyo, on=["unit_id", "week_start"], how="left")
    z["R2"] = z["y"] / (z["L_loyo"] * z["ref_S"]) - 1
    z["zl"] = z["y"] / z["L_loyo"]                       # forme de l'année (niveau de l'année supposé connu)
    z["R3"] = _local_reference(z, c.local_half_window, c.local_min_neighbours)
    z["block"] = T.week_blocks(z["week_start"], cfg.uncertainty.block_weeks)
    return z


def _local_reference(z: pd.DataFrame, h: int, min_n: int) -> np.ndarray:
    out = np.full(len(z), np.nan)
    for _, g in z.groupby("unit_id"):
        s = pd.Series(g["y"].to_numpy(), index=g["week_idx"].to_numpy())
        o = pd.Series(g["ordinary"].to_numpy(bool), index=g["week_idx"].to_numpy())
        so = s.where(o)
        tot = pd.Series(0.0, index=s.index)
        cnt = pd.Series(0, index=s.index)
        for j in list(range(-h, 0)) + list(range(1, h + 1)):
            v = so.reindex(s.index + j).to_numpy()
            ok = np.isfinite(v)
            tot += np.where(ok, v, 0.0)
            cnt += ok.astype(int)
        ref = np.where(cnt >= min_n, tot / cnt.clip(lower=1), np.nan)
        out[g.index.to_numpy()] = s.to_numpy() / ref - 1
    return out


# =========================================================================== familles de modalités
def families(df: pd.DataFrame) -> dict[str, pd.Series]:
    cat = df["vacation_week_category"].astype(str)
    typ = df["vacation_type"].astype(str)
    is_vac = df["is_vacation_week"].astype(bool)
    hw = df["has_holiday_weekday"].astype(bool)
    br = df["has_bridge"].astype(bool)
    nhw = df["n_holidays_weekday"].clip(upper=2).astype(int).astype(str).str.replace("2", "2+")
    f = {}
    f["ordinaire (référence)"] = pd.Series(np.where(df["ordinary"], "semaine ordinaire", None), index=df.index)
    f["vacances : phase x type"] = pd.Series(np.where(cat.isin(VACATION_PHASES), cat + " | " + typ, None), index=df.index)
    f["vacances : phase"] = pd.Series(np.where(cat != "nan", cat, None), index=df.index)
    f["vacances : phase x jours de vacances"] = pd.Series(
        np.where(cat.isin(VACATION_PHASES), cat + " | " + df["vacation_days_class"].astype(str) + " j", None),
        index=df.index)
    f["fériés : nombre en semaine"] = pd.Series("férié(s) en semaine : " + nhw, index=df.index)
    f["fériés : position"] = pd.Series(np.where(df["has_holiday"], "férié " + df["holiday_position"].astype(str), None),
                                       index=df.index)
    f["fériés : identité (semaine à un seul férié en semaine)"] = pd.Series(
        np.where((df["n_holidays_weekday"] == 1), df["holiday_names_weekday"].astype(str), None), index=df.index)
    f["fériés : semaine adjacente"] = pd.Series(np.select(
        [~hw & df["next_holiday_weekday"].astype(bool), ~hw & df["prev_holiday_weekday"].astype(bool)],
        ["semaine précédant un férié", "semaine suivant un férié"], default=""), index=df.index)
    f["ponts : position"] = pd.Series(np.where(br, "pont " + df["bridge_position"].astype(str), None), index=df.index)
    f["ponts : pont scolaire"] = pd.Series(np.where(df["has_school_bridge"], "pont scolaire", None), index=df.index)
    f["ponts : effet additionnel (semaines avec férié en semaine)"] = pd.Series(
        np.where(hw, np.where(br, "férié + pont", "férié sans pont"), None), index=df.index)
    f["interaction : férié x vacances"] = pd.Series(
        np.where(hw, np.where(is_vac, "férié pendant les vacances", "férié hors vacances"), None), index=df.index)
    f["interaction : pont x vacances"] = pd.Series(
        np.where(br, np.where(is_vac, "pont pendant les vacances", "pont hors vacances"), None), index=df.index)
    f["interaction : plusieurs fériés"] = pd.Series(
        np.where(df["n_holidays"] >= 2, "au moins 2 fériés", np.where(df["n_holidays"] == 1, "1 férié", None)),
        index=df.index)
    f["interaction : saison x vacances"] = pd.Series(
        np.where(is_vac, "vacances | " + df["season"].astype(str), "hors vacances | " + df["season"].astype(str)),
        index=df.index)
    return {k: v.where(v.notna() & ~v.astype(str).isin(["None", "", "nan"])) for k, v in f.items()}


def effects(df: pd.DataFrame, ref: str, cfg, group_cols: list[str]) -> pd.DataFrame:
    """Statistiques d'effet par famille et modalité (IC bootstrap en grappes de blocs de semaines, BH par famille)."""
    u = cfg.uncertainty
    st = cfg.stats
    rows = []
    for keys, g in df.groupby(group_cols, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        fam = families(g)
        base = g.loc[g["ordinary"], ref].mean()
        for fname, lab in fam.items():
            sub = g.assign(_m=lab)[[ref, "_m", "block", "week_start", "iso_year", "unit_id"]].dropna(subset=["_m"])
            sub = sub[np.isfinite(sub[ref])]
            for m, gm in sub.groupby("_m"):
                v = gm[ref].to_numpy()
                lo, hi, p = T.cluster_bootstrap(v, gm["block"].to_numpy(), "mean", u.n_boot, u.seed, u.ci_level)
                nw, ny = gm["week_start"].nunique(), gm["iso_year"].nunique()
                rows.append({**dict(zip(group_cols, keys)), "référence": ref, "famille": fname, "modalité": m,
                             "n_obs": len(v), "n_semaines": nw, "n_annees": ny, "n_unites": gm["unit_id"].nunique(),
                             "moyenne": v.mean(), "mediane": np.median(v), "ecart_type": v.std(ddof=1) if len(v) > 1 else np.nan,
                             "q10": np.quantile(v, 0.1), "q90": np.quantile(v, 0.9), "ic_bas": lo, "ic_haut": hi,
                             "p_boot": p, "ecart_vs_ordinaire": v.mean() - base if np.isfinite(base) else np.nan,
                             "effectif_suffisant": bool(nw >= st.min_weeks and ny >= st.min_years)})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["q_bh"] = np.nan
    for _, idx in t.groupby(group_cols + ["référence", "famille"]).groups.items():
        sub = t.loc[idx]
        ok = (sub["effectif_suffisant"] & (sub["modalité"] != "semaine ordinaire")).to_numpy()
        t.loc[sub.index[ok], "q_bh"] = T.bh_fdr(sub["p_boot"].to_numpy()[ok])
    t["significatif_fdr"] = t["q_bh"] <= cfg.stats.fdr_alpha
    return t


def cross_year(df: pd.DataFrame, cfg, group_cols: list[str]) -> pd.DataFrame:
    """R4 : contrastes entre années à semaine ISO égale (z de l'année avec la caractéristique - z de l'année sans)."""
    u = cfg.uncertainty
    rows = []
    for keys, g in df.groupby(group_cols, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        g = g[np.isfinite(g["zl"])]
        for feat in cfg.calendar.cross_year_features:
            if feat not in g:
                continue
            a = g[g[feat].astype(bool)][["unit_id", "iso_week", "iso_year", "zl", "block", "week_start"]]
            b = g[~g[feat].astype(bool)][["unit_id", "iso_week", "iso_year", "zl"]]
            m = a.merge(b, on=["unit_id", "iso_week"], suffixes=("", "_sans"))
            m = m[m["iso_year"] != m["iso_year_sans"]]
            if m.empty:
                continue
            c = (m["zl"] - m["zl_sans"]).to_numpy()
            lo, hi, p = T.cluster_bootstrap(c, m["block"].to_numpy(), "mean", u.n_boot, u.seed, u.ci_level)
            nw = m["week_start"].nunique()
            rows.append({**dict(zip(group_cols, keys)), "référence": "R4", "caractéristique": feat, "n_paires": len(c),
                         "n_semaines_avec": nw, "n_annees_avec": m["iso_year"].nunique(), "contraste_moyen": c.mean(),
                         "contraste_median": np.median(c), "ic_bas": lo, "ic_haut": hi, "p_boot": p,
                         "effectif_suffisant": bool(nw >= cfg.stats.min_weeks)})
    t = pd.DataFrame(rows)
    if len(t):
        t["q_bh"] = np.nan
        for _, idx in t.groupby(group_cols).groups.items():
            ok = t.loc[idx, "effectif_suffisant"]
            t.loc[np.asarray(idx)[ok.to_numpy()], "q_bh"] = T.bh_fdr(t.loc[idx, "p_boot"][ok].to_numpy())
    return t


# =========================================================================== construction
def build(w, panel) -> None:
    cfg = panel.cfg
    w.p("Les effets calendaires sont mesurés sur plusieurs références (définies ci-dessous) afin de séparer, autant "
        "que possible, l'effet d'une caractéristique de celui de la saisonnalité. Une semaine de vacances d'été ne "
        "se compare pas à une semaine ordinaire de juin : la référence R2 retire une saisonnalité lisse estimée sans "
        "l'année de la semaine, R3 compare aux semaines ordinaires proches de la même année, R4 compare la même "
        "semaine ISO entre années où la caractéristique diffère.")
    data = {}
    for a in panel.approaches():
        data[a] = w.safe(f"références calendaires ({a})", with_references, panel, a)
    data = {a: d for a, d in data.items() if d is not None}
    if not data:
        return
    w.safe("Effets calendaires", _effects_section, w, panel, data)
    w.safe("Information calendaire incrémentale", _incremental, w, panel, data)
    w.safe("Similarité calendaire", _similarity, w, panel, data)
    w.methods([f"{k} — {v}" for k, v in REF_LABEL.items()] + [
        f"Référence lisse R2 : Fourier à {cfg.calendar.reference_fourier_harmonics} harmoniques sur les années "
        f"{', '.join(map(str, cfg.profile_years()))} sauf l'année de la semaine ; R3 : semaines ordinaires à "
        f"+/- {cfg.calendar.local_half_window} semaines, au moins {cfg.calendar.local_min_neighbours}.",
        f"IC {int(cfg.uncertainty.ci_level * 100)} % : bootstrap en grappes de blocs de {cfg.uncertainty.block_weeks} "
        "semaines consécutives (toutes les unités d'un bloc sont rééchantillonnées ensemble) ; p bootstrap approché ; "
        f"q-valeurs de Benjamini-Hochberg par famille de modalités (seuil {cfg.stats.fdr_alpha}).",
        f"Modalité présentée si au moins {cfg.stats.min_weeks} semaines distinctes et {cfg.stats.min_years} années ; "
        "les autres restent dans les CSV, marquées « effectif insuffisant ».",
        "Information incrémentale : validation croisée en laissant une année de côté sur les années comparatives ; "
        "cible = forme de l'année zl = y / L (niveau de l'année supposé connu, profil de désaisonnalisation estimé "
        "sans cette année) ; les modèles sont descriptifs et ne constituent pas une proposition de modèle.",
        "Similarité : les semaines historiques similaires sont choisies uniquement à partir des descripteurs "
        "calendaires (connus à l'avance), jamais du trafic de la semaine cible."])
    w.warn("la saisonnalité et le calendrier sont fortement confondus (les vacances d'été occupent toujours les mêmes "
           "semaines ISO) : l'effet propre des grandes vacances n'est pas identifiable séparément de la saisonnalité ; "
           "seules les variations entre années (décalages de calendrier) et les ruptures brèves sont informatives. Les "
           "fériés à date fixe changent de jour de la semaine d'une année à l'autre, ce qui rend R4 informatif pour eux.")


def _effects_section(w, panel, data) -> None:
    cfg = panel.cfg
    allt, r4 = [], []
    for a, z in data.items():
        for ref in ("R0", "R1", "R2", "R3"):
            allt.append(effects(z, ref, cfg, ["direction"]).assign(approach=a))
        r4.append(cross_year(z, cfg, ["direction"]).assign(approach=a))
    t = pd.concat(allt, ignore_index=True)
    t = t[["approach"] + [c for c in t.columns if c != "approach"]]
    r4 = pd.concat(r4, ignore_index=True)
    w.csv(t, "effets_calendaires_toutes_references", "effets par approche, sens, référence, famille et modalité")
    w.csv(r4, "contrastes_entre_annees_R4", "contrastes entre années à semaine ISO égale par caractéristique")
    show = ["direction", "famille", "modalité", "n_semaines", "n_annees", "moyenne", "ic_bas", "ic_haut", "q_bh",
            "ecart_vs_ordinaire"]
    ring = t[(t["approach"] == "ring") & t["effectif_suffisant"]]
    w.heading("Vacances scolaires (après contrôle de la saisonnalité)")
    for ref in ("R2", "R3"):
        sub = ring[(ring["référence"] == ref) & ring["famille"].isin(["vacances : phase x type", "vacances : phase",
                                                                      "ordinaire (référence)"])]
        w.table(sub[show], f"Cercles — vacances, référence {ref} ({REF_LABEL[ref]}) ; écart relatif (0,05 = +5 %)",
                f"effets_vacances_{ref}", index_columns=3, max_rows=70, formats={"moyenne": "pct", "ic_bas": "pct",
                                                                                 "ic_haut": "pct",
                                                                                 "ecart_vs_ordinaire": "pct"})
    sub = ring[(ring["référence"] == "R2") & (ring["famille"] == "vacances : phase x jours de vacances")]
    w.table(sub[show], "Cercles — interaction phase des vacances x nombre de jours de vacances effectives (R2)",
            "effets_vacances_jours_R2", index_columns=3, max_rows=60,
            formats={"moyenne": "pct", "ic_bas": "pct", "ic_haut": "pct", "ecart_vs_ordinaire": "pct"})
    w.heading("Jours fériés, ponts et interactions")
    fams = [f for f in t["famille"].unique() if f.startswith(("fériés", "ponts", "interaction"))]
    for ref in ("R2", "R3"):
        sub = ring[(ring["référence"] == ref) & ring["famille"].isin(fams)]
        w.table(sub[show], f"Cercles — fériés, ponts et interactions, référence {ref} ({REF_LABEL[ref]})",
                f"effets_feries_ponts_{ref}", index_columns=3, max_rows=90,
                formats={"moyenne": "pct", "ic_bas": "pct", "ic_haut": "pct", "ecart_vs_ordinaire": "pct"})
    rr = r4[r4["approach"] == "ring"]
    w.table(rr[["direction", "caractéristique", "n_paires", "n_semaines_avec", "n_annees_avec", "contraste_moyen",
                "ic_bas", "ic_haut", "q_bh", "effectif_suffisant"]],
            "Cercles — R4 : contraste de forme entre années à semaine ISO égale (année avec - année sans)",
            "effets_R4_cercles", index_columns=2, formats={"contraste_moyen": "pct", "ic_bas": "pct", "ic_haut": "pct"})
    seg = t[(t["approach"] == "segment") & t["effectif_suffisant"] & t["référence"].isin(["R2", "R3"])]
    if len(seg):
        key = seg[seg["famille"].isin(["vacances : phase", "fériés : position", "ponts : position",
                                       "fériés : nombre en semaine"])]
        w.table(key[["direction", "référence", "famille", "modalité", "n_semaines", "n_unites", "moyenne", "ic_bas",
                     "ic_haut", "q_bh"]], "Tronçons (regroupés par sens, IC en grappes de blocs de semaines) — "
                "principales familles, références R2 et R3", "effets_troncons_principaux", index_columns=4, max_rows=80,
                formats={"moyenne": "pct", "ic_bas": "pct", "ic_haut": "pct"})
    # Robustesse des effets à la série (observations réelles seules).
    sens = []
    for s_ in cfg.data.sensitivity_series:
        try:
            zz = _with_series(panel, "ring", s_)
            sens.append(effects(zz, "R2", cfg, ["direction"]).assign(série=s_))
        except Exception as exc:          # noqa: BLE001
            w.unavailable(f"effets calendaires avec la série {s_}", str(exc))
    if sens:
        base = ring[ring["référence"] == "R2"][["direction", "famille", "modalité", "moyenne"]]
        cmp_ = pd.concat(sens).merge(base, on=["direction", "famille", "modalité"], suffixes=("", "_principale"))
        cmp_ = cmp_[cmp_["effectif_suffisant"]]
        cmp_["ecart"] = cmp_["moyenne"] - cmp_["moyenne_principale"]
        w.csv(cmp_, "effets_sensibilite_series", "effets R2 des cercles selon la série (observations réelles seules)")
        summ = cmp_.groupby(["série", "direction"]).agg(modalites=("modalité", "size"),
                                                        ecart_abs_median=("ecart", lambda s: s.abs().median()),
                                                        ecart_abs_max=("ecart", lambda s: s.abs().max()),
                                                        meme_signe=("ecart", lambda s: np.nan)).reset_index()
        same = cmp_.assign(_s=np.sign(cmp_["moyenne"]) == np.sign(cmp_["moyenne_principale"])).groupby(
            ["série", "direction"])["_s"].mean()
        summ["meme_signe"] = summ.set_index(["série", "direction"]).index.map(same.to_dict())
        w.table(summ, "Sensibilité des effets calendaires (R2, cercles) à la reconstruction : écarts aux effets de la "
                "série principale", "effets_sensibilite_resume", index_columns=2,
                formats={"ecart_abs_median": "pct2", "ecart_abs_max": "pct2", "meme_signe": "pct"})
        w.find("calendar_sensitivity_same_sign", {f"{r.série}_{r.direction}": r.meme_signe for r in summ.itertuples()})
    sig = ring[(ring["référence"] == "R2") & ring["significatif_fdr"]]
    w.find("calendar_significant_R2_ring", sig.groupby("direction")["modalité"].apply(list).to_dict())
    w.find("calendar_effects_R2_ring", {f"{r.direction}|{r.famille}|{r.modalité}": r.moyenne
                                        for r in ring[ring["référence"] == "R2"].itertuples()})
    w.find("calendar_R4_ring", {f"{r.direction}|{r.caractéristique}": {"contraste": r.contraste_moyen,
                                "ic": [r.ic_bas, r.ic_haut]} for r in rr.itertuples()})
    _fig_vacations(w, panel, ring)
    _fig_holidays(w, panel, ring, rr)


def _with_series(panel, approach: str, series: str) -> pd.DataFrame:
    class _P:                                   # panel dont la série principale est remplacée
        pass
    p = _P()
    p.__dict__.update(panel.__dict__)
    p.data = lambda a, s=None, years=None, directions=None: panel.data(a, series, years, directions)
    return with_references(p, approach)


def _fig_vacations(w, panel, ring) -> None:
    cfg = panel.cfg
    sub = ring[(ring["référence"] == "R2") & (ring["famille"] == "vacances : phase x type")].copy()
    if sub.empty:
        w.unavailable("figure des effets des vacances", "aucune modalité avec un effectif suffisant")
        return
    sub[["phase", "type"]] = sub["modalité"].str.split(" \\| ", n=1, expand=True)
    dirs = sorted(sub["direction"].unique())
    fig, axes = S.figure(1, len(dirs), height=3.5, sharey=True)
    types = [t for t in VACATION_TYPES if t in set(sub["type"])]
    for ax, d in zip(axes[0], dirs):
        g = sub[sub["direction"] == d]
        for k, typ in enumerate(types):
            gt = g[g["type"] == typ].set_index("phase").reindex(VACATION_PHASES)
            off = (k - (len(types) - 1) / 2) * 0.12
            V.errorbars(ax, np.arange(len(VACATION_PHASES)), 100 * gt["moyenne"], 100 * gt["ic_bas"], 100 * gt["ic_haut"],
                        TYPE_COLORS[typ], typ, offset=off)
        ordn = ring[(ring["direction"] == d) & (ring["référence"] == "R2") & (ring["modalité"] == "semaine ordinaire")]
        if len(ordn):
            ax.axhline(100 * ordn["moyenne"].iloc[0], color="#555555", ls=":", lw=0.9, label="semaines ordinaires")
        ax.axhline(0, color="#222222", lw=0.6)
        ax.set_xticks(np.arange(len(VACATION_PHASES)), ["pré-vac.", "début", "milieu", "fin", "rentrée"])
        S.labels(ax, f"Cercle {d}", "phase des vacances (catégorie D8)", "écart à la saisonnalité lisse (%)")
    S.suptitle(fig, "Effet des vacances scolaires après contrôle de la saisonnalité (référence R2)",
               f"{min(cfg.years)}-{max(cfg.years)} ; écart relatif à un profil lisse estimé sans l'année ; IC "
               f"{int(cfg.uncertainty.ci_level * 100)} % bootstrap par blocs ; modalités à effectif suffisant uniquement")
    S.legend_below(fig, axes, ncol=7)
    w.fig(fig, "effets_vacances", "Écart relatif moyen des semaines de chaque phase de vacances, par type de vacances, "
          "à la saisonnalité lisse des autres années (cercles). Effectifs et autres références dans les tableaux.",
          legend_rows=1)


def _fig_holidays(w, panel, ring, r4) -> None:
    cfg = panel.cfg
    fams = ["fériés : position", "fériés : semaine adjacente", "ponts : position", "ponts : pont scolaire",
            "ponts : effet additionnel (semaines avec férié en semaine)", "interaction : férié x vacances"]
    sub = ring[ring["famille"].isin(fams) & ring["référence"].isin(["R2", "R3"])]
    if sub.empty:
        w.unavailable("figure des fériés et ponts", "aucune modalité avec un effectif suffisant")
        return
    labels = [m for f in fams for m in sorted(sub.loc[sub["famille"] == f, "modalité"].unique())]
    r4map = {"has_holiday_weekday": "férié(s) en semaine (R4)", "has_bridge": "pont (R4)",
             "has_school_bridge": "pont scolaire (R4)", "has_holiday_weekend": "férié le week-end seulement (R4)"}
    r4s = r4[r4["caractéristique"].isin(r4map) & r4["effectif_suffisant"]] if len(r4) else r4
    labels_r4 = [r4map[c] for c in r4map if len(r4s) and c in set(r4s["caractéristique"])]
    all_labels = labels + labels_r4
    dirs = sorted(sub["direction"].unique())
    fig, axes = S.figure(1, len(dirs), height=0.22 * len(all_labels) + 1.6, sharey=True)
    for ax, d in zip(axes[0], dirs):
        for k, ref in enumerate(("R2", "R3")):
            g = sub[(sub["direction"] == d) & (sub["référence"] == ref)].set_index("modalité").reindex(labels)
            mk, col = REF_MARKER[ref]
            y = np.arange(len(labels)) + (k - 0.5) * 0.25
            ax.errorbar(100 * g["moyenne"], y, xerr=np.vstack([100 * (g["moyenne"] - g["ic_bas"]).clip(lower=0),
                                                              100 * (g["ic_haut"] - g["moyenne"]).clip(lower=0)]),
                        fmt=mk, color=col, ms=4, lw=0.9, capsize=2, label=REF_LABEL[ref])
        if labels_r4:
            g = r4s[r4s["direction"] == d].assign(lab=lambda x: x["caractéristique"].map(r4map)).set_index("lab") \
                .reindex(labels_r4)
            y = len(labels) + np.arange(len(labels_r4))
            mk, col = REF_MARKER["R4"]
            ax.errorbar(100 * g["contraste_moyen"], y, xerr=np.vstack([
                100 * (g["contraste_moyen"] - g["ic_bas"]).clip(lower=0),
                100 * (g["ic_haut"] - g["contraste_moyen"]).clip(lower=0)]), fmt=mk, color=col, ms=4, lw=0.9,
                capsize=2, label=REF_LABEL["R4"])
        ax.axvline(0, color="#222222", lw=0.6)
        ax.set_yticks(np.arange(len(all_labels)), all_labels, fontsize=6.3)
        ax.invert_yaxis()
        S.labels(ax, f"Cercle {d}", "écart relatif (%)", "")
    S.suptitle(fig, "Jours fériés et ponts : écarts relatifs selon trois références",
               f"{min(cfg.years)}-{max(cfg.years)} ; IC {int(cfg.uncertainty.ci_level * 100)} % bootstrap par blocs ; "
               "modalités à effectif suffisant uniquement")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "effets_feries_ponts", "Effets des jours fériés (position, semaines adjacentes), des ponts et de leur "
          "interaction avec les vacances, mesurés par l'écart à la saisonnalité lisse (R2), aux semaines ordinaires "
          "voisines (R3) et par contraste entre années à semaine ISO égale (R4).", legend_rows=1)


# =========================================================================== information incrémentale
GROUPS = {"vacances": ["cat_pre_vacances", "cat_vacances_debut", "cat_vacances", "cat_vacances_fin", "cat_rentree",
                       "type_ete", "type_noel", "type_hiver", "type_printemps", "type_toussaint", "n_vacation_days"],
          "fériés": ["n_holidays_weekday", "has_holiday_weekend", "pos_lundi", "pos_vendredi", "pos_mardi-jeudi"],
          "ponts": ["n_bridge_days", "n_school_bridge_days"],
          "adjacence": ["prev_holiday_weekday", "next_holiday_weekday", "prev_vacation", "next_vacation"]}


def calendar_design(df: pd.DataFrame) -> pd.DataFrame:
    cat = df["vacation_week_category"].astype(str)
    typ = df["vacation_type"].astype(str)
    X = pd.DataFrame(index=df.index)
    for c in ["pre_vacances", "vacances_debut", "vacances", "vacances_fin", "rentree"]:
        X[f"cat_{c}"] = (cat == c).astype(float)
    for t in ["ete", "noel", "hiver", "printemps", "toussaint"]:
        X[f"type_{t}"] = ((typ == t) & cat.isin(["vacances_debut", "vacances", "vacances_fin"])).astype(float)
    X["n_vacation_days"] = df["n_vacation_days"].astype(float)
    X["n_holidays_weekday"] = df["n_holidays_weekday"].astype(float)
    X["has_holiday_weekend"] = df["has_holiday_weekend"].astype(float)
    for p in ["lundi", "vendredi", "mardi-jeudi"]:
        X[f"pos_{p}"] = (df["holiday_position"].astype(str) == p).astype(float)
    X["n_bridge_days"] = df["n_bridge_days"].astype(float)
    X["n_school_bridge_days"] = df["n_school_bridge_days"].astype(float)
    for c in ["prev_holiday_weekday", "next_holiday_weekday", "prev_vacation", "next_vacation"]:
        X[c] = df[c].astype(float)
    return X


def _cv_unit(g: pd.DataFrame, years: list[int], K: int, ridge: float = 1e-3) -> pd.DataFrame:
    """Prévisions LOYO de la forme zl d'une unité par plusieurs modèles descriptifs."""
    out = []
    X = calendar_design(g)
    F = T.fourier_basis(g["year_fraction"].to_numpy("float64"), K)
    wk = g["iso_week"].clip(upper=52).to_numpy()
    zl = g["zl"].to_numpy("float64")
    yr = g["iso_year"].to_numpy()
    variants = {"fourier": [], "fourier+calendrier": list(X.columns)}
    for grp, cols in GROUPS.items():
        variants[f"fourier+calendrier sans {grp}"] = [c for c in X.columns if c not in cols]
    for y0 in years:
        tr = np.isin(yr, [y for y in years if y != y0]) & np.isfinite(zl)
        te = (yr == y0) & np.isfinite(zl)
        if tr.sum() < 52 or te.sum() < 8:
            continue
        pred = {}
        iso = pd.Series(zl[tr]).groupby(wk[tr]).mean()
        pred["même semaine ISO (autres années)"] = pd.Series(wk[te]).map(iso).to_numpy("float64")
        prev = [y for y in sorted(set(yr[tr])) if y < y0][-2:]
        if prev:
            m2 = np.isin(yr, prev) & np.isfinite(zl)
            iso2 = pd.Series(zl[m2]).groupby(wk[m2]).mean()
            pred["même semaine ISO (2 années précédentes)"] = pd.Series(wk[te]).map(iso2).to_numpy("float64")
        for name, cols in variants.items():
            D = np.column_stack([F] + ([X[cols].to_numpy("float64")] if cols else []))
            beta = T.lstsq_fit(D[tr], zl[tr], ridge)
            pred[name] = D[te] @ beta
        # même semaine ISO + ajustement calendaire (différences de calendrier entre l'année cible et les autres)
        Xv = X.to_numpy("float64")
        others = [y for y in years if y != y0]
        rows_r, rows_d = [], []
        for y1 in others:
            ref_years = [y for y in others if y != y1]
            mref = np.isin(yr, ref_years) & np.isfinite(zl)
            if not mref.any():
                continue
            iso_r = pd.Series(zl[mref]).groupby(wk[mref]).mean()
            xbar = pd.DataFrame(Xv[mref]).groupby(wk[mref]).mean()
            m1 = (yr == y1) & np.isfinite(zl)
            base = pd.Series(wk[m1]).map(iso_r).to_numpy("float64")
            dx = Xv[m1] - xbar.reindex(wk[m1]).to_numpy("float64")
            rows_r.append(zl[m1] - base)
            rows_d.append(dx)
        if rows_r:
            r = np.concatenate(rows_r)
            dX = np.vstack(rows_d)
            ok = np.isfinite(r) & np.isfinite(dX).all(axis=1)
            if ok.sum() > dX.shape[1] + 5:
                beta = T.lstsq_fit(np.column_stack([np.ones(ok.sum()), dX[ok]]), r[ok], ridge)
                xbar_all = pd.DataFrame(Xv[tr]).groupby(wk[tr]).mean()
                dte = Xv[te] - xbar_all.reindex(wk[te]).to_numpy("float64")
                adj = np.column_stack([np.ones(te.sum()), dte]) @ beta
                pred["même semaine ISO + ajustement calendaire"] = pred["même semaine ISO (autres années)"] + adj
        base_frame = g.loc[te, ["unit_id", "direction", "iso_year", "iso_week", "week_start", "block", "L_loyo",
                                "vacation_week_category", "has_holiday_weekday", "has_bridge"]].reset_index(drop=True)
        for name, p in pred.items():
            out.append(base_frame.assign(modele=name, pred=p, actual=zl[te]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _incremental(w, panel, data) -> None:
    cfg = panel.cfg
    years = cfg.comparison_years
    K = cfg.calendar.reference_fourier_harmonics
    frames = []
    for a, z in data.items():
        for u, g in z.groupby("unit_id"):
            r = _cv_unit(g.reset_index(drop=True), years, K)
            if len(r):
                frames.append(r.assign(approach=a))
    if not frames:
        w.unavailable("information calendaire incrémentale", "historique insuffisant")
        return
    cv = pd.concat(frames, ignore_index=True)
    cv["err"] = cv["pred"] - cv["actual"]
    cv["err_k"] = cv["err"] * cv["L_loyo"]
    ref = "même semaine ISO (autres années)"
    m = T.metrics_by(cv, ["approach", "direction", "modele"])
    mk = T.metrics_by(cv.assign(err=cv["err_k"]), ["approach", "direction", "modele"])[["approach", "direction",
                                                                                         "modele", "mae"]]
    m = m.merge(mk.rename(columns={"mae": "mae_points_k"}), on=["approach", "direction", "modele"])
    # Comparaison appariée à la même semaine ISO (mêmes lignes), IC en grappes de blocs de semaines.
    key = ["approach", "unit_id", "week_start"]
    base = cv[cv["modele"] == ref][key + ["err"]].rename(columns={"err": "err_ref"})
    pair = cv.merge(base, on=key)
    rows = []
    u = cfg.uncertainty
    for (a, d, mo), g in pair.groupby(["approach", "direction", "modele"]):
        diff = g["err"].abs().to_numpy() - g["err_ref"].abs().to_numpy()
        lo, hi, p = T.cluster_bootstrap(diff, g["block"].to_numpy(), "mean", u.n_boot, u.seed, u.ci_level)
        rows.append({"approach": a, "direction": d, "modele": mo, "n_apparie": len(g), "delta_mae_vs_iso": diff.mean(),
                     "ic_bas": lo, "ic_haut": hi, "p_boot": p})
    pr = pd.DataFrame(rows)
    pr["q_bh"] = np.nan
    for _, idx in pr.groupby(["approach", "direction"]).groups.items():
        sub = pr.loc[idx]
        ok = (sub["modele"] != ref).to_numpy()
        pr.loc[sub.index[ok], "q_bh"] = T.bh_fdr(sub["p_boot"].to_numpy()[ok])
    m = m.merge(pr, on=["approach", "direction", "modele"], how="left")
    w.heading("Information calendaire incrémentale (validation croisée par année)")
    w.p("Chaque modèle prédit la forme de l'année laissée de côté (zl) à partir des autres années comparatives. "
        "Δ MAE < 0 : le modèle fait mieux que la moyenne de la même semaine ISO sur les mêmes lignes. Les variantes "
        "« sans groupe » mesurent la contribution d'un groupe de variables (ablation).")
    cols = ["approach", "direction", "modele", "n", "mae", "rmse", "mae_points_k", "delta_mae_vs_iso", "ic_bas",
            "ic_haut", "q_bh"]
    w.table(m[cols], "Erreur de forme hors année (unités de zl ; MAE en points de k équivalents) et écart apparié à la "
            "même semaine ISO", "information_incrementale", index_columns=3, max_rows=60)
    w.csv(T.metrics_by(cv, ["approach", "direction", "modele", "iso_year"]), "information_incrementale_par_annee",
          "erreurs de forme par modèle et année laissée de côté (stabilité entre années)")
    w.csv(T.metrics_by(cv, ["approach", "direction", "modele", "vacation_week_category"]),
          "information_incrementale_par_categorie", "erreurs de forme par modèle et catégorie de vacances")
    w.find("incremental_delta_mae", {f"{r.approach}_{r.direction}_{r.modele}": {"delta": r.delta_mae_vs_iso,
                                     "ic": [r.ic_bas, r.ic_haut]} for r in pr.itertuples() if r.modele != ref})
    # Figure
    dirs = sorted(pr["direction"].unique())
    models = [mo for mo in m["modele"].unique() if mo != ref]
    fig, axes = S.figure(1, len(dirs), height=0.28 * len(models) + 1.7, sharey=True)
    for ax, d in zip(axes[0], dirs):
        for k, (a, col) in enumerate((("ring", V.direction_color(d)), ("segment", "#555555"))):
            g = pr[(pr["approach"] == a) & (pr["direction"] == d)].set_index("modele").reindex(models)
            if g["delta_mae_vs_iso"].isna().all():
                continue
            y = np.arange(len(models)) + (k - 0.5) * 0.25
            ax.errorbar(g["delta_mae_vs_iso"], y, xerr=np.vstack([
                (g["delta_mae_vs_iso"] - g["ic_bas"]).clip(lower=0), (g["ic_haut"] - g["delta_mae_vs_iso"]).clip(lower=0)]),
                fmt="o" if a == "ring" else "s", color=col, ms=4, lw=0.9, capsize=2,
                label="cercle" if a == "ring" else "tronçons (regroupés)")
        ax.axvline(0, color="#222222", lw=0.6)
        ax.set_yticks(np.arange(len(models)), models, fontsize=6.3)
        ax.invert_yaxis()
        S.labels(ax, f"Sens {d}", "Δ MAE de forme vs même semaine ISO (zl)", "")
    S.suptitle(fig, "Apport du calendrier au-delà de la saisonnalité : validation croisée par année",
               f"années laissées de côté : {', '.join(map(str, years))} ; < 0 : meilleur que la même semaine ISO ; "
               f"IC {int(u.ci_level * 100)} % bootstrap par blocs")
    S.legend_below(fig, axes, ncol=2)
    w.fig(fig, "information_calendaire_incrementale", "Écart apparié de MAE de forme entre chaque modèle descriptif et "
          "la moyenne de la même semaine ISO des autres années, cercles et tronçons regroupés.", legend_rows=1)


# =========================================================================== similarité calendaire
def _week_descriptors(weeks: pd.DataFrame) -> pd.DataFrame:
    d = weeks.copy()
    d["wk"] = d["iso_week"].clip(upper=52).astype(int)
    for c in ("prev_holiday_weekday", "next_holiday_weekday", "prev_vacation", "next_vacation"):
        d[c] = d[c].astype(bool)
    return d.reset_index(drop=True)


def _distance(a: pd.DataFrame, b: pd.DataFrame, wts: dict, window: int) -> np.ndarray:
    """Distance calendaire (matrice len(a) x len(b)) ; aucune information de trafic."""
    def neq(col):
        return (a[col].astype(str).to_numpy()[:, None] != b[col].astype(str).to_numpy()[None, :]).astype(float)

    def absd(col, cap):
        return np.minimum(np.abs(a[col].to_numpy("float64")[:, None] - b[col].to_numpy("float64")[None, :]) / cap, 1)
    cyc = T.cyclic_week_distance(a["wk"].to_numpy()[:, None], b["wk"].to_numpy()[None, :])
    adj = sum(neq(c) for c in ("prev_holiday_weekday", "next_holiday_weekday", "prev_vacation", "next_vacation")) / 4
    return (wts.get("cyclic_distance", 0) * cyc / max(window, 1) + wts.get("vacation_category", 0) * neq("vacation_week_category")
            + wts.get("vacation_type", 0) * neq("vacation_type") + wts.get("n_vacation_days", 0) * absd("n_vacation_days", 7)
            + wts.get("n_holidays_weekday", 0) * absd("n_holidays_weekday", 1)
            + wts.get("holiday_position", 0) * neq("holiday_position") + wts.get("n_bridge_days", 0) * absd("n_bridge_days", 1)
            + wts.get("adjacent", 0) * adj + wts.get("month", 0) * neq("month"))


def similarity_sets(weeks: pd.DataFrame, years: list[int], cfg) -> dict[str, dict[int, list[int]]]:
    """Pour chaque définition : semaine cible (indice) -> semaines analogues (indices), années différentes."""
    sc = cfg.calendar.similarity
    wts = cfg.raw["calendar"]["similarity"]["weights"]
    wd = _week_descriptors(weeks[weeks["iso_year"].isin(years)])
    D = _distance(wd, wd, wts, sc.window_weeks)
    cyc = T.cyclic_week_distance(wd["wk"].to_numpy()[:, None], wd["wk"].to_numpy()[None, :])
    yr = wd["iso_year"].to_numpy()
    if sc.history == "past_years":
        other = yr[None, :] < yr[:, None]
    else:
        other = yr[None, :] != yr[:, None]
    idx = wd["week_idx"].to_numpy()
    sets: dict[str, dict[int, list[int]]] = {"même semaine ISO": {}, "semaine ISO +/- 1": {}}
    exact_cols = ["vacation_week_category", "vacation_type", "has_holiday_weekday", "holiday_position", "has_bridge"]
    ex = np.ones_like(D, dtype=bool)
    for c in exact_cols:
        v = wd[c].astype(str).to_numpy()
        ex &= v[:, None] == v[None, :]
    for k in sc.k_values:
        sets[f"calendrier, fenêtre +/-{sc.window_weeks}, k={k}"] = {}
        sets[f"calendrier sans fenêtre, k={k}"] = {}
    sets[f"calendrier exact, fenêtre +/-{sc.window_weeks}"] = {}
    for i in range(len(wd)):
        o = other[i]
        sets["même semaine ISO"][idx[i]] = list(idx[o & (cyc[i] == 0)])
        sets["semaine ISO +/- 1"][idx[i]] = list(idx[o & (cyc[i] <= 1)])
        win = o & (cyc[i] <= sc.window_weeks)
        for k in sc.k_values:
            cand = np.flatnonzero(win)
            sets[f"calendrier, fenêtre +/-{sc.window_weeks}, k={k}"][idx[i]] = \
                list(idx[cand[np.lexsort((cyc[i, cand], D[i, cand]))[:k]]]) if len(cand) else []
            cand = np.flatnonzero(o)
            # sans fenêtre : la position n'intervient plus que par le mois (pondération `month`)
            dd = D[i, cand] - wts.get("cyclic_distance", 0) * cyc[i, cand] / max(sc.window_weeks, 1)
            sets[f"calendrier sans fenêtre, k={k}"][idx[i]] = \
                list(idx[cand[np.lexsort((cyc[i, cand], dd))[:k]]]) if len(cand) else []
        cand = np.flatnonzero(win & ex[i])
        if len(cand):
            best = cyc[i, cand].min()
            sets[f"calendrier exact, fenêtre +/-{sc.window_weeks}"][idx[i]] = list(idx[cand[cyc[i, cand] == best]])
        else:
            sets[f"calendrier exact, fenêtre +/-{sc.window_weeks}"][idx[i]] = list(idx[o & (cyc[i] == 0)])
    return sets, wd, D, cyc


def _similarity(w, panel, data) -> None:
    cfg = panel.cfg
    years = cfg.comparison_years
    sets, wd, D, cyc = similarity_sets(panel.weeks, years, cfg)
    rows = []
    for a, z in data.items():
        zz = z[z["iso_year"].isin(years) & np.isfinite(z["zl"])]
        pv = zz.pivot_table(index="unit_id", columns="week_idx", values="zl")
        cols = {c: j for j, c in enumerate(pv.columns)}
        M = pv.to_numpy("float64")
        meta = zz.drop_duplicates("week_idx").set_index("week_idx")
        for name, mp in sets.items():
            for t_idx, cands in mp.items():
                if t_idx not in cols:
                    continue
                cj = [cols[c] for c in cands if c in cols]
                if not cj:
                    continue
                est = np.nanmean(M[:, cj], axis=1) if len(cj) > 1 else M[:, cj[0]]
                act = M[:, cols[t_idx]]
                ok = np.isfinite(est) & np.isfinite(act)
                if not ok.any():
                    continue
                mrow = meta.loc[t_idx]
                rows.append(pd.DataFrame({"approach": a, "definition": name, "unit_id": pv.index[ok],
                                          "week_idx": t_idx, "err": (est - act)[ok], "n_analogues": len(cj),
                                          "vacation_week_category": mrow["vacation_week_category"],
                                          "has_holiday_weekday": mrow["has_holiday_weekday"],
                                          "block": mrow["block"]}))
    if not rows:
        w.unavailable("similarité calendaire", "aucune semaine comparable")
        return
    r = pd.concat(rows, ignore_index=True)
    seg_dir = pd.concat([d.drop_duplicates("unit_id").set_index("unit_id")["direction"] for d in data.values()])
    r["direction"] = r["unit_id"].map(seg_dir[~seg_dir.index.duplicated()])
    ref = "même semaine ISO"
    m = T.metrics_by(r, ["approach", "direction", "definition"])
    base = r[r["definition"] == ref][["approach", "unit_id", "week_idx", "err"]].rename(columns={"err": "err_iso"})
    pr = r.merge(base, on=["approach", "unit_id", "week_idx"])
    out = []
    u = cfg.uncertainty
    for (a, d, de), g in pr.groupby(["approach", "direction", "definition"]):
        diff = g["err"].abs().to_numpy() - g["err_iso"].abs().to_numpy()
        lo, hi, p = T.cluster_bootstrap(diff, g["block"].to_numpy(), "mean", u.n_boot, u.seed, u.ci_level)
        out.append({"approach": a, "direction": d, "definition": de, "n_apparie": len(g), "delta_mae_vs_iso": diff.mean(),
                    "ic_bas": lo, "ic_haut": hi, "p_boot": p})
    pr2 = pd.DataFrame(out)
    m = m.merge(pr2, on=["approach", "direction", "definition"], how="left")
    w.heading("Similarité calendaire entre semaines")
    w.p(f"Pour chaque semaine cible des années {', '.join(map(str, years))}, la forme (zl) est estimée par la moyenne "
        f"des semaines analogues d'autres années ({cfg.calendar.similarity.history}) selon plusieurs définitions : "
        "même numéro ISO, voisinage ISO, plus proches voisins selon une distance calendaire pondérée (avec ou sans "
        "fenêtre de position), correspondance exacte des descripteurs principaux. Les analogues sont choisis sans "
        "regarder le trafic de la semaine cible.")
    w.table(m[["approach", "direction", "definition", "n", "mae", "rmse", "delta_mae_vs_iso", "ic_bas", "ic_haut"]],
            "Erreur de forme par définition de similarité (unités de zl) et écart apparié à la même semaine ISO",
            "similarite_calendaire", index_columns=3, max_rows=60)
    bycat = pr.assign(gain=pr["err"].abs() - pr["err_iso"].abs()).groupby(
        ["approach", "direction", "definition", "vacation_week_category"]).agg(
        n=("gain", "size"), delta_mae_vs_iso=("gain", "mean")).reset_index()
    w.csv(bycat, "similarite_par_categorie", "écart de MAE à la même semaine ISO par catégorie de vacances de la cible")
    w.find("similarity_delta", {f"{r_.approach}_{r_.direction}_{r_.definition}": {"delta": r_.delta_mae_vs_iso,
                                "ic": [r_.ic_bas, r_.ic_haut]} for r_ in pr2.itertuples() if r_.definition != ref})
    # Proximité des niveaux normalisés selon la distance calendaire (toutes paires de semaines d'années différentes).
    pairs = []
    yr = wd["iso_year"].to_numpy()
    diff_year = yr[:, None] != yr[None, :]
    iu = np.triu_indices(len(wd), 1)
    sel = diff_year[iu]
    ii, jj = iu[0][sel], iu[1][sel]
    same_iso = cyc[ii, jj] == 0
    dist = D[ii, jj]
    bins = np.quantile(dist[~same_iso], [0, 0.1, 0.25, 0.5, 1.0]) if (~same_iso).any() else np.array([0, 1])
    for a, z in data.items():
        zz = z[z["iso_year"].isin(years) & np.isfinite(z["zl"])]
        pv = zz.pivot_table(index="unit_id", columns="week_idx", values="zl").reindex(columns=wd["week_idx"])
        M = pv.to_numpy("float64")
        dirs = zz.drop_duplicates("unit_id").set_index("unit_id")["direction"].reindex(pv.index).to_numpy()
        for d in np.unique(dirs):
            Md = M[dirs == d]
            diffs = np.nanmean(np.abs(Md[:, ii] - Md[:, jj]), axis=0)
            for lab, mask in [("même semaine ISO", same_iso)] + [
                    (f"ISO différent, distance calendaire [{bins[k]:.2f} ; {bins[k + 1]:.2f}]",
                     ~same_iso & (dist >= bins[k]) & (dist <= bins[k + 1])) for k in range(len(bins) - 1)]:
                v = diffs[mask]
                v = v[np.isfinite(v)]
                if len(v):
                    pairs.append({"approach": a, "direction": d, "paires": lab, "n_paires": len(v),
                                  "ecart_abs_moyen_zl": v.mean(), "ecart_abs_median_zl": np.median(v),
                                  "distance_calendaire_moyenne": dist[mask].mean()})
    pt = pd.DataFrame(pairs)
    w.table(pt, "Écart absolu moyen de forme (zl) entre deux semaines d'années différentes : même semaine ISO, ou "
            "semaines ISO différentes regroupées par distance calendaire", "proximite_selon_distance",
            index_columns=3, max_rows=40)
    # Figure
    defs = list(sets)
    dirs = sorted(m["direction"].dropna().unique())
    fig, axes = S.figure(1, len(dirs), height=0.3 * len(defs) + 1.7, sharey=True)
    for ax, d in zip(axes[0], dirs):
        for k, (a, col) in enumerate((("ring", V.direction_color(d)), ("segment", "#555555"))):
            g = m[(m["approach"] == a) & (m["direction"] == d)].set_index("definition").reindex(defs)
            if g["mae"].isna().all():
                continue
            y = np.arange(len(defs)) + (k - 0.5) * 0.25
            ax.plot(g["mae"], y, "o" if a == "ring" else "s", color=col, ms=4,
                    label="cercle" if a == "ring" else "tronçons (regroupés)")
        ax.set_yticks(np.arange(len(defs)), defs, fontsize=6.3)
        ax.invert_yaxis()
        S.labels(ax, f"Sens {d}", "MAE de forme (zl)", "")
    S.suptitle(fig, "Semaines analogues : même numéro ISO ou similarité calendaire",
               f"cibles {min(years)}-{max(years)} ; analogues issus des autres années ; écarts appariés et IC dans le "
               "tableau")
    S.legend_below(fig, axes, ncol=2)
    w.fig(fig, "similarite_calendaire", "MAE de la forme hebdomadaire estimée par la moyenne des semaines analogues, "
          "selon la définition de la similarité (cercles et tronçons regroupés).", legend_rows=1)
