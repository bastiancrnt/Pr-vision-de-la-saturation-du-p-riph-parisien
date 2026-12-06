"""08 — Comparaison A / B / C sur des populations identiques.

Unité de comparaison : une prévision émise (unité, semaine cible, date d'émission) du périmètre commun B/C.
La prévision A d'une cible est unique (émission initiale) : la même valeur est comparée à toutes les émissions de
B et C de cette cible. Deux comparaisons distinctes pour B :
1. B face à la prévision A qu'elle corrige réellement (`correction.base_method`) : effet de la correction ;
2. B face aux autres variantes A : l'écart B − A(autre) = [B − A(base)] + [A(base) − A(autre)] ; le second terme
   provient uniquement de la différence entre modèles initiaux et n'est pas imputable à la correction.
Les « meilleures » variantes sont désignées a posteriori sur les années de validation : descriptif, pas sélection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.report.document import pct
from periph.run_analysis import stats as st
from periph.run_analysis.plots import heatmap, period_text


def build(w) -> None:
    an, ev = w.an, w.an.ev
    per = period_text(an)
    base = ev.base_b
    w.p("Unité de comparaison : une prévision émise (unité, semaine cible, date d'émission) appartenant au périmètre "
        "commun où toutes les variantes B et C existent et où la semaine est comparable. La prévision A, figée, est "
        "répétée à l'identique pour chaque émission de la même cible (contrôle : au plus "
        f"{ev.checks.get('a_versions_max', '?')} version A par cible). Les variantes qualifiées de « meilleures » le "
        "sont a posteriori, sur les années de validation elles-mêmes : ces valeurs décrivent la simulation et ne "
        "constituent pas une performance indépendante.")
    _counts(w)
    _global(w, per)
    _b_vs_a_variants(w, per, base)
    _breakdowns(w, per, base)
    _gain_distribution(w, per, base)
    _issue_target(w, per, base)


def _counts(w) -> None:
    ev = w.an.ev
    w.heading("Effectifs réellement évalués")
    rows = []
    for ap in ev.approaches:
        t = ev.targets[ev.targets["approach"] == ap]
        rows.append({"approach": ap, "stratégie": "A", "lignes": int(t["pair_ok"].sum()),
                     "unités": t.loc[t["pair_ok"], "unit_id"].nunique(),
                     "semaines cibles": t.loc[t["pair_ok"], "target_start"].nunique(), "émissions": 1,
                     "unités-semaines de l'année": len(t), "part comparable": t["pair_ok"].mean()})
        for s in ("B", "C"):
            f = ev.load(ap, s, columns=["method", "tkey", "issue_sequence"], common=True)
            if f.empty:
                continue
            n_m = f["method"].nunique()
            rows.append({"approach": ap, "stratégie": s, "lignes": len(f) // max(n_m, 1),
                         "unités": ev.targets.loc[f["tkey"].unique(), "unit_id"].nunique(),
                         "semaines cibles": ev.targets.loc[f["tkey"].unique(), "target_start"].nunique(),
                         "émissions": f["issue_sequence"].nunique(), "méthodes": n_m})
    w.table(pd.DataFrame(rows), "Effectifs évalués par approche et stratégie (lignes par méthode ; périmètre commun "
            "pour B et C)", "effectifs", formats={"part comparable": "pct", "lignes": "int"}, index_columns=2)


def _load_all(ev, ap: str, a_methods: list[str]) -> pd.DataFrame:
    f = pd.concat([ev.load(ap, s, columns=["method", "tkey", "horizon_weeks", "issue_sequence", "err"], common=True)
                   for s in ("B", "C")], ignore_index=True)
    if f.empty:
        return f
    t = ev.targets
    tk = f["tkey"].to_numpy()
    for m in a_methods:
        f[f"errA_{m}"] = (t[f"predA_{m}"].to_numpy() - t["actual"].to_numpy())[tk]
    codes, cats = pd.factorize(t["target_start"])
    f["target_start"] = pd.Categorical.from_codes(codes[tk], categories=cats)
    f["target_iso_year"] = t["target_iso_year"].to_numpy()[tk]
    f["direction"] = pd.Categorical(t["direction"].to_numpy()[tk])
    f["method"] = f["strategy"] + " " + f["method"].astype(str)
    return f


def _global(w, per) -> None:
    an, ev = w.an, w.an.ev
    w.heading("Comparaison globale (mêmes prévisions émises)")
    rows = []
    for ap in ev.approaches:
        f = _load_all(ev, ap, ev.a_methods)
        if f.empty:
            continue
        m = st.metrics(f, ["method"]).assign(approach=ap)
        a = pd.concat([st.metrics(f.drop_duplicates(["tkey", "horizon_weeks", "issue_sequence"]).assign(
            method=f"A {am}", err=lambda x, am=am: x[f"errA_{am}"]), ["method"]) for am in ev.a_methods]).assign(approach=ap)
        rows.append(pd.concat([a, m]))
        an.findings[f"global_{ap}"] = pd.concat([a, m])
        del f
    t = pd.concat(rows, ignore_index=True)
    t["stratégie"] = t["method"].str[0]
    w.table(t[["approach", "stratégie", "method", "n", "mae", "rmse", "bias", "std", "median_ae", "p90_ae", "p95_ae"]]
            .sort_values(["approach", "stratégie", "mae"]),
            "Métriques globales de toutes les variantes sur les mêmes prévisions émises (A répétée à chaque émission)",
            "metriques_globales", formats={"n": "int"}, index_columns=3)
    fig, axes = S.figure(1, len(rows), height=5.2)
    for ax, (ap, g) in zip(axes[0], t.groupby("approach")):
        g = g.sort_values("mae", ascending=False)
        ax.barh(g["method"], g["mae"], color=[S.STRATEGY.get(s, "#777777") for s in g["stratégie"]])
        for i, v in enumerate(g["mae"]):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=6)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)} (n = {int(g['n'].iloc[0])})", "MAE (points de k)", "")
        ax.tick_params(axis="y", labelsize=6.3)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=S.STRATEGY[s], label=S.STRATEGY_LABEL[s]) for s in "ABC"], loc="lower center", ncol=3)
    S.suptitle(fig, "MAE de toutes les variantes A, B et C sur la même population", per + " ; tous horizons")
    w.fig(fig, "mae_globale_ABC", "MAE de toutes les variantes, évaluées sur exactement les mêmes prévisions émises.",
          legend_rows=1)


def _b_vs_a_variants(w, per, base) -> None:
    an, ev = w.an, w.an.ev
    w.heading("B et C face à chaque variante A : effet de la correction et effet du modèle initial")
    rows, deco = [], []
    for ap in ev.approaches:
        f = _load_all(ev, ap, ev.a_methods)
        if f.empty:
            continue
        for am in ev.a_methods:
            p = st.paired(f, f"errA_{am}", "err", ["method"]).assign(approach=ap, a_method=am)
            rows.append(p)
        best_b = an.findings.get(f"B_best_{ap}", (None,))[0]
        best_c = an.findings.get(f"C_best_{ap}", (None,))[0]
        a_best = an.findings.get(f"A_best_{ap}", (None,))[0]
        for lab, meth in (("B", best_b), ("C", best_c)):
            if meth is None:
                continue
            g = f[f["method"] == f"{lab} {meth}"]
            for am in ev.a_methods:
                total = g["err"].abs().mean() - g[f"errA_{am}"].abs().mean()
                corr = g["err"].abs().mean() - g[f"errA_{base}"].abs().mean()
                deco.append({"approach": ap, "prévision": f"{lab} {meth}", "variante A comparée": am,
                             "écart total": total, "dont effet de la révision (vs base)": corr,
                             "dont différence des modèles initiaux": total - corr,
                             "a posteriori meilleure A": am == a_best})
        del f
    t = pd.concat(rows, ignore_index=True)
    w.csv(t, "B_C_vs_variantes_A")
    for ap, g in t.groupby("approach"):
        piv = g.pivot(index="method", columns="a_method", values="diff_mae")
        fig, axes = S.figure(1, 1, height=0.22 * len(piv) + 1.6)
        heatmap(axes[0, 0], piv.to_numpy(), piv.columns, piv.index, "MAE (B ou C) − MAE (A) (points)", cmap=S.CMAP_DIV,
                center=0.0, annotate=True, fmt="{:+.2f}")
        S.labels(axes[0, 0], "", "variante A de comparaison", "")
        S.suptitle(fig, f"Écart de MAE de chaque variante B / C face à chaque variante A — "
                        f"{S.APPROACH_LABEL.get(ap, ap)}", per + " ; mêmes prévisions émises ; bleu : B / C meilleure")
        w.fig(fig, f"ecart_vs_variantes_A_{ap}", "Écart de MAE entre chaque variante B ou C et chaque variante A, sur "
              f"les mêmes lignes (approche {S.APPROACH_LABEL.get(ap, ap)}).")
    w.attach("B_C_vs_variantes_A.csv")
    d = pd.DataFrame(deco)
    if len(d):
        w.table(d, "Décomposition de l'écart de MAE : effet de la révision (face à la base corrigée ou réajustée) et "
                "différence entre modèles initiaux (A base face à la variante A comparée)", "decomposition_ecarts",
                formats={"a posteriori meilleure A": "str"}, index_columns=3)
        for ap, g in d[d["a posteriori meilleure A"]].groupby("approach"):
            for r in g.itertuples():
                w.p(f"{S.APPROACH_LABEL.get(ap, ap).capitalize()} — `{r.prévision}` face à A `{r._3}` (meilleure variante "
                    f"A a posteriori) : écart total {r._4:+.3f} point, dont {r._5:+.3f} attribuable à la révision "
                    f"elle-même (face à `{base}`) et {r._6:+.3f} à la différence entre `{base}` et `{r._3}`.")
        an.findings["decomposition"] = d


def _breakdowns(w, per, base) -> None:
    an, ev = w.an, w.an.ev
    w.heading("Comparaisons par année, par sens et par horizon")
    rows = []
    for ap in ev.approaches:
        keep = [f"B {an.findings.get(f'B_best_{ap}', (None,))[0]}", f"C {an.findings.get(f'C_best_{ap}', (None,))[0]}"]
        f = _load_all(ev, ap, list({base, an.findings.get(f"A_best_{ap}", (base,))[0]}))
        if f.empty:
            continue
        f = f[f["method"].isin(keep)]
        for by in (["target_iso_year"], ["direction"]):
            for am in {base, an.findings.get(f"A_best_{ap}", (base,))[0]}:
                p = st.paired(f, f"errA_{am}", "err", ["method"] + by).assign(approach=ap, a_method=am,
                                                                            dimension=by[0])
                p = p.rename(columns={by[0]: "modalité"})
                rows.append(p)
        del f
    t = pd.concat(rows, ignore_index=True)
    t["modalité"] = t["modalité"].astype(str)
    w.table(t[["approach", "dimension", "modalité", "method", "a_method", "n", "mae_1", "mae_2", "diff_mae", "ci_low",
               "ci_high", "share_2_better"]].rename(columns={"mae_1": "MAE A", "mae_2": "MAE B/C",
                                                             "share_2_better": "part améliorée"}),
            "Meilleures variantes B et C (a posteriori) face à la base A et à la meilleure A, par année et par sens",
            "comparaison_annee_sens", formats={"part améliorée": "pct", "n": "int"}, index_columns=4)
    rows = []
    for ap in ev.approaches:
        for s in ("B", "C"):
            f = ev.load(ap, s, columns=["method", "tkey", "horizon_weeks", "issue_sequence", "err"],
                        target_cols=["target_start"], a_errors=[base])
            if f.empty:
                continue
            rows.append(st.paired(f, f"errA_{base}", "err", ["method", "horizon_weeks"], ci=False).assign(
                approach=ap, strategy=s))
    t = pd.concat(rows, ignore_index=True)
    w.csv(t, "variante_x_horizon")
    fig, axes = S.figure(len(ev.approaches), 1, height=4.4 * len(ev.approaches))
    for ax, (ap, g) in zip(axes[:, 0], t.groupby("approach")):
        g = g.assign(lab=g["strategy"] + " " + g["method"])
        piv = g.pivot(index="lab", columns="horizon_weeks", values="rel_diff")
        heatmap(ax, 100 * piv.to_numpy(), piv.columns, piv.index, "écart relatif de MAE face à A base (%)",
                cmap=S.CMAP_DIV, center=0.0, xstep=max(1, piv.shape[1] // 13))
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "horizon (semaines)", "")
    S.suptitle(fig, f"Carte thermique variante × horizon (B et C face à A `{base}`)", per + " ; bleu : meilleure que A")
    w.fig(fig, "carte_variante_horizon", "Écart relatif de MAE de chaque variante B et C face à la base A, par horizon.")
    w.attach("variante_x_horizon.csv")


def _gain_distribution(w, per, base) -> None:
    an, ev = w.an, w.an.ev
    w.heading("Distribution des gains individuels")
    fig, axes = S.figure(1, len(ev.approaches), height=3.2)
    rows = []
    for ax, ap in zip(axes[0], ev.approaches):
        for s in ("B", "C"):
            meth = an.findings.get(f"{s}_best_{ap}", (None,))[0]
            if meth is None:
                continue
            f = ev.load(ap, s, columns=["method", "tkey", "horizon_weeks", "issue_sequence", "err"], methods=[meth],
                        a_errors=[base])
            gain = f[f"errA_{base}"].abs() - f["err"].abs()
            lim = np.nanquantile(np.abs(gain), 0.99) or 1
            ax.hist(gain.clip(-lim, lim), bins=80, histtype="step", density=True, color=S.STRATEGY[s], label=f"{s} {meth}")
            rows.append({"approach": ap, "prévision": f"{s} {meth}", "n": len(gain), "gain moyen": gain.mean(),
                         "gain médian": gain.median(), "part > 0": (gain > 1e-9).mean(), "part < 0": (gain < -1e-9).mean(),
                         "P10": gain.quantile(0.1), "P90": gain.quantile(0.9)})
        ax.axvline(0, color="#333333", lw=0.8)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", f"|erreur A {base}| − |erreur| (points ; > 0 : gain)",
                 "densité")
    S.suptitle(fig, "Distribution des gains individuels face à la base A", per + " ; meilleures variantes a posteriori")
    S.legend_below(fig, axes)
    w.fig(fig, "gains_individuels", "Distribution, prévision par prévision, du gain d'erreur absolue de B et C face à "
          "la base A.", legend_rows=1)
    w.table(pd.DataFrame(rows), "Gains individuels face à la base A (points de k)", "gains_individuels",
            formats={"part > 0": "pct", "part < 0": "pct", "n": "int"}, index_columns=2)


def _issue_target(w, per, base) -> None:
    an, ev = w.an, w.an.ev
    w.heading("Cartes thermiques date d'émission × semaine cible")
    ap = "ring" if "ring" in ev.approaches else ev.approaches[0]
    year = max(ev.years)
    for s in ("B", "C"):
        meth = an.findings.get(f"{s}_best_{ap}", (None,))[0]
        if meth is None:
            continue
        f = ev.load(ap, s, columns=["method", "tkey", "issue_date", "err"], methods=[meth], common=False,
                    target_cols=["direction", "target_start", "target_iso_year"], a_errors=[base])
        f = f[f["target_iso_year"] == year]
        if f.empty:
            continue
        fig, axes = S.figure(2, 2, height=7.0)
        for i, d in enumerate(["PI", "PE"]):
            g = f[f["direction"] == d]
            if ap != "ring":
                g = g.groupby(["issue_date", "target_start"])[["err", f"errA_{base}"]].apply(lambda x: x.abs().mean()).reset_index()
            piv = g.pivot_table(index="issue_date", columns="target_start", values="err", aggfunc=lambda x: np.mean(np.abs(x)))
            pa = g.pivot_table(index="issue_date", columns="target_start", values=f"errA_{base}",
                               aggfunc=lambda x: np.mean(np.abs(x)))
            xl = [f"{x:%m-%d}" for x in piv.columns]
            yl = [f"{y:%m-%d}" for y in piv.index]
            heatmap(axes[0, i], piv.to_numpy(), xl, yl, "|erreur| (points)", xstep=max(1, len(xl) // 8),
                    ystep=max(1, len(yl) // 10))
            S.labels(axes[0, i], f"{s} {meth} — sens {d}", "semaine cible (début)", "date d'émission")
            heatmap(axes[1, i], (piv - pa).to_numpy(), xl, yl, f"|erreur {s}| − |erreur A| (points)", cmap=S.CMAP_DIV,
                    center=0.0, xstep=max(1, len(xl) // 8), ystep=max(1, len(yl) // 10))
            S.labels(axes[1, i], f"Gain face à A {base} — sens {d}", "semaine cible (début)", "date d'émission")
        S.suptitle(fig, f"Erreur selon la date d'émission et la semaine cible — {s} `{meth}`, {year}",
                   f"approche {S.APPROACH_LABEL.get(ap, ap)} ; triangle supérieur vide : cibles déjà observées ; bas : "
                   "bleu = meilleure que A")
        w.fig(fig, f"carte_emission_cible_{s}", f"Erreur absolue de {s} `{meth}` (haut) et écart à A (bas) pour "
              "chaque couple (date d'émission, semaine cible).")
