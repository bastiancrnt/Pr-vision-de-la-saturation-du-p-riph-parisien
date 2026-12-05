"""Exploration statistique complète (lecture seule) du CSV de comptages routiers permanents.

Lit le fichier par blocs avec pyarrow (aucun chargement intégral), calcule des statistiques
exactes sur la totalité des lignes, et n'affiche que des agrégats. Ne modifie, ne nettoie,
n'impute et ne supprime aucune donnée.

Usage : python explore_csv.py [chemin_csv] [--arcs arcs.csv]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

# Noms réels des colonnes du CSV (ordre du fichier).
COL_ID = "Identifiant arc"
COL_LIB = "Libelle"
COL_T = "Date et heure de comptage"
COL_Q = "Débit horaire"
COL_K = "Taux d'occupation"
COL_ETAT_TRAFIC = "Etat trafic"
COL_ETAT_ARC = "Etat arc"
COL_DEBUT = "Date debut dispo data"
COL_FIN = "Date fin dispo data"
COLUMNS: list[str] = [
    COL_ID, COL_LIB, COL_T, COL_Q, COL_K, COL_ETAT_TRAFIC,
    "Identifiant noeud amont", "Libelle noeud amont",
    "Identifiant noeud aval", "Libelle noeud aval",
    COL_ETAT_ARC, COL_DEBUT, COL_FIN, "geo_point_2d", "geo_shape",
]
PREFIXES: dict[str, str] = {"PI_": "PI", "PE_": "PE"}
EXPECTED_COUNTS: dict[str, int] = {"PI": 82, "PE": 85}
BLOCK_SIZE = 64 * 1024 * 1024
MAX_BAD_EXAMPLES = 5
OFFSET_RE = r"(Z|[+-]\d{2}:?\d{2})$"

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)


# --------------------------------------------------------------------------- utilitaires
def section(title: str) -> None:
    """Affiche un titre de section."""
    print("\n" + "=" * 90 + f"\n{title}\n" + "=" * 90)


def sub(title: str) -> None:
    """Affiche un sous-titre."""
    print(f"\n--- {title} ---")


def pct(n: float, d: float) -> str:
    """Pourcentage formaté, robuste à d = 0."""
    return f"{100 * n / d:.2f} %" if d else "n/a"


def table(df: pd.DataFrame | pd.Series) -> None:
    """Affiche un tableau sans index superflu."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    print(df.to_string())


def parse_utc(s: pd.Series) -> pd.Series:
    """Parse des horodatages ISO 8601 en instants UTC ; invalide -> NaT (jamais de remplissage)."""
    return pd.to_datetime(s, utc=True, format="ISO8601", errors="coerce")


def check_header(path: Path) -> None:
    """Vérifie que l'en-tête réel correspond aux colonnes attendues (BOM retiré)."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        header = f.readline().rstrip("\r\n").split(";")
    if header != COLUMNS:
        print("ERREUR : en-tête inattendu.")
        print("  attendu :", COLUMNS)
        print("  lu      :", header)
        sys.exit(2)


def load_expected_ids(arcs_path: Path) -> dict[str, set[str]] | None:
    """Identifiants PI/PE attendus d'après arcs.csv, s'il existe."""
    if not arcs_path.exists():
        return None
    arcs = pd.read_csv(arcs_path, dtype=str)
    out: dict[str, set[str]] = {}
    for prefix, sens in PREFIXES.items():
        m = arcs["libelle"].str.startswith(prefix, na=False)
        out[sens] = set(arcs.loc[m, "iu_ac"].str.strip().dropna())
    return out


# --------------------------------------------------------------------------- accumulateurs
class Acc:
    """Agrégats globaux calculés progressivement, bloc par bloc."""

    def __init__(self) -> None:
        self.rows = 0
        self.nulls: Counter[str] = Counter()
        self.ids: set[str] = set()
        self.t_invalid = 0  # horodatage présent mais non parsable
        self.t_min: pd.Timestamp | None = None
        self.t_max: pd.Timestamp | None = None
        self.t_min_raw = self.t_max_raw = ""
        self.offsets: Counter[str] = Counter()
        self.rows_per_day: Counter[str] = Counter()
        self.rows_per_month: Counter[str] = Counter()
        self.ids_per_month: dict[str, set[str]] = defaultdict(set)
        self.etat_trafic: Counter[str] = Counter()
        self.etat_arc: Counter[str] = Counter()
        self.dispo_invalid: Counter[str] = Counter()
        self.dispo_min: dict[str, pd.Timestamp] = {}
        self.dispo_max: dict[str, pd.Timestamp] = {}
        self.dispo_values: dict[str, dict[str, set[str]]] = {
            COL_DEBUT: defaultdict(set), COL_FIN: defaultdict(set)}
        self.before_debut = 0
        self.after_fin = 0
        self.rows_with_debut = 0
        self.rows_with_fin = 0
        self.perim_parts: list[pd.DataFrame] = []
        self.perim_raw_nonnum: Counter[str] = Counter()  # valeur présente mais non numérique

    def update_minmax(self, ts: pd.Series, raw: pd.Series) -> None:
        """Met à jour les bornes temporelles globales (en UTC) et les chaînes originales."""
        if ts.notna().any():
            i_min, i_max = ts.idxmin(), ts.idxmax()
            if self.t_min is None or ts[i_min] < self.t_min:
                self.t_min, self.t_min_raw = ts[i_min], raw[i_min]
            if self.t_max is None or ts[i_max] > self.t_max:
                self.t_max, self.t_max_raw = ts[i_max], raw[i_max]

    def process(self, batch: pa.RecordBatch) -> None:
        """Intègre un bloc dans les agrégats."""
        n = batch.num_rows
        self.rows += n
        for name, col in zip(batch.schema.names, batch.columns):
            self.nulls[name] += col.null_count
        df = batch.select([c for c in COLUMNS if not c.startswith("geo_")]).to_pandas()
        df[COL_ID] = df[COL_ID].str.strip()
        self.ids.update(df[COL_ID].dropna().unique())

        # --- horodatage (chaîne originale conservée)
        raw_t = df[COL_T]
        ts = parse_utc(raw_t)
        self.t_invalid += int((raw_t.notna() & ts.isna()).sum())
        self.update_minmax(ts, raw_t)
        offs = raw_t.str.extract(OFFSET_RE, expand=False)
        offs = offs.where(raw_t.isna() | offs.notna(), "<sans offset>").fillna("<horodatage manquant>")
        self.offsets.update(offs.value_counts().to_dict())
        valid = ts.notna()
        day = raw_t.str[:10].where(valid)   # date civile telle qu'écrite dans le CSV
        month = raw_t.str[:7].where(valid)
        self.rows_per_day.update(day.value_counts().to_dict())
        self.rows_per_month.update(month.value_counts().to_dict())
        for m, g in df.loc[valid, COL_ID].groupby(month[valid]):
            self.ids_per_month[m].update(g.dropna().unique())

        # --- catégorielles
        self.etat_trafic.update(df[COL_ETAT_TRAFIC].fillna("<manquant>").value_counts().to_dict())
        self.etat_arc.update(df[COL_ETAT_ARC].fillna("<manquant>").value_counts().to_dict())

        # --- dates de disponibilité
        parsed = {}
        for col in (COL_DEBUT, COL_FIN):
            p = parse_utc(df[col])
            parsed[col] = p
            self.dispo_invalid[col] += int((df[col].notna() & p.isna()).sum())
            if p.notna().any():
                lo, hi = p.min(), p.max()
                self.dispo_min[col] = min(self.dispo_min.get(col, lo), lo)
                self.dispo_max[col] = max(self.dispo_max.get(col, hi), hi)
            pairs = df[[COL_ID, col]].dropna().drop_duplicates()
            for i, v in zip(pairs[COL_ID], pairs[col]):
                self.dispo_values[col][i].add(v)
        has_d = ts.notna() & parsed[COL_DEBUT].notna()
        has_f = ts.notna() & parsed[COL_FIN].notna()
        self.rows_with_debut += int(has_d.sum())
        self.rows_with_fin += int(has_f.sum())
        self.before_debut += int((ts[has_d] < parsed[COL_DEBUT][has_d]).sum())
        self.after_fin += int((ts[has_f] > parsed[COL_FIN][has_f]).sum())

        # --- périmètre PI_/PE_ : on ne garde que les colonnes utiles, typées compactement
        lib = df[COL_LIB].fillna("")
        sens = pd.Series(pd.NA, index=df.index, dtype="object")
        for prefix, s in PREFIXES.items():
            sens[lib.str.startswith(prefix)] = s
        m = sens.notna()
        if m.any():
            p = df.loc[m]
            q = pd.to_numeric(p[COL_Q], errors="coerce")
            k = pd.to_numeric(p[COL_K], errors="coerce")
            self.perim_raw_nonnum["q"] += int((p[COL_Q].notna() & q.isna()).sum())
            self.perim_raw_nonnum["k"] += int((p[COL_K].notna() & k.isna()).sum())
            self.perim_parts.append(pd.DataFrame({
                "id": p[COL_ID], "libelle": p[COL_LIB], "sens": sens[m],
                "t_raw": p[COL_T], "ts": ts[m], "month": month[m],
                "q_raw_null": p[COL_Q].isna(), "k_raw_null": p[COL_K].isna(),
                "q": q.astype("float64"), "k": k.astype("float64"),
                "etat_trafic": p[COL_ETAT_TRAFIC], "etat_arc": p[COL_ETAT_ARC],
                "debut": parsed[COL_DEBUT][m], "fin": parsed[COL_FIN][m],
            }))


# --------------------------------------------------------------------------- lecture
def read_all(path: Path) -> tuple[Acc, int, list[str]]:
    """Parcourt tout le CSV en flux ; compte et échantillonne les lignes mal formées."""
    bad: list[str] = []
    n_bad = 0

    def on_invalid(row: pacsv.InvalidRow) -> str:
        nonlocal n_bad
        n_bad += 1
        if len(bad) < MAX_BAD_EXAMPLES:
            bad.append(f"ligne {row.number} : {row.actual_columns} colonnes au lieu de "
                       f"{row.expected_columns} ; début = {row.text[:100]!r}")
        return "skip"  # comptée et signalée, pas ignorée silencieusement

    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(skip_rows=1, column_names=COLUMNS, block_size=BLOCK_SIZE),
        parse_options=pacsv.ParseOptions(delimiter=";", invalid_row_handler=on_invalid),
        convert_options=pacsv.ConvertOptions(
            column_types={c: pa.string() for c in COLUMNS}, strings_can_be_null=True),
    )
    acc = Acc()
    for i, batch in enumerate(reader, 1):
        acc.process(batch)
        print(f"\r  blocs lus : {i}  lignes : {acc.rows:,}", end="", flush=True)
    print()
    return acc, n_bad, bad


# --------------------------------------------------------------------------- rapport
def report_general(path: Path, acc: Acc, n_bad: int) -> None:
    section("1. INFORMATIONS GÉNÉRALES (exact)")
    size = path.stat().st_size
    print(f"Fichier                    : {path}")
    print(f"Taille                     : {size:,} octets ({size / 1024**3:.3f} Gio)")
    print(f"Lignes de données lues     : {acc.rows:,}")
    print(f"Lignes mal formées (rejet) : {n_bad:,}  -> total enregistrements = {acc.rows + n_bad:,}")
    print(f"Colonnes                   : {len(COLUMNS)}")
    print(f"Tronçons distincts ({COL_ID}) : {len(acc.ids):,}")
    sub("Colonnes : type de lecture et valeurs manquantes (chaîne vide = manquant)")
    t = pd.DataFrame({
        "type lu": "string (lecture brute, aucune conversion)",
        "manquants": [acc.nulls[c] for c in COLUMNS],
        "% manquants": [pct(acc.nulls[c], acc.rows) for c in COLUMNS],
    }, index=COLUMNS)
    table(t)
    print("Types interprétés pour l'analyse : horodatages ISO 8601 -> instant UTC ; "
          "débit/occupation -> float64 (périmètre PI_/PE_).")


def report_time(acc: Acc) -> None:
    section("2. COUVERTURE TEMPORELLE (exact, toutes lignes)")
    print(f"Min : {acc.t_min_raw}  (UTC {acc.t_min})")
    print(f"Max : {acc.t_max_raw}  (UTC {acc.t_max})")
    print("Convention : jour/mois = date civile telle qu'écrite dans le CSV (avant l'offset).")
    days = pd.Series(acc.rows_per_day).sort_index()
    print(f"Jours distincts : {len(days):,}")
    sub("Lignes et tronçons distincts par mois")
    months = sorted(acc.rows_per_month)
    table(pd.DataFrame({"lignes": [acc.rows_per_month[m] for m in months],
                        "tronçons distincts": [len(acc.ids_per_month[m]) for m in months]},
                       index=months))
    sub("Lignes par jour")
    if len(days):
        print(f"min {days.min():,} | max {days.max():,} | moyenne {days.mean():,.1f} | "
              f"médiane {days.median():,.1f}")
        full = pd.date_range(days.index.min(), days.index.max(), freq="D").strftime("%Y-%m-%d")
        missing = sorted(set(full) - set(days.index))
        print(f"Jours entièrement absents entre les bornes : {len(missing)}"
              + (f" -> {missing[:30]}{' ...' if len(missing) > 30 else ''}" if missing else ""))
        print("Jours les moins fournis :")
        table(days.nsmallest(5).rename("lignes"))
    sub("Offsets horaires présents dans les horodatages")
    o = pd.Series(acc.offsets).sort_values(ascending=False)
    table(pd.DataFrame({"lignes": o, "%": [pct(v, acc.rows) for v in o]}))
    print("NB : une plage temporelle continue ne prouve pas l'exhaustivité du fichier "
          "(heures manquantes possibles à l'intérieur des jours présents).")


def report_perimeter(per: pd.DataFrame, expected: dict[str, set[str]] | None) -> None:
    section("3. PÉRIMÈTRE PI_ / PE_ (exact)")
    print(f"Lignes du périmètre : {len(per):,}")
    for sens in PREFIXES.values():
        d = per[per["sens"] == sens]
        ids = set(d["id"].dropna())
        sub(f"Sens {sens}")
        print(f"Lignes : {len(d):,}")
        print(f"Tronçons distincts : {len(ids)} (attendus : {EXPECTED_COUNTS[sens]})")
        print(f"Dates : {d['ts'].min()} -> {d['ts'].max()} (UTC)")
        print("Identifiants :", ", ".join(sorted(ids, key=lambda x: (len(x), x))))
        if expected is not None:
            exp = expected[sens]
            print(f"arcs.csv : {len(exp)} attendus | absents du CSV : {sorted(exp - ids) or 'aucun'}"
                  f" | présents mais non attendus : {sorted(ids - exp) or 'aucun'}")
    if expected is None:
        print("\narcs.csv introuvable : comparaison des identifiants non effectuée.")
    sub("Lignes par mois et par sens")
    table(pd.crosstab(per["month"], per["sens"], margins=True, margins_name="total"))
    sub("Lignes par tronçon")
    by = per.groupby(["sens", "id"], observed=True).size()
    table(by.groupby(level="sens").describe()[["min", "max", "mean", "50%"]]
          .rename(columns={"50%": "médiane", "mean": "moyenne"}))
    sub("10 tronçons les moins représentés")
    lib = per.drop_duplicates("id").set_index("id")["libelle"]
    low = by.nsmallest(10).rename("lignes").reset_index()
    low["libelle"] = low["id"].map(lib)
    print(low.to_string(index=False))


def report_numeric(per: pd.DataFrame, acc: Acc) -> None:
    section("4. VARIABLES NUMÉRIQUES — périmètre PI_/PE_ (exact)")
    rows = []
    for key, col in (("q", COL_Q), ("k", COL_K)):
        v = per[key].to_numpy()
        inf = np.isinf(v)
        fin = v[np.isfinite(v)]
        qs = np.quantile(fin, [0.25, 0.5, 0.75]) if fin.size else [np.nan] * 3
        rows.append({
            "variable": col,
            "disponibles (finies)": fin.size,
            "manquantes (vide)": int(per[f"{key}_raw_null"].sum()),
            "non numériques": acc.perim_raw_nonnum[key],
            "infinies": int(inf.sum()),
            "min": fin.min() if fin.size else np.nan,
            "Q1": qs[0], "médiane": qs[1], "Q3": qs[2],
            "max": fin.max() if fin.size else np.nan,
            "moyenne": fin.mean() if fin.size else np.nan,
            "écart-type": fin.std(ddof=1) if fin.size > 1 else np.nan,
            "= 0": int((fin == 0).sum()),
            "< 0": int((fin < 0).sum()),
            "> 100": int((fin > 100).sum()) if key == "k" else "-",
        })
    table(pd.DataFrame(rows).set_index("variable").T)
    print("Quartiles EXACTS (np.quantile, interpolation linéaire, sur toutes les valeurs finies).")
    print("Écart-type d'échantillon (ddof=1). Aucune valeur atypique corrigée ni supprimée.")
    print("'non numériques' = cellule non vide que la conversion numérique ne sait pas lire "
          "(texte, 'NaN'...).")


def report_categorical(per: pd.DataFrame, acc: Acc) -> None:
    section("5. VARIABLES CATÉGORIELLES (exact)")
    for name, c in ((COL_ETAT_TRAFIC, acc.etat_trafic), (COL_ETAT_ARC, acc.etat_arc)):
        sub(f"{name} — toutes lignes")
        s = pd.Series(c).sort_values(ascending=False)
        table(pd.DataFrame({"lignes": s, "%": [pct(v, acc.rows) for v in s]}))
    p = per.assign(etat_arc=per["etat_arc"].fillna("<manquant>"),
                   etat_trafic=per["etat_trafic"].fillna("<manquant>"),
                   q_dispo=np.isfinite(per["q"]), k_dispo=np.isfinite(per["k"]))
    sub(f"{COL_ETAT_TRAFIC} — périmètre PI_/PE_")
    table(p["etat_trafic"].value_counts())
    sub(f"{COL_ETAT_ARC} × disponibilité des mesures — périmètre PI_/PE_")
    table(p.groupby("etat_arc", observed=True).agg(lignes=("q", "size"), q_dispo=("q_dispo", "sum"),
                                    k_dispo=("k_dispo", "sum")))
    table(pd.crosstab(p["etat_arc"], [p["q_dispo"], p["k_dispo"]]).rename_axis(
        columns=["q dispo", "k dispo"]))
    open_mods = [m for m in p["etat_arc"].unique() if "ouvert" in str(m).lower()]
    print(f"\nModalité(s) considérée(s) comme « ouvert » (contient 'ouvert') : {open_mods}")
    o = p[p["etat_arc"].isin(open_mods)]
    if len(o):
        print(f"Lignes ouvertes : {len(o):,} | q manquant : {(~o['q_dispo']).sum():,} "
              f"({pct((~o['q_dispo']).sum(), len(o))}) | k manquant : {(~o['k_dispo']).sum():,} "
              f"({pct((~o['k_dispo']).sum(), len(o))})")
        g = o.groupby(["sens", "id", "libelle"], observed=True)[["q_dispo", "k_dispo"]].sum()
        g["lignes ouvertes"] = o.groupby(["sens", "id", "libelle"], observed=True).size()
        for key in ("q", "k"):
            never = g[g[f"{key}_dispo"] == 0]
            sub(f"Tronçons sans aucun {key} disponible sur les lignes ouvertes : {len(never)}")
            if len(never):
                print(never.reset_index()[["sens", "id", "libelle", "lignes ouvertes"]]
                      .to_string(index=False))


def report_dispo(per: pd.DataFrame, acc: Acc) -> None:
    section("6. DATES DE DISPONIBILITÉ (exact)")
    for col in (COL_DEBUT, COL_FIN):
        multi = sum(1 for v in acc.dispo_values[col].values() if len(v) > 1)
        print(f"{col} : min {acc.dispo_min.get(col)} | max {acc.dispo_max.get(col)} (UTC) | "
              f"manquants {acc.nulls[col]:,} ({pct(acc.nulls[col], acc.rows)}) | "
              f"non parsables {acc.dispo_invalid[col]:,} | "
              f"tronçons avec plusieurs valeurs distinctes : {multi}")
    print("\nConvention de comparaison (exploratoire, PAS une règle de nettoyage) :")
    print("  instants comparés en UTC ; bornes inclusives [début, fin] ;")
    print("  une date sans heure est lue comme minuit (UTC si pas d'offset).")
    print("  On ne compare qu'aux bornes renseignées et parsables.")
    print(f"Toutes lignes : avant début {acc.before_debut:,} / {acc.rows_with_debut:,} ; "
          f"après fin {acc.after_fin:,} / {acc.rows_with_fin:,}")
    hd, hf = per["debut"].notna(), per["fin"].notna()
    b = int((per.loc[hd, "ts"] < per.loc[hd, "debut"]).sum())
    a = int((per.loc[hf, "ts"] > per.loc[hf, "fin"]).sum())
    print(f"Périmètre PI_/PE_ : avant début {b:,} / {int(hd.sum()):,} ; "
          f"après fin {a:,} / {int(hf.sum()):,}")


def report_quality(per: pd.DataFrame, acc: Acc, n_bad: int, bad: list[str]) -> None:
    section("7. CONTRÔLES DE QUALITÉ (exact)")
    print(f"{COL_ID} manquants (toutes lignes) : {acc.nulls[COL_ID]:,}")
    print(f"{COL_T} manquants : {acc.nulls[COL_T]:,} | présents mais invalides : {acc.t_invalid:,}")
    print(f"Lignes rejetées par le parseur CSV (nb de colonnes incorrect) : {n_bad:,}")
    for b in bad:
        print("   ", b)
    sub(f"Doublons sur ({COL_ID}, {COL_T}) — périmètre PI_/PE_")
    print("Clé temporelle = instant UTC (deux écritures du même instant avec offsets différents "
          "sont donc considérées identiques) ; lignes sans id ou horodatage valide exclues.")
    k = per[per["id"].notna() & per["ts"].notna()]
    dup = k[k.duplicated(["id", "ts"], keep=False)]
    if dup.empty:
        print("Aucun doublon.")
        return
    meas = ["q", "k", "etat_trafic", "etat_arc"]
    n_keys = dup.groupby(["id", "ts"], observed=True).ngroups
    nuniq = dup.fillna({"etat_trafic": "<NA>", "etat_arc": "<NA>"}).astype({"q": str, "k": str}) \
        .groupby(["id", "ts"], observed=True)[meas].nunique().max(axis=1)
    print(f"Clés dupliquées : {n_keys:,} | lignes concernées : {len(dup):,} | "
          f"lignes excédentaires : {len(dup) - n_keys:,}")
    print(f"  - clés aux mesures strictement identiques : {(nuniq == 1).sum():,}")
    print(f"  - clés aux mesures différentes            : {(nuniq > 1).sum():,}")
    print("Tronçons les plus touchés :")
    table(dup.groupby(["sens", "id"], observed=True).size().nlargest(10).rename("lignes"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, nargs="?",
                        default=Path("data/comptages-routiers-permanents.csv"))
    parser.add_argument("--arcs", type=Path, default=Path("arcs.csv"))
    args = parser.parse_args()
    start = time.perf_counter()
    if not args.path.exists():
        print(f"Fichier introuvable : {args.path}")
        return 1
    check_header(args.path)
    print(f"Lecture en flux de {args.path} ...")
    acc, n_bad, bad = read_all(args.path)
    per = pd.concat(acc.perim_parts, ignore_index=True) if acc.perim_parts else \
        pd.DataFrame(columns=["id", "libelle", "sens", "t_raw", "ts", "month", "q_raw_null",
                              "k_raw_null", "q", "k", "etat_trafic", "etat_arc", "debut", "fin"])
    acc.perim_parts.clear()
    for c in ("id", "libelle", "sens", "month", "etat_trafic", "etat_arc"):
        per[c] = per[c].astype("category")

    report_general(args.path, acc, n_bad)
    report_time(acc)
    report_perimeter(per, load_expected_ids(args.arcs))
    report_numeric(per, acc)
    report_categorical(per, acc)
    report_dispo(per, acc)
    report_quality(per, acc, n_bad, bad)
    section("FIN")
    print("Toutes les statistiques ci-dessus sont exactes (calculées sur la totalité des lignes lues).")
    print(f"Temps d'exécution : {time.perf_counter() - start:,.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
