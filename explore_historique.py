"""Exploration factuelle (lecture seule) des fichiers historiques de comptage routier 2020-2025.

Parcourt data/<année>/* en flux (pyarrow, par blocs), calcule des statistiques exactes et
affiche uniquement des chiffres et des tableaux. Aucune interprétation, aucun nettoyage,
aucune imputation, aucune suppression, aucun fichier produit.

Usage : python explore_historique.py [--years 2020 2021 ...] [--data-dir data] [--arcs arcs.csv]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

DEFAULT_YEARS: list[int] = list(range(2020, 2026))
CORE = ["iu_ac", "libelle", "t_1h"]
REQUIRED = ["iu_ac", "libelle", "t_1h", "q", "k", "etat_trafic", "etat_barre"]
NODES = ["iu_nd_amont", "iu_nd_aval"]
KEEP_PERIM = REQUIRED + NODES
GEOM = {"dessin", "geo_shape", "geo_point_2d"}
PREFIXES: dict[str, str] = {"PI_": "PI", "PE_": "PE"}
EXPECTED_N: dict[str, int] = {"PI": 82, "PE": 85}
DOC_ETAT_TRAFIC = {"0": "inconnu", "1": "fluide", "2": "pré-saturé", "3": "saturé", "4": "bloqué"}
DOC_ETAT_BARRE = {"0": "inconnu", "1": "ouvert", "2": "barré", "3": "invalide"}
OPEN = "1"
BLOCK_SIZE = 32 * 1024 * 1024
OFFSET_RE = r"(?<=:\d\d)(Z|[+-]\d{2}:?\d{2})$"
HOUR = pd.Timedelta(hours=1)
TYPE_PATTERNS = [("entier", r"-?\d+"), ("décimal", r"-?\d+[.,]\d+"),
                 ("date-heure", r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?.*")]

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 1000)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 120)


# =========================================================================== affichage
def section(title: str) -> None:
    """Titre de section."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def sub(title: str) -> None:
    """Sous-titre."""
    print(f"\n--- {title} ---")


def pct(n: float, d: float) -> str:
    """Pourcentage formaté (n/a si dénominateur nul)."""
    return f"{100 * n / d:.2f} %" if d else "n/a"


def show(obj: pd.DataFrame | pd.Series, index: bool = True) -> None:
    """Affiche un tableau complet (ou la mention 'aucun')."""
    if len(obj) == 0:
        print("(aucun)")
        return
    if isinstance(obj, pd.Series):
        obj = obj.to_frame()
    print(obj.to_string(index=index))


def intervals(idx: pd.DatetimeIndex, step: pd.Timedelta) -> pd.DataFrame:
    """Regroupe des instants triés en intervalles consécutifs (début, fin, nombre)."""
    if len(idx) == 0:
        return pd.DataFrame(columns=["début", "fin", "nombre"])
    idx = pd.DatetimeIndex(sorted(idx)).as_unit("ns")
    brk = np.r_[True, np.diff(idx.asi8) != step.value]
    grp = np.cumsum(brk)
    s = pd.Series(idx, index=grp)
    out = s.groupby(level=0).agg(["min", "max", "size"])
    out.columns = ["début", "fin", "nombre"]
    return out.reset_index(drop=True)


# =========================================================================== temps
def parse_raw_ts(raw: pd.Series) -> pd.DataFrame:
    """Analyse des chaînes d'horodatage uniques : motif, offset, instant naïf (heure murale)."""
    s = pd.Series(raw, dtype="object").astype(str).reset_index(drop=True)
    motif = s.str.replace(r"\d", "9", regex=True)
    offset = s.str.extract(OFFSET_RE, expand=False)
    base = s.str.replace(OFFSET_RE, "", regex=True).str.strip()
    ts = pd.to_datetime(base, format="ISO8601", errors="coerce")
    return pd.DataFrame({"raw": s, "motif": motif, "offset": offset, "ts": ts})


def last_sunday(year: int, month: int) -> pd.Timestamp:
    """Dernier dimanche du mois (31 mars / 31 octobre comme point de départ)."""
    d = pd.Timestamp(year, month, 31)
    return d - pd.Timedelta(days=(d.weekday() + 1) % 7)


# =========================================================================== structures
@dataclass
class FileInfo:
    """Informations collectées sur un fichier."""
    idx: int
    year: int
    path: Path
    size: int
    encoding: str = ""
    header: tuple[str, ...] = ()
    rows: int = 0
    bad: int = 0
    bad_examples: list[str] = field(default_factory=list)
    error: str = ""
    missing_required: list[str] = field(default_factory=list)
    ts_set: set[str] = field(default_factory=set)
    types: dict[str, set[str]] = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class YearAcc:
    """Agrégats incrémentaux d'une année (toutes lignes) + lignes PI/PE compactes."""
    year: int
    files: list[FileInfo] = field(default_factory=list)
    rows: int = 0
    nulls: Counter = field(default_factory=Counter)
    col_rows: Counter = field(default_factory=Counter)
    ids: set = field(default_factory=set)
    ts_counter: Counter = field(default_factory=Counter)
    ts_null: int = 0
    month_ids: dict = field(default_factory=lambda: defaultdict(set))
    cat_all: dict = field(default_factory=lambda: {"etat_trafic": Counter(), "etat_barre": Counter()})
    perim_parts: list = field(default_factory=list)


@dataclass
class GlobalAcc:
    """Agrégats conservés entre années (tous de taille modérée)."""
    years: list = field(default_factory=list)
    missing_dirs: list = field(default_factory=list)
    year_accs: dict = field(default_factory=dict)
    summaries: dict = field(default_factory=dict)
    id_year: list = field(default_factory=list)
    assoc: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    num_vc: dict = field(default_factory=dict)
    num_cnt: dict = field(default_factory=lambda: defaultdict(Counter))
    cat_perim: dict = field(default_factory=lambda: {"etat_trafic": Counter(), "etat_barre": Counter()})
    cross_barre: Counter = field(default_factory=Counter)
    k_vs_etat: list = field(default_factory=list)
    open_by_id: list = field(default_factory=list)


# =========================================================================== lecture
def detect(path: Path) -> tuple[str, str, list[str]]:
    """Encodage (sur le premier Mo) et en-tête normalisé (minuscules, sans BOM ni guillemets)."""
    with path.open("rb") as f:
        raw = f.read(1 << 20)
    if raw.startswith(b"\xef\xbb\xbf"):
        enc, label, raw = "utf8", "UTF-8 avec BOM", raw[3:]
    else:
        try:
            raw.decode("utf-8")
            enc, label = "utf8", "UTF-8 sans BOM"
        except UnicodeDecodeError as e:
            if e.start >= len(raw) - 4 and len(raw) == 1 << 20:
                enc, label = "utf8", "UTF-8 sans BOM"
            else:
                enc, label = "latin-1", "non UTF-8 (lu en latin-1)"
    first = raw.split(b"\n", 1)[0].rstrip(b"\r")
    text = first.decode("utf-8" if enc == "utf8" else "latin-1", errors="replace")
    header = [h.strip().strip('"').strip().lower() for h in text.split(";")]
    seen: Counter = Counter()
    out = []
    for h in header:  # noms dupliqués rendus uniques pour la lecture
        seen[h] += 1
        out.append(h if seen[h] == 1 else f"{h}__{seen[h]}")
    return enc, label, out


def classify_types(arr: pa.Array) -> set[str]:
    """Types observés sur les valeurs distinctes d'une colonne (premier bloc, ≤ 2000 valeurs)."""
    u = pc.unique(arr).drop_null().slice(0, 2000)
    s = pd.Series(u.to_pylist(), dtype="object").astype(str)
    if s.empty:
        return {"(vide)"}
    left = pd.Series(True, index=s.index)
    found = set()
    for name, pat in TYPE_PATTERNS:
        m = left & s.str.fullmatch(pat)
        if m.any():
            found.add(name)
        left &= ~m
    if left.any():
        found.add("texte")
    return found


def process_batch(batch: pa.RecordBatch, fi: FileInfo, ya: YearAcc, first: bool) -> None:
    """Intègre un bloc : agrégats toutes lignes + extraction des lignes PI/PE."""
    n = batch.num_rows
    fi.rows += n
    ya.rows += n
    names = batch.schema.names
    for name, col in zip(names, batch.columns):
        ya.nulls[name] += col.null_count
        ya.col_rows[name] += n
        if first:
            fi.types[name] = classify_types(col)
    if "iu_ac" in names:
        ya.ids.update(x.strip() for x in pc.unique(batch.column("iu_ac")).to_pylist() if x is not None)
    if "t_1h" in names:
        t = batch.column("t_1h")
        ya.ts_null += t.null_count
        for it in pc.value_counts(t).to_pylist():
            if it["values"] is not None:
                ya.ts_counter[it["values"]] += it["counts"]
                fi.ts_set.add(it["values"])
        if "iu_ac" in names:
            month = pc.utf8_slice_codeunits(t, start=0, stop=7)
            g = pa.table({"m": month, "id": batch.column("iu_ac")}).group_by(["m", "id"]).aggregate([])
            for m, i in zip(g.column("m").to_pylist(), g.column("id").to_pylist()):
                if m is not None and i is not None:
                    ya.month_ids[m].add(i.strip())
    for c in ("etat_trafic", "etat_barre"):
        if c in names:
            for it in pc.value_counts(batch.column(c)).to_pylist():
                key = "<manquant>" if it["values"] is None else it["values"]
                ya.cat_all[c][key] += it["counts"]
    if not all(c in names for c in CORE):
        return
    lib = batch.column("libelle")
    mask = pc.fill_null(pc.or_(pc.starts_with(lib, pattern="PI_"), pc.starts_with(lib, pattern="PE_")), False)
    sub_b = batch.filter(mask)
    if sub_b.num_rows == 0:
        return
    df = sub_b.select([c for c in KEEP_PERIM if c in names]).to_pandas()
    for c in KEEP_PERIM:
        if c not in df.columns:
            df[c] = pd.Series(pd.NA, index=df.index, dtype="object")
    df["file"] = np.int32(fi.idx)
    ya.perim_parts.append(df)


def read_file(fi: FileInfo, ya: YearAcc) -> None:
    """Lit un fichier en flux ; toute erreur est consignée (lecture éventuellement partielle)."""
    def on_invalid(row: pacsv.InvalidRow) -> str:
        fi.bad += 1
        if len(fi.bad_examples) < 3:
            fi.bad_examples.append(f"ligne {row.number} : {row.actual_columns} colonnes au lieu de "
                                   f"{row.expected_columns} ; début = {str(row.text)[:80]!r}")
        return "skip"  # comptée et signalée

    try:
        enc, label, header = detect(fi.path)
        fi.encoding, fi.header = label, tuple(header)
        if len(header) < 2:
            fi.error = "séparateur ';' absent de la première ligne : fichier non lu"
            return
        fi.missing_required = [c for c in REQUIRED if c not in header]
        include = [c for c in header if c not in GEOM]
        reader = pacsv.open_csv(
            fi.path,
            read_options=pacsv.ReadOptions(skip_rows=1, column_names=header,
                                           block_size=BLOCK_SIZE, encoding=enc),
            parse_options=pacsv.ParseOptions(delimiter=";", invalid_row_handler=on_invalid),
            convert_options=pacsv.ConvertOptions(include_columns=include,
                                                 column_types={c: pa.string() for c in include},
                                                 strings_can_be_null=True, null_values=[""]),
        )
        first = True
        for batch in reader:
            process_batch(batch, fi, ya, first)
            first = False
    except Exception as e:  # noqa: BLE001 — consigné et affiché, jamais ignoré
        fi.error = f"{type(e).__name__}: {str(e)[:300]}" + (
            f" (lecture partielle : {fi.rows:,} lignes intégrées)" if fi.rows else "")


# =========================================================================== stats numériques
def stats_from_vc(vc: pd.Series | None, cnt: Counter, is_k: bool) -> dict:
    """Statistiques exactes à partir des effectifs par valeur (valeurs finies uniquement)."""
    rows = cnt["lignes"]
    d = {"lignes": rows, "disponibles": cnt["finies"],
         "manquantes (vide)": cnt["vides"], "% manquantes": pct(cnt["vides"], rows),
         "non numériques": cnt["non_num"], "infinies": cnt["inf"]}
    vc = pd.Series(dtype="float64") if vc is None else vc[vc > 0].sort_index()
    n = int(vc.sum())
    if n == 0:
        d.update({k: np.nan for k in ("min", "Q1", "médiane", "Q3", "max", "moyenne", "écart-type")})
        d.update({"= 0": 0, "< 0": 0, "> 100": 0 if is_k else "-"})
        return d
    v = vc.index.to_numpy(dtype="float64")
    c = vc.to_numpy(dtype="int64")
    cum = np.cumsum(c)

    def at(r: int) -> float:
        return float(v[np.searchsorted(cum, r, side="right")])

    def quant(p: float) -> float:
        h = (n - 1) * p
        lo, hi = int(np.floor(h)), int(np.ceil(h))
        return at(lo) + (h - lo) * (at(hi) - at(lo))

    mean = float((v * c).sum() / n)
    std = float(np.sqrt((c * (v - mean) ** 2).sum() / (n - 1))) if n > 1 else np.nan
    d.update({"min": v[0], "Q1": quant(0.25), "médiane": quant(0.5), "Q3": quant(0.75),
              "max": v[-1], "moyenne": mean, "écart-type": std,
              "= 0": int(c[v == 0].sum()), "< 0": int(c[v < 0].sum()),
              "> 100": int(c[v > 100].sum()) if is_k else "-"})
    return d


def numeric_parts(P: pd.DataFrame) -> dict:
    """Effectifs par valeur et compteurs, par (sous-ensemble, sens, variable)."""
    out = {}
    subsets = {"toutes": pd.Series(True, index=P.index), "etat_barre=1": P["etat_barre"] == OPEN}
    for sname, sm in subsets.items():
        for sens in ("PI", "PE", "PI+PE"):
            m = sm if sens == "PI+PE" else sm & (P["sens"] == sens)
            for var in ("q", "k"):
                x = P.loc[m, var]
                fin = np.isfinite(x)
                cnt = Counter(lignes=int(m.sum()), finies=int(fin.sum()),
                              vides=int(P.loc[m, f"{var}_vide"].sum()),
                              non_num=int(P.loc[m, f"{var}_nonnum"].sum()),
                              inf=int(np.isinf(x).sum()))
                out[(sname, sens, var)] = (x[fin].value_counts(), cnt)
    return out


def print_numeric(parts: dict) -> None:
    """Tableau des statistiques numériques par sous-ensemble."""
    for sname in ("toutes", "etat_barre=1"):
        sub(f"Variables numériques — lignes : {sname}")
        rows = {f"{var} {sens}": stats_from_vc(parts[(sname, sens, var)][0],
                                               parts[(sname, sens, var)][1], var == "k")
                for var in ("q", "k") for sens in ("PI", "PE", "PI+PE")}
        show(pd.DataFrame(rows))
    print("Quantiles EXACTS (calculés sur les effectifs exhaustifs de chaque valeur, interpolation "
          "linéaire identique à numpy.quantile). Écart-type d'échantillon (ddof=1).")
    print("'manquantes (vide)' = cellule vide ; 'non numériques' = cellule non vide non convertible.")


# =========================================================================== année
def build_perimeter(ya: YearAcc) -> pd.DataFrame:
    """Assemble les lignes PI/PE de l'année en DataFrame compact (aucune ligne retirée)."""
    if not ya.perim_parts:
        return pd.DataFrame()
    P = pd.concat(ya.perim_parts, ignore_index=True)
    ya.perim_parts.clear()
    P["iu_ac"] = P["iu_ac"].str.strip()
    P["sens"] = np.where(P["libelle"].str.startswith("PI_"), "PI", "PE")
    codes, uniq = pd.factorize(P["t_1h"])
    parsed = parse_raw_ts(pd.Series(uniq))
    P["ts"] = pd.Series(parsed["ts"].array.take(codes, allow_fill=True), index=P.index)
    P["t_vide"] = P["t_1h"].isna()
    P["t_invalide"] = P["t_1h"].notna() & P["ts"].isna()
    for var in ("q", "k"):
        raw = P[var]
        num = pd.to_numeric(raw, errors="coerce").astype("float64")
        P[f"{var}_vide"] = raw.isna()
        P[f"{var}_nonnum"] = raw.notna() & num.isna()
        P[var] = num
    P = P.drop(columns=["t_1h"])
    for c in ("iu_ac", "libelle", "sens", "etat_trafic", "etat_barre", "iu_nd_amont", "iu_nd_aval"):
        P[c] = P[c].astype("category")
    P["q_ok"] = np.isfinite(P["q"])
    P["k_ok"] = np.isfinite(P["k"])
    P["h"] = pd.util.hash_pandas_object(P[["q", "k", "etat_trafic", "etat_barre"]], index=False)
    return P


def year_general(ya: YearAcc) -> None:
    """Section 4 pour une année."""
    sub("Fichiers")
    t = pd.DataFrame([{"fichier": f.path.name, "Mo": round(f.size / 1024**2, 1), "encodage": f.encoding,
                       "colonnes": len(f.header), "lignes": f.rows, "rejetées": f.bad,
                       "secondes": round(f.seconds, 1), "erreur": f.error or ""} for f in ya.files])
    show(t, index=False)
    n_err = sum(1 for f in ya.files if f.error)
    size = sum(f.size for f in ya.files)
    print(f"Fichiers détectés : {len(ya.files)} | lus sans erreur : {len(ya.files) - n_err} | "
          f"avec erreur : {n_err}")
    print(f"Taille totale : {size:,} octets ({size / 1024**3:.3f} Gio)")
    print(f"Lignes lues : {ya.rows:,} | lignes rejetées : {sum(f.bad for f in ya.files):,}")
    for f in ya.files:
        for b in f.bad_examples:
            print(f"   rejet {f.path.name} : {b}")
        if f.missing_required:
            print(f"   colonnes indispensables absentes dans {f.path.name} : {f.missing_required}")
    sub("Colonnes : présence, types observés (premier bloc de chaque fichier), valeurs manquantes")
    cols = sorted(ya.col_rows, key=lambda c: (c not in REQUIRED, c))
    types: dict[str, set] = defaultdict(set)
    for f in ya.files:
        for c, s in f.types.items():
            types[c] |= s
    show(pd.DataFrame({
        "fichiers avec la colonne": [sum(c in f.header for f in ya.files) for c in cols],
        "types observés": [", ".join(sorted(types[c])) for c in cols],
        "lignes": [ya.col_rows[c] for c in cols],
        "manquants": [ya.nulls[c] for c in cols],
        "% manquants": [pct(ya.nulls[c], ya.col_rows[c]) for c in cols]}, index=cols))
    geo = sorted({c for f in ya.files for c in f.header if c in GEOM})
    print(f"Colonnes géométriques présentes mais non chargées : {geo or 'aucune'}")
    print(f"Tronçons distincts (iu_ac, toutes lignes) : {len(ya.ids):,}")


def year_time(ya: YearAcc) -> dict:
    """Section 5 pour une année ; renvoie des éléments réutilisés plus loin."""
    y = ya.year
    if not ya.ts_counter:
        print("Aucun horodatage lu.")
        return {"H": pd.Series(dtype="int64"), "days_absent": np.nan, "days": 0}
    tc = pd.Series(ya.ts_counter, name="lignes")
    info = parse_raw_ts(pd.Series(tc.index))
    info["lignes"] = tc.to_numpy()
    sub("Formats d'horodatage (chiffres remplacés par 9) et offsets")
    show(info.groupby("motif")["lignes"].sum().sort_values(ascending=False))
    show(info.assign(offset=info["offset"].fillna("<aucun offset>")).groupby("offset")["lignes"].sum())
    inval = info[info["ts"].isna()]
    print(f"Horodatages vides : {ya.ts_null:,} | non parsables : {int(inval['lignes'].sum()):,} lignes "
          f"({len(inval)} valeurs distinctes)")
    if len(inval):
        show(inval[["raw", "lignes"]].head(20), index=False)
    print("Convention : heure murale telle qu'écrite (offset éventuel retiré, aucun fuseau attribué).")
    H = info.dropna(subset=["ts"]).groupby("ts")["lignes"].sum().sort_index()
    print(f"Min : {H.index.min()} | Max : {H.index.max()}")
    D = H.groupby(H.index.normalize()).sum()
    print(f"Jours distincts : {len(D):,} | horodatages distincts : {len(H):,}")
    other = H[H.index.year != y]
    print(f"Lignes dont l'année de comptage ≠ dossier {y} : {int(other.sum()):,}")
    if len(other):
        show(other.groupby(other.index.year).sum().rename("lignes"))
    sub("Lignes et tronçons distincts par mois (toutes lignes)")
    M = H.groupby(H.index.to_period("M")).sum()
    show(pd.DataFrame({"lignes": M, "tronçons distincts":
                       [len(ya.month_ids.get(str(m), ())) for m in M.index]}))
    sub("Lignes par jour")
    print(f"min {D.min():,} | max {D.max():,} | moyenne {D.mean():,.1f} | médiane {D.median():,.1f}")
    print("10 jours les moins représentés :")
    show(D.nsmallest(10).rename("lignes"))
    cal = pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D")
    absent = cal.difference(D.index)
    sub(f"Jours entièrement absents (calendrier {y}) : {len(absent)}")
    show(intervals(absent, pd.Timedelta(days=1)), index=False)
    grid = pd.date_range(H.index.min(), H.index.max(), freq="h")
    miss = grid.difference(H.index)
    sub(f"Heures manquantes entre min et max observés : {len(miss)} (intervalles)")
    show(intervals(miss, HOUR), index=False)
    off_grid = H.index.difference(grid)
    print(f"Horodatages hors grille horaire pleine (minutes/secondes ≠ 0) : {len(off_grid)}")
    return {"H": H, "days_absent": len(absent), "days": len(D), "grid": grid}


def year_files_overlap(ya: YearAcc) -> None:
    """Bornes de chaque fichier et chevauchements."""
    sub("Bornes temporelles par fichier et chevauchements")
    rows = []
    for f in ya.files:
        ts = parse_raw_ts(pd.Series(sorted(f.ts_set)))["ts"].dropna() if f.ts_set else pd.Series(dtype="object")
        rows.append({"fichier": f.path.name, "min": ts.min() if len(ts) else pd.NaT,
                     "max": ts.max() if len(ts) else pd.NaT, "horodatages": len(f.ts_set)})
    t = pd.DataFrame(rows).sort_values("min")
    show(t, index=False)
    t = t.dropna(subset=["min"]).reset_index(drop=True)
    ov = [(t.loc[i - 1, "fichier"], t.loc[i, "fichier"]) for i in range(1, len(t))
          if t.loc[i, "min"] <= t.loc[i - 1, "max"]]
    print(f"Paires de fichiers consécutifs qui se chevauchent : {len(ov)}")
    for a, b in ov:
        print(f"   {a}  <->  {b}")
    c = Counter(s for f in ya.files for s in f.ts_set)
    shared = sorted(s for s, n in c.items() if n > 1)
    print(f"Horodatages présents dans plusieurs fichiers : {len(shared)}"
          + (f" -> {shared[:20]}{' ...' if len(shared) > 20 else ''}" if shared else ""))


def year_dst(ya: YearAcc, P: pd.DataFrame, H: pd.Series) -> None:
    """Lignes aux heures des changements d'heure (aucune correction)."""
    sub("Changements d'heure (dernier dimanche de mars / octobre), heures 00:00 à 05:00")
    rows = []
    dup = P[P["ts"].notna()].groupby(["iu_ac", "ts"], observed=True).size() if len(P) else pd.Series(dtype="int64")
    dup_ts = dup[dup > 1].groupby(level="ts").size() if len(dup) else pd.Series(dtype="int64")
    pts = P.groupby("ts").size() if len(P) else pd.Series(dtype="int64")
    for month in (3, 10):
        day = last_sunday(ya.year, month)
        for h in range(6):
            t = day + pd.Timedelta(hours=h)
            rows.append({"horodatage": t, "lignes (toutes)": int(H.get(t, 0)),
                         "lignes PI/PE": int(pts.get(t, 0)), "clés PI/PE dupliquées": int(dup_ts.get(t, 0))})
    show(pd.DataFrame(rows), index=False)


def year_perimeter(P: pd.DataFrame, expected: dict | None, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Section 6 pour une année ; renvoie le tableau par tronçon."""
    show(pd.DataFrame({"lignes": P.groupby("sens").size(),
                       "tronçons distincts": P.groupby("sens")["iu_ac"].nunique(),
                       "référence actuelle": pd.Series(EXPECTED_N)}))
    if expected is not None:
        for sens in ("PI", "PE"):
            obs = set(P.loc[P["sens"] == sens, "iu_ac"].dropna().astype(str))
            print(f"{sens} vs arcs.csv : absents = {sorted(expected[sens] - obs) or 'aucun'} ; "
                  f"supplémentaires = {sorted(obs - expected[sens]) or 'aucun'}")
    else:
        print("arcs.csv introuvable : comparaison non effectuée.")
    sub("Tronçons présents par mois et par sens")
    month = P["ts"].dt.to_period("M")
    show(P.groupby([month, "sens"], observed=True)["iu_ac"].nunique().unstack())
    sub("Associations identifiant / libellé / sens")
    A = P[["iu_ac", "libelle", "sens"]].drop_duplicates().astype(str)
    for a, b, lab in (("iu_ac", "libelle", "Identifiants à plusieurs libellés"),
                      ("libelle", "iu_ac", "Libellés à plusieurs identifiants"),
                      ("iu_ac", "sens", "Identifiants changeant de sens")):
        g = A.groupby(a)[b].agg(lambda s: " | ".join(sorted(set(s))))
        n = A.groupby(a)[b].nunique()
        print(f"{lab} : {int((n > 1).sum())}")
        show(g[n > 1])
    # Tableau par tronçon : présence, absences, lignes sans mesure
    V = P[P["ts"].notna() & P["iu_ac"].notna()]
    labels = A.groupby("iu_ac").agg(libelle=("libelle", lambda s: " | ".join(sorted(set(s)))),
                                    sens=("sens", lambda s: " | ".join(sorted(set(s)))))
    T = V.groupby("iu_ac", observed=True).agg(lignes=("ts", "size"), heures=("ts", "nunique"),
                                              début=("ts", "min"), fin=("ts", "max"),
                                              lignes_sans_q=("q_ok", lambda s: int((~s).sum())),
                                              lignes_sans_k=("k_ok", lambda s: int((~s).sum())))
    T.index = T.index.astype(str)
    S = V[["iu_ac", "ts"]].drop_duplicates().sort_values(["iu_ac", "ts"])
    gap = (S.groupby("iu_ac", observed=True)["ts"].diff() / HOUR - 1)
    S = S.assign(gap=gap)
    inner = S.groupby("iu_ac", observed=True)["gap"].agg(trous=lambda s: int((s > 0).sum()), plus_long=lambda s: s.max())
    inner.index = inner.index.astype(str)
    T = labels.join(T, how="right").join(inner)
    n_grid = len(grid)
    T["heures_absentes (grille année)"] = n_grid - T["heures"]
    lead = (T["début"] - grid.min()) / HOUR
    trail = (grid.max() - T["fin"]) / HOUR
    T["plus long trou (h)"] = pd.concat([T["plus_long"].fillna(0), lead, trail], axis=1).max(axis=1)
    T = T.drop(columns=["plus_long"]).rename(columns={"trous": "trous internes"})
    T = T.sort_values(["sens", "libelle"])
    sub(f"Couverture individuelle par tronçon (grille horaire de l'année : {n_grid} heures)")
    print("heures_absentes = heures de la grille sans aucune ligne ; lignes_sans_q/k = lignes "
          "présentes mais sans mesure ; trous mesurés sur heures absentes, bornes de grille incluses.")
    show(T)
    sub("Lignes par tronçon : résumé par sens")
    show(T.groupby("sens")["lignes"].describe()[["count", "min", "max", "mean", "50%"]]
         .rename(columns={"count": "tronçons", "mean": "moyenne", "50%": "médiane"}))
    sub("10 tronçons les moins représentés")
    show(T.nsmallest(10, "lignes")[["libelle", "sens", "lignes", "heures", "début", "fin"]])
    return T


def year_categorical(P: pd.DataFrame, ya: YearAcc) -> dict:
    """Section 8 pour une année ; renvoie des proportions pour le tableau interannuel."""
    for c, doc in (("etat_trafic", DOC_ETAT_TRAFIC), ("etat_barre", DOC_ETAT_BARRE)):
        sub(f"{c} — modalités observées")
        allc = pd.Series(ya.cat_all[c], dtype="int64")
        per = P[c].astype("object").fillna("<manquant>").value_counts()
        idx = sorted(set(allc.index) | set(per.index), key=str)
        tot_a, tot_p = int(allc.sum()), len(P)
        show(pd.DataFrame({
            "libellé documenté": [doc.get(str(i), "INATTENDUE") for i in idx],
            "toutes lignes": [int(allc.get(i, 0)) for i in idx],
            "% toutes": [pct(allc.get(i, 0), tot_a) for i in idx],
            "PI/PE": [int(per.get(i, 0)) for i in idx],
            "% PI/PE": [pct(per.get(i, 0), tot_p) for i in idx]}, index=idx))
    sub("etat_barre × disponibilité de q et k (PI/PE)")
    eb = P["etat_barre"].astype("object").fillna("<manquant>")
    show(pd.crosstab(eb, [P["q_ok"].rename("q dispo"), P["k_ok"].rename("k dispo")], margins=True))
    o = P[P["etat_barre"] == OPEN]
    nq, nk = int((~o["q_ok"]).sum()), int((~o["k_ok"]).sum())
    print(f"Lignes ouvertes (etat_barre=1) : {len(o):,} ({pct(len(o), len(P))}) | q manquant : {nq:,} "
          f"({pct(nq, len(o))}) | k manquant : {nk:,} ({pct(nk, len(o))})")
    ids_all = set(P["iu_ac"].dropna().astype(str))
    ids_open = set(o["iu_ac"].dropna().astype(str))
    print(f"Tronçons PI/PE sans aucune ligne ouverte : {sorted(ids_all - ids_open) or 'aucun'}")
    g = o.groupby("iu_ac", observed=True).agg(lignes_ouvertes=("q_ok", "size"), q=("q_ok", "sum"), k=("k_ok", "sum"))
    lab = P[["iu_ac", "libelle", "sens"]].drop_duplicates().astype(str).groupby("iu_ac").agg(
        libelle=("libelle", lambda s: " | ".join(sorted(set(s)))), sens=("sens", lambda s: " | ".join(sorted(set(s)))))
    g.index = g.index.astype(str)
    g = lab.join(g, how="right")
    for var in ("q", "k"):
        z = g[g[var] == 0]
        sub(f"Tronçons sans aucune mesure de {var} sur leurs lignes ouvertes : {len(z)}")
        show(z[["libelle", "sens", "lignes_ouvertes"]])
    sub("k (classes de la notice) × etat_trafic (PI/PE, sans modification)")
    kc = pd.cut(P["k"], [-np.inf, 15, 30, 50, np.inf], right=False,
                labels=["k<15", "15≤k<30", "30≤k<50", "k≥50"]).astype("object").fillna("k non disponible")
    et = P["etat_trafic"].astype("object").fillna("<manquant>")
    show(pd.crosstab(kc, et, margins=True))
    et_open = o["etat_trafic"].astype("object").fillna("<manquant>").value_counts()
    return {"open_rate": len(o) / len(P) if len(P) else np.nan,
            "q_open": 1 - nq / len(o) if len(o) else np.nan,
            "k_open": 1 - nk / len(o) if len(o) else np.nan,
            "et": P["etat_trafic"].astype("object").fillna("<manquant>").value_counts() / len(P),
            "et_open_n": et_open}


def year_quality(P: pd.DataFrame, H: pd.Series, grid: pd.DatetimeIndex, files: list[FileInfo]) -> int:
    """Section 9 pour une année ; renvoie le nombre de clés dupliquées."""
    print(f"Lignes PI/PE : {len(P):,} | iu_ac manquant : {int(P['iu_ac'].isna().sum()):,} | "
          f"t_1h vide : {int(P['t_vide'].sum()):,} | t_1h non parsable : {int(P['t_invalide'].sum()):,}")
    sub("Doublons sur (iu_ac, t_1h) — PI/PE, dans l'année")
    V = P[P["iu_ac"].notna() & P["ts"].notna()]
    d = V[V.duplicated(["iu_ac", "ts"], keep=False)]
    n_keys = 0
    if d.empty:
        print("Aucun doublon.")
    else:
        g = d.groupby(["iu_ac", "ts"], observed=True).agg(lignes=("h", "size"), mesures=("h", "nunique"),
                                                          fichiers=("file", "nunique"))
        n_keys = len(g)
        print(f"Clés dupliquées : {n_keys:,} | lignes concernées : {len(d):,} | lignes excédentaires : "
              f"{len(d) - n_keys:,}")
        print(f"  mesures identiques (q, k, etat_trafic, etat_barre) : {int((g['mesures'] == 1).sum()):,}")
        print(f"  mesures différentes                                : {int((g['mesures'] > 1).sum()):,}")
        print(f"  clés réparties sur plusieurs fichiers              : {int((g['fichiers'] > 1).sum()):,}")
        names = {f.idx: f.path.name for f in files}
        fp = d.groupby("file").size().rename("lignes dupliquées")
        fp.index = [names.get(i, i) for i in fp.index]
        show(fp)
    sub("Interruptions collectives")
    pts = P[P["ts"].notna()].groupby("ts").size()
    kts = P[P["ts"].notna()].groupby("ts")["k_ok"].sum()
    absent_net = grid.difference(H.index)
    absent_per = grid.difference(pts.index)
    nomeas = kts[kts == 0].index
    print(f"Heures sans aucune ligne (tout le réseau) : {len(absent_net)}")
    print(f"Heures sans aucune ligne PI/PE : {len(absent_per)}")
    show(intervals(absent_per, HOUR), index=False)
    print(f"Heures avec lignes PI/PE présentes mais aucun k disponible : {len(nomeas)}")
    show(intervals(pd.DatetimeIndex(nomeas), HOUR), index=False)
    print("(Les interruptions individuelles figurent dans le tableau de couverture par tronçon.)")
    sub("Nœuds amont/aval : identifiants associés à plusieurs couples (iu_nd_amont, iu_nd_aval)")
    N = P[["iu_ac", "iu_nd_amont", "iu_nd_aval"]].astype("object").fillna("<manquant>").drop_duplicates()
    nn = N.groupby("iu_ac").size()
    print(f"Tronçons concernés : {int((nn > 1).sum())}")
    show(N[N["iu_ac"].isin(nn[nn > 1].index)].sort_values("iu_ac"), index=False)
    return n_keys


def report_year(ya: YearAcc, expected: dict | None, G: GlobalAcc) -> None:
    """Rapport complet d'une année puis mise à jour des agrégats globaux."""
    y = ya.year
    section(f"ANNÉE {y} — 4. INFORMATIONS GÉNÉRALES")
    year_general(ya)
    section(f"ANNÉE {y} — 5. COUVERTURE TEMPORELLE (toutes lignes)")
    tinfo = year_time(ya)
    year_files_overlap(ya)
    P = build_perimeter(ya)
    H = tinfo["H"]
    grid = tinfo.get("grid", pd.DatetimeIndex([]))
    summ = {"fichiers": len(ya.files), "Gio": round(sum(f.size for f in ya.files) / 1024**3, 3),
            "lignes": ya.rows, "lignes PI/PE": len(P), "jours couverts": tinfo["days"],
            "jours absents": tinfo["days_absent"]}
    if P.empty:
        print("\nAucune ligne PI/PE pour cette année : sections 6 à 9 sans objet.")
        G.summaries[y] = summ
        return
    year_dst(ya, P, H)
    section(f"ANNÉE {y} — 6. PÉRIPHÉRIQUE PI_/PE_")
    year_perimeter(P, expected, grid)
    section(f"ANNÉE {y} — 7. VARIABLES NUMÉRIQUES (PI/PE)")
    parts = numeric_parts(P)
    print_numeric(parts)
    section(f"ANNÉE {y} — 8. VARIABLES CATÉGORIELLES")
    cat = year_categorical(P, ya)
    section(f"ANNÉE {y} — 9. CONTRÔLES DE QUALITÉ (PI/PE)")
    n_dup = year_quality(P, H, grid, ya.files)

    # ---- agrégats globaux
    ko = parts[("etat_barre=1", "PI+PE", "k")]
    kst = stats_from_vc(ko[0], ko[1], True)
    summ.update({"tronçons PI": P.loc[P["sens"] == "PI", "iu_ac"].nunique(),
                 "tronçons PE": P.loc[P["sens"] == "PE", "iu_ac"].nunique(),
                 "% ouvert": cat["open_rate"], "q dispo/ouvert": cat["q_open"], "k dispo/ouvert": cat["k_open"],
                 "k moy/ouvert": kst["moyenne"], "k méd/ouvert": kst["médiane"], "clés dupliquées": n_dup})
    for mod, v in cat["et"].items():
        summ[f"% etat_trafic={mod}"] = v
    G.summaries[y] = summ
    for key, (vc, cnt) in parts.items():
        G.num_vc[key] = vc if key not in G.num_vc else G.num_vc[key].add(vc, fill_value=0)
        G.num_cnt[key].update(cnt)
    for c in ("etat_trafic", "etat_barre"):
        G.cat_perim[c].update(P[c].astype("object").fillna("<manquant>").value_counts().to_dict())
    G.cross_barre.update(pd.DataFrame({
        "eb": P["etat_barre"].astype("object").fillna("<manquant>"), "q": P["q_ok"], "k": P["k_ok"]}
    ).value_counts().to_dict())
    V = P[P["ts"].notna() & P["iu_ac"].notna()]
    iy = V.groupby(["iu_ac", "libelle", "sens"], observed=True).agg(lignes=("ts", "size"), début=("ts", "min"),
                                                                     fin=("ts", "max")).reset_index()
    iy["année"] = y
    G.id_year.append(iy.astype({"iu_ac": str, "libelle": str, "sens": str}))
    N = P[["iu_ac", "iu_nd_amont", "iu_nd_aval"]].astype("object").fillna("<manquant>").drop_duplicates()
    G.nodes.append(N.assign(année=y))
    o = P[P["etat_barre"] == OPEN]
    G.open_by_id.append(o.groupby(["iu_ac", "libelle", "sens"], observed=True).agg(
        n=("q_ok", "size"), q=("q_ok", "sum"), k=("k_ok", "sum")).reset_index().astype(
        {"iu_ac": str, "libelle": str, "sens": str}))
    G.keys.append(pd.DataFrame({"iu_ac": V["iu_ac"].astype(str).to_numpy(), "ts": V["ts"].to_numpy(),
                                "h": V["h"].to_numpy(), "année": np.int16(y)}).drop_duplicates())


# =========================================================================== global
def report_global(G: GlobalAcc, expected: dict | None) -> None:
    """Synthèse toutes années confondues."""
    accs: list[YearAcc] = [G.year_accs[y] for y in G.years]
    files = [f for a in accs for f in a.files]
    section("GLOBAL — 4. INFORMATIONS GÉNÉRALES")
    if G.missing_dirs:
        print(f"Dossiers annuels introuvables : {G.missing_dirs}")
    show(pd.DataFrame([{"année": a.year, "fichiers": len(a.files),
                        "avec erreur": sum(1 for f in a.files if f.error),
                        "octets": sum(f.size for f in a.files), "lignes": a.rows,
                        "rejetées": sum(f.bad for f in a.files), "tronçons distincts": len(a.ids)}
                       for a in accs]).set_index("année").assign() if accs else pd.DataFrame())
    print(f"Total : {len(files)} fichiers | {sum(f.size for f in files):,} octets | "
          f"{sum(a.rows for a in accs):,} lignes | {sum(f.bad for f in files):,} rejetées | "
          f"{len(set().union(*[a.ids for a in accs])) if accs else 0:,} tronçons distincts")
    errs = [f for f in files if f.error]
    sub(f"Fichiers en erreur : {len(errs)}")
    for f in errs:
        print(f"   {f.year}/{f.path.name} : {f.error}")
    sub("Schémas (en-têtes) distincts")
    sch: dict[tuple, list[FileInfo]] = defaultdict(list)
    for f in files:
        sch[f.header].append(f)
    ref = max(sch, key=lambda h: len(sch[h])) if sch else ()
    for i, (h, fl) in enumerate(sorted(sch.items(), key=lambda kv: -len(kv[1])), 1):
        per_year = Counter(f.year for f in fl)
        print(f"Schéma {i} : {len(fl)} fichiers {dict(sorted(per_year.items()))}")
        print(f"   colonnes : {list(h)}")
        if h != ref:
            print(f"   vs schéma 1 : absentes {sorted(set(ref) - set(h))} ; en plus {sorted(set(h) - set(ref))}"
                  f" ; même ensemble, ordre différent : {set(h) == set(ref)}")
        if len(fl) <= 5 or h != ref:
            print(f"   fichiers : {[f'{f.year}/{f.path.name}' for f in fl][:50]}")
    enc = Counter((f.year, f.encoding) for f in files)
    sub("Encodages détectés")
    show(pd.Series(enc, name="fichiers"))
    miss = [f for f in files if f.missing_required]
    print(f"Fichiers avec colonnes indispensables absentes : {len(miss)}")
    for f in miss:
        print(f"   {f.year}/{f.path.name} : {f.missing_required}")
    sub("Valeurs manquantes par colonne et par année (toutes lignes)")
    cols = sorted(set().union(*[a.col_rows for a in accs]), key=lambda c: (c not in REQUIRED, c)) if accs else []
    show(pd.DataFrame({a.year: [pct(a.nulls[c], a.col_rows[c]) if a.col_rows[c] else "absente" for c in cols]
                       for a in accs}, index=cols))
    tn = Counter()
    tr = Counter()
    for a in accs:
        tn.update(a.nulls)
        tr.update(a.col_rows)
    show(pd.DataFrame({"manquants": [tn[c] for c in cols], "lignes": [tr[c] for c in cols],
                       "%": [pct(tn[c], tr[c]) for c in cols]}, index=cols))

    section("GLOBAL — 5. COUVERTURE TEMPORELLE ENTRE FICHIERS ET ANNÉES")
    c = Counter(s for f in files for s in f.ts_set)
    multi = {s: n for s, n in c.items() if n > 1}
    print(f"Horodatages (chaînes) présents dans plusieurs fichiers, toutes années : {len(multi)}")
    if multi:
        owners = defaultdict(list)
        for f in files:
            for s in f.ts_set & multi.keys():
                owners[s].append(f"{f.year}/{f.path.name}")
        pairs = Counter(tuple(sorted(v)) for v in owners.values())
        show(pd.Series({" + ".join(k): n for k, n in pairs.items()}, name="horodatages partagés"))

    if not G.id_year:
        print("\nAucune ligne PI/PE sur les années analysées.")
        return
    section("GLOBAL — 6. PÉRIPHÉRIQUE PI_/PE_")
    IY = pd.concat(G.id_year, ignore_index=True)
    show(IY.groupby(["année", "sens"])["lignes"].sum().unstack().assign())
    show(IY.groupby(["année", "sens"])["iu_ac"].nunique().unstack().rename(columns=lambda s: f"tronçons {s}"))
    pres = IY.groupby(["iu_ac", "année"]).size().unstack(fill_value=0).gt(0)
    sub("Apparitions / disparitions d'identifiants PI/PE d'une année à l'autre")
    ys = list(pres.columns)
    for a, b in zip(ys, ys[1:]):
        print(f"{a} -> {b} : apparus {sorted(pres.index[~pres[a] & pres[b]])} ; "
              f"disparus {sorted(pres.index[pres[a] & ~pres[b]])}")
    part = pres[~pres.all(axis=1)]
    print(f"Identifiants absents d'au moins une année analysée : {len(part)}")
    show(part.astype(int))
    sub("Associations identifiant / libellé / sens (toutes années)")
    A = IY[["iu_ac", "libelle", "sens", "année"]].drop_duplicates()
    for a, b, lab in (("iu_ac", "libelle", "Identifiants à plusieurs libellés"),
                      ("libelle", "iu_ac", "Libellés à plusieurs identifiants"),
                      ("iu_ac", "sens", "Identifiants changeant de sens")):
        n = A.groupby(a)[b].nunique()
        print(f"{lab} : {int((n > 1).sum())}")
        sel = A[A[a].isin(n[n > 1].index)]
        show(sel.groupby([a, b])["année"].agg(lambda s: ",".join(map(str, sorted(set(s))))).rename("années"))
    if expected is not None:
        for sens in ("PI", "PE"):
            obs = set(IY.loc[IY["sens"] == sens, "iu_ac"])
            print(f"{sens} (toutes années) vs arcs.csv : absents {sorted(expected[sens] - obs) or 'aucun'} ; "
                  f"supplémentaires {sorted(obs - expected[sens]) or 'aucun'}")
    sub("Couverture individuelle toutes années")
    cov = IY.groupby(["iu_ac"]).agg(libelle=("libelle", lambda s: " | ".join(sorted(set(s)))),
                                    sens=("sens", lambda s: " | ".join(sorted(set(s)))),
                                    lignes=("lignes", "sum"), début=("début", "min"), fin=("fin", "max"),
                                    années=("année", lambda s: ",".join(map(str, sorted(set(s))))))
    show(cov.sort_values(["sens", "libelle"]))
    sub("Nœuds amont/aval : identifiants à plusieurs couples (toutes années)")
    N = pd.concat(G.nodes, ignore_index=True).astype({"iu_ac": str, "iu_nd_amont": str, "iu_nd_aval": str})
    nn = N.drop_duplicates(["iu_ac", "iu_nd_amont", "iu_nd_aval"]).groupby("iu_ac").size()
    print(f"Tronçons concernés : {int((nn > 1).sum())}")
    sel = N[N["iu_ac"].isin(nn[nn > 1].index)]
    show(sel.groupby(["iu_ac", "iu_nd_amont", "iu_nd_aval"])["année"].agg(
        lambda s: ",".join(map(str, sorted(set(s))))).rename("années"))

    section("GLOBAL — 7. VARIABLES NUMÉRIQUES (PI/PE, toutes années)")
    print_numeric({k: (G.num_vc[k], G.num_cnt[k]) for k in G.num_vc})

    section("GLOBAL — 8. VARIABLES CATÉGORIELLES (toutes années)")
    for c, doc in (("etat_trafic", DOC_ETAT_TRAFIC), ("etat_barre", DOC_ETAT_BARRE)):
        allc = Counter()
        for a in accs:
            allc.update(a.cat_all[c])
        per = G.cat_perim[c]
        idx = sorted(set(allc) | set(per), key=str)
        sub(c)
        show(pd.DataFrame({"libellé documenté": [doc.get(str(i), "INATTENDUE") for i in idx],
                           "toutes lignes": [allc[i] for i in idx], "% toutes": [pct(allc[i], sum(allc.values())) for i in idx],
                           "PI/PE": [per[i] for i in idx], "% PI/PE": [pct(per[i], sum(per.values())) for i in idx]},
                          index=idx))
    sub("etat_barre × disponibilité q / k (PI/PE)")
    cb = pd.Series(G.cross_barre, dtype="int64")
    cb.index.names = ["etat_barre", "q dispo", "k dispo"]
    show(cb.unstack(["q dispo", "k dispo"], fill_value=0))
    OB = pd.concat(G.open_by_id, ignore_index=True).groupby(["iu_ac"]).agg(
        libelle=("libelle", lambda s: " | ".join(sorted(set(s)))), sens=("sens", lambda s: " | ".join(sorted(set(s)))),
        lignes_ouvertes=("n", "sum"), q=("q", "sum"), k=("k", "sum"))
    tot = OB["lignes_ouvertes"].sum()
    print(f"Lignes ouvertes : {tot:,} | q manquant : {pct(tot - OB['q'].sum(), tot)} | "
          f"k manquant : {pct(tot - OB['k'].sum(), tot)}")
    for var in ("q", "k"):
        z = OB[OB[var] == 0]
        sub(f"Tronçons sans aucune mesure de {var} sur toutes leurs lignes ouvertes : {len(z)}")
        show(z[["libelle", "sens", "lignes_ouvertes"]])

    section("GLOBAL — 9. DOUBLONS ENTRE ANNÉES (PI/PE)")
    K = pd.concat(G.keys, ignore_index=True)
    g = K.groupby(["iu_ac", "ts"]).agg(années=("année", "nunique"), mesures=("h", "nunique"))
    x = g[g["années"] > 1]
    print(f"Clés (iu_ac, t_1h) présentes dans plusieurs dossiers annuels : {len(x):,}")
    print(f"  mesures identiques : {int((x['mesures'] == 1).sum()):,} | mesures différentes : "
          f"{int((x['mesures'] > 1).sum()):,}")
    if len(x):
        show(x.reset_index().groupby(x.reset_index()["ts"].dt.date).size().rename("clés").head(50))

    section("10. COMPARAISON INTERANNUELLE")
    S = pd.DataFrame(G.summaries).T
    for c in S.columns:
        if c.startswith("%") or "dispo" in c:
            S[c] = pd.to_numeric(S[c], errors="coerce").map(lambda v: f"{100 * v:.2f} %" if pd.notna(v) else "n/a")
    show(S.T)
    print("Proportions etat_trafic calculées sur toutes les lignes PI/PE de l'année ; "
          "k moy/méd sur lignes etat_barre=1 (valeurs exactes).")


# =========================================================================== sortie
REPORTS_DIR = Path("reports")


class Tee:
    """Duplique la sortie standard vers le terminal et, si ouvert, un fichier de rapport UTF-8."""

    def __init__(self, terminal) -> None:
        self.terminal = terminal
        self.file = None

    def open(self, path: Path) -> None:
        """Commence l'enregistrement dans `path` (écrasé s'il existe)."""
        self.close()
        self.file = path.open("w", encoding="utf-8", newline="\n")

    def close(self) -> None:
        """Termine l'enregistrement en cours."""
        if self.file is not None:
            self.file.close()
            self.file = None

    def write(self, s: str) -> int:
        self.terminal.write(s)
        if self.file is not None:
            self.file.write(s)
        return len(s)

    def flush(self) -> None:
        self.terminal.flush()
        if self.file is not None:
            self.file.flush()


def setup_output() -> Tee:
    """Sortie console en UTF-8 (Windows/PowerShell, y compris redirigée) + duplication vers fichiers."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:  # noqa: BLE001 — sans effet si pas de console
            pass
    tee = Tee(sys.stdout)
    sys.stdout = tee
    return tee


# =========================================================================== main
def load_expected(path: Path) -> dict | None:
    """Identifiants PI/PE de référence d'après arcs.csv."""
    if not path.exists():
        return None
    arcs = pd.read_csv(path, dtype=str)
    return {s: set(arcs.loc[arcs["libelle"].str.startswith(p, na=False), "iu_ac"].str.strip())
            for p, s in PREFIXES.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--arcs", type=Path, default=Path("arcs.csv"))
    args = parser.parse_args()
    tee = setup_output()
    REPORTS_DIR.mkdir(exist_ok=True)
    start = time.perf_counter()
    expected = load_expected(args.arcs)
    G = GlobalAcc()
    file_idx = 0
    for y in args.years:
        d = args.data_dir / str(y)
        if not d.is_dir():
            print(f"[{y}] dossier introuvable : {d}")
            G.missing_dirs.append(y)
            continue
        paths = sorted(p for p in d.iterdir() if p.is_file())
        ya = YearAcc(y)
        tee.open(REPORTS_DIR / f"rapport_{y}.txt")
        print(f"\n[{y}] {len(paths)} fichiers détectés dans {d}")
        for i, p in enumerate(paths, 1):
            fi = FileInfo(file_idx, y, p, p.stat().st_size)
            file_idx += 1
            t0 = time.perf_counter()
            print(f"[{y}] {i}/{len(paths)} {p.name} ...", end="", flush=True)
            read_file(fi, ya)
            fi.seconds = time.perf_counter() - t0
            print(f" {fi.rows:,} lignes, {fi.bad:,} rejetées, {fi.seconds:.1f} s"
                  + (f"  ERREUR : {fi.error}" if fi.error else ""))
            ya.files.append(fi)
        G.years.append(y)
        G.year_accs[y] = ya
        try:
            report_year(ya, expected, G)
        finally:
            tee.close()  # rapport annuel écrit dès la fin de l'année
        print(f"[{y}] rapport enregistré : {REPORTS_DIR / f'rapport_{y}.txt'}")
    tee.open(REPORTS_DIR / "rapport_global.txt")
    try:
        if G.years:
            report_global(G, expected)
        elif G.missing_dirs:
            print(f"Dossiers annuels introuvables : {G.missing_dirs}")
        section("FIN")
        print(f"Années analysées : {G.years}")
        print(f"Temps d'exécution total : {time.perf_counter() - start:,.1f} s")
    finally:
        tee.close()
    print(f"Rapport global enregistré : {REPORTS_DIR / 'rapport_global.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
