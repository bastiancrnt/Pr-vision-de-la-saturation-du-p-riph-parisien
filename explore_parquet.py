"""Exploration en lecture seule d'un fichier Parquet de comptages routiers.

Commence par un diagnostic physique (taille, octets de début/fin, signatures
PAR1, format probable). Si le fichier est un Parquet valide, affiche des métadonnées et un résumé agrégé sur les tronçons du périphérique
(PI_ / PE_). N'affiche aucune ligne brute, ne modifie rien, ne télécharge rien.

Usage : python explore_parquet.py <chemin_du_fichier.parquet>
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REQUIRED_COLUMNS: list[str] = ["iu_ac", "libelle", "t_1h", "k", "q", "etat_barre"]
PREFIXES: tuple[str, ...] = ("PI_", "PE_")
BATCH_SIZE: int = 500_000
HEAD_BYTES: int = 4096
TAIL_BYTES: int = 64
MAGIC: bytes = b"PAR1"


def _preview(data: bytes, n: int = 48) -> str:
    """Rendu court et sûr d'octets : hexadécimal + ASCII imprimable."""
    chunk = data[:n]
    ascii_ = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
    return f"{chunk.hex(' ')}\n    ASCII : {ascii_}"


def guess_format(head: bytes, tail: bytes, size: int) -> list[str]:
    """Hypothèses sur le format réel d'après les signatures (indices, pas des preuves)."""
    hints: list[str] = []
    if size == 0:
        return ["fichier vide (0 octet)"]
    h = head.lstrip(b"\xef\xbb\xbf").lstrip()
    low = h[:512].lower()
    if head.startswith(MAGIC) and not tail.endswith(MAGIC):
        hints.append("début Parquet valide mais fin absente : cohérent avec un "
                     "téléchargement interrompu/tronqué (non vérifiable ici)")
    if head.startswith(b"PK\x03\x04"):
        hints.append("signature ZIP (archive : fichier compressé à extraire ?)")
    if head.startswith(b"\x1f\x8b"):
        hints.append("signature GZIP (contenu compressé, Content-Encoding non décodé ?)")
    if low.startswith((b"<!doctype html", b"<html")) or b"<html" in low:
        hints.append("contenu HTML (page d'erreur, de connexion ou de redirection ?)")
    elif low.startswith(b"<?xml") or low.startswith(b"<"):
        hints.append("contenu XML/balisé")
    if h[:1] in (b"{", b"["):
        hints.append("contenu JSON (réponse d'erreur API ou export JSON ?)")
        if b"error" in low or b"message" in low:
            hints.append("le JSON contient « error »/« message » : probable réponse d'erreur")
    if not hints:
        try:
            text = head.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is not None:
            first = text.splitlines()[0] if text.splitlines() else ""
            if first.count(";") >= 2 or first.count(",") >= 2:
                hints.append(f"texte tabulaire (CSV ?), séparateur probable "
                             f"« {';' if first.count(';') >= first.count(',') else ','} »")
            else:
                hints.append("texte UTF-8 de format non identifié")
        else:
            hints.append("binaire de format non identifié")
    return hints


def diagnose_file(path: Path) -> bool:
    """Diagnostic physique en lecture seule. Renvoie True si les signatures Parquet sont présentes."""
    print("== Diagnostic physique ==")
    if not path.exists():
        print(f"ERREUR : fichier introuvable : {path}", file=sys.stderr)
        sys.exit(2)
    if not path.is_file():
        print(f"ERREUR : ce chemin n'est pas un fichier : {path}", file=sys.stderr)
        sys.exit(2)
    size = path.stat().st_size
    print(f"Nom     : {path.name}")
    print(f"Chemin  : {path.resolve()}")
    print(f"Taille  : {size:,} octets ({size / 1024**2:.1f} Mio)")
    try:
        with path.open("rb") as f:
            head = f.read(HEAD_BYTES)
            f.seek(max(0, size - TAIL_BYTES))
            tail = f.read(TAIL_BYTES)
    except OSError as exc:
        print(f"ERREUR : lecture impossible : {exc}", file=sys.stderr)
        sys.exit(3)
    print(f"Premiers octets : {_preview(head)}")
    print(f"Derniers octets : {_preview(tail[-32:])}")
    ok_head, ok_tail = head.startswith(MAGIC), tail.endswith(MAGIC)
    print(f"Signature PAR1 en début : {'OK' if ok_head else 'ABSENTE'}")
    print(f"Signature PAR1 en fin   : {'OK' if ok_tail else 'ABSENTE'}")
    if ok_head and ok_tail and size >= 12:
        footer_len = int.from_bytes(tail[-8:-4], "little")
        coherent = footer_len <= size - 12
        print(f"Longueur du footer déclarée : {footer_len:,} octets "
              f"({'cohérente' if coherent else 'INCOHÉRENTE avec la taille'})")
        if not coherent:
            print("DIAGNOSTIC : signatures présentes mais footer incohérent "
                  "(fichier probablement altéré ; cause non déterminable ici).")
            return False
        return True
    print("DIAGNOSTIC : ce fichier n'est pas un Parquet complet. Indices :")
    for hint in guess_format(head, tail, size):
        print(f"  - {hint}")
    print("Ces indices reposent uniquement sur les octets lus ; la cause exacte "
          "(URL, paramètres d'export, coupure réseau…) n'est pas vérifiable par ce script.")
    return False


def open_parquet(path: Path) -> pq.ParquetFile:
    """Ouvre le fichier Parquet ou termine avec un message précis et un code non nul."""
    if not path.exists():
        print(f"ERREUR : fichier introuvable : {path}", file=sys.stderr)
        sys.exit(2)
    if not path.is_file():
        print(f"ERREUR : ce chemin n'est pas un fichier : {path}", file=sys.stderr)
        sys.exit(2)
    try:
        return pq.ParquetFile(path)
    except PermissionError as exc:
        print(f"ERREUR : lecture refusée (permissions) : {exc}", file=sys.stderr)
        sys.exit(3)
    except pa.ArrowInvalid as exc:
        # Pied (footer) ou magic bytes invalides : on ne présume pas de la cause
        # (téléchargement tronqué, autre format, corruption…).
        print(f"ERREUR : pied Parquet invalide ou fichier non Parquet : {exc}", file=sys.stderr)
        sys.exit(4)
    except OSError as exc:
        print(f"ERREUR : fichier illisible : {exc}", file=sys.stderr)
        sys.exit(5)


def print_metadata(pf: pq.ParquetFile) -> None:
    """Affiche le schéma Arrow, le nombre de lignes et de row groups."""
    print("\n== Schéma Arrow ==")
    print(pf.schema_arrow)
    md = pf.metadata
    print("\n== Métadonnées ==")
    print(f"Lignes totales : {md.num_rows:,}")
    print(f"Colonnes       : {md.num_columns}")
    print(f"Row groups     : {md.num_row_groups}")
    print(f"Version format : {md.format_version}")
    print(f"Créé par       : {md.created_by}")
    kv = pf.schema_arrow.metadata or {}
    if kv:
        print("Métadonnées clé/valeur (clé : taille, aperçu) :")
        for key, val in kv.items():
            print(f"    {key.decode(errors='replace')} : {len(val):,} octets ; "
                  f"{val[:80].decode(errors='replace')!r}")
    else:
        print("Métadonnées clé/valeur : aucune")


def summarize_periph(pf: pq.ParquetFile) -> int:
    """Résumé agrégé sur les tronçons PI_/PE_, lu par lots. Renvoie un code de sortie."""
    print("\n== Résumé périphérique (libelle commençant par PI_ ou PE_) ==")
    available = set(pf.schema_arrow.names)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in available]
    if missing_cols:
        print(f"ERREUR : colonnes requises absentes : {missing_cols}", file=sys.stderr)
        return 6

    ids: dict[str, set] = {p: set() for p in PREFIXES}
    rows: Counter = Counter()
    null_k: Counter = Counter()
    null_q: Counter = Counter()
    nan_k: Counter = Counter()
    nan_q: Counter = Counter()
    barre: Counter = Counter()
    t_min = t_max = None
    t_null = 0
    total_scanned = 0
    all_ids: set = set()
    g_min = g_max = None

    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=REQUIRED_COLUMNS):
        total_scanned += batch.num_rows
        all_ids.update(pc.unique(batch.column("iu_ac")).to_pylist())
        gm = pc.min_max(batch.column("t_1h"))
        if gm["min"].as_py() is not None:
            g_min = gm["min"].as_py() if g_min is None else min(g_min, gm["min"].as_py())
            g_max = gm["max"].as_py() if g_max is None else max(g_max, gm["max"].as_py())
        libelle = pc.cast(batch.column("libelle"), pa.string())
        for prefix in PREFIXES:
            mask = pc.fill_null(pc.starts_with(libelle, prefix), False)
            sub = batch.filter(mask)
            n = sub.num_rows
            if n == 0:
                continue
            rows[prefix] += n
            ids[prefix].update(pc.unique(sub.column("iu_ac")).to_pylist())
            for col, nulls, nans in (("k", null_k, nan_k), ("q", null_q, nan_q)):
                arr = sub.column(col)
                nulls[prefix] += arr.null_count
                if pa.types.is_floating(arr.type):
                    nans[prefix] += pc.sum(pc.is_nan(arr)).as_py() or 0
            t = sub.column("t_1h")
            t_null += t.null_count
            mm = pc.min_max(t)
            lo, hi = mm["min"].as_py(), mm["max"].as_py()
            if lo is not None:
                t_min = lo if t_min is None else min(t_min, lo)
                t_max = hi if t_max is None else max(t_max, hi)
            vc = pc.value_counts(pc.cast(sub.column("etat_barre"), pa.string()))
            for item in vc.to_pylist():
                barre[(prefix, item["values"])] += item["counts"]

    all_ids.discard(None)
    print(f"Lignes parcourues (toutes) : {total_scanned:,}")
    print(f"Tronçons distincts (iu_ac, tous) : {len(all_ids):,}")
    print(f"Plage t_1h (toutes lignes) : {g_min} -> {g_max}")
    tot = rows["PI_"] + rows["PE_"]
    for col, nulls, nans in (("k", null_k, nan_k), ("q", null_q, nan_q)):
        miss = sum(nulls.values()) + sum(nans.values())
        pct = 100 * miss / tot if tot else float("nan")
        print(f"{col} manquant sur PI_+PE_ (null+NaN) : {miss:,} / {tot:,} ({pct:.2f} %)")
    for prefix in PREFIXES:
        n = rows[prefix]
        ids[prefix].discard(None)
        print(f"\n-- {prefix} --")
        print(f"Lignes            : {n:,}")
        print(f"iu_ac distincts   : {len(ids[prefix])}")
        for col, nulls, nans in (("k", null_k, nan_k), ("q", null_q, nan_q)):
            pct = 100 * nulls[prefix] / n if n else float("nan")
            print(f"{col} manquant (null) : {nulls[prefix]:,} / {n:,} ({pct:.2f} %)"
                  f" ; NaN : {nans[prefix]:,}")
        print("etat_barre        :")
        for (p, val), c in sorted(barre.items(), key=lambda kv: -kv[1]):
            if p == prefix:
                print(f"    {val!r:<20} {c:>12,} ({100 * c / n:.2f} %)")

    both = ids["PI_"] & ids["PE_"]
    print(f"\niu_ac présents dans les deux sens : {len(both)}")
    print(f"Plage t_1h (PI_+PE_) : {t_min} -> {t_max} ; t_1h null : {t_null:,}")
    print("(Doublons, complétude horaire et fuseau : laissés à l'audit suivant.)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="chemin du fichier Parquet")
    args = parser.parse_args()
    if not diagnose_file(args.path):
        return 4
    pf = open_parquet(args.path)
    print_metadata(pf)
    return summarize_periph(pf)


if __name__ == "__main__":
    sys.exit(main())
