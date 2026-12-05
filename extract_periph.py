"""Regroupe les lignes PI_/PE_ des fichiers historiques 2020-2025 dans un Parquet unique.

Seul filtre appliqué : `libelle` commence par PI_ ou PE_. Toutes les colonnes sont conservées
telles quelles (type texte, horodatages non convertis, aucun fuseau). Aucun nettoyage,
aucune imputation, aucune déduplication. Les sources ne sont pas modifiées.

Usage : python extract_periph.py [--years 2020 ... 2025] [--data-dir data] [--out data/periph_2020_2025.parquet]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

COLUMNS: list[str] = ["iu_ac", "libelle", "iu_nd_amont", "libelle_nd_amont", "iu_nd_aval",
                      "libelle_nd_aval", "t_1h", "q", "k", "etat_trafic", "etat_barre", "dessin"]
SCHEMA = pa.schema([(c, pa.string()) for c in COLUMNS])
DEFAULT_YEARS: list[int] = list(range(2020, 2026))
EXPECTED_TOTAL = 8_802_904
BLOCK_SIZE = 64 * 1024 * 1024


def setup_output() -> None:
    """Sortie console en UTF-8 (Windows/PowerShell, y compris redirigée)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:  # noqa: BLE001
            pass


def read_header(path: Path) -> list[str]:
    """En-tête du fichier (BOM éventuel retiré, noms normalisés)."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        line = f.readline().rstrip("\r\n")
    return [h.strip().strip('"').strip().lower() for h in line.split(";")]


def extract_file(path: Path, writer: pq.ParquetWriter) -> tuple[int, int, int, set[str], set[str], list[str]]:
    """Lit un fichier par blocs, écrit les lignes PI_/PE_. Renvoie lues, gardées, rejetées, ids PI, ids PE, exemples."""
    bad_examples: list[str] = []
    n_bad = 0

    def on_invalid(row: pacsv.InvalidRow) -> str:
        nonlocal n_bad
        n_bad += 1
        if len(bad_examples) < 3:
            bad_examples.append(f"ligne {row.number} : {row.actual_columns} colonnes au lieu de "
                                f"{row.expected_columns} ; début = {str(row.text)[:80]!r}")
        return "skip"  # comptée et affichée

    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(skip_rows=1, column_names=COLUMNS, block_size=BLOCK_SIZE,
                                       encoding="utf8"),
        parse_options=pacsv.ParseOptions(delimiter=";", invalid_row_handler=on_invalid),
        convert_options=pacsv.ConvertOptions(column_types={c: pa.string() for c in COLUMNS},
                                             strings_can_be_null=True, null_values=[""]),
    )
    n_read = n_kept = 0
    ids = {"PI_": set(), "PE_": set()}
    for batch in reader:
        n_read += batch.num_rows
        lib = batch.column("libelle")
        m_pi = pc.fill_null(pc.starts_with(lib, pattern="PI_"), False)
        m_pe = pc.fill_null(pc.starts_with(lib, pattern="PE_"), False)
        kept = batch.filter(pc.or_(m_pi, m_pe))
        if kept.num_rows:
            writer.write_table(pa.Table.from_batches([kept]).cast(SCHEMA))
            n_kept += kept.num_rows
            for prefix, m in (("PI_", m_pi), ("PE_", m_pe)):
                ids[prefix].update(x for x in pc.unique(batch.filter(m).column("iu_ac")).to_pylist()
                                   if x is not None)
    return n_read, n_kept, n_bad, ids["PI_"], ids["PE_"], bad_examples


def main() -> int:
    setup_output()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/periph_2020_2025.parquet"))
    args = parser.parse_args()
    start = time.perf_counter()

    out: Path = args.out
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    total_read = total_kept = total_bad = 0
    ids_pi: set[str] = set()
    ids_pe: set[str] = set()
    errors: list[str] = []

    writer = pq.ParquetWriter(tmp, SCHEMA, compression="zstd")
    try:
        for y in args.years:
            d = args.data_dir / str(y)
            if not d.is_dir():
                msg = f"[{y}] dossier introuvable : {d}"
                print(msg)
                errors.append(msg)
                continue
            paths = sorted(p for p in d.iterdir() if p.is_file())
            print(f"\n[{y}] {len(paths)} fichiers détectés dans {d}")
            y_read = y_kept = y_bad = 0
            for i, p in enumerate(paths, 1):
                t0 = time.perf_counter()
                print(f"[{y}] {i}/{len(paths)} {p.name} ...", end="", flush=True)
                header = read_header(p)
                if header != COLUMNS:
                    msg = f"{y}/{p.name} : en-tête inattendu {header}"
                    print(f" ERREUR : en-tête inattendu, fichier non lu : {header}")
                    errors.append(msg)
                    continue
                try:
                    n_read, n_kept, n_bad, pi, pe, bad = extract_file(p, writer)
                except Exception as e:  # noqa: BLE001 — affiché puis arrêt (pas de Parquet partiel)
                    print(f" ERREUR : {type(e).__name__}: {e}")
                    raise
                y_read += n_read
                y_kept += n_kept
                y_bad += n_bad
                ids_pi |= pi
                ids_pe |= pe
                print(f" lues {n_read:,} | conservées {n_kept:,} | rejetées {n_bad:,} | "
                      f"{time.perf_counter() - t0:.1f} s")
                for b in bad:
                    print(f"     rejet : {b}")
                if n_bad:
                    errors.append(f"{y}/{p.name} : {n_bad:,} lignes mal formées non lisibles")
            print(f"[{y}] total : lues {y_read:,} | conservées {y_kept:,} | rejetées {y_bad:,}")
            total_read += y_read
            total_kept += y_kept
            total_bad += y_bad
        writer.close()
    except BaseException:
        writer.close()
        tmp.unlink(missing_ok=True)
        print("\nExtraction interrompue : fichier temporaire supprimé, aucun Parquet final écrit.")
        raise

    written = pq.ParquetFile(tmp).metadata.num_rows
    os.replace(tmp, out)

    print("\n" + "=" * 80)
    print(f"Lignes lues (toutes)           : {total_read:,}")
    print(f"Lignes mal formées (non lues)  : {total_bad:,}")
    print(f"Lignes conservées (PI_/PE_)    : {total_kept:,}")
    print(f"Lignes enregistrées (Parquet)  : {written:,}")
    print(f"Total attendu (rapports)       : {EXPECTED_TOTAL:,} | écart : {written - EXPECTED_TOTAL:+,}")
    print(f"Tronçons distincts PI : {len(ids_pi)} | PE : {len(ids_pe)}")
    size = out.stat().st_size
    print(f"Fichier : {out} | {size:,} octets ({size / 1024**2:,.1f} Mo)")
    if errors:
        print(f"Anomalies de lecture signalées : {len(errors)}")
        for e in errors:
            print(f"   {e}")
    print(f"Temps d'exécution : {time.perf_counter() - start:,.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
