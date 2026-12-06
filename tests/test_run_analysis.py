"""Couche d'analyse d'un dossier d'exécution (D29) sur la simulation synthétique `weekly_run`."""
from __future__ import annotations

import json

import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("reportlab")

from periph.report.document import Report  # noqa: E402
from periph.run_analysis import analyse_run  # noqa: E402
from periph.run_analysis.sections import REGISTRY  # noqa: E402


@pytest.fixture(scope="module")
def analysed(weekly_run):
    """L'étape `report` du pipeline a déjà lancé l'analyse ; on la relance explicitement (cache réutilisé)."""
    ctx, _ = weekly_run
    summary = analyse_run(ctx.run_dir)
    return ctx.run_dir, summary


def test_pdf_and_manifest(analysed):
    run_dir, s = analysed
    assert (run_dir / "rapport.pdf").stat().st_size > 10_000
    m = json.loads((run_dir / "analysis" / "manifest.json").read_text(encoding="utf-8"))
    assert m["ok"], m["problems"]
    assert s["ok"] and s["pages"] > 20
    assert [x["key"] for x in m["sections"]] == [k for k, _, _ in REGISTRY]


def test_all_sections_generated(analysed):
    run_dir, _ = analysed
    rep = Report.load(run_dir / "analysis" / "document.json")
    status = {s.key: s.status for s in rep.sections}
    assert all(v == "generated" for v in status.values()), {k: (s.status, s.message) for s in rep.sections
                                                            for k in [s.key] if s.status != "generated"}
    # toutes les figures produites sont dans le document (contrôle indépendant du manifeste)
    figs = {p.relative_to(run_dir).as_posix() for p in (run_dir / "analysis").rglob("*.png")}
    in_doc = {b.path for _, b in rep.blocks("figure")}
    assert figs <= in_doc
    assert len(figs) >= 30


def test_saved_metrics_reproduced(analysed):
    run_dir, _ = analysed
    rep = pd.read_csv(run_dir / "analysis" / "15_coherence_validation" / "reproduction_weekly_overall.csv")
    both = rep.dropna(subset=["mae", "mae_r"])
    assert len(both) > 0
    assert (both["mae"] - both["mae_r"]).abs().max() < 1e-6
    assert (both["n"] == both["n_r"]).all()
    cells = pd.read_csv(run_dir / "analysis" / "15_coherence_validation" / "reproduction_cells.csv")
    assert cells["mae_r"].notna().all()
    assert (cells["mae"] - cells["mae_r"]).abs().max() < 1e-6


def test_shapes_rebuilt_identically(analysed):
    run_dir, _ = analysed
    t = pd.read_csv(run_dir / "analysis" / "15_coherence_validation" / "fidelite_formes.csv")
    assert (t["status"] == "identique").all(), t


def test_horizons_in_numeric_order(analysed):
    run_dir, _ = analysed
    t = pd.read_csv(run_dir / "analysis" / "09_horizons" / "cells_par_horizon.csv")
    hcols = [c for c in t.columns if c not in ("granularity", "approach", "strategy", "method")]
    assert hcols[0] == "annual"
    nums = [int(c) for c in hcols[1:]]
    assert nums == sorted(nums)


def test_report_only_regenerates_without_compute(analysed):
    run_dir, _ = analysed
    pdf = run_dir / "rapport.pdf"
    before = pdf.stat().st_mtime_ns
    cache = sorted(p.stat().st_mtime_ns for p in (run_dir / "analysis" / "cache").rglob("*.parquet"))
    s = analyse_run(run_dir, report_only=True)
    assert s["ok"]
    assert pdf.stat().st_mtime_ns >= before
    assert sorted(p.stat().st_mtime_ns for p in (run_dir / "analysis" / "cache").rglob("*.parquet")) == cache


def test_cli_rapport(analysed):
    from periph.cli import main
    run_dir, _ = analysed
    assert main(["rapport", str(run_dir)]) == 0


def test_without_saved_actuals_factor_is_rebuilt(analysed):
    """Exécutions antérieures (sans actuals.csv) : facteur recalculé par les formes, mêmes métriques."""
    run_dir, _ = analysed
    saved = list((run_dir / "weekly").rglob("actuals.csv"))
    assert saved
    moved = [p.rename(p.with_suffix(".bak")) for p in saved]
    try:
        s = analyse_run(run_dir, force=True)
        assert s["ok"], s["problems"]
        rep = pd.read_csv(run_dir / "analysis" / "15_coherence_validation" / "reproduction_weekly_overall.csv")
        both = rep.dropna(subset=["mae", "mae_r"])
        assert (both["mae"] - both["mae_r"]).abs().max() < 1e-6
        sig = json.loads((run_dir / "analysis" / "cache" / "weekly" / "signature.json").read_text(encoding="utf-8"))
        assert sig["factor_source"].startswith("recalculé")
    finally:
        for p in moved:
            p.rename(p.with_suffix(".csv"))
