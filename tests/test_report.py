"""Document de rapport, rendu PDF et contrôle d'exhaustivité (D29)."""
from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("reportlab")

from periph.report.document import Report, format_frame  # noqa: E402
from periph.report.manifest import build_manifest  # noqa: E402
from periph.report.pdf import render_pdf  # noqa: E402


def png(path):
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [1, 0])
    fig.savefig(path, dpi=40)
    plt.close(fig)


def make_report(root):
    png(root / "out" / "a.png")
    df = pd.DataFrame({"x": [1, 2], "y": [0.5, 0.25]})
    df.to_csv(root / "out" / "t.csv", index=False)
    r = Report("Titre", "Sous-titre", cover=[("Exécution", "test")])
    s = r.section("s1", "Première section")
    s.p("Voir la [[fig:a]] et le [[tab:t]].")
    s.heading("Sous-section")
    s.figure("out/a.png", "Une figure", label="a")
    s.table(df, "Un tableau", source="out/t.csv", label="t", formats={"y": "pct"})
    s.unavailable("analyse X", "donnée absente")
    return r


def test_numbering_roundtrip_and_render(tmp_path):
    r = make_report(tmp_path)
    n = r.numbering()
    assert n["fig:a"] == 1 and n["tab:t"] == 1
    assert r.resolve("[[fig:a]] / [[tab:zz]]", n) == "figure 1 / tableau (non produit)"
    r.save(tmp_path / "doc.json")
    r2 = Report.load(tmp_path / "doc.json")
    assert r2.to_dict() == r.to_dict()
    stats = render_pdf(r2, tmp_path, tmp_path / "r.pdf")
    assert (tmp_path / "r.pdf").read_bytes()[:4] == b"%PDF"
    assert stats["figures"] == ["out/a.png"] and stats["pages"] >= 3
    assert not list(tmp_path.glob("*.tmp"))
    cols, rows = format_frame(pd.DataFrame({"y": [0.5]}), {"y": "pct"})
    assert rows == [["50.0 %"]]


def test_manifest_detects_omissions(tmp_path):
    r = make_report(tmp_path)
    kw = dict(figure_dirs=["out"], table_dirs=["out"], expected_sections=[("s1", "Première section"), ("s2", "X")])
    m = build_manifest(r, tmp_path, **kw)
    assert not m["ok"]
    assert any("s2" in p for p in m["problems"])                       # section attendue manquante
    assert m["unavailable_analyses"][0]["reason"] == "donnée absente"
    png(tmp_path / "out" / "oubliee.png")
    (tmp_path / "out" / "orphelin.csv").write_text("a\n1\n", encoding="utf-8")
    m = build_manifest(r, tmp_path, **{**kw, "expected_sections": [("s1", "Première section")]})
    assert m["missing_figures"] == ["out/oubliee.png"]
    assert m["tables_not_in_pdf"] == ["out/orphelin.csv"]
    r.sections[0].figure("out/oubliee.png", "Rattrapée")
    r.sections[0].table(pd.DataFrame({"a": [1]}), "Orphelin", source="out/orphelin.csv")
    assert build_manifest(r, tmp_path, **{**kw, "expected_sections": [("s1", "Première section")]})["ok"]
