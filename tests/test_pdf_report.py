"""Rapport PDF générique (D28, D29) : découverte récursive, ordre des sections, exhaustivité, fichiers intacts."""
import hashlib

import pytest

matplotlib = pytest.importorskip("matplotlib")
pytest.importorskip("reportlab")

from periph.pdf_report import build_pdf_report, discover, humanize, natural_key  # noqa: E402


def png(path, w=4, h=2):
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(w, h))
    ax.plot([0, 1], [0, 1])
    fig.savefig(path, dpi=40)
    plt.close(fig)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_pdf_collects_all_png_by_theme(tmp_path):
    png(tmp_path / "overview.png")
    png(tmp_path / "10_details" / "b.png")
    png(tmp_path / "2_reconstruction" / "methodes_2.png", 2, 6)          # portrait : proportions conservées
    png(tmp_path / "2_reconstruction" / "methodes_10.png")
    png(tmp_path / "1_couverture" / "sub" / "statut.png")
    (tmp_path / "metrics.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    before = {p: digest(p) for p in tmp_path.rglob("*") if p.is_file()}

    figs = discover(tmp_path)
    assert [f.section for f in figs] == ["", "1_couverture/sub", "2_reconstruction", "2_reconstruction", "10_details"]
    assert [f.path.name for f in figs if f.section == "2_reconstruction"] == ["methodes_2.png", "methodes_10.png"]
    meta = build_pdf_report(tmp_path, "Test")
    pdf = tmp_path / "rapport.pdf"
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"
    assert meta["n_figures"] == 5 and meta["n_sections"] == 4          # une section par dossier de premier niveau
    assert meta["sections"] == ["Vue d'ensemble", "Couverture", "Reconstruction", "Details"]
    assert meta["n_pages"] >= 1 + 1 + 4                                 # garde, sommaire, sections (+ annexe)
    assert meta["ok"], meta["problems"]                                 # toutes les figures et le CSV intégrés
    assert {p: digest(p) for p in before} == before                     # CSV et PNG non modifiés
    assert not list(tmp_path.glob("*.tmp"))
    # Reconstruction idempotente : le PDF précédent n'est pas pris pour une image.
    assert build_pdf_report(tmp_path, "Test")["n_figures"] == 5


def test_empty_folder_and_helpers(tmp_path):
    meta = build_pdf_report(tmp_path)
    assert meta["n_figures"] == 0 and (tmp_path / "rapport.pdf").exists()
    assert humanize("03_comparaison_methodes") == "Comparaison methodes"
    assert natural_key("2_a") < natural_key("10_b")
