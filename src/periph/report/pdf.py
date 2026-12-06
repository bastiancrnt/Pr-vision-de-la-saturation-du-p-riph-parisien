"""Rendu PDF d'un `Report` (reportlab) : document scientifique paginé, en français.

Page de garde, table des matières paginée (deux passes), sections et sous-sections numérotées, signets PDF,
figures et tableaux numérotés avec légende et source, tableaux longs répartis sur plusieurs pages (en-tête
répété), tableaux larges découpés en blocs de colonnes, pagination continue « page n / N ».
Les figures sont placées à l'endroit où le document les appelle (jamais regroupées en fin de rapport).
"""
from __future__ import annotations

import datetime as dt
import html
import re
from pathlib import Path

from periph.report.document import Block, Report

FONT = "DejaVuSans"


def _register_fonts() -> str:
    """Police Unicode (accents, ≤, ≥, ×, →) : DejaVu Sans fournie avec matplotlib ; Helvetica à défaut."""
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    if FONT in pdfmetrics.getRegisteredFontNames():
        return FONT
    try:
        import matplotlib
        d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for name, file in ((FONT, "DejaVuSans.ttf"), (FONT + "-Bold", "DejaVuSans-Bold.ttf"),
                           (FONT + "-Oblique", "DejaVuSans-Oblique.ttf"),
                           (FONT + "-BoldOblique", "DejaVuSans-BoldOblique.ttf"), ("DejaVuMono", "DejaVuSansMono.ttf")):
            pdfmetrics.registerFont(TTFont(name, str(d / file)))
        addMapping(FONT, 0, 0, FONT)
        addMapping(FONT, 1, 0, FONT + "-Bold")
        addMapping(FONT, 0, 1, FONT + "-Oblique")
        addMapping(FONT, 1, 1, FONT + "-BoldOblique")
        return FONT
    except Exception:          # noqa: BLE001 - police de repli
        return "Helvetica"


def markup(text: str) -> str:
    """Texte brut -> balisage reportlab : échappement, **gras**, `code`, retours à la ligne."""
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`([^`]+)`", r'<font name="DejaVuMono" size="7.5">\1</font>', t)
    return t.replace("\n", "<br/>")


class _Styles:
    def __init__(self, font: str) -> None:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
        from reportlab.lib.styles import ParagraphStyle
        bold = font + "-Bold" if font == FONT else "Helvetica-Bold"
        ital = font + "-Oblique" if font == FONT else "Helvetica-Oblique"
        self.body = ParagraphStyle("body", fontName=font, fontSize=9, leading=12.2, alignment=TA_JUSTIFY,
                                   spaceAfter=5)
        self.h1 = ParagraphStyle("h1", fontName=bold, fontSize=15, leading=19, spaceBefore=4, spaceAfter=10,
                                 textColor=colors.HexColor("#1a3c6e"), keepWithNext=True)
        self.h2 = ParagraphStyle("h2", fontName=bold, fontSize=11.5, leading=14.5, spaceBefore=10, spaceAfter=5,
                                 textColor=colors.HexColor("#1a3c6e"), keepWithNext=True)
        self.h3 = ParagraphStyle("h3", fontName=bold, fontSize=9.8, leading=12.5, spaceBefore=7, spaceAfter=3,
                                 keepWithNext=True)
        self.caption = ParagraphStyle("caption", fontName=font, fontSize=8, leading=10, textColor=colors.HexColor(
            "#333333"), spaceBefore=2, spaceAfter=2, alignment=TA_JUSTIFY)
        self.caption_top = ParagraphStyle("caption_top", parent=self.caption, keepWithNext=True, spaceBefore=6)
        self.source = ParagraphStyle("source", fontName=ital, fontSize=6.8, leading=8.5,
                                     textColor=colors.HexColor("#777777"), spaceAfter=8)
        self.note = ParagraphStyle("note", fontName=ital, fontSize=8.3, leading=11, textColor=colors.HexColor(
            "#444444"), leftIndent=8, spaceAfter=6, borderPadding=4)
        self.cell = ParagraphStyle("cell", fontName=font, fontSize=7, leading=8.4)
        self.cell_head = ParagraphStyle("cell_head", fontName=bold, fontSize=7, leading=8.4)
        self.title = ParagraphStyle("title", fontName=bold, fontSize=22, leading=27, alignment=TA_CENTER,
                                    textColor=colors.HexColor("#1a3c6e"))
        self.subtitle = ParagraphStyle("subtitle", fontName=font, fontSize=12, leading=16, alignment=TA_CENTER,
                                       textColor=colors.HexColor("#444444"))
        self.toc_title = ParagraphStyle("toc_title", parent=self.h1)
        self.toc = [ParagraphStyle("toc0", fontName=bold, fontSize=9.5, leading=13, leftIndent=10,
                                   firstLineIndent=-10, spaceBefore=4),
                    ParagraphStyle("toc1", fontName=font, fontSize=8.5, leading=11, leftIndent=28,
                                   firstLineIndent=-10)]
        self.unavail = ParagraphStyle("unavail", fontName=font, fontSize=8.5, leading=11,
                                      textColor=colors.HexColor("#7a2e00"), backColor=colors.HexColor("#fff3e6"),
                                      borderColor=colors.HexColor("#e8731a"), borderWidth=0.6, borderPadding=5,
                                      spaceBefore=5, spaceAfter=9)


def render_pdf(report: Report, root: Path, output: Path) -> dict:
    """Écrit le PDF (écriture atomique) ; renvoie pages, figures et tableaux effectivement intégrés."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                    PageTemplate, Paragraph, Spacer, Table, TableStyle)
    from reportlab.platypus.tableofcontents import TableOfContents

    font = _register_fonts()
    st = _Styles(font)
    numbers = report.numbering()
    stats = {"figures": [], "tables": [], "missing_figures": [], "pages": 0}
    title = report.title

    class NumberedCanvas(rl_canvas.Canvas):
        """Pied de page « page n / N » (nombre total connu à l'enregistrement)."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._pages = []

        def showPage(self):
            self._pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            n = len(self._pages)
            for i, state in enumerate(self._pages):
                self.__dict__.update(state)
                if i > 0:
                    self.setFont(font, 7)
                    self.setFillColor(colors.HexColor("#777777"))
                    self.drawString(1.8 * cm, 1.1 * cm, title[:110])
                    self.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {i + 1} / {n}")
                    self.setStrokeColor(colors.HexColor("#cccccc"))
                    self.line(1.8 * cm, 1.45 * cm, A4[0] - 1.8 * cm, 1.45 * cm)
                super().showPage()
            stats["pages"] = n
            super().save()

    class Doc(BaseDocTemplate):
        def __init__(self, path: str) -> None:
            super().__init__(path, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.7 * cm,
                             bottomMargin=2.0 * cm, title=title, author=report.author, subject=report.subtitle)
            frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
            self.addPageTemplates([PageTemplate("p", [frame])])

        def afterFlowable(self, f):
            toc = getattr(f, "_toc", None)
            if toc:
                level, text, key = toc
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
                if level <= 1:
                    self.notify("TOCEntry", (level, text, self.page, key))

    doc = Doc(str(output))
    W, H = doc.width, doc.height
    story: list = []

    # ------------------------------------------------------------------ page de garde
    story += [Spacer(1, 4.5 * cm), Paragraph(markup(report.title), st.title), Spacer(1, 0.5 * cm)]
    if report.subtitle:
        story += [Paragraph(markup(report.subtitle), st.subtitle), Spacer(1, 1.2 * cm)]
    if report.cover:
        data = [[Paragraph(markup(k), st.cell_head), Paragraph(markup(str(v)), st.cell)] for k, v in report.cover]
        t = Table(data, colWidths=[5.5 * cm, W - 7.5 * cm], hAlign="CENTER")
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
                               ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f3f8")),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(t)
    story += [Spacer(1, 1 * cm), Paragraph(markup(f"Généré le {dt.datetime.now():%Y-%m-%d %H:%M} — "
                                                  f"{report.author}"), st.subtitle), PageBreak()]
    # ------------------------------------------------------------------ table des matières
    toc = TableOfContents()
    toc.levelStyles = st.toc
    toc.dotsMinLevel = 0
    story += [Paragraph("Table des matières", st.toc_title), toc, PageBreak()]

    def heading(text: str, style, level: int, key: str):
        p = Paragraph(markup(text), style)
        p._toc = (level, text, key)
        return p

    def figure(b: Block, num: int, sec_no: str):
        p = root / b.path
        cap = Paragraph(f"<b>Figure {num}</b> — " + markup(report.resolve(b.text, numbers)), st.caption)
        src = Paragraph(markup(f"Fichier : {b.path}"), st.source)
        if not p.is_file():
            stats["missing_figures"].append(b.path)
            return [Paragraph(markup(f"Figure {num} absente du disque : {b.path}"), st.unavail), cap]
        iw, ih = ImageReader(str(p)).getSize()
        w = W * float(b.meta.get("width", 1.0))
        h = w * ih / iw
        max_h = H * 0.80
        if h > max_h:
            w, h = w * max_h / h, max_h
        stats["figures"].append(b.path)
        return [KeepTogether([Image(str(p), width=w, height=h), cap, src])]

    def table(b: Block, num: int):
        out = []
        cap = f"<b>Tableau {num}</b> — " + markup(report.resolve(b.text, numbers))
        out.append(Paragraph(cap, st.caption_top))
        cols, rows = b.columns, b.rows
        if not cols:
            out.append(Paragraph("(tableau vide)", st.note))
            return out
        n_idx = max(0, min(int(b.meta.get("index_columns", 1)), len(cols) - 1))
        fs = 7 if len(cols) <= 9 else 6.3
        cell = st.cell.clone("c", fontSize=fs, leading=fs * 1.2)
        head = st.cell_head.clone("h", fontSize=fs, leading=fs * 1.2)
        lens = []
        for j, c in enumerate(cols):
            body = max([len(r[j]) for r in rows[:400]] + [1])
            word = max(len(w) for w in str(c).replace("_", " ").split() or [""])
            lens.append(min(max(body, word, 3), 42))
        char_w = fs * 0.55
        min_w = [min(l, 14) * char_w + 6 for l in lens]
        want = [l * char_w + 6 for l in lens]
        # Blocs de colonnes : colonnes d'index répétées, autant de colonnes que la largeur le permet.
        chunks, cur, used = [], [], sum(min_w[:n_idx])
        for j in range(n_idx, len(cols)):
            if cur and used + min_w[j] > W:
                chunks.append(cur)
                cur, used = [], sum(min_w[:n_idx])
            cur.append(j)
            used += min_w[j]
        chunks.append(cur)
        for k, chunk in enumerate(chunks):
            idx = list(range(n_idx)) + chunk
            widths = [want[j] for j in idx]
            scale = W / sum(widths) if sum(widths) > W else 1.0
            if scale < 1:
                widths = [max(min_w[j], w * scale) for j, w in zip(idx, widths)]
                extra = sum(widths) - W
                if extra > 0:          # réduire les colonnes les plus larges
                    big = sorted(range(len(idx)), key=lambda i: -widths[i])
                    for i in big:
                        cut = min(extra, widths[i] - min_w[idx[i]] * 0.7)
                        widths[i] -= cut
                        extra -= cut
                        if extra <= 0:
                            break
            data = [[Paragraph(markup(str(cols[j]).replace("_", " ")), head) for j in idx]]
            data += [[Paragraph(markup(r[j]), cell) for j in idx] for r in rows]
            t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            style = [("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c4c4c4")),
                     ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ebf3")),
                     ("VALIGN", (0, 0), (-1, -1), "TOP"),
                     ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                     ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2)]
            for i in range(2, len(data), 2):
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f8fa")))
            t.setStyle(TableStyle(style))
            if len(chunks) > 1:
                out.append(Paragraph(f"Colonnes, partie {k + 1} / {len(chunks)}", st.source))
            out.append(t)
        notes = []
        if b.meta.get("synthesis"):
            notes.append(f"Synthèse : {b.meta['synthesis']}")
        if b.path:
            notes.append(f"Données : {b.path}")
        if b.meta.get("sources"):
            notes.append("Sources : " + ", ".join(b.meta["sources"]))
        out.append(Paragraph(markup(" — ".join(notes)) if notes else "", st.source))
        stats["tables"].append(b.path or b.text[:60])
        return out

    # ------------------------------------------------------------------ sections
    block_i = -1
    for sec_no, sec in report.all_sections():
        is_annex = not sec_no.isdigit()
        label = f"Annexe {sec_no} — {sec.title}" if is_annex else f"{sec_no}. {sec.title}"
        story.append(PageBreak() if story and not isinstance(story[-1], PageBreak) else Spacer(1, 0))
        story.append(heading(label, st.h1, 0, f"s{sec_no}"))
        if sec.status != "generated":
            story.append(Paragraph(markup(f"Section non produite ({sec.status}) : {sec.message}"), st.unavail))
        sub = 0
        subsub = 0
        for b in sec.blocks:
            block_i += 1
            if b.kind == "heading":
                if b.level <= 2:
                    sub += 1
                    subsub = 0
                    txt = f"{sec_no}.{sub} {b.text}"
                    story.append(heading(txt, st.h2, 1, f"s{sec_no}_{sub}"))
                else:
                    subsub += 1
                    story.append(heading(f"{sec_no}.{sub}.{subsub} {b.text}", st.h3, 2 if sub else 1,
                                         f"s{sec_no}_{sub}_{subsub}"))
            elif b.kind == "paragraph":
                story.append(Paragraph(markup(report.resolve(b.text, numbers)), st.body))
            elif b.kind == "note":
                story.append(Paragraph(markup(report.resolve(b.text, numbers)), st.note))
            elif b.kind == "bullets":
                items = [ListItem(Paragraph(markup(report.resolve(i, numbers)), st.body), leftIndent=12)
                         for i in b.items]
                story.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8))
            elif b.kind == "unavailable":
                story.append(Paragraph(markup(f"Analyse indisponible — {b.text}. Motif : {b.meta.get('reason', '')}"),
                                       st.unavail))
            elif b.kind == "figure":
                story += figure(b, numbers[f"#fig:{block_i}"], sec_no)
            elif b.kind == "table":
                story += table(b, numbers[f"#tab:{block_i}"])

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    doc.filename = str(tmp)
    doc.multiBuild(story, canvasmaker=NumberedCanvas)
    tmp.replace(output)
    return stats
