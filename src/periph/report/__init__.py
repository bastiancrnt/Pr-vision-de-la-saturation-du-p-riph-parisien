"""Couche générique de rapport scientifique (D29) : document structuré, rendu PDF, contrôle d'exhaustivité.

- `document` : modèle sérialisable (sections numérotées, paragraphes, tableaux, figures, analyses indisponibles) ;
- `pdf` : rendu PDF (page de garde, table des matières paginée, numérotation des figures et tableaux) ;
- `manifest` : recensement des figures et tableaux produits / intégrés, omissions signalées ;
- `folder` : rapport d'un dossier de résultats quelconque (toutes les images, tables et notes Markdown) ;
- `style` : couleurs et mise en forme communes des graphiques.
"""
from periph.report.document import Block, Report, Section

__all__ = ["Block", "Report", "Section"]
