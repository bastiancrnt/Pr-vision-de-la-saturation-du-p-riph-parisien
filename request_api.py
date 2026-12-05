from pathlib import Path

import pandas as pd
import requests

URL = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/comptages-routiers-permanents/records"
COLS = "iu_ac, libelle, libelle_nd_amont, libelle_nd_aval"
CACHE = Path("arcs.csv")


def fetch_arcs() -> pd.DataFrame:
    """Liste unique des tronçons (1 ligne par arc), mise en cache locale."""
    if CACHE.exists():
        return pd.read_csv(CACHE)
    rows, offset = [], 0
    while True:
        params = {"select": COLS, "group_by": COLS, "limit": 100, "offset": offset}
        r = requests.get(URL, params=params, timeout=60)
        r.raise_for_status()
        batch = r.json()["results"]
        if not batch:
            break
        rows += batch
        offset += 100
    df = pd.DataFrame(rows)
    df.to_csv(CACHE, index=False)
    return df


arcs = fetch_arcs()
print(f"{len(arcs)} tronçons, {arcs['iu_ac'].nunique()} iu_ac distincts\n")

# 1. Familles de noms : préfixe avant le premier "_"
prefixes = arcs["libelle"].str.split("_").str[0].value_counts()
print("=== 40 préfixes les plus fréquents ===")
print(prefixes.head(40).to_string(), "\n")

# 2. Noms de voies : libellé sans suffixe numérique (ex. "Gentilly_bretelle_11" -> "Gentilly_bretelle")
voies = arcs["libelle"].str.replace(r"_\d+$", "", regex=True).value_counts()
print(f"=== {len(voies)} voies distinctes, les 60 plus équipées ===")
print(voies.head(60).to_string(), "\n")

# 3. Chaussée principale du périph : codes possibles en début de libellé
main = arcs[arcs["libelle"].str.contains(r"^(?:BP|Bd_P|PI|PE|BPI|BPE|Periph|Périph)", case=False)]
print(f"=== {len(main)} tronçons candidats 'chaussée principale du périph' ===")
print(main.head(40).to_string())

# 4. Sauvegarde de la liste complète des voies pour la parcourir dans Excel
voies.rename("nb_troncons").to_csv("voies.csv")
print("\nListe complète des voies -> voies.csv")