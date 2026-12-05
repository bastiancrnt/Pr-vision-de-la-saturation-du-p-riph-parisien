import pandas as pd

arcs = pd.read_csv("arcs.csv")


def chaine(sens: str) -> None:
    """Liste les tronçons d'un sens et essaie de les enchaîner nœud aval -> nœud amont."""
    df = arcs[arcs["libelle"].str.startswith(f"{sens}_", na=False)].drop_duplicates("iu_ac")
    print(f"\n===== {sens} : {len(df)} tronçons =====")
    print(df[["iu_ac", "libelle", "libelle_nd_amont", "libelle_nd_aval"]].head(15).to_string(index=False))

    # Dictionnaire : nœud amont -> tronçons qui partent de ce nœud
    suivants = df.groupby("libelle_nd_amont")["iu_ac"].apply(list).to_dict()
    par_id = df.set_index("iu_ac")

    depart = df["iu_ac"].iloc[0]
    courant, vus = depart, []
    while courant not in vus:
        vus.append(courant)
        aval = par_id.loc[courant, "libelle_nd_aval"]
        candidats = suivants.get(aval, [])
        if not candidats:
            print(f"\nChaîne coupée après {len(vus)} tronçons : aucun tronçon ne part de '{aval}'")
            break
        courant = candidats[0]
    else:
        boucle = "bouclée sur le départ" if courant == depart else "entrée dans une boucle"
        print(f"\nChaîne de {len(vus)} tronçons, {boucle}")

    print("Ordre parcouru :", " -> ".join(par_id.loc[i, "libelle"] for i in vus[:20]))


chaine("PI")
chaine("PE")