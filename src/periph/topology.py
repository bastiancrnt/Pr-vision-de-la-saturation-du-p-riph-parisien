"""Reconstruction et validation de la topologie des anneaux PI et PE.

L'ordre physique est obtenu par chaînage : le successeur (aval) d'un tronçon est le tronçon dont le
nœud amont est le nœud aval du tronçon courant (D10). L'ordre numérique des `iu_ac` n'est jamais utilisé.
Position 0 = tronçon de plus petit libellé (même convention que l'analyse des corrélations), positions
croissantes dans le sens de circulation.

Distance signée de i vers j : +d si j est d tronçons en aval de i, -d s'il est d tronçons en amont
(plus court chemin sur l'anneau, en cas d'égalité la valeur positive est retenue).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from periph.validation import DataValidationError, require_columns

log = logging.getLogger(__name__)

ARC_COLUMNS = ["iu_ac", "libelle", "libelle_nd_amont", "libelle_nd_aval"]


class TopologyError(ValueError):
    """Anneau non fermé, ambigu ou incomplet alors qu'un anneau valide est exigé."""


@dataclass(frozen=True)
class Ring:
    """Un anneau orienté : liste ordonnée des tronçons dans le sens de circulation."""

    direction: str
    order: tuple[int, ...]
    closed: bool
    table: pd.DataFrame          # position, iu_ac, libelle, nœuds
    issues: pd.DataFrame         # type, objet, détail

    @property
    def size(self) -> int:
        return len(self.order)

    def position(self, iu_ac: int) -> int:
        return self.order.index(iu_ac)

    def signed_distance(self, i: int, j: int) -> int:
        """Distance signée de i vers j (aval > 0)."""
        n = self.size
        d = (self.position(j) - self.position(i)) % n
        return d if d <= n - d else d - n


def read_arcs(path: Path) -> pd.DataFrame:
    """Référentiel des tronçons ; iu_ac converti en entier, lignes non numériques ignorées."""
    return normalize_arcs(pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False))


def normalize_arcs(arcs: pd.DataFrame) -> pd.DataFrame:
    """Colonnes utiles, textes nettoyés, iu_ac entier (lignes à identifiant non numérique écartées)."""
    require_columns(arcs, ARC_COLUMNS, "arcs")
    arcs = arcs[ARC_COLUMNS].astype("string").apply(lambda s: s.str.strip()).fillna("")
    ids = pd.to_numeric(arcs["iu_ac"], errors="coerce")
    arcs = arcs[ids.notna()].assign(iu_ac=ids[ids.notna()].astype(np.int64))
    return arcs.astype({c: object for c in ARC_COLUMNS[1:]}).reset_index(drop=True)


def build_ring(arcs: pd.DataFrame, direction: str, prefix: str) -> Ring:
    """Chaîne les tronçons d'un sens et liste toutes les ambiguïtés rencontrées."""
    a = arcs[arcs["libelle"].str.startswith(prefix)]
    issues: list[dict[str, str]] = []
    n_desc = a.groupby("iu_ac")[["libelle", "libelle_nd_amont", "libelle_nd_aval"]].nunique()
    for arc in n_desc.index[(n_desc > 1).any(axis=1)]:
        issues.append({"type": "iu_ac_with_several_descriptions", "object": str(arc), "detail": ""})
    a = a.drop_duplicates("iu_ac").sort_values(["libelle", "iu_ac"])
    succ = a.groupby("libelle_nd_amont")["iu_ac"].apply(lambda s: sorted(s)).to_dict()
    pred = a.groupby("libelle_nd_aval")["iu_ac"].apply(lambda s: sorted(s)).to_dict()
    for kind, mapping in (("shared_upstream_node", succ), ("shared_downstream_node", pred)):
        for node, lst in mapping.items():
            if len(lst) > 1:
                issues.append({"type": kind, "object": node, "detail": " | ".join(map(str, lst))})

    by_id = a.set_index("iu_ac")
    order: list[int] = []
    closed = False
    if len(a):
        start = int(a["iu_ac"].iloc[0])
        cur: int | None = start
        while cur is not None and cur not in order:
            order.append(cur)
            nxt = succ.get(by_id.at[cur, "libelle_nd_aval"], [])
            if not nxt:
                issues.append({"type": "broken_chain", "object": str(cur),
                               "detail": f"aucun tronçon ne part de {by_id.at[cur, 'libelle_nd_aval']}"})
                cur = None
                break
            if len(nxt) > 1:
                issues.append({"type": "several_successors", "object": str(cur), "detail": " | ".join(map(str, nxt))})
            cur = int(nxt[0])
        if cur is not None:
            closed = cur == start
            if not closed:
                issues.append({"type": "loop_not_returning_to_start", "object": str(cur), "detail": ""})
    for arc in sorted(set(a["iu_ac"]) - set(order)):
        issues.append({"type": "segment_outside_chain", "object": str(arc), "detail": by_id.at[arc, "libelle"]})

    table = by_id.loc[order, ["libelle", "libelle_nd_amont", "libelle_nd_aval"]].reset_index()
    table.insert(0, "position", np.arange(len(table), dtype=np.int32))
    table.insert(0, "direction", direction)
    return Ring(direction, tuple(int(x) for x in order), closed, table,
                pd.DataFrame(issues, columns=["type", "object", "detail"]))


@dataclass(frozen=True)
class Topology:
    """Ensemble des anneaux et tables dérivées (positions, voisins)."""

    rings: dict[str, Ring]

    def segments_table(self) -> pd.DataFrame:
        """Une ligne par tronçon : sens, position, voisins immédiats amont et aval, taille de l'anneau."""
        frames = []
        for ring in self.rings.values():
            t = ring.table.copy()
            order = np.array(ring.order)
            t["upstream_iu_ac"] = np.roll(order, 1) if ring.closed else np.r_[-1, order[:-1]]
            t["downstream_iu_ac"] = np.roll(order, -1) if ring.closed else np.r_[order[1:], -1]
            t["ring_size"] = ring.size
            frames.append(t)
        return pd.concat(frames, ignore_index=True)

    def neighbours(self, max_distance: int) -> pd.DataFrame:
        """Paires (tronçon, voisin) du même anneau à distance signée non nulle dans [-D, D]."""
        rows = []
        for ring in self.rings.values():
            n = ring.size
            order = np.array(ring.order)
            depth = min(max_distance, (n - 1) // 2) if ring.closed else max_distance
            for d in range(-depth, depth + 1):
                if d == 0:
                    continue
                pos = np.arange(n)
                nb = pos + d
                ok = np.ones(n, bool) if ring.closed else (nb >= 0) & (nb < n)
                rows.append(pd.DataFrame({"direction": ring.direction, "iu_ac": order[pos[ok]],
                                          "neighbour_iu_ac": order[nb[ok] % n], "signed_distance": d}))
        if not rows:
            return pd.DataFrame(columns=["direction", "iu_ac", "neighbour_iu_ac", "signed_distance"])
        return pd.concat(rows, ignore_index=True)

    def issues(self) -> pd.DataFrame:
        return pd.concat([r.issues.assign(direction=d) for d, r in self.rings.items()], ignore_index=True)


def build_topology(arcs: pd.DataFrame, prefixes: dict[str, str], require_closed: bool) -> Topology:
    """Construit tous les anneaux ; lève TopologyError si `require_closed` et un anneau est invalide."""
    arcs = normalize_arcs(arcs)
    rings = {d: build_ring(arcs, d, p) for d, p in prefixes.items()}
    for d, r in rings.items():
        log.info("Anneau %s : %d tronçons, fermé = %s, anomalies = %d", d, r.size, r.closed, len(r.issues))
        if require_closed and (not r.closed or len(r.issues)):
            raise TopologyError(f"Anneau {d} invalide : fermé = {r.closed}, anomalies :\n{r.issues.to_string()}")
    all_ids = [s for r in rings.values() for s in r.order]
    if len(all_ids) != len(set(all_ids)):
        raise TopologyError("Un même iu_ac apparaît dans plusieurs anneaux")
    return Topology(rings)


def check_against_observations(topology: Topology, observed: pd.DataFrame) -> pd.DataFrame:
    """Compare les tronçons observés (iu_ac, direction) à la topologie ; renvoie les incohérences."""
    ref = topology.segments_table()[["iu_ac", "direction"]].rename(columns={"direction": "direction_topology"})
    obs = observed[["iu_ac", "direction"]].drop_duplicates().astype({"iu_ac": np.int64, "direction": str})
    m = obs.merge(ref, on="iu_ac", how="outer", indicator=True)
    issues = pd.concat([
        m[m["_merge"] == "left_only"].assign(issue="observed_not_in_topology"),
        m[m["_merge"] == "right_only"].assign(issue="topology_never_observed"),
        m[(m["_merge"] == "both") & (m["direction"] != m["direction_topology"])].assign(issue="direction_mismatch"),
    ], ignore_index=True)
    if (issues["issue"] == "direction_mismatch").any():
        raise DataValidationError(f"Sens incohérents entre observations et topologie :\n{issues.to_string()}")
    return issues.drop(columns="_merge")


# --------------------------------------------------------------------------- opérateurs spatiaux
def neighbour_columns(segments: np.ndarray, neighbours_table: pd.DataFrame,
                      distances: list[int] | range) -> list[np.ndarray]:
    """Pour chaque colonne (tronçon), colonnes de ses voisins aux distances signées demandées."""
    col_of = {int(s): i for i, s in enumerate(segments)}
    nb = neighbours_table[neighbours_table["signed_distance"].isin(list(distances))]
    grouped = {int(k): v for k, v in nb.groupby("iu_ac")["neighbour_iu_ac"]}
    out = []
    for s in segments:
        ids = grouped.get(int(s), pd.Series(dtype=np.int64))
        out.append(np.array([col_of[int(i)] for i in ids if int(i) in col_of], dtype=np.int64))
    return out


def neighbour_column_at(segments: np.ndarray, neighbours_table: pd.DataFrame, distance: int) -> np.ndarray:
    """Colonne du voisin à une distance signée exacte (-1 si absent de la matrice)."""
    cols = neighbour_columns(segments, neighbours_table, [distance])
    return np.array([c[0] if len(c) else -1 for c in cols], dtype=np.int64)


def neighbour_mean(values: np.ndarray, neighbour_cols: list[np.ndarray]) -> np.ndarray:
    """Moyenne des valeurs finies des voisins de chaque colonne, ligne par ligne (NaN si aucune)."""
    out = np.full(values.shape, np.nan, dtype=np.float32)
    for j, cols in enumerate(neighbour_cols):
        if len(cols):
            sub = values[:, cols]
            n = np.isfinite(sub).sum(axis=1)
            s = np.nansum(sub, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:, j] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return out
