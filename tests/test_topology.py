import pytest

from periph.topology import TopologyError, build_topology
from tests.conftest import PE_IDS, PI_IDS, make_arcs

PREFIXES = {"PI": "PI_", "PE": "PE_"}


def test_rings_are_closed_and_follow_the_chain_not_the_ids():
    topo = build_topology(make_arcs(), PREFIXES, require_closed=True)
    assert topo.rings["PI"].closed and topo.rings["PE"].closed
    assert list(topo.rings["PI"].order) == PI_IDS     # ordre physique, pas l'ordre numérique
    assert list(topo.rings["PE"].order) == PE_IDS
    assert topo.issues().empty


def test_neighbours_and_signed_distances():
    topo = build_topology(make_arcs(), PREFIXES, require_closed=True)
    ring = topo.rings["PI"]
    assert ring.signed_distance(PI_IDS[0], PI_IDS[1]) == 1     # aval
    assert ring.signed_distance(PI_IDS[0], PI_IDS[-1]) == -1   # amont (anneau fermé)
    seg = topo.segments_table().set_index("iu_ac")
    assert seg.loc[PI_IDS[0], "downstream_iu_ac"] == PI_IDS[1]
    assert seg.loc[PI_IDS[0], "upstream_iu_ac"] == PI_IDS[-1]
    nb = topo.neighbours(2)
    assert set(nb["signed_distance"]) == {-2, -1, 1, 2}
    assert not ((nb["direction"] == "PI") & nb["neighbour_iu_ac"].isin(PE_IDS)).any()  # jamais PI <-> PE


def test_broken_chain_is_detected():
    arcs = make_arcs()
    arcs = arcs[arcs["libelle"] != "PI_S03"]
    with pytest.raises(TopologyError):
        build_topology(arcs, PREFIXES, require_closed=True)
    topo = build_topology(arcs, PREFIXES, require_closed=False)
    assert not topo.rings["PI"].closed
    assert "broken_chain" in set(topo.rings["PI"].issues["type"])


def test_ambiguous_successor_is_reported():
    arcs = make_arcs()
    extra = arcs[arcs["libelle"] == "PI_S02"].assign(iu_ac="999", libelle="PI_S02bis")
    topo = build_topology(__import__("pandas").concat([arcs, extra]), PREFIXES, require_closed=False)
    assert "shared_upstream_node" in set(topo.rings["PI"].issues["type"])
