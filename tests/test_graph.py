"""Tests for unweighted, undirected communication graphs."""

import pytest

from conops import Graph


def test_duplicate_edges_preserve_neighbor_order() -> None:
    graph = Graph(edges=[("1", "3"), ("1", "2"), ("1", "3"), ("2", "1")])

    assert graph["1"] == ("3", "2")
    assert graph["2"] == graph["3"] == ("1",)
    assert len(graph.edges) == 2
    assert {frozenset(edge) for edge in graph.edges} == {
        frozenset(("1", "2")),
        frozenset(("1", "3")),
    }


def test_isolated_node() -> None:
    graph = Graph(["1", "2", "3"], [("1", "2")])

    assert graph.num_nodes == 3
    assert graph["3"] == ()
    assert not graph.is_connected()


def test_self_loop_rejected() -> None:
    with pytest.raises(ValueError):
        Graph(edges=[("1", "1")])


def test_connectivity() -> None:
    edges = [("1", "2"), ("3", "4")]

    assert not Graph(edges=edges).is_connected()
    assert Graph(edges=[*edges, ("2", "3")]).is_connected()
