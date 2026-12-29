from collections import deque
from collections.abc import Iterable, KeysView, Mapping
from types import MappingProxyType


class Graph:
    """
    A lightweight undirected graph for communication topologies.

    Each node is identified by a string. ``graph[node_id]`` returns
    its neighbors in insertion order.

    Parameters
    ----------
    nodes : Iterable[str], optional
        Node IDs, including isolated nodes.
    edges : Iterable[tuple[str, str]], optional
        Undirected edges. Missing nodes are added automatically.
    """

    def __init__(
        self,
        nodes: Iterable[str] | None = None,
        edges: Iterable[tuple[str, str]] | None = None,
    ) -> None:
        adj: dict[str, dict[str, None]] = {}

        if nodes is not None:
            adj = {u: {} for u in nodes}

        if edges is not None:
            for u, v in edges:
                if u == v:
                    raise ValueError(f"Self-loop is not allowed: {u}")

                adj.setdefault(u, {})[v] = None
                adj.setdefault(v, {})[u] = None

        self._adj = {u: tuple(neighbors) for u, neighbors in adj.items()}

    def __getitem__(self, node_id: str) -> tuple[str, ...]:
        """Return the neighbors of a node."""
        return self._adj[node_id]

    @property
    def nodes(self) -> KeysView[str]:
        return self._adj.keys()

    @property
    def edges(self) -> list[tuple[str, str]]:
        return [
            (u, v) for u, neighbors in self._adj.items() for v in neighbors if u < v
        ]

    @property
    def num_nodes(self) -> int:
        return len(self._adj)

    @property
    def adj(self) -> Mapping[str, tuple[str, ...]]:
        return MappingProxyType(self._adj)

    def is_connected(self) -> bool:
        """Return whether the graph is connected."""
        if not self._adj:
            return True

        start = next(iter(self._adj))
        visited = {start}
        queue = deque([start])

        while queue:
            u = queue.popleft()
            for v in self._adj[u]:
                if v not in visited:
                    visited.add(v)
                    queue.append(v)

        return len(visited) == len(self._adj)
