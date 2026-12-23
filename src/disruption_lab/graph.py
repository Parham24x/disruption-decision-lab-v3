"""Graph helpers: simple-path enumeration over the logistics network.

Deliberately simple DFS enumeration (hop-limited). This is honest about
scope: laboratory networks of tens of nodes. For production-sized graphs,
replace ``simple_paths`` with k-shortest-paths (Yen) — the planner only
depends on this interface.
"""

from disruption_lab.models import Edge, NetworkState


def simple_paths(
    network: NetworkState,
    source_id: str,
    target_id: str,
    blocked_edge_ids: frozenset[str] = frozenset(),
    max_hops: int = 4,
    limit: int = 12,
) -> list[list[Edge]]:
    """All simple source->target paths up to ``max_hops``, cheapest first."""
    adjacency: dict[str, list[Edge]] = {}
    for edge in network.edges:
        if edge.blocked or edge.id in blocked_edge_ids:
            continue
        adjacency.setdefault(edge.source, []).append(edge)

    results: list[list[Edge]] = []

    def dfs(current: str, visited: frozenset[str], path: list[Edge]) -> None:
        if len(results) >= limit * 4:
            return
        if current == target_id and path:
            results.append(list(path))
            return
        if len(path) >= max_hops:
            return
        for edge in adjacency.get(current, []):
            if edge.target in visited:
                continue
            path.append(edge)
            dfs(edge.target, visited | {edge.target}, path)
            path.pop()

    dfs(source_id, frozenset({source_id}), [])
    results.sort(
        key=lambda p: (sum(e.travel_mean_hours for e in p), sum(e.cost_per_trip for e in p))
    )
    return results[:limit]


def path_travel_mean(path: list[Edge]) -> float:
    return sum(e.travel_mean_hours for e in path)


def path_trip_cost(path: list[Edge]) -> float:
    return sum(e.cost_per_trip for e in path)


def blocked_edges_for_disruption(
    network: NetworkState, node_id: str | None, edge_id: str | None
) -> set[str]:
    """Edges made unusable by a route blockage.

    Explicit edge if given; otherwise the primary depot->node route(s).
    Hub/supplier alternatives into the same node stay open — that is what
    makes "reroute" a meaningful recovery action. Planner and simulator
    share this single definition.
    """
    if edge_id:
        return {edge_id}
    if node_id:
        try:
            depot_id = network.depot().id
        except ValueError:
            depot_id = None
        primary = {e.id for e in network.edges if e.target == node_id and e.source == depot_id}
        if primary:
            return primary
        return {e.id for e in network.edges if e.target == node_id}
    return set()
