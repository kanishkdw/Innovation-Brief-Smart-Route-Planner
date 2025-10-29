# bmssp.py
"""
Simplified BMSSP-inspired heuristic.

This is a prototype/hook — NOT the full deterministic Duan et al. algorithm.
It provides a hybrid SSSP approach you can replace with the research implementation later.
"""
import heapq
import networkx as nx
import time

def select_pivots(G, k=20):
    """
    Select up to k pivot nodes heuristically: highest degree nodes.
    """
    degs = sorted(G.degree(), key=lambda x: x[1], reverse=True)
    pivots = [n for n,_ in degs[:k]]
    return pivots

def bmssp_sssp(G, src, weight_attr='distance_km', k_pivots=20, debug=False):
    """
    Returns (dist, prev) dictionaries.
    Steps:
      1) limited Dijkstra expansion around src (initial_limit nodes)
      2) select pivots and compute single-source distances from pivots
      3) relax via pivot shortcuts
      4) run final seeded Dijkstra to ensure consistency

    This function returns:
      dist: dict node -> distance
      prev: dict node -> predecessor (approximate)
    """
    t_start = time.time()
    initial_limit = max(50, int(len(G.nodes()) * 0.05))  # adaptive initial limit
    # 1) limited Dijkstra
    dist = {}
    prev = {}
    pq = []
    heapq.heappush(pq, (0.0, src, None))
    seen = set()
    popped = 0
    while pq and popped < initial_limit:
        d, u, parent = heapq.heappop(pq)
        if u in seen:
            continue
        seen.add(u)
        popped += 1
        dist[u] = d
        prev[u] = parent
        for v, attrs in G[u].items():
            w = attrs.get(weight_attr, 1.0)
            if v not in seen:
                heapq.heappush(pq, (d + w, v, u))

    # 2) pivots
    pivots = select_pivots(G, k=k_pivots)

    # 3) compute distances from pivots
    pivot_dists = {}
    for p in pivots:
        try:
            pdist = nx.single_source_dijkstra_path_length(G, p, weight=weight_attr)
            pivot_dists[p] = pdist
        except Exception:
            pivot_dists[p] = {}

    # 4) integrate pivot distances
    for p, pd in pivot_dists.items():
        try:
            sp = nx.shortest_path_length(G, source=src, target=p, weight=weight_attr)
        except Exception:
            continue
        for node, pdist in pd.items():
            candidate = sp + pdist
            if node not in dist or candidate < dist[node]:
                dist[node] = candidate
                prev[node] = p

    # 5) seeded final Dijkstra (manual)
    final_dist = dict(dist)
    final_prev = dict(prev)
    pq = []
    for n, d in final_dist.items():
        heapq.heappush(pq, (d, n))
    if src not in final_dist:
        heapq.heappush(pq, (0.0, src))
        final_dist[src] = 0.0
        final_prev[src] = None

    visited = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        final_dist[u] = d
        for v, attrs in G[u].items():
            w = attrs.get(weight_attr, 1.0)
            nd = d + w
            if v not in final_dist or nd < final_dist.get(v, float('inf')):
                final_dist[v] = nd
                final_prev[v] = u
                heapq.heappush(pq, (nd, v))

    if debug:
        print(f"bmssp_sssp: nodes={len(G.nodes())}, initial_limit={initial_limit}, pivots={len(pivots)}, time_s={time.time()-t_start:.3f}")

    return final_dist, final_prev
