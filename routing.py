# routing.py
import networkx as nx
import pandas as pd
import math
import streamlit as st
from bmssp import bmssp_sssp
import re

def normalize_columns(df: pd.DataFrame):
    # produce a mapping of normalized_name -> original_name
    mapping = {}
    for c in df.columns:
        nc = c.strip().lower().replace(' ', '_')
        mapping[nc] = c
    return mapping

def parse_route_field(route_val):
    """
    Try to parse a 'Route' string into (src, dst).
    Handles patterns like:
        "A -> B", "A - B", "A to B", "A|B", "A/B", "A,B,C" (take first,last)
    If route_val is iterable/list, handle accordingly.
    """
    if pd.isna(route_val):
        return None, None
    # if it's a list-like already
    if isinstance(route_val, (list, tuple)):
        if len(route_val) >= 2:
            return str(route_val[0]).strip(), str(route_val[-1]).strip()
        elif len(route_val) == 1:
            return str(route_val[0]).strip(), str(route_val[0]).strip()

    s = str(route_val).strip()
    # common separators (ordered)
    separators = [r'\s*->\s*', r'\s*-\s*', r'\s*—\s*', r'\s*–\s*', r'\s*\|\s*', r'\s*/\s*', r'\s+to\s+', r'\s*,\s+']
    for sep in separators:
        parts = re.split(sep, s)
        if len(parts) >= 2:
            # if many parts, choose first and last as src/dst
            src = parts[0].strip()
            dst = parts[-1].strip()
            if src != "" and dst != "":
                return src, dst
    # fallback: maybe route encoded as JSON-like or "['A','B']"
    # extract quoted tokens
    quotes = re.findall(r"'([^']+)'|\"([^\"]+)\"", s)
    if quotes:
        # quotes is list of tuples due to two capture groups; flatten
        tokens = [t[0] or t[1] for t in quotes]
        if len(tokens) >= 2:
            return tokens[0].strip(), tokens[-1].strip()
    # last fallback: treat entire string as both src and dst (degenerate)
    return s, s

def pick_col_by_names(mapping, candidates):
    for cand in candidates:
        if cand in mapping:
            return mapping[cand]
    return None

def build_graph(routes_df: pd.DataFrame):
    """
    Build graph robustly from routes_df.
    - Accepts explicit source/target columns (many name variants)
    - Or parses a single Route column into src/dst
    - Detects distance/time/fuel/toll/traffic columns with common name variants
    """
    df = routes_df.copy()
    # normalize header mapping
    mapping = normalize_columns(df)
    # detect endpoint columns
    from_candidates = ['source','from','origin','u','src','node_from','start']
    to_candidates   = ['target','to','destination','v','dst','node_to','end']

    src_col = pick_col_by_names(mapping, from_candidates)
    dst_col = pick_col_by_names(mapping, to_candidates)

    # If no explicit src/dst, look for a 'route' style column
    route_col = None
    if src_col is None or dst_col is None:
        route_col = pick_col_by_names(mapping, ['route','path','route_info','route_str'])
        if route_col is None:
            st.error(f"Build graph failed: couldn't find source/target columns and no 'Route'-like column. CSV columns: {list(df.columns)}")
            raise KeyError("No source/target or route column found in routes dataframe.")
        else:
            st.info(f"No explicit src/dst found. Will parse endpoints from '{route_col}' column.")

    # detect numeric attribute columns using normalized names
    dist_col = pick_col_by_names(mapping, ['distance_km', 'distance', 'dist_km', 'dist'])
    time_col = pick_col_by_names(mapping, ['travel_time_min', 'travel_time', 'time_min', 'time', 'travel_time_minutes'])
    fuel_col = pick_col_by_names(mapping, ['fuel_consumption_l','fuel_l','fuel_liters','fuel'])
    toll_col = pick_col_by_names(mapping, ['toll','tolls','toll_charges','toll_charges_inr'])
    traffic_col = pick_col_by_names(mapping, ['traffic_delay_min','traffic_delay','traffic_delay_minutes','traffic','traffic_minutes'])
    # optional lat/lng (not expected here but included)
    u_lat_col = pick_col_by_names(mapping, ['u_lat','from_lat','origin_lat','src_lat','start_lat'])
    u_lng_col = pick_col_by_names(mapping, ['u_lng','from_lng','origin_lng','src_lng','start_lng'])
    v_lat_col = pick_col_by_names(mapping, ['v_lat','to_lat','destination_lat','dst_lat','end_lat'])
    v_lng_col = pick_col_by_names(mapping, ['v_lng','to_lng','destination_lng','dst_lng','end_lng'])

    st.info(f"build_graph mapping: src_col='{src_col}', dst_col='{dst_col}', route_col='{route_col}', dist_col='{dist_col}', time_col='{time_col}', fuel_col='{fuel_col}', toll_col='{toll_col}', traffic_col='{traffic_col}'")

    G = nx.DiGraph()
    for idx, row in df.iterrows():
        # determine u and v
        if src_col and dst_col:
            u = row[src_col]
            v = row[dst_col]
        else:
            # parse route column
            route_val = row[route_col]
            u, v = parse_route_field(route_val)

        # coerce to str for node keys to avoid float issues
        u_key = str(u).strip()
        v_key = str(v).strip()

        def get_float(col, default=0.0):
            try:
                if col is None:
                    return default
                val = row[col]
                if pd.isna(val):
                    return default
                return float(val)
            except Exception:
                return default

        attrs = {
            "distance_km": get_float(dist_col, 0.0),
            "travel_time_min": get_float(time_col, 0.0),
            "fuel_l": get_float(fuel_col, 0.0),
            "toll": get_float(toll_col, 0.0),
            "traffic_delay_min": get_float(traffic_col, 0.0)
        }

        # attach lat/lng if available
        if u_lat_col: attrs["u_lat"] = row.get(u_lat_col)
        if u_lng_col: attrs["u_lng"] = row.get(u_lng_col)
        if v_lat_col: attrs["v_lat"] = row.get(v_lat_col)
        if v_lng_col: attrs["v_lng"] = row.get(v_lng_col)

        # add edge
        G.add_edge(u_key, v_key, **attrs)

    st.info(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G

def compute_route_metrics(G: nx.DiGraph, path: list):
    """
    Summarize a path (list of nodes). Returns dict with distance_km, travel_time_min, cost, traffic_delay_min.
    """
    distance = 0.0
    travel_time = 0.0
    fuel = 0.0
    tolls = 0.0
    traffic_delay = 0.0
    for u, v in zip(path[:-1], path[1:]):
        if G.has_edge(u, v):
            e = G[u][v]
            distance += e.get('distance_km', 0.0)
            travel_time += e.get('travel_time_min', 0.0)
            fuel += e.get('fuel_l', 0.0)
            tolls += e.get('toll', 0.0)
            traffic_delay += e.get('traffic_delay_min', 0.0)
    return {
        "distance_km": distance,
        "travel_time_min": travel_time,
        "fuel_l": fuel,
        "tolls": tolls,
        "traffic_delay_min": traffic_delay,
        "cost": tolls  # baseline; you can add fuel cost, labor, etc.
    }

def score_route(metrics: dict, weights: dict, baseline_stats: dict = None):
    """
    Normalize and score route for weighted combo objective.
    baseline_stats expected keys: max_time, max_cost, max_emiss
    """
    if baseline_stats is None:
        # basic normalization by raw numbers (may want to use dataset-level max)
        t = metrics['travel_time_min']
        c = metrics.get('cost', 0.0)
        e = metrics.get('emissions_kg', 0.0)
        # avoid division by zero
        return weights['time'] * t + weights['cost'] * c + weights['emissions'] * e
    else:
        tn = metrics['travel_time_min'] / baseline_stats['max_time'] if baseline_stats['max_time']>0 else 0
        cn = metrics.get('cost',0) / baseline_stats['max_cost'] if baseline_stats['max_cost']>0 else 0
        en = metrics.get('emissions_kg',0) / baseline_stats['max_emiss'] if baseline_stats['max_emiss']>0 else 0
        return weights['time']*tn + weights['cost']*cn + weights['emissions']*en

def find_best_route_for_order(G: nx.DiGraph, src, dst, objective="Minimize time", weights=None, use_bmssp=False):
    """
    Returns a list of nodes representing the path from src to dst.
    """
    # simple mapping of objective -> edge weight attribute
    if use_bmssp:
        # use BMSSP placeholder to compute SSSP from src and extract path
        dist, prev = bmssp_sssp(G, src, weight_attr = 'distance_km' if objective!='Minimize time' else 'travel_time_min')
        if dst not in dist:
            return None
        # Reconstruct path
        path = []
        node = dst
        while node is not None:
            path.append(node)
            node = prev.get(node, None)
        path.reverse()
        return path
    else:
        # choose weight_attr
        if objective == "Minimize time":
            weight = 'travel_time_min'
        elif objective == "Minimize cost":
            weight = 'cost'  # cost may be missing on edges; fallback to distance
            # ensure edges have 'cost'
            # We'll create a temporary weight function
            def w(u,v,attrs):
                return attrs.get('toll', 0.0) + attrs.get('fuel_l', 0.0)
            try:
                path = nx.shortest_path(G, source=src, target=dst, weight=w)
                return path
            except Exception:
                pass
            weight = 'distance_km'
        elif objective == "Minimize emissions":
            weight = 'distance_km'  # best proxy without detailed emissions
        else:
            # Weighted combo: compute k-best candidates by single-objective heuristics and pick best by scoring
            # generate candidate paths by minimizing time, distance and cost
            candidates = []
            for w_attr in ['travel_time_min', 'distance_km']:
                try:
                    p = nx.shortest_path(G, source=src, target=dst, weight=w_attr)
                    candidates.append(p)
                except Exception:
                    pass
            # deduplicate
            uniq = []
            for p in candidates:
                if p not in uniq:
                    uniq.append(p)
            # evaluate metrics and pick best by score
            best = None
            best_score = float('inf')
            for p in uniq:
                metrics = compute_route_metrics(G, p)
                # emissions -> placeholder: distance proxy
                metrics['emissions_kg'] = metrics['distance_km'] * 0.2
                s = score_route(metrics, weights)
                if s < best_score:
                    best_score = s
                    best = p
            return best

        # default Dijkstra
        try:
            path = nx.shortest_path(G, source=src, target=dst, weight=weight)
            return path
        except Exception:
            try:
                # fallback: unweighted shortest path
                return nx.shortest_path(G, source=src, target=dst)
            except Exception:
                return None
