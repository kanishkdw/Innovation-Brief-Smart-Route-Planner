# app.py
import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import time
import altair as alt
import folium
from streamlit_folium import st_folium
from io import StringIO
import math

from routing import build_graph, find_best_route_for_order, compute_route_metrics
from emissions import compute_emissions_for_route
from ml_predictor import DelayPredictor
from bmssp import bmssp_sssp

# Page config
st.set_page_config(layout="wide", page_title="Smart Route Planner — Prototype", initial_sidebar_state="expanded")
st.title("Smart Route Planner — Prototype")
st.markdown("Multi-objective route planner • emissions tracker • delay predictor • benchmark • ML Viz")

# ---------------------- Data loading ----------------------
@st.cache_data
def load_all():
    base = "dataset/"
    orders = pd.read_csv(base + "orders.csv")
    routes = pd.read_csv(base + "routes_distance.csv")
    fleet = pd.read_csv(base + "vehicle_fleet.csv")
    inventory = pd.read_csv(base + "warehouse_inventory.csv")
    perf = pd.read_csv(base + "delivery_performance.csv")
    feedback = pd.read_csv(base + "customer_feedback.csv")
    cost = pd.read_csv(base + "cost_breakdown.csv")
    return {"orders": orders, "routes": routes, "fleet": fleet, "inventory": inventory, "perf": perf, "feedback": feedback, "cost": cost}

data = load_all()
orders = data["orders"]
routes = data["routes"]
fleet = data["fleet"]
perf = data["perf"]
cost = data["cost"]

# Build the routing graph (routing.py handles detection of route columns)
G = build_graph(routes)

# ---------------------- Helpers: detect cols ----------------------
def detect_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    lower_to_orig = {col.lower(): col for col in df.columns}
    for cand in candidates:
        lc = cand.lower()
        if lc in lower_to_orig:
            return lower_to_orig[lc]
    return None

order_id_candidates = ['order_id', 'Order_ID', 'Order Id', 'OrderId', 'OrderID', 'ID', 'id', 'Order', 'OrderNumber']
origin_candidates = ['origin', 'Origin', 'from', 'From', 'pickup_location', 'pickup', 'source', 'Source']
destination_candidates = ['destination', 'Destination', 'to', 'To', 'dropoff_location', 'dropoff', 'target', 'Target']

found_order_col = detect_column(orders, order_id_candidates)
found_origin_col = detect_column(orders, origin_candidates)
found_destination_col = detect_column(orders, destination_candidates)

if found_order_col is None:
    st.error("Couldn't find an order ID column in orders.csv. Please ensure dataset/orders.csv has an order id column.")
    st.stop()

# ---------------------- Sidebar: controls ----------------------
st.sidebar.header("Scenario & Controls")
with st.sidebar.expander("Routing options", expanded=True):
    max_orders = min(20, len(orders))
    order_ids = orders[found_order_col].astype(str).tolist()
    selected_orders = st.multiselect("Select orders to plan (max 20)", order_ids, default=order_ids[:5], help="Pick orders from orders.csv", max_selections=max_orders)
    objective = st.selectbox("Objective", ["Minimize time", "Minimize cost", "Minimize emissions", "Weighted combo"], help="Choose an optimization objective")
    use_bmssp = st.checkbox("Use BMSSP heuristic (experimental)", value=False, help="Enable the BMSSP-inspired heuristic")
    if objective == "Weighted combo":
        w_time = st.slider("Time weight", 0.0, 1.0, 0.4)
        w_cost = st.slider("Cost weight", 0.0, 1.0, 0.3)
        w_emiss = st.slider("Emissions weight", 0.0, 1.0, 0.3)
        weights = {'time': w_time, 'cost': w_cost, 'emissions': w_emiss}
    else:
        weights = None

with st.sidebar.expander("Delay predictor (ML)", expanded=False):
    st.write("Train a RandomForest to predict delivery delays (in minutes). Trainer attempts multiple fallbacks if columns are missing.")
    dp = DelayPredictor()
    if st.button("Train delay model"):
        with st.spinner("Training delay model..."):
            ok, strategy, msg = dp.train(perf)
            # store training results in session for visualizations
            st.session_state['ml_train_ok'] = ok
            st.session_state['ml_train_strategy'] = strategy
            st.session_state['ml_train_msg'] = msg
            # if training succeeded, prepare eval data (predictions on whole perf)
            if ok:
                try:
                    X_all, y_all, cats_all, strat_all, details = dp._prepare(perf)
                    if X_all is not None:
                        preds = None
                        try:
                            preds = dp.model.predict(X_all)
                        except Exception:
                            preds = None
                        if preds is not None:
                            eval_df = pd.DataFrame({
                                'actual_delay_min': np.asarray(y_all).astype(float),
                                'predicted_delay_min': np.asarray(preds).astype(float)
                            })
                            eval_df['residual_min'] = eval_df['predicted_delay_min'] - eval_df['actual_delay_min']
                            st.session_state['ml_eval_df'] = eval_df
                            st.success(msg)
                        else:
                            st.warning("Model trained but could not generate predictions for evaluation.")
                            st.session_state['ml_eval_df'] = None
                    else:
                        st.warning("Could not prepare evaluation features from perf dataset after training.")
                        st.session_state['ml_eval_df'] = None
                except Exception as e:
                    st.error(f"Trained but evaluation failed: {e}")
                    st.session_state['ml_eval_df'] = None
            else:
                st.error(msg)
    else:
        # keep previous session info if any
        pass

# ------------------- Benchmark controls -------------------
with st.sidebar.expander("Benchmark (Dijkstra vs BMSSP)", expanded=False):
    st.write("Run single-source shortest path timing comparisons.")
    bench_source = st.selectbox("Sample sources from", ["CSV orders (origin)", "Random nodes from graph"])
    bench_weight_attr = st.selectbox("Edge weight attribute", ["distance_km", "travel_time_min"])
    bench_sample = st.slider("Number of sources to sample", 5, 100, 20, step=5)
    bench_trials_per_source = st.slider("Trials per source", 1, 3, 1)
    run_bench = st.button("Run benchmark")
    st.write("Benchmark runs SSSP from each sampled source and measures single-source times. Use modest sample sizes for quick feedback.")

# ---------------------- Utilities ----------------------
def sample_sources_from_orders(n):
    srcs = []
    if found_origin_col:
        srcs = orders[found_origin_col].dropna().astype(str).tolist()
    else:
        rc = 'Route' if 'Route' in orders.columns else ('route' if 'route' in orders.columns else None)
        if rc:
            for r in orders[rc].astype(str).dropna().tolist():
                for sep in ['->',' - ',' to ', '|', '/', ',']:
                    if sep in r:
                        parts = [p.strip() for p in r.split(sep) if p.strip()!='']
                        if parts:
                            srcs.append(parts[0])
                            break
    if not srcs:
        return list(G.nodes())[:n]
    uniq = list(dict.fromkeys(srcs))
    return uniq[:n]

def sample_random_sources(n):
    nodes = list(G.nodes())
    if len(nodes) == 0:
        return []
    rng = np.random.default_rng(seed=42)
    idx = rng.choice(len(nodes), size=min(n, len(nodes)), replace=False)
    return [nodes[i] for i in idx]

def run_benchmark(sources, weight_attr, trials=1):
    records = []
    total = len(sources) * trials * 2
    p = st.progress(0)
    step = 0
    for src in sources:
        for t in range(trials):
            t0 = time.perf_counter()
            try:
                _ = nx.single_source_dijkstra_path_length(G, src, weight=weight_attr)
            except Exception:
                pass
            t1 = time.perf_counter()
            dij_time = t1 - t0
            step += 1
            p.progress(min(step/total, 1.0))

            t0 = time.perf_counter()
            try:
                _dist, _prev = bmssp_sssp(G, src, weight_attr=weight_attr)
            except Exception:
                pass
            t1 = time.perf_counter()
            bmssp_time = t1 - t0
            step += 1
            p.progress(min(step/total, 1.0))

            records.append({
                "source": src,
                "trial": t,
                "dijkstra_time_s": dij_time,
                "bmssp_time_s": bmssp_time,
                "weight_attr": weight_attr,
                "num_nodes": G.number_of_nodes(),
                "num_edges": G.number_of_edges()
            })
    p.empty()
    return pd.DataFrame(records)

# ---------------------- Run benchmark (if requested) ----------------------
if 'last_benchmark' not in st.session_state:
    st.session_state['last_benchmark'] = None

if run_bench:
    st.info("Starting benchmark — this may take a while for larger samples.")
    if bench_source.startswith("CSV"):
        sources = sample_sources_from_orders(bench_sample)
    else:
        sources = sample_random_sources(bench_sample)
    if not sources:
        st.error("No sources available (graph may be empty).")
    else:
        bench_df = run_benchmark(sources, bench_weight_attr, trials=bench_trials_per_source)
        st.session_state['last_benchmark'] = bench_df
        st.success("Benchmark completed.")

bench_df = st.session_state.get('last_benchmark', None)

# ---------------------- Main layout ----------------------
left_col, right_col = st.columns([1, 1.6])

with left_col:
    st.subheader("Benchmark results")
    if bench_df is None or bench_df.empty:
        st.info("No benchmark run yet. Use the sidebar to run a benchmark.")
    else:
        st.write(f"Rows: {len(bench_df)}, Nodes: {int(bench_df['num_nodes'].iloc[0])}, Edges: {int(bench_df['num_edges'].iloc[0])}")
        summary = bench_df.agg({'dijkstra_time_s': ['mean','median','min','max'],'bmssp_time_s': ['mean','median','min','max']}).T
        st.dataframe(summary)
        long = pd.melt(bench_df, id_vars=['source','trial'], value_vars=['dijkstra_time_s','bmssp_time_s'], var_name='method', value_name='time_s')
        st.altair_chart(alt.Chart(long).mark_boxplot().encode(x='method:N', y='time_s:Q').properties(height=240), use_container_width=True)
        med = long.groupby(['source','method'])['time_s'].median().reset_index()
        pivot = med.pivot(index='source', columns='method', values='time_s').reset_index().dropna()
        if not pivot.empty:
            scatter = alt.Chart(pivot).mark_circle(size=80).encode(x=alt.X('bmssp_time_s', title='BMSSP median (s)'), y=alt.Y('dijkstra_time_s', title='Dijkstra median (s)'), tooltip=['source','bmssp_time_s','dijkstra_time_s']).interactive()
            st.altair_chart(scatter.properties(height=300), use_container_width=True)
        st.download_button("Download benchmark CSV", bench_df.to_csv(index=False), file_name="benchmark_results.csv", mime="text/csv")

    # ---------------- ML Visualizations (appear after training) ----------------
    st.markdown("---")
    st.subheader("Delay Predictor — ML Visualizations")
    if st.session_state.get('ml_train_ok') is None:
        st.info("Train the delay model from the sidebar to see visualizations and evaluation.")
    else:
        ok = st.session_state.get('ml_train_ok', False)
        strat = st.session_state.get('ml_train_strategy', None)
        msg = st.session_state.get('ml_train_msg', "")
        st.write(f"Training status: **{'Success' if ok else 'Failed'}**")
        if strat:
            st.write(f"Strategy used: **{strat}**")
        if msg:
            st.caption(msg)

        eval_df = st.session_state.get('ml_eval_df', None)
        if eval_df is None:
            st.info("No evaluation data available (model may have trained but evaluation failed).")
        else:
            # compute metrics
            try:
                from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
                mae = mean_absolute_error(eval_df['actual_delay_min'], eval_df['predicted_delay_min'])
                rmse = math.sqrt(mean_squared_error(eval_df['actual_delay_min'], eval_df['predicted_delay_min']))
                r2 = r2_score(eval_df['actual_delay_min'], eval_df['predicted_delay_min'])
                st.metric("MAE (minutes)", f"{mae:.2f}")
                st.metric("RMSE (minutes)", f"{rmse:.2f}")
                st.metric("R²", f"{r2:.3f}")
            except Exception:
                st.write("Could not compute regression metrics (sklearn missing).")

            # histogram actual vs predicted (overlay)
            try:
                df_plot = eval_df.copy()
                df_melt = df_plot.melt(value_vars=['actual_delay_min','predicted_delay_min'], var_name='type', value_name='delay_min')
                hist = alt.Chart(df_melt).transform_density('delay_min', as_=['delay_min', 'density'], groupby=['type']).mark_area(opacity=0.4).encode(
                    x='delay_min:Q',
                    y='density:Q',
                    color='type:N',
                    tooltip=['type','delay_min']
                ).properties(height=220)
                st.altair_chart(hist, use_container_width=True)
            except Exception:
                st.write("Could not render histogram plot.")

            # predicted vs actual scatter
            try:
                scatter = alt.Chart(eval_df).mark_circle(size=60).encode(
                    x=alt.X('actual_delay_min', title='Actual delay (min)'),
                    y=alt.Y('predicted_delay_min', title='Predicted delay (min)'),
                    tooltip=['actual_delay_min','predicted_delay_min']
                ).interactive().properties(height=320)
                # add diagonal line reference
                line = alt.Chart(pd.DataFrame({'x':[eval_df['actual_delay_min'].min(), eval_df['actual_delay_min'].max()]})).mark_line(color='red').encode(
                    x='x:Q',
                    y='x:Q'
                )
                st.subheader("Predicted vs Actual")
                st.altair_chart((scatter + line).resolve_scale(y='independent'), use_container_width=True)
            except Exception:
                st.write("Could not render predicted vs actual scatter.")

            # residuals histogram
            try:
                res = alt.Chart(eval_df).transform_density('residual_min', as_=['residual_min', 'density']).mark_area(opacity=0.5).encode(
                    x='residual_min:Q',
                    y='density:Q',
                    tooltip=['residual_min']
                ).properties(height=180)
                st.subheader("Residuals (predicted - actual) distribution")
                st.altair_chart(res, use_container_width=True)
            except Exception:
                st.write("Could not render residuals plot.")

            # feature importances (try robust extraction)
            try:
                if hasattr(dp, 'model') and dp.model is not None:
                    pipeline = dp.model
                    # get RF estimator (last step)
                    try:
                        last_step = pipeline.steps[-1][1]
                    except Exception:
                        # pipeline may be sklearn Pipeline without .steps
                        last_step = None
                    importances = None
                    feature_names = None
                    if last_step is not None and hasattr(last_step, 'feature_importances_'):
                        importances = last_step.feature_importances_
                        # try to extract feature names from preprocessor
                        try:
                            preproc = pipeline.steps[0][1]  # ColumnTransformer
                            # sklearn >=1.0 supports get_feature_names_out
                            try:
                                feature_names = preproc.get_feature_names_out()
                            except Exception:
                                # try with input columns fallback
                                feature_names = X.columns if 'X' in locals() else eval_df.columns
                        except Exception:
                            feature_names = X.columns if 'X' in locals() else eval_df.columns
                    # fallback: if importances None, try attribute directly on pipeline
                    if importances is None:
                        try:
                            # pipeline may be a simple estimator
                            if hasattr(pipeline, 'feature_importances_'):
                                importances = pipeline.feature_importances_
                                feature_names = X.columns if 'X' in locals() else eval_df.columns
                        except Exception:
                            importances = None
                    if importances is not None:
                        # align names
                        if feature_names is None or len(feature_names) != len(importances):
                            # fallback to X columns if available via dp._prepare
                            try:
                                X_all, y_all, cats_all, strat_all, details = dp._prepare(perf)
                                feature_names = list(X_all.columns)
                            except Exception:
                                feature_names = [f"f{i}" for i in range(len(importances))]
                        fi_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
                        fi_df = fi_df.sort_values('importance', ascending=False).head(20)
                        bar = alt.Chart(fi_df).mark_bar().encode(
                            x=alt.X('importance:Q'),
                            y=alt.Y('feature:N', sort='-x'),
                            tooltip=['feature','importance']
                        ).properties(height=300)
                        st.subheader("Feature importances (RandomForest)")
                        st.altair_chart(bar, use_container_width=True)
                    else:
                        st.info("Feature importances are not available for this model.")
            except Exception:
                st.write("Could not extract feature importances.")

with right_col:
    st.subheader("Route planner (compute & persist results)")

    # session results init
    if 'results' not in st.session_state:
        st.session_state['results'] = []

    # map helper (single function used for display)
    def show_route_on_map(route_edges, center=None, width=800, height=420):
        if center is None:
            center = (20.5937, 78.9629)
        m = folium.Map(location=center, zoom_start=6)
        for edge in route_edges:
            u, v, attrs = edge
            if attrs is None:
                continue
            if all(k in attrs for k in ['u_lat','u_lng','v_lat','v_lng']):
                try:
                    folium.Marker(location=(float(attrs['u_lat']), float(attrs['u_lng'])), tooltip=str(u)).add_to(m)
                    folium.Marker(location=(float(attrs['v_lat']), float(attrs['v_lng'])), tooltip=str(v)).add_to(m)
                    folium.PolyLine(locations=[(float(attrs['u_lat']), float(attrs['u_lng'])), (float(attrs['v_lat']), float(attrs['v_lng']))], weight=4).add_to(m)
                except Exception:
                    pass
        st_folium(m, width=width, height=height)

    # Compute button
    if st.button("Compute routes for selected orders"):
        if len(selected_orders) == 0:
            st.warning("Pick at least one order in the sidebar.")
        else:
            st.session_state['results'] = []
            if use_bmssp:
                st.info("BMSSP heuristic enabled — results will include routing_time and bmssp_used flag.")
            for oid in selected_orders:
                order_row = orders[found_order_col].astype(str) == str(oid)
                order_row = orders[order_row]
                if order_row.empty:
                    st.warning(f"Order {oid} not found; skipping.")
                    continue
                order = order_row.iloc[0]

                # extract src/dst
                src = order.get(found_origin_col) if found_origin_col in order.index else None
                dst = order.get(found_destination_col) if found_destination_col in order.index else None
                if (not src or pd.isna(src) or str(src).strip()=='') or (not dst or pd.isna(dst) or str(dst).strip()==''):
                    for rc in ['Route','route','Path','path']:
                        if rc in order.index:
                            rstr = str(order.get(rc))
                            for sep in ['->',' - ',' - ', ' to ', '|', '/', ',']:
                                if sep in rstr:
                                    parts = [p.strip() for p in rstr.split(sep) if p.strip()!='']
                                    if len(parts) >= 2:
                                        src = src or parts[0]
                                        dst = dst or parts[-1]
                                        break
                            if src and dst:
                                break
                if not src or not dst:
                    st.warning(f"Order {oid} missing origin/destination; skipping.")
                    continue

                t0 = time.perf_counter()
                route = find_best_route_for_order(G, str(src), str(dst), objective=objective, weights=weights, use_bmssp=use_bmssp)
                t1 = time.perf_counter()
                if route is None:
                    st.error(f"No route found for {oid} ({src}->{dst})")
                    continue

                metrics = compute_route_metrics(G, route)
                # assign vehicle (simple heuristic)
                assigned_vehicle = None
                try:
                    if 'capacity' in fleet.columns and 'weight' in order.index:
                        for _, vrow in fleet.sort_values("capacity").iterrows():
                            try:
                                if float(vrow.get('capacity', 0)) >= float(order.get('weight', 0)):
                                    assigned_vehicle = vrow.to_dict()
                                    break
                            except Exception:
                                continue
                except Exception:
                    assigned_vehicle = fleet.iloc[0].to_dict() if not fleet.empty else None
                if assigned_vehicle is None and not fleet.empty:
                    assigned_vehicle = fleet.iloc[0].to_dict()

                emissions = compute_emissions_for_route(metrics, assigned_vehicle if assigned_vehicle is not None else None)
                predicted_delay = None
                if dp.is_trained:
                    try:
                        predicted_delay = dp.predict_single({
                            "distance_km": metrics.get('distance_km', 0.0),
                            "promised_time_min": order.get('promised_time_min', np.nan),
                            "carrier": order.get('carrier', None),
                            "traffic_delay_min": metrics.get('traffic_delay_min', 0)
                        })
                    except Exception:
                        predicted_delay = None

                st.session_state['results'].append({
                    found_order_col: str(oid),
                    "src": src,
                    "dst": dst,
                    "path": route,
                    "metrics": metrics,
                    "assigned_vehicle": assigned_vehicle,
                    "emissions_kg": emissions,
                    "predicted_delay_min": predicted_delay,
                    "routing_time_s": round(t1 - t0, 6),
                    "bmssp_used": bool(use_bmssp)
                })
            st.success("Routes computed and stored in session.")

    # Show persisted results if any
    if st.session_state['results']:
        st.subheader("Persisted route results")
        df_rows = []
        for r in st.session_state['results']:
            df_rows.append({
                found_order_col: r[found_order_col],
                "src": r['src'],
                "dst": r['dst'],
                "distance_km": r['metrics'].get('distance_km', np.nan),
                "time_min": r['metrics'].get('travel_time_min', np.nan),
                "emissions_kg": r['emissions_kg'],
                "predicted_delay_min": r['predicted_delay_min'],
                "routing_time_s": r.get('routing_time_s', np.nan),
                "bmssp_used": r.get('bmssp_used', False)
            })
        df_out = pd.DataFrame(df_rows)
        st.dataframe(df_out, use_container_width=True)

        # Pareto chart (time vs emissions)
        if not df_out.empty and 'time_min' in df_out.columns and 'emissions_kg' in df_out.columns:
            st.subheader("Time vs Emissions (Pareto view)")
            chart = alt.Chart(df_out).mark_circle(size=80).encode(
                x=alt.X('time_min', title='Travel time (min)'),
                y=alt.Y('emissions_kg', title='Emissions (kg CO2)'),
                color=found_order_col,
                tooltip=[found_order_col, 'distance_km', 'time_min', 'emissions_kg', 'routing_time_s', 'bmssp_used']
            ).interactive()
            st.altair_chart(chart.properties(height=320), use_container_width=True)

        # let user choose which persisted order to view on map
        choice = st.selectbox("Select persisted order to view on map", [r[found_order_col] for r in st.session_state['results']])
        sel = next((r for r in st.session_state['results'] if r[found_order_col] == choice), None)
        if sel:
            path = sel['path']
            edge_list = []
            for u, v in zip(path[:-1], path[1:]):
                if G.has_edge(u, v):
                    attrs = dict(G[u][v])
                    edge_list.append((u, v, attrs))
            st.subheader(f"Map — Order {sel[found_order_col]}: {sel['src']} → {sel['dst']}")
            show_route_on_map(edge_list, width=900, height=480)

        # CSV download
        st.download_button("Download persisted planned_routes.csv", df_out.to_csv(index=False), file_name="planned_routes.csv", mime="text/csv")
    else:
        st.info("No computed routes yet. Select orders in the sidebar and click Compute.")

# ---------------------- Footer / notes ----------------------
st.markdown("---")
