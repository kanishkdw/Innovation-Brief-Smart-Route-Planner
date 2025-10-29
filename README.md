# Smart Route Planner - Prototype

Run locally:
1. Create a virtualenv and install dependencies:
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt

2. Put CSV files in the project root:
   orders.csv, routes_distance.csv, vehicle_fleet.csv, delivery_performance.csv, warehouse_inventory.csv, customer_feedback.csv, cost_breakdown.csv

3. Run:
   streamlit run app.py

Files:
- app.py: Streamlit front-end
- routing.py: Graph and routing helpers
- bmssp.py: BMSSP-inspired placeholder (hook for Duan et al. algorithm)
- emissions.py: emissions calculator
- ml_predictor.py: delay model training/prediction

Notes:
- The BMSSP function provided is a starting point and not a full implementation of the research algorithm. Use it as a scaffold to implement the deterministic algorithm from "Breaking the Sorting Barrier ...".
- Customize cost and emissions formulas in emissions.py and routing.compute_route_metrics.
