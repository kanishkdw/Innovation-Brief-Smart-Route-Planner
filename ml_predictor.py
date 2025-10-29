# ml_predictor.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
import joblib
import warnings

class DelayPredictor:
    def __init__(self):
        self.model = None
        # common categorical columns used in datasets (case-insensitive)
        self.cat_cols = ['carrier', 'vehicle_type']
        self.is_trained = False

    def _col_exists_ci(self, df, names):
        """
        Case-insensitive *substring-aware* column matcher.
        `names` is a list of candidate keys (short tokens).
        Returns the first matching column name from df.columns or None.
        Matching order:
          1) exact match
          2) case-insensitive exact match
          3) substring match (token in column.lower())
        """
        cols = list(df.columns)
        lower_map = {c.lower(): c for c in cols}

        # exact or case-insensitive exact
        for n in names:
            if n in cols:
                return n
            ln = n.lower()
            if ln in lower_map:
                return lower_map[ln]

        # substring match
        for n in names:
            ln = n.lower()
            for col in cols:
                if ln in col.lower():
                    return col

        return None

    def _col_unit_is_days(self, col_name):
        """Heuristic: if column name contains 'day' treat it as days unit."""
        if col_name is None:
            return False
        return 'day' in col_name.lower()

    def _prepare(self, df: pd.DataFrame):
        """
        Prepare features X and target y.
        Returns (X, y, cat_cols_used, used_strategy, details)
          - X: feature dataframe
          - y: target series (delay in minutes)
          - cat_cols_used: list of categorical columns present
          - used_strategy: string code of used strategy
          - details: dict with extra info (which columns used)
        """
        df2 = df.copy()
        details = {}

        # detect likely numeric features
        dist_col = self._col_exists_ci(df2, ['distance_km', 'distance', 'dist_km', 'route_distance'])
        promised_col = self._col_exists_ci(df2, ['promised_time_min', 'promised_time', 'promised', 'promised_delivery_days', 'promised_delivery'])
        traffic_col = self._col_exists_ci(df2, ['traffic_delay_min', 'traffic_delay', 'traffic_delay_minutes', 'traffic', 'traffic_delay_minutes'])

        # categorical detection (case-insensitive)
        cat = []
        for c in self.cat_cols:
            found = self._col_exists_ci(df2, [c])
            if found:
                cat.append(found)

        features = []
        if dist_col:
            features.append(dist_col)
            details['distance_col'] = dist_col
        if promised_col:
            features.append(promised_col)
            details['promised_col'] = promised_col
        if traffic_col:
            features.append(traffic_col)
            details['traffic_col'] = traffic_col

        # detect actual / delay columns
        actual_col = self._col_exists_ci(df2, ['actual_delivery_min', 'actual_delivery', 'actual_time', 'actual_delivery_days'])
        delay_col = self._col_exists_ci(df2, ['delivery_delay_min', 'delivery_delay', 'delay_min', 'delay', 'delay_days'])

        # Strategy 1: actual & promised -> delay = actual - promised
        if actual_col and promised_col:
            used_strategy = "actual_minus_promised"
            details['actual_col'] = actual_col
            details['promised_col'] = promised_col
            # attempt numeric conversion
            actual_vals = pd.to_numeric(df2[actual_col], errors='coerce').fillna(0).astype(float)
            promised_vals = pd.to_numeric(df2[promised_col], errors='coerce').fillna(0).astype(float)

            # if either column name suggests days, convert days->minutes
            if self._col_unit_is_days(actual_col) or self._col_unit_is_days(promised_col):
                df2['delay_min'] = (actual_vals - promised_vals) * 24.0 * 60.0
                details['delay_unit_source'] = 'days_converted_to_minutes'
            else:
                df2['delay_min'] = (actual_vals - promised_vals)
                details['delay_unit_source'] = 'raw_subtraction'
        # Strategy 2: explicit delay column exists
        elif delay_col:
            used_strategy = "explicit_delay_column"
            details['delay_col'] = delay_col
            try:
                if self._col_unit_is_days(delay_col):
                    df2['delay_min'] = pd.to_numeric(df2[delay_col], errors='coerce').fillna(0).astype(float) * 24.0 * 60.0
                    details['delay_unit_source'] = 'delay_days_converted_to_minutes'
                else:
                    df2['delay_min'] = pd.to_numeric(df2[delay_col], errors='coerce').fillna(0).astype(float)
                    details['delay_unit_source'] = 'delay_as_is'
            except Exception:
                df2['delay_min'] = pd.to_numeric(df2[delay_col], errors='coerce').fillna(0).astype(float)
                details['delay_unit_source'] = 'delay_as_is_fallback'
        # Strategy 3: traffic delay available -> use as proxy
        elif traffic_col:
            used_strategy = "traffic_as_proxy"
            details['traffic_col'] = traffic_col
            df2['delay_min'] = pd.to_numeric(df2[traffic_col], errors='coerce').fillna(0).astype(float)
            details['delay_unit_source'] = 'traffic_proxy'
            if traffic_col not in features:
                features.append(traffic_col)
        # Strategy 4: fallback - synthesize target from distance (demo)
        elif dist_col:
            used_strategy = "synthetic_from_distance"
            details['distance_col'] = dist_col
            df2['delay_min'] = pd.to_numeric(df2[dist_col], errors='coerce').fillna(0).astype(float) * 0.05 + np.random.normal(0, 1, size=len(df2))
            details['delay_unit_source'] = 'synthetic_minutes'
            if dist_col not in features:
                features.append(dist_col)
        else:
            return None, None, None, None, {"reason": "no suitable columns found"}

        X_cols = features + cat
        if len(X_cols) == 0:
            return None, None, None, None, {"reason": "no features identified"}

        # Build X, y
        X = df2[X_cols].fillna(0)
        y = df2['delay_min'].fillna(0)
        return X, y, cat, used_strategy, details

    def train(self, perf_df: pd.DataFrame):
        """
        Train RandomForest regressor to predict delivery delay in MINUTES.
        Returns (success: bool, strategy: str or None, msg: str).
        """
        X, y, cats, strategy, details = self._prepare(perf_df)
        if X is None:
            msg = ("delivery_performance.csv doesn't have required columns "
                   "(promised+actual OR explicit delay OR traffic OR distance) — cannot prepare training features.")
            if details and 'reason' in details:
                msg += f" Details: {details['reason']}."
            return False, None, msg

        try:
            # build OneHotEncoder in a version-compatible way
            try:
                # sklearn <= 1.1 supports sparse=False
                encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
            except TypeError:
                # sklearn >= 1.2 uses sparse_output=False
                encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

            num_cols = [c for c in X.columns if c not in cats]
            preproc = ColumnTransformer([
                ("num", "passthrough", num_cols),
                ("cat", encoder, cats)
            ])

            model = RandomForestRegressor(n_estimators=100, random_state=42)
            pipeline = make_pipeline(preproc, model)

            # small-sample guard
            if len(X) < 5:
                pipeline.fit(X, y)
            else:
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                pipeline.fit(X_train, y_train)

            self.model = pipeline
            self.is_trained = True

            # persist model (best-effort)
            try:
                joblib.dump(self.model, "delay_model.joblib")
            except Exception:
                warnings.warn("Could not save delay model to disk (joblib).")

            details_msg = ""
            if isinstance(details, dict):
                used_cols = {k: v for k, v in details.items() if k.endswith('_col') or k == 'delay_unit_source'}
                if used_cols:
                    details_msg = f" Columns/details: {used_cols}."
            msg = f"Trained model using strategy '{strategy}'.{details_msg}"
            return True, strategy, msg
        except Exception as e:
            return False, None, f"Training failed: {e}"

    def predict_single(self, record: dict):
        """
        Predict a single example (record: dict of feature names -> values).
        Returns predicted delay in MINUTES (float) or None.
        """
        if not self.is_trained:
            try:
                self.model = joblib.load("delay_model.joblib")
                self.is_trained = True
            except Exception:
                return None
        X = pd.DataFrame([record])
        try:
            pred = self.model.predict(X)[0]
            return float(pred)
        except Exception:
            return None
