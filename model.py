"""Model configuration from the KUAgent Colab notebook; no raw data bundled."""
from io import BytesIO
from urllib.request import urlopen
import time
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor

SOURCE = "https://raw.githubusercontent.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics/master/"
FILES = ("dat_train.csv", "dat_test.csv", "dat_test_o2.csv")
TARGETS = ("Trot", "Tvib")
MODELS = ("Ridge", "Random Forest", "Lasso")
SCALE = np.array([550., 4000.])

def read_csv(payload, columns):
    df = pd.read_csv(BytesIO(payload), header=None)
    if df.shape[1] != columns or len(df) == 0:
        raise ValueError(f"Expected {columns} columns and nonempty data, got {df.shape}.")
    df = df.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Data contains NaN or infinity.")
    return df

def fetch_original():
    data = []
    for name in FILES:
        with urlopen(SOURCE + name, timeout=25) as response:
            raw = response.read(10_000_001)
        if len(raw) > 10_000_000:
            raise ValueError("Source CSV exceeds 10 MB.")
        data.append(raw)
    return data

def make_polynomial(X):
    X = np.asarray(X)
    return np.hstack([X, X**2, X**3, X**4])

def scale_y(y):
    return y / SCALE

def unscale_y(y):
    return y * SCALE

def inputs(df):
    return df.iloc[:, :51]

def targets(df):
    return df.iloc[:, 53:55]

def train_models(train):
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Lasso": TransformedTargetRegressor(
            regressor=make_pipeline(FunctionTransformer(make_polynomial), Lasso(alpha=7.1e-6, max_iter=50000)),
            func=scale_y, inverse_func=unscale_y),
    }
    for mdl in models.values():
        mdl.fit(inputs(train), targets(train))
    return models

def make_session(payloads):
    train, test, oxygen = [read_csv(p, c) for p, c in zip(payloads, (56, 56, 57))]
    if len(train) < 2:
        raise ValueError("At least two training rows are required.")
    return train_models(train), test, oxygen

def predict_sample(models, sample, target):
    j = TARGETS.index(target)
    x = inputs(sample)
    ref = float(sample.iloc[0, 53+j])
    results = []
    for name, model in models.items():
        start = time.perf_counter()
        pred = float(model.predict(x)[0, j])
        ms = (time.perf_counter() - start) * 1000
        results.append({"Model": name, "Reference (K)": ref, "Prediction (K)": pred,
                        "Absolute Error (K)": abs(ref-pred), "Latency (ms)": ms})
    return pd.DataFrame(results)

def evaluate(train, test, oxygen, models):
    baseline = DummyRegressor(strategy="mean").fit(inputs(train), targets(train))
    rows = []
    for ds, df in [("Normal Test", test), ("O2 Test", oxygen)]:
        for name, mdl in {"Mean Baseline": baseline, **models}.items():
            pred = mdl.predict(inputs(df))
            for j, target in enumerate(TARGETS):
                y = targets(df).iloc[:, j]
                rows.append({"Dataset": ds, "Model": name, "Target": target,
                             "MAE (K)": mean_absolute_error(y, pred[:,j]),
                             "RMSE (K)": np.sqrt(mean_squared_error(y,pred[:,j])),
                             "R2": r2_score(y,pred[:,j]) if len(y)>1 else np.nan})
    return pd.DataFrame(rows)
