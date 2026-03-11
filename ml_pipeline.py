"""
Tornado Forecasting ML Pipeline
================================
Loads the US tornado dataset (1950-2021), engineers features,
trains 7 models with 5-fold CV, computes SHAP values, and
persists everything for the Streamlit dashboard.
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
from math import radians, cos, sin, asin, sqrt

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
import shap

# TensorFlow / Keras for the Neural Network
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"          # suppress TF info logs
import tensorflow as tf
tf.random.set_seed(42)
from tensorflow import keras

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join(os.path.dirname(__file__), "us_tornado_dataset_1950_2021.csv")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "pipeline_results.pkl")

# ---------------------------------------------------------------------------
# 1. HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def haversine(lat1, lon1, lat2, lon2):
    """Vectorised haversine distance in miles."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 3956 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))   # miles


REGION_MAP = {
    "Tornado Alley": ["TX", "OK", "KS", "NE", "SD", "ND", "IA"],
    "Southeast":     ["AL", "MS", "TN", "GA", "SC", "NC", "FL", "LA", "AR"],
    "Midwest":       ["IL", "IN", "OH", "MI", "MO", "WI", "MN", "KY", "WV"],
    "Northeast":     ["NY", "PA", "NJ", "CT", "MA", "NH", "VT", "ME", "RI", "MD", "DE", "VA", "DC"],
    "West":          ["CA", "OR", "WA", "CO", "WY", "MT", "NM", "AZ", "UT", "NV", "ID", "HI", "AK"],
}

def state_to_region(st):
    for region, states in REGION_MAP.items():
        if st in states:
            return region
    return "Other"

# ---------------------------------------------------------------------------
# 2. DATA LOADING & FEATURE ENGINEERING
# ---------------------------------------------------------------------------

def load_and_engineer(path: str) -> tuple:
    """Return (X DataFrame, y Series, feature_names list, raw df)."""
    df = pd.read_csv(path)

    # Fix zero end coordinates → set to start coords
    mask = (df["elat"] == 0) & (df["elon"] == 0)
    df.loc[mask, "elat"] = df.loc[mask, "slat"]
    df.loc[mask, "elon"] = df.loc[mask, "slon"]

    # Engineered features
    df["path_distance"] = haversine(df["slat"], df["slon"], df["elat"], df["elon"])
    df["month_sin"] = np.sin(2 * np.pi * df["mo"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["mo"] / 12)
    df["decade"] = (df["yr"] // 10) * 10
    df["region"] = df["st"].apply(state_to_region)

    # One-hot encode region
    region_dummies = pd.get_dummies(df["region"], prefix="reg", drop_first=True)

    feature_cols = ["mo", "slat", "slon", "len", "wid",
                    "path_distance", "month_sin", "month_cos", "decade"]
    X = pd.concat([df[feature_cols], region_dummies], axis=1)
    y = df["mag"]

    feature_names = list(X.columns)
    return X, y, feature_names, df

# ---------------------------------------------------------------------------
# 3. SKLEARN MODEL DEFINITIONS
# ---------------------------------------------------------------------------

def get_sklearn_models():
    """Return dict of sklearn models (everything except the Keras NN)."""
    return {
        "Linear Regression": LinearRegression(),
        "LASSO":             Lasso(alpha=0.01, max_iter=10000),
        "Ridge":             Ridge(alpha=1.0),
        "CART":              DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest":     RandomForestRegressor(n_estimators=200, max_depth=12,
                                                     random_state=42, n_jobs=-1),
        "LightGBM":          lgb.LGBMRegressor(n_estimators=300, max_depth=8,
                                                learning_rate=0.05, random_state=42,
                                                verbosity=-1, n_jobs=-1),
    }

# ---------------------------------------------------------------------------
# 3b. KERAS NEURAL NETWORK BUILDER
# ---------------------------------------------------------------------------

NN_EPOCHS = 100
NN_BATCH  = 256

def build_keras_nn(n_features: int) -> keras.Model:
    """Build a Keras MLP: Input → 128 ReLU → 64 ReLU → 1 Linear."""
    model = keras.Sequential([
        keras.layers.Input(shape=(n_features,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(64,  activation="relu"),
        keras.layers.Dense(1,   activation="linear"),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

# ---------------------------------------------------------------------------
# 4. TRAINING WITH 5-FOLD CV
# ---------------------------------------------------------------------------

def train_evaluate(X, y, feature_names):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    sklearn_models = get_sklearn_models()

    results = {}          # model_name → {folds, mean_MAE, …, nn_history (optional)}
    trained_models = {}   # model_name → fitted model (on full data)
    scalers = {}          # for models that need scaling

    # ---- sklearn models ---------------------------------------------------
    for name, model in sklearn_models.items():
        print(f"  Training {name} …")
        fold_metrics = []
        y_test_all, y_pred_all = [], []

        for fold, (train_idx, test_idx) in enumerate(kf.split(X), 1):
            X_tr, X_te = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

            if name in ("Linear Regression", "LASSO", "Ridge"):
                scaler = StandardScaler()
                X_tr = pd.DataFrame(scaler.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index)
                X_te = pd.DataFrame(scaler.transform(X_te), columns=X_te.columns, index=X_te.index)

            clone = type(model)(**model.get_params())
            clone.fit(X_tr, y_tr)
            preds = clone.predict(X_te)

            fold_metrics.append({
                "fold": fold,
                "MAE":  mean_absolute_error(y_te, preds),
                "RMSE": np.sqrt(mean_squared_error(y_te, preds)),
                "R2":   r2_score(y_te, preds),
            })
            y_test_all.extend(y_te.tolist())
            y_pred_all.extend(preds.tolist())

        mdf = pd.DataFrame(fold_metrics)
        results[name] = {
            "folds": mdf,
            "mean_MAE": mdf["MAE"].mean(), "std_MAE": mdf["MAE"].std(),
            "mean_RMSE": mdf["RMSE"].mean(), "std_RMSE": mdf["RMSE"].std(),
            "mean_R2": mdf["R2"].mean(), "std_R2": mdf["R2"].std(),
            "y_test": np.array(y_test_all), "y_pred": np.array(y_pred_all),
        }

        # Full-data retrain
        if name in ("Linear Regression", "LASSO", "Ridge"):
            sc = StandardScaler()
            X_sc = pd.DataFrame(sc.fit_transform(X), columns=X.columns, index=X.index)
            scalers[name] = sc
            full = type(model)(**model.get_params()); full.fit(X_sc, y)
        else:
            full = type(model)(**model.get_params()); full.fit(X, y)
        trained_models[name] = full

    # ---- Keras Neural Network ---------------------------------------------
    name = "Neural Network"
    print(f"  Training {name} …")
    fold_metrics = []
    y_test_all, y_pred_all = [], []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X), 1):
        X_tr, X_te = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        nn = build_keras_nn(X_tr_sc.shape[1])
        nn.fit(X_tr_sc, y_tr.values, epochs=NN_EPOCHS, batch_size=NN_BATCH,
               validation_split=0.1, verbose=0)
        preds = nn.predict(X_te_sc, verbose=0).flatten()

        fold_metrics.append({
            "fold": fold,
            "MAE":  mean_absolute_error(y_te, preds),
            "RMSE": np.sqrt(mean_squared_error(y_te, preds)),
            "R2":   r2_score(y_te, preds),
        })
        y_test_all.extend(y_te.tolist())
        y_pred_all.extend(preds.tolist())

    mdf = pd.DataFrame(fold_metrics)

    # Full-data retrain (record training history for the dashboard)
    sc_full = StandardScaler()
    X_full_sc = sc_full.fit_transform(X)
    scalers[name] = sc_full

    nn_full = build_keras_nn(X_full_sc.shape[1])
    history = nn_full.fit(
        X_full_sc, y.values,
        epochs=NN_EPOCHS, batch_size=NN_BATCH,
        validation_split=0.1, verbose=0,
    )

    results[name] = {
        "folds": mdf,
        "mean_MAE": mdf["MAE"].mean(), "std_MAE": mdf["MAE"].std(),
        "mean_RMSE": mdf["RMSE"].mean(), "std_RMSE": mdf["RMSE"].std(),
        "mean_R2": mdf["R2"].mean(), "std_R2": mdf["R2"].std(),
        "y_test": np.array(y_test_all), "y_pred": np.array(y_pred_all),
        "nn_history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }

    # Extract weights as numpy arrays so the app doesn't need TensorFlow
    nn_weights = []
    for layer in nn_full.layers:
        w = layer.get_weights()
        if w:  # skip Input layer (has no weights)
            nn_weights.append((w[0].copy(), w[1].copy()))  # (kernel, bias)
    trained_models[name] = {"nn_weights": nn_weights}

    return results, trained_models, scalers

# ---------------------------------------------------------------------------
# 5. SHAP VALUES
# ---------------------------------------------------------------------------

def _nn_forward(X, nn_weights):
    """Pure-numpy forward pass for the saved MLP weights."""
    h = np.array(X)
    for i, (W, b) in enumerate(nn_weights):
        h = h @ W + b
        if i < len(nn_weights) - 1:   # ReLU on hidden layers only
            h = np.maximum(0, h)
    return h.flatten()


def compute_shap(trained_models, X, scalers, feature_names):
    shap_results = {}
    sample = X.sample(n=min(500, len(X)), random_state=42)

    for name, model in trained_models.items():
        print(f"  SHAP for {name} …")
        if name in ("Linear Regression", "LASSO", "Ridge"):
            sample_scaled = pd.DataFrame(
                scalers[name].transform(sample),
                columns=sample.columns, index=sample.index,
            )
            explainer = shap.LinearExplainer(model, sample_scaled)
            sv = explainer.shap_values(sample_scaled)
        elif name in ("CART", "Random Forest", "LightGBM"):
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(sample)
        elif name == "Neural Network":
            nn_w = model["nn_weights"]
            nn_bg = X.sample(n=min(100, len(X)), random_state=42)
            nn_bg_scaled = pd.DataFrame(
                scalers[name].transform(nn_bg),
                columns=nn_bg.columns, index=nn_bg.index,
            )
            nn_sample = sample.head(100)
            nn_sample_scaled = pd.DataFrame(
                scalers[name].transform(nn_sample),
                columns=nn_sample.columns, index=nn_sample.index,
            )
            predict_fn = lambda x: _nn_forward(x, nn_w)
            explainer = shap.KernelExplainer(predict_fn, nn_bg_scaled)
            sv = explainer.shap_values(nn_sample_scaled, nsamples=100)
        else:
            continue

        if name == "Neural Network":
            shap_results[name] = {
                "shap_values": sv,
                "sample": nn_sample_scaled,
                "feature_names": feature_names,
                "expected_value": float(explainer.expected_value),
            }
        else:
            shap_results[name] = {
                "shap_values": sv,
                "sample": sample if name not in ("Linear Regression", "LASSO", "Ridge") else sample_scaled,
                "feature_names": feature_names,
                "expected_value": explainer.expected_value,
            }
    return shap_results

# ---------------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("TORNADO FORECASTING ML PIPELINE")
    print("=" * 60)

    print("\n[1/4] Loading & engineering features …")
    X, y, feature_names, raw_df = load_and_engineer(DATA_PATH)
    print(f"       Dataset shape: {X.shape}")

    print("\n[2/4] Training models with 5-fold CV …")
    results, trained_models, scalers = train_evaluate(X, y, feature_names)

    print("\n[3/4] Computing SHAP values …")
    shap_results = compute_shap(trained_models, X, scalers, feature_names)

    print("\n[4/4] Saving results …")
    payload = {
        "results": results,
        "trained_models": trained_models,
        "scalers": scalers,
        "shap_results": shap_results,
        "feature_names": feature_names,
        "X": X,
        "y": y,
        "raw_df": raw_df,
    }
    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(payload, f)

    print(f"\n✓  Saved to {OUTPUT_PATH}")
    print("\nModel Summary:")
    print("-" * 60)
    for name, m in results.items():
        print(f"  {name:20s}  MAE={m['mean_MAE']:.4f}  RMSE={m['mean_RMSE']:.4f}  R²={m['mean_R2']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
