import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠️ XGBoost not installed. Using RandomForest as fallback.")

from features import build_features

RAW_CSV = "data/wingo_30s_data.csv"
FEAT_CSV = "data/wingo_features.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Train only on recent data (rolling window)
ROLLING_ROWS = 2000   # increase if you have more data
TEST_RATIO = 0.20     # last 20% = test (time-based)

def time_split(df, test_ratio=0.2):
    n = len(df)
    cut = int(n * (1 - test_ratio))
    return df.iloc[:cut], df.iloc[cut:]

def class_weights(y):
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {c: w for c, w in zip(classes, weights)}

def train_one_xgboost(X_train, y_train):
    """Train using XGBoost with balanced class weights"""
    cw = class_weights(y_train)
    scale_pos_weight = cw.get(1, 1.0) / cw.get(0, 1.0) if 0 in cw and 1 in cw else 1.0
    
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        tree_method='hist',
        eval_metric='logloss'
    )
    model.fit(X_train, y_train, verbose=False)
    return model

def train_one_rf(X_train, y_train):
    """Train using RandomForest (fallback)"""
    cw = class_weights(y_train)
    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
        class_weight=cw,
    )
    model.fit(X_train, y_train)
    return model

def train_one(X_train, y_train):
    """Auto-select best trainer"""
    if HAS_XGBOOST:
        return train_one_xgboost(X_train, y_train)
    else:
        return train_one_rf(X_train, y_train)

def save_model(name, model):
    joblib.dump(model, os.path.join(MODEL_DIR, f"{name}.pkl"))

def main():
    feats = build_features(RAW_CSV, min_history=60)
    if feats.empty:
        print("❌ Not enough data to train.")
        return

    # keep only recent rows (rolling window)
    if len(feats) > ROLLING_ROWS:
        feats = feats.iloc[-ROLLING_ROWS:].reset_index(drop=True)

    feats.to_csv(FEAT_CSV, index=False)

    X = feats.drop(columns=["y_number", "y_color", "y_big_small"])
    y_num = feats["y_number"].astype(int)
    y_col = feats["y_color"].astype(int)
    y_bs  = feats["y_big_small"].astype(int)

    # time-based split
    X_tr, X_te = time_split(X, TEST_RATIO)
    ynum_tr, ynum_te = time_split(y_num, TEST_RATIO)
    ycol_tr, ycol_te = time_split(y_col, TEST_RATIO)
    ybs_tr,  ybs_te  = time_split(y_bs, TEST_RATIO)

    model_type = "XGBoost" if HAS_XGBOOST else "RandomForest"
    print(f"🧠 Training WinGo AI models using {model_type} (time-split + rolling window)...")

    number_model = train_one(X_tr, ynum_tr)
    color_model  = train_one(X_tr, ycol_tr)
    bs_model     = train_one(X_tr, ybs_tr)

    # evaluate
    num_acc = accuracy_score(ynum_te, number_model.predict(X_te))
    col_acc = accuracy_score(ycol_te, color_model.predict(X_te))
    bs_acc  = accuracy_score(ybs_te,  bs_model.predict(X_te))

    print(f"🎯 number_model accuracy: {num_acc:.2f}")
    print(f"🎯 color_model  accuracy: {col_acc:.2f}")
    print(f"🎯 big_small    accuracy: {bs_acc:.2f}")

    save_model("number_model", number_model)
    save_model("color_model", color_model)
    save_model("big_small_model", bs_model)

    print("✅ Training complete. Models saved to /models")

if __name__ == "__main__":
    main()
