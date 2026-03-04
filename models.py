import joblib
import os
from sklearn.ensemble import RandomForestClassifier

MODEL_DIR = "models"

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)


# =========================
# MODEL BUILDERS
# =========================

def build_number_model():
    """
    Predict next number (0–9)
    """
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )


def build_color_model():
    """
    Predict next color (red / green / violet)
    """
    return RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        random_state=42
    )


def build_big_small_model():
    """
    Predict next big/small
    """
    return RandomForestClassifier(
        n_estimators=120,
        max_depth=6,
        random_state=42
    )


# =========================
# SAVE / LOAD
# =========================

def save_model(model, name):
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    joblib.dump(model, path)
    print(f"💾 Model saved: {path}")


def load_model(name):
    path = os.path.join(MODEL_DIR, f"{name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)
