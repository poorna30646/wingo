import os
import time
import json
import subprocess
from datetime import datetime, timezone

import requests
import pandas as pd

from models import load_model
from features import build_features

API_URL = "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json"

RAW_CSV = "data/wingo_30s_data.csv"
FEAT_CSV = "data/wingo_features.csv"
LOG_CSV = "data/predictions_log.csv"
LATEST_PRED_FILE = "data/latest_prediction.json"
PENDING_PRED_FILE = "data/pending_next_pred.json"  # stores prediction awaiting next actual

# ====== SPEED TUNING ======
ROUND_SECONDS = 30.0
TURBO_WINDOW = 1.5
TURBO_POLL = 0.05
FAST_POLL = 0.15
NORMAL_POLL = 0.60
FALLBACK_POLL = 0.25

HISTORY_KEEP = 800
FEATURE_MIN_HISTORY = 60          # use 60 if you updated features.py; else keep 30
RETRAIN_EVERY_NEWROWS = 30

# ====== ACCURACY TUNING ======
# Show/log prediction only when it is confident enough (raise to increase hit-rate, lower to increase coverage)
MIN_NUM_CONF = 0.45
MIN_COLOR_CONF = 0.55
MIN_BS_CONF_BIG = 0.55            # prob_big threshold for showing; we use abs(prob-0.5)

COLOR_MAP = {0: "red", 1: "green", 2: "violet"}


def ensure_files():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(LOG_CSV):
        pd.DataFrame(columns=[
            "timestamp_utc",
            "issueNumber_pred_for",
            "pred_number", "pred_color", "pred_big_small",
            "prob_num_top1", "prob_color_top1", "prob_big",
            "num_top3", "color_top3",

            "issueNumber_actual",
            "actual_number", "actual_color", "actual_big_small",

            "hit_number", "hit_color", "hit_big_small"
        ]).to_csv(LOG_CSV, index=False)


def fetch_latest(session: requests.Session):
    params = {"ts": int(time.time() * 1000)}
    r = session.get(API_URL, params=params, timeout=4)
    r.raise_for_status()
    j = r.json()
    latest_list = j["data"]["list"]
    service_time = j.get("serviceTime")  # ms
    return latest_list, service_time


def normalize_rows(rows):
    out = []
    for r in rows:
        out.append({
            "issueNumber": int(r["issueNumber"]),
            "number": int(r["number"]),
            "color": str(r["color"]).lower(),
            "premium": int(r.get("premium", r["number"])),
            "sum": int(r.get("sum", 0)),
        })
    return out


def remaining_seconds(service_time_ms):
    if not service_time_ms:
        return None
    t = service_time_ms / 1000.0
    rem = ROUND_SECONDS - (t % ROUND_SECONDS)
    # keep nice 2 decimals
    return float(f"{rem:.2f}")


def smart_sleep(service_time_ms):
    if not service_time_ms:
        return FALLBACK_POLL

    t = service_time_ms / 1000.0
    rem = ROUND_SECONDS - (t % ROUND_SECONDS)

    if rem <= TURBO_WINDOW:
        return TURBO_POLL
    if rem <= 5.0:
        return FAST_POLL
    return NORMAL_POLL


def load_history_df():
    if os.path.exists(RAW_CSV):
        df = pd.read_csv(RAW_CSV)
        df["issueNumber"] = df["issueNumber"].astype(int)
        df["number"] = df["number"].astype(int)
        df["color"] = df["color"].astype(str).str.lower()
        return df
    return pd.DataFrame(columns=["issueNumber", "number", "color", "premium", "sum"])


def save_history_df(df: pd.DataFrame):
    df = df.sort_values("issueNumber", ascending=False)
    df = df.drop_duplicates(subset=["issueNumber"], keep="first")
    df = df.head(HISTORY_KEEP)
    df.to_csv(RAW_CSV, index=False)
    return df


def append_latest10_to_history(df_hist: pd.DataFrame, latest10: list[dict]):
    df_new = pd.DataFrame(latest10)
    df = pd.concat([df_hist, df_new], ignore_index=True)
    df = df.drop_duplicates(subset=["issueNumber"], keep="first")
    df = df.sort_values("issueNumber", ascending=False)
    return df


def load_models():
    return (
        load_model("number_model"),
        load_model("color_model"),
        load_model("big_small_model"),
    )


def topk_from_proba(model, X_last, k=3):
    """Return list of (label, prob) sorted desc."""
    probs = model.predict_proba(X_last)[0]
    classes = list(model.classes_)
    pairs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)[:k]
    return [(int(c), float(p)) for c, p in pairs]


def predict_next(models):
    feats = build_features(RAW_CSV, min_history=FEATURE_MIN_HISTORY)
    if feats.empty:
        return None

    X_last = feats.drop(columns=["y_number", "y_color", "y_big_small"]).iloc[[-1]]

    number_model, color_model, bs_model = models

    # top-k probabilities (better than only argmax)
    num_top3 = topk_from_proba(number_model, X_last, k=3)
    col_top3 = topk_from_proba(color_model, X_last, k=3)

    num_pred = num_top3[0][0]
    col_pred = col_top3[0][0]

    bs_pred = int(bs_model.predict(X_last)[0])
    bs_probs = bs_model.predict_proba(X_last)[0]

    # prob big (=1)
    if hasattr(bs_model, "classes_") and 1 in bs_model.classes_:
        idx_big = list(bs_model.classes_).index(1)
        prob_big = float(bs_probs[idx_big])
    else:
        prob_big = 0.5

    prob_num_top1 = float(num_top3[0][1])
    prob_color_top1 = float(col_top3[0][1])

    pred = {
        "pred_number": int(num_pred),
        "pred_color": COLOR_MAP.get(int(col_pred), str(col_pred)),
        "pred_big_small": "big" if bs_pred == 1 else "small",
        "prob_num_top1": prob_num_top1,
        "prob_color_top1": prob_color_top1,
        "prob_big": prob_big,
        "num_top3": num_top3,         # e.g. [(7,0.22),(3,0.18),(1,0.15)]
        "color_top3": col_top3,       # e.g. [(1,0.58),(0,0.32),(2,0.10)]
    }
    return pred


def is_confident(pred: dict) -> bool:
    # big/small confidence: distance from 0.5
    bs_conf = abs(float(pred["prob_big"]) - 0.5) + 0.5  # maps 0.5->0.5, 0.8->0.8
    return (
        pred["prob_num_top1"] >= MIN_NUM_CONF
        or pred["prob_color_top1"] >= MIN_COLOR_CONF
        or bs_conf >= MIN_BS_CONF_BIG
    )


def save_latest_prediction(pred, newest_actual, service_time_ms=None):
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "remaining_seconds": remaining_seconds(service_time_ms),
        "last_actual": {
            "issueNumber": int(newest_actual["issueNumber"]),
            "number": int(newest_actual["number"]),
            "color": str(newest_actual["color"]),
            "big_small": "big" if int(newest_actual["number"]) >= 5 else "small"
        },
        "next_prediction": {
            "number": int(pred["pred_number"]),
            "color": str(pred["pred_color"]),
            "big_small": str(pred["pred_big_small"]),
            "conf_number_top1": float(pred["prob_num_top1"]),
            "conf_color_top1": float(pred["prob_color_top1"]),
            "prob_big": float(pred["prob_big"]),
            "num_top3": pred["num_top3"],
            "color_top3": pred["color_top3"],
            "is_confident": bool(is_confident(pred))
        }
    }
    with open(LATEST_PRED_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_pending_prediction(pred, issue_pred_for: int):
    """Store prediction that is meant for a specific upcoming issue number."""
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "issueNumber_pred_for": int(issue_pred_for),
        **pred
    }
    with open(PENDING_PRED_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_pending_prediction():
    if not os.path.exists(PENDING_PRED_FILE):
        return None
    try:
        with open(PENDING_PRED_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def clear_pending_prediction():
    try:
        if os.path.exists(PENDING_PRED_FILE):
            os.remove(PENDING_PRED_FILE)
    except Exception:
        pass


def append_log_match(pending_pred: dict, actual: dict):
    """Compare a stored 'pred for issue X' with the actual issue X."""
    log = pd.read_csv(LOG_CSV)

    pred_color = str(pending_pred["pred_color"]).lower()
    actual_color = str(actual["color"]).lower()

    hit_number = int(int(pending_pred["pred_number"]) == int(actual["number"]))
    hit_color = int(pred_color in actual_color)  # handles 'red,violet'
    hit_bs = int(str(pending_pred["pred_big_small"]) == ("big" if int(actual["number"]) >= 5 else "small"))

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "issueNumber_pred_for": int(pending_pred["issueNumber_pred_for"]),
        "pred_number": int(pending_pred["pred_number"]),
        "pred_color": str(pending_pred["pred_color"]),
        "pred_big_small": str(pending_pred["pred_big_small"]),
        "prob_num_top1": float(pending_pred["prob_num_top1"]),
        "prob_color_top1": float(pending_pred["prob_color_top1"]),
        "prob_big": float(pending_pred["prob_big"]),
        "num_top3": json.dumps(pending_pred.get("num_top3", [])),
        "color_top3": json.dumps(pending_pred.get("color_top3", [])),

        "issueNumber_actual": int(actual["issueNumber"]),
        "actual_number": int(actual["number"]),
        "actual_color": str(actual_color),
        "actual_big_small": "big" if int(actual["number"]) >= 5 else "small",

        "hit_number": hit_number,
        "hit_color": hit_color,
        "hit_big_small": hit_bs
    }

    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    log.to_csv(LOG_CSV, index=False)


def retrain_and_reload_models():
    print("♻️ Retraining models...")
    try:
        feats = build_features(RAW_CSV, min_history=FEATURE_MIN_HISTORY)
        if not feats.empty:
            feats.to_csv(FEAT_CSV, index=False)
        subprocess.run(["python", "trainer.py"], check=False)
        print("✅ Retrain done.")
    except Exception as e:
        print("⚠️ Retrain error:", e)
    return load_models()


if __name__ == "__main__":
    ensure_files()

    print("📦 Loading models...")
    models = load_models()

    session = requests.Session()

    df_hist = load_history_df()
    df_hist = save_history_df(df_hist)

    last_seen_issue = int(df_hist["issueNumber"].max()) if len(df_hist) else None
    newrows_since_train = 0

    print("🚀 Ultra-fast boundary polling enabled.\n")

    while True:
        try:
            latest_raw, service_time = fetch_latest(session)
            latest10 = normalize_rows(latest_raw)
            newest = latest10[0]

            if last_seen_issue is None:
                last_seen_issue = newest["issueNumber"]

            # Polling loop: no new actual
            if newest["issueNumber"] <= last_seen_issue:
                time.sleep(smart_sleep(service_time))
                continue

            # NEW ACTUAL ARRIVED
            last_seen_issue = newest["issueNumber"]
            newrows_since_train += 1

            # Update history on disk (only now)
            df_hist = append_latest10_to_history(df_hist, latest10)
            df_hist = save_history_df(df_hist)

            # 1) Evaluate pending prediction if it was for this issue
            pending = load_pending_prediction()
            if pending and int(pending.get("issueNumber_pred_for", -1)) == int(newest["issueNumber"]):
                append_log_match(pending, newest)
                clear_pending_prediction()

            # 2) Create prediction for NEXT issue
            pred = predict_next(models)
            if pred:
                next_issue_guess = int(newest["issueNumber"]) + 1  # usually next increments by 1
                save_latest_prediction(pred, newest, service_time_ms=service_time)

                if is_confident(pred):
                    save_pending_prediction(pred, issue_pred_for=next_issue_guess)
                    print("🆕 NEW ACTUAL:", newest["issueNumber"], "=>", newest["number"], newest["color"])
                    print("🔮 NEXT PRED:", pred["pred_number"], pred["pred_color"], pred["pred_big_small"],
                          "| conf:", round(pred["prob_num_top1"], 2),
                          round(pred["prob_color_top1"], 2),
                          round(pred["prob_big"], 2),
                          "| top3:", pred["num_top3"])
                    print("-" * 60)
                else:
                    print("🆕 NEW ACTUAL:", newest["issueNumber"], "=>", newest["number"], newest["color"])
                    print("😶 Skipped prediction (low confidence).",
                          "num_conf:", round(pred["prob_num_top1"], 2),
                          "color_conf:", round(pred["prob_color_top1"], 2),
                          "prob_big:", round(pred["prob_big"], 2))
                    print("-" * 60)

            # 3) Retrain occasionally
            if newrows_since_train >= RETRAIN_EVERY_NEWROWS:
                models = retrain_and_reload_models()
                newrows_since_train = 0

            time.sleep(0.25)

        except Exception as e:
            print("⚠️ Error:", e)
            time.sleep(0.5)
