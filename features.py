import pandas as pd
import numpy as np

def _color_to_vec(color_str: str):
    s = str(color_str).lower()
    return {
        "is_red": int("red" in s),
        "is_green": int("green" in s),
        "is_violet": int("violet" in s),
    }

def _entropy(values):
    # values: 1D array-like
    vals, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p + 1e-12)).sum())

def build_features(raw_csv: str, min_history: int = 60, windows=(10, 30, 60)):
    """
    Builds features with strict causal ordering (no future leakage).
    Target y_* is the NEXT row outcome.
    Assumes RAW_CSV sorted by issueNumber descending; we convert to ascending for time series.
    """
    df = pd.read_csv(raw_csv)
    if len(df) < (min_history + 5):
        return pd.DataFrame()

    df["issueNumber"] = df["issueNumber"].astype(int)
    df["number"] = df["number"].astype(int)
    df["color"] = df["color"].astype(str).str.lower()

    # sort oldest -> newest
    df = df.sort_values("issueNumber", ascending=True).reset_index(drop=True)

    # basic derived
    df["big_small"] = (df["number"] >= 5).astype(int)  # 1=big
    df["odd_even"] = (df["number"] % 2).astype(int)    # 1=odd

    # color one-hot
    color_vecs = df["color"].apply(_color_to_vec).apply(pd.Series)
    df = pd.concat([df, color_vecs], axis=1)

    feats = pd.DataFrame(index=df.index)

    # lag features (last 1..5 numbers)
    for k in range(1, 6):
        feats[f"lag_num_{k}"] = df["number"].shift(k)
        feats[f"lag_big_{k}"] = df["big_small"].shift(k)
        feats[f"lag_odd_{k}"] = df["odd_even"].shift(k)
        feats[f"lag_red_{k}"] = df["is_red"].shift(k)
        feats[f"lag_green_{k}"] = df["is_green"].shift(k)
        feats[f"lag_violet_{k}"] = df["is_violet"].shift(k)

    # rolling stats
    for w in windows:
        feats[f"roll_mean_{w}"] = df["number"].shift(1).rolling(w).mean()
        feats[f"roll_std_{w}"] = df["number"].shift(1).rolling(w).std()
        feats[f"roll_entropy_num_{w}"] = (
            df["number"].shift(1).rolling(w).apply(_entropy, raw=False)
        )
        feats[f"roll_big_rate_{w}"] = df["big_small"].shift(1).rolling(w).mean()
        feats[f"roll_odd_rate_{w}"] = df["odd_even"].shift(1).rolling(w).mean()
        feats[f"roll_red_rate_{w}"] = df["is_red"].shift(1).rolling(w).mean()
        feats[f"roll_green_rate_{w}"] = df["is_green"].shift(1).rolling(w).mean()
        feats[f"roll_violet_rate_{w}"] = df["is_violet"].shift(1).rolling(w).mean()

        # digit frequencies 0-9 in last w
        for d in range(10):
            feats[f"freq_{d}_{w}"] = (
                df["number"].shift(1).rolling(w)
                .apply(lambda x, dd=d: np.mean(np.array(x) == dd), raw=False)
            )

    # streak features (current streak length based on previous outcomes)
    def streak_len(arr):
        # arr is last N values including most recent at end
        last = arr[-1]
        k = 0
        for v in arr[::-1]:
            if v == last:
                k += 1
            else:
                break
        return k

    for w in windows:
        feats[f"streak_big_{w}"] = (
            df["big_small"].shift(1).rolling(w)
            .apply(lambda x: streak_len(list(x)), raw=False)
        )
        feats[f"streak_red_{w}"] = (
            df["is_red"].shift(1).rolling(w)
            .apply(lambda x: streak_len(list(x)), raw=False)
        )

    # targets = next outcome
    out = feats.copy()
    out["y_number"] = df["number"].shift(-1)
    # map color to label
    def color_label(s):
        s = str(s)
        if "red" in s and "violet" in s:  # combo case
            return 0  # keep as red label (or make separate class if you want)
        if "green" in s and "violet" in s:
            return 1
        if "red" in s:
            return 0
        if "green" in s:
            return 1
        return 2

    out["y_color"] = df["color"].shift(-1).apply(color_label)
    out["y_big_small"] = df["big_small"].shift(-1)

    # drop rows with NaN due to shifting/rolling
    out = out.dropna().reset_index(drop=True)

    # require enough rows
    if len(out) < min_history:
        return pd.DataFrame()

    return out
