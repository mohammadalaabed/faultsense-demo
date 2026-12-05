"""FaultSense demo: synthetic dataset and the supervised fault-split model.

Everything here is fictional and generated for the demo. Run `python model.py`
to regenerate the dataset and print the model's test performance.
"""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
N_ROWS = 600
UNKNOWN_RATE = 0.05   # share of each feature hidden at random
VAGUE_RATE = 0.12     # share of rows from vague statements, with most facts missing
NOISE_RATE = 0.10     # share of labels shifted one step, as when assessors disagree

# The five allowed fault splits, written as Party A % / Party B %.
# Party A is the reporting driver.
SPLITS = ["0/100", "25/75", "50/50", "75/25", "100/0"]

FEATURES = {
    "collision_type": ["rear_end", "junction", "lane_change", "head_on", "reversing", "parked", "unknown"],
    "impact_point_a": ["front", "rear", "side", "unknown"],
    "signal_a": ["red", "green", "none", "unknown"],
    "signal_b": ["red", "green", "none", "unknown"],
    "a_moving": ["yes", "no", "unknown"],
    "b_moving": ["yes", "no", "unknown"],
    "lane_change_by": ["a", "b", "none", "unknown"],
    "speeding_by": ["a", "b", "none", "unknown"],
}
FEATURE_NAMES = list(FEATURES)


def _shift(split_a, step):
    """Move Party A's share by one step of 25, staying within 0 and 100."""
    return int(min(100, max(0, split_a + 25 * step)))


def _rule_split(r):
    """Fault share of Party A under simple, traffic-law-style rules."""
    c = r["collision_type"]
    if c == "rear_end":
        if r["impact_point_a"] == "front":          # A hit B from behind
            a = 100
        elif r["lane_change_by"] == "a":           # A cut in, then was hit
            a = 75
        else:                                      # A was hit from behind
            a = 0
    elif c == "junction":
        sa, sb = r["signal_a"], r["signal_b"]
        if sa == "red" and sb == "green":
            a = 100
        elif sa == "green" and sb == "red":
            a = 0
        else:
            a = 50
    elif c == "lane_change":
        a = 100 if r["lane_change_by"] == "a" else 0 if r["lane_change_by"] == "b" else 50
    elif c == "head_on":
        a = 50
    elif c == "reversing":
        if r["a_moving"] == "yes" and r["b_moving"] == "no":
            a = 100
        elif r["a_moving"] == "no" and r["b_moving"] == "yes":
            a = 0
        else:
            a = 50
    else:  # parked
        a = 0 if r["a_moving"] == "no" else 100
    # Speeding moves one step of fault toward the speeding driver
    if r["speeding_by"] == "a":
        a = _shift(a, 1)
    elif r["speeding_by"] == "b":
        a = _shift(a, -1)
    return a


def _sample_row(rng):
    c = rng.choice(FEATURES["collision_type"][:-1])
    r = {"collision_type": c}
    if c == "rear_end":
        r["impact_point_a"] = rng.choice(["rear", "front"], p=[0.6, 0.4])
        hit_from_behind = r["impact_point_a"] == "rear"
        r["a_moving"] = "no" if hit_from_behind and rng.random() < 0.7 else "yes"
        r["b_moving"] = "yes" if hit_from_behind else rng.choice(["yes", "no"])
        sig = rng.choice(["red", "green", "none"], p=[0.5, 0.2, 0.3])
        r["signal_a"] = r["signal_b"] = sig
        r["lane_change_by"] = "a" if (hit_from_behind and r["a_moving"] == "yes" and rng.random() < 0.4) else "none"
    elif c == "junction":
        r["impact_point_a"] = rng.choice(["front", "side"])
        r["signal_a"] = rng.choice(["red", "green", "none"], p=[0.35, 0.45, 0.2])
        r["signal_b"] = rng.choice(["red", "green", "none"], p=[0.35, 0.45, 0.2])
        r["a_moving"] = r["b_moving"] = "yes"
        r["lane_change_by"] = "none"
    elif c == "lane_change":
        r["impact_point_a"] = "side"
        r["signal_a"] = r["signal_b"] = "none"
        r["a_moving"] = r["b_moving"] = "yes"
        r["lane_change_by"] = rng.choice(["a", "b"])
    elif c == "head_on":
        r["impact_point_a"] = "front"
        r["signal_a"] = r["signal_b"] = "none"
        r["a_moving"] = r["b_moving"] = "yes"
        r["lane_change_by"] = "none"
    elif c == "reversing":
        r["impact_point_a"] = rng.choice(["rear", "front", "side"])
        r["signal_a"] = r["signal_b"] = "none"
        r["a_moving"] = rng.choice(["yes", "no"])
        r["b_moving"] = "no" if r["a_moving"] == "yes" and rng.random() < 0.7 else rng.choice(["yes", "no"])
        r["lane_change_by"] = "none"
    else:
        r["impact_point_a"] = rng.choice(["rear", "front", "side"])
        r["signal_a"] = r["signal_b"] = "none"
        r["a_moving"] = rng.choice(["yes", "no"])
        r["b_moving"] = "yes" if r["a_moving"] == "no" else "no"
        r["lane_change_by"] = "none"
    r["speeding_by"] = rng.choice(["none", "a", "b"], p=[0.75, 0.125, 0.125])
    return r


def make_dataset(n=N_ROWS, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        r = _sample_row(rng)
        a = _rule_split(r)
        if rng.random() < NOISE_RATE:                       # assessor disagreement
            a = _shift(a, rng.choice([-1, 1]))
        vague = rng.random() < VAGUE_RATE                   # vague statements
        for f in FEATURE_NAMES:
            if rng.random() < (0.75 if vague else 0 if f == "collision_type" else UNKNOWN_RATE):
                r[f] = "unknown"
        r["fault_split"] = f"{a}/{100 - a}"
        rows.append(r)
    return pd.DataFrame(rows)[FEATURE_NAMES + ["fault_split"]]


def train(df):
    X, y = df[FEATURE_NAMES], df["fault_split"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    pre = ColumnTransformer([("cat", OneHotEncoder(categories=[FEATURES[f] for f in FEATURE_NAMES], handle_unknown="ignore"), FEATURE_NAMES)])
    gb = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=SEED)
    model = Pipeline([("pre", pre), ("clf", CalibratedClassifierCV(gb, method="sigmoid", cv=5))])
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)
    conf = proba.max(axis=1)
    hi = conf >= 0.80
    metrics = {
        "rows": len(df), "train_rows": len(X_tr), "test_rows": len(X_te),
        "accuracy": accuracy_score(y_te, pred),
        "macro_f1": f1_score(y_te, pred, average="macro"),
        "within_one_step": float(np.mean([abs(SPLITS.index(p) - SPLITS.index(t)) <= 1 for p, t in zip(pred, y_te)])),
        "high_band_share": float(hi.mean()),
        "high_band_accuracy": float((pred[hi] == y_te.values[hi]).mean()) if hi.any() else float("nan"),
        "confusion": confusion_matrix(y_te, pred, labels=SPLITS),
        "labels": SPLITS,
    }
    return model, metrics


def predict(model, case):
    X = pd.DataFrame([case])[FEATURE_NAMES]
    p = model.predict_proba(X)[0]
    classes = list(model.classes_)
    probs = {s: float(p[classes.index(s)]) if s in classes else 0.0 for s in SPLITS}
    best = max(probs, key=probs.get)
    return best, probs[best], probs


def drivers(model, case, best):
    """How much each known fact supports the prediction: drop in confidence when that fact is hidden."""
    _, _, base = predict(model, case)
    out = []
    for f in FEATURE_NAMES:
        if case[f] == "unknown":
            continue
        c2 = dict(case, **{f: "unknown"})
        _, _, p2 = predict(model, c2)
        out.append((f, base[best] - p2[best]))
    return sorted(out, key=lambda t: -t[1])


def band(conf):
    return "high" if conf >= 0.80 else "medium" if conf >= 0.60 else "low"


if __name__ == "__main__":
    df = make_dataset()
    df.to_csv("synthetic_cases.csv", index=False)
    model, m = train(df)
    print(df["fault_split"].value_counts().sort_index())
    for k in ["rows", "train_rows", "test_rows", "accuracy", "macro_f1", "within_one_step", "high_band_share", "high_band_accuracy"]:
        print(k, round(m[k], 3) if isinstance(m[k], float) else m[k])
    print(pd.DataFrame(m["confusion"], index=SPLITS, columns=SPLITS))
    case = {"collision_type": "rear_end", "impact_point_a": "rear", "signal_a": "red", "signal_b": "red", "a_moving": "no", "b_moving": "yes", "lane_change_by": "none", "speeding_by": "none"}
    print("demo case:", predict(model, case)[:2], drivers(model, case, predict(model, case)[0])[:4])
    vague = {f: "unknown" for f in FEATURE_NAMES}
    print("vague:", predict(model, vague)[:2])
    vague = {"collision_type": "rear_end", **{f: "unknown" for f in FEATURE_NAMES[1:]}}
    print("vague:", predict(model, vague)[:2])
