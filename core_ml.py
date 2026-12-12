"""Machine-learning insights for the owner.

Trains real models on the portal's own history and compares them:
* No-show risk — who is likely to miss an appointment (Logistic Regression, Random Forest, Neural Network).
* Revenue forecast — expected income for the coming days (Linear Regression vs Random Forest).

Everything is computed from the data already in the database. With little data the models are weak and the
page says so; they get better as the clinic grows. Nothing here is medical advice — it is operational planning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import core_db as db
from core_timeutil import now, parse

MIN_ROWS = 40  # below this, predictions are too shaky to show


# ── Feature table ───────────────────────────────────────────────────────────
def _appointment_features() -> pd.DataFrame:
    rows = db.query(
        """SELECT a.id, a.patient_id, a.doctor_id, a.scheduled_at, a.created_at, a.mode, a.status,
                  dp.specialty, dp.fee
           FROM appointments a
           LEFT JOIN doctor_profiles dp ON dp.user_id = a.doctor_id""")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["scheduled_at"] = pd.to_datetime(df["scheduled_at"], errors="coerce")
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df.dropna(subset=["scheduled_at"])
    # only appointments whose time has passed can be labelled showed / missed
    df = df[df["scheduled_at"] < pd.Timestamp(now().replace(tzinfo=None))]
    df["lead_days"] = (df["scheduled_at"] - df["created_at"]).dt.total_seconds().fillna(0) / 86400
    df["lead_days"] = df["lead_days"].clip(0, 120)
    df["hour"] = df["scheduled_at"].dt.hour
    df["weekday"] = df["scheduled_at"].dt.weekday
    df["is_video"] = (df["mode"] == "video").astype(int)
    df["fee"] = pd.to_numeric(df["fee"], errors="coerce").fillna(0)
    # patient history: how many past appointments and how many they missed
    df = df.sort_values("scheduled_at")
    df["missed"] = df["status"].isin(["no_show", "cancelled"]).astype(int)
    df["patient_prior"] = df.groupby("patient_id").cumcount()
    df["patient_prior_missed"] = (df.groupby("patient_id")["missed"].cumsum() - df["missed"]).clip(lower=0)
    return df


FEATURES = ["lead_days", "hour", "weekday", "is_video", "fee", "patient_prior", "patient_prior_missed"]
FEATURE_LABELS = {
    "lead_days": "Days booked ahead", "hour": "Time of day", "weekday": "Day of week",
    "is_video": "Video vs in-person", "fee": "Consultation fee",
    "patient_prior": "Patient's past visits", "patient_prior_missed": "Patient's past misses",
}


# ── No-show models ──────────────────────────────────────────────────────────
def noshow_models() -> dict:
    df = _appointment_features()
    if df.empty or len(df) < MIN_ROWS:
        return {"ok": False, "reason": f"Need at least {MIN_ROWS} completed-or-missed appointments to train "
                                       f"(have {0 if df.empty else len(df)}). It improves as the clinic grows."}
    y = df["missed"].to_numpy()
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        return {"ok": False, "reason": "Not enough variety yet — need more of both kept and missed appointments."}

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = df[FEATURES].to_numpy(dtype=float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=1),
        "Neural Network": make_pipeline(StandardScaler(),
                                        MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=600, random_state=42)),
    }
    results, importances = [], []
    for name, m in models.items():
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        try:
            proba = m.predict_proba(Xte)[:, 1]
            auc = float(roc_auc_score(yte, proba))
        except Exception:
            auc = float("nan")
        results.append({"model": name, "accuracy": float(accuracy_score(yte, pred)), "auc": auc})
        if name == "Random Forest":
            importances = sorted(
                [{"feature": FEATURE_LABELS[f], "importance": float(v)} for f, v in zip(FEATURES, m.feature_importances_)],
                key=lambda d: d["importance"], reverse=True)
    best = max(results, key=lambda r: (r["auc"] if not np.isnan(r["auc"]) else r["accuracy"]))
    return {"ok": True, "n": len(df), "base_rate": float(y.mean()), "results": results,
            "importances": importances, "best": best["model"]}


# ── Revenue forecast ────────────────────────────────────────────────────────
def revenue_forecast(days_ahead: int = 14) -> dict:
    rows = db.query("SELECT created_at, total FROM invoices WHERE status='paid'")
    if not rows:
        return {"ok": False, "reason": "No paid invoices yet to forecast from."}
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["created_at"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"])
    daily = df.groupby("date")["total"].sum().asfreq("D", fill_value=0.0)
    if len(daily) < 10:
        return {"ok": False, "reason": f"Need about 10 days of payments to forecast (have {len(daily)})."}

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    t = np.arange(len(daily)).reshape(-1, 1)
    yv = daily.to_numpy(dtype=float)
    future_t = np.arange(len(daily), len(daily) + days_ahead).reshape(-1, 1)
    lin = LinearRegression().fit(t, yv)
    rf = RandomForestRegressor(n_estimators=150, max_depth=5, random_state=42).fit(t, yv)
    lin_pred = np.clip(lin.predict(future_t), 0, None)
    rf_pred = np.clip(rf.predict(future_t), 0, None)
    future_dates = pd.date_range(daily.index[-1] + pd.Timedelta(days=1), periods=days_ahead)
    trend = "up" if lin.coef_[0] > 0 else "down"
    return {"ok": True, "history_dates": [d.strftime("%Y-%m-%d") for d in daily.index],
            "history": [float(v) for v in yv],
            "future_dates": [d.strftime("%Y-%m-%d") for d in future_dates],
            "linear": [float(v) for v in lin_pred], "forest": [float(v) for v in rf_pred],
            "trend": trend, "next_total": float(lin_pred.sum())}


# ── Live risk score for a single upcoming appointment ───────────────────────
def upcoming_risk() -> pd.DataFrame:
    """Rank the next few confirmed appointments by no-show risk, if a model can be trained."""
    info = noshow_models()
    if not info.get("ok"):
        return pd.DataFrame()
    df = _appointment_features()
    y = df["missed"].to_numpy()
    from sklearn.ensemble import RandomForestClassifier

    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=1)
    rf.fit(df[FEATURES].to_numpy(dtype=float), y)

    up = db.query(
        """SELECT a.id, a.patient_id, a.scheduled_at, a.created_at, a.mode, dp.fee, dp.specialty,
                  pu.full_name AS patient, du.full_name AS doctor
           FROM appointments a
           LEFT JOIN doctor_profiles dp ON dp.user_id=a.doctor_id
           LEFT JOIN users pu ON pu.id=a.patient_id
           LEFT JOIN users du ON du.id=a.doctor_id
           WHERE a.status='confirmed' AND a.scheduled_at >= ? ORDER BY a.scheduled_at LIMIT 40""",
        (now().replace(tzinfo=None).isoformat(" "),))
    if not up:
        return pd.DataFrame()
    u = pd.DataFrame(up)
    u["scheduled_at"] = pd.to_datetime(u["scheduled_at"], errors="coerce")
    u["created_at"] = pd.to_datetime(u["created_at"], errors="coerce")
    u["lead_days"] = ((u["scheduled_at"] - u["created_at"]).dt.total_seconds().fillna(0) / 86400).clip(0, 120)
    u["hour"] = u["scheduled_at"].dt.hour
    u["weekday"] = u["scheduled_at"].dt.weekday
    u["is_video"] = (u["mode"] == "video").astype(int)
    u["fee"] = pd.to_numeric(u["fee"], errors="coerce").fillna(0)
    hist = df.groupby("patient_id").agg(patient_prior=("missed", "size"),
                                        patient_prior_missed=("missed", "sum")).reset_index()
    u = u.merge(hist, on="patient_id", how="left").fillna({"patient_prior": 0, "patient_prior_missed": 0})
    u["risk"] = rf.predict_proba(u[FEATURES].to_numpy(dtype=float))[:, 1]
    return u[["scheduled_at", "patient", "doctor", "risk"]].sort_values("risk", ascending=False)
