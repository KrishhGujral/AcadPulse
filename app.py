"""
AcadPulse — student-facing pass likelihood predictor (Flask).

Serves a form matching the Kaggle Students Grading Dataset features and
shows predicted end-term pass probability (Final_Score ≥ threshold).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
PASS_THRESHOLD = 60.0

DATA_CANDIDATES = [
    Path("data/Students Performance Dataset.csv"),
    Path("data/Students_Grading_Dataset_Biased.csv"),
    Path("Students Performance Dataset.csv"),
    Path("Students_Grading_Dataset_Biased.csv"),
]

# Indian UG programs shown in the UI → canonical "Department" in the Kaggle CSV (model training space).
INDIAN_DEPARTMENT_MAP: dict[str, str] = {
    "BBA": "Business",
    "B.Com": "Business",
    "BCA": "CS",
    "CSE": "CS",
    "B.Tech (branches other than CSE)": "Engineering",
    "Fashion Designing": "Engineering",
    "Pharmacy (B.Pharm / D.Pharm)": "Engineering",
    "B.Sc (Science stream)": "Mathematics",
    "Mathematics (Honours)": "Mathematics",
}
DEPARTMENT_OPTIONS_UI: list[str] = list(INDIAN_DEPARTMENT_MAP.keys())

CAT_FORM_KEYS = [
    ("gender", "Gender"),
    ("department", "Department"),
    ("extracurricular", "Extracurricular_Activities"),
    ("internet", "Internet_Access_at_Home"),
    ("parent_education", "Parent_Education_Level"),
    ("family_income", "Family_Income_Level"),
]

NUM_FORM_KEYS = [
    ("age", "Age"),
    ("attendance_pct", "Attendance (%)"),
    ("midterm", "Midterm_Score"),
    ("assignments", "Assignments_Avg"),
    ("quizzes", "Quizzes_Avg"),
    ("participation", "Participation_Score"),
    ("projects", "Projects_Score"),
    ("study_hours", "Study_Hours_per_Week"),
    ("stress", "Stress_Level (1-10)"),
    ("sleep", "Sleep_Hours_per_Night"),
]

# Early academic signals used only for a descriptive "vs training cohort" percentile (not the classifier).
ACADEMIC_TRACKING_COLS = [
    "Midterm_Score",
    "Assignments_Avg",
    "Quizzes_Avg",
    "Participation_Score",
    "Projects_Score",
    "Attendance (%)",
]


@dataclass
class ModelBundle:
    pipeline: Pipeline
    feature_columns: list[str]
    choices: dict[str, list[str]]
    ranges: dict[str, tuple[float, float]]
    defaults: dict[str, Any]
    # K-Means risk groups (continuous features only; labels from training pass rates)
    num_cols_cluster: list[str]
    risk_imputer: SimpleImputer
    risk_scaler: StandardScaler
    risk_kmeans: KMeans
    cluster_to_risk: dict[int, str]
    numeric_medians: dict[str, float]
    academic_cols: list[str]
    academic_composite_train: np.ndarray


_bundle: ModelBundle | None = None


def find_data_path() -> Path:
    for p in DATA_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Add 'Students Performance Dataset.csv' from Kaggle under ./data/ "
        "(see DATA_CANDIDATES in app.py)."
    )


def _make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ]
    )


def train_bundle() -> ModelBundle:
    path = find_data_path()
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if "Final_Score" not in df.columns:
        raise KeyError("Expected 'Final_Score' in dataset.")

    y = (df["Final_Score"] >= PASS_THRESHOLD).astype(int)
    id_like = {"Student_ID", "First_Name", "Last_Name", "Email"}
    leakage = {"Final_Score", "Total_Score", "Grade"}
    drop_cols = [c for c in id_like.union(leakage) if c in df.columns]
    X = df.drop(columns=drop_cols)

    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    choices: dict[str, list[str]] = {}
    for c in cat_cols:
        choices[c] = sorted(x for x in X[c].dropna().unique().tolist())

    ranges: dict[str, tuple[float, float]] = {}
    for c in num_cols:
        s = pd.to_numeric(X[c], errors="coerce")
        ranges[c] = (float(s.min()), float(s.max()))

    defaults: dict[str, Any] = {}
    med = X.median(numeric_only=True)
    for form_key, col in NUM_FORM_KEYS:
        if col in med.index:
            v = med[col]
            defaults[form_key] = int(round(v)) if col == "Stress_Level (1-10)" or col == "Age" else float(round(v, 2))
    for form_key, col in CAT_FORM_KEYS:
        if col == "Department":
            defaults[form_key] = DEPARTMENT_OPTIONS_UI[0]
        elif col in X.columns and choices.get(col):
            defaults[form_key] = choices[col][0]

    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pipe = Pipeline(
        steps=[
            ("prep", _make_preprocessor(num_cols, cat_cols)),
            ("clf", clf),
        ]
    )
    pipe.fit(X, y)

    X_num = X[num_cols].copy()
    for c in X_num.columns:
        X_num[c] = pd.to_numeric(X_num[c], errors="coerce")
    numeric_medians = {c: float(X_num[c].median()) for c in num_cols}

    academic_cols = [c for c in ACADEMIC_TRACKING_COLS if c in X.columns]
    X_acad = X[academic_cols].apply(pd.to_numeric, errors="coerce")
    academic_composite_train = X_acad.mean(axis=1, skipna=True).to_numpy(dtype=float)

    risk_imputer = SimpleImputer(strategy="median")
    risk_scaler = StandardScaler()
    X_num_imp = risk_imputer.fit_transform(X_num)
    X_scaled = risk_scaler.fit_transform(X_num_imp)

    k_risk = 3
    risk_kmeans = KMeans(n_clusters=k_risk, random_state=RANDOM_STATE, n_init="auto")
    train_cluster = risk_kmeans.fit_predict(X_scaled)
    risk_stats = (
        pd.DataFrame({"cluster": train_cluster, "pass": y.to_numpy()})
        .groupby("cluster")["pass"]
        .mean()
        .sort_values(ascending=True)
    )
    ordered = [int(i) for i in risk_stats.index]
    cluster_to_risk = {
        ordered[0]: "high-risk",
        ordered[1]: "medium-risk",
        ordered[2]: "low-risk",
    }

    return ModelBundle(
        pipeline=pipe,
        feature_columns=list(X.columns),
        choices=choices,
        ranges=ranges,
        defaults=defaults,
        num_cols_cluster=list(num_cols),
        risk_imputer=risk_imputer,
        risk_scaler=risk_scaler,
        risk_kmeans=risk_kmeans,
        cluster_to_risk=cluster_to_risk,
        numeric_medians=numeric_medians,
        academic_cols=academic_cols,
        academic_composite_train=academic_composite_train,
    )


def get_bundle() -> ModelBundle:
    global _bundle
    if _bundle is None:
        _bundle = train_bundle()
    return _bundle


def parse_form(form: Any) -> dict[str, Any]:
    """Build one dataset row from posted form (snake_case keys)."""
    row: dict[str, Any] = {}
    for form_key, col in CAT_FORM_KEYS:
        if col == "Department":
            continue
        val = (form.get(form_key) or "").strip()
        if not val:
            raise ValueError(f"Please select {form_key.replace('_', ' ')}.")
        row[col] = val

    dept_label = (form.get("department") or "").strip()
    if dept_label not in INDIAN_DEPARTMENT_MAP:
        raise ValueError("Please select your program / branch.")
    row["Department"] = INDIAN_DEPARTMENT_MAP[dept_label]

    try:
        for form_key, col in NUM_FORM_KEYS:
            raw = form.get(form_key, "").strip()
            if raw == "":
                raise ValueError("All numeric fields are required.")
            if col in ("Age", "Stress_Level (1-10)"):
                row[col] = int(float(raw))
            else:
                row[col] = float(raw)
    except ValueError as e:
        if "Please" in str(e):
            raise
        raise ValueError("Enter valid numbers for all score and hours fields.") from e

    b = get_bundle()
    for col in b.feature_columns:
        if col not in row:
            continue
        if col in b.ranges:
            lo, hi = b.ranges[col]
            if isinstance(row[col], (int, float)):
                v = float(row[col])
                row[col] = type(row[col])(max(lo, min(hi, v)))

    return row


def row_to_feature_frame(bundle: ModelBundle, row: dict[str, Any]) -> pd.DataFrame:
    """One prediction row aligned to training columns (no silent NaNs from missing keys)."""
    missing = [c for c in bundle.feature_columns if c not in row]
    if missing:
        raise ValueError("Internal error: incomplete feature row: " + ", ".join(missing))
    aligned = {c: row[c] for c in bundle.feature_columns}
    return pd.DataFrame([aligned], columns=bundle.feature_columns)


def academic_profile_strength_pct(bundle: ModelBundle, row: dict[str, Any]) -> float:
    """Share of training students at or below this row's mean of core early academic fields (0–100)."""
    if not bundle.academic_cols:
        return float("nan")
    vals = []
    for c in bundle.academic_cols:
        v = row.get(c)
        if v is None:
            continue
        vals.append(float(v))
    if not vals:
        return float("nan")
    user_mean = float(np.mean(vals))
    t = bundle.academic_composite_train
    t = t[np.isfinite(t)]
    if t.size == 0:
        return float("nan")
    return float(100.0 * np.mean(t <= user_mean))


def predict_risk_group(bundle: ModelBundle, row: dict[str, Any]) -> str:
    x_row = pd.DataFrame([{c: row[c] for c in bundle.num_cols_cluster}])[bundle.num_cols_cluster]
    x_imp = bundle.risk_imputer.transform(x_row)
    x_sc = bundle.risk_scaler.transform(x_imp)
    cid = int(bundle.risk_kmeans.predict(x_sc)[0])
    return bundle.cluster_to_risk[cid]


def build_recommendations(
    row: dict[str, Any],
    bundle: ModelBundle,
    risk_group: str,
    pass_prob: float,
) -> list[str]:
    """Dataset-grounded tips: compare inputs to training medians + risk / probability."""
    med = bundle.numeric_medians
    tips: list[str] = []

    def add(msg: str) -> None:
        if msg not in tips:
            tips.append(msg)

    if risk_group == "high-risk":
        add(
            "Your continuous scores cluster with students who historically had lower pass rates — "
            "use this as an early nudge to tighten habits, not as a final judgment."
        )
    elif risk_group == "low-risk":
        add("Your profile is in the stronger cluster on continuous metrics — keep attendance and assessment prep steady.")

    if pass_prob < 40:
        add("Predicted pass chance is low — consider speaking with a faculty mentor or academic cell this term.")
    elif pass_prob < 55:
        add("You are near the decision boundary — small gains in attendance and internals can matter.")

    if row.get("Attendance (%)", 100) < med.get("Attendance (%)", 75) * 0.95:
        add("Raise class attendance where you can; it is one of the strongest levers in the data.")

    if row.get("Midterm_Score", 100) < med.get("Midterm_Score", 70) * 0.95:
        add("ST marks look below the typical profile — add structured revision and clarify doubts early.")

    if row.get("Assignments_Avg", 100) < med.get("Assignments_Avg", 75) * 0.95:
        add("Project evaluation averages are on the low side — start submissions earlier and use rubrics/checklists.")

    if row.get("Quizzes_Avg", 100) < med.get("Quizzes_Avg", 75) * 0.95:
        add("FA / quiz averages trail peers — short weekly tests on weak topics can help.")

    if row.get("Projects_Score", 100) < med.get("Projects_Score", 75) * 0.95:
        add("Lab / project scores are soft — reserve focused blocks for practicals and demos.")

    if row.get("Study_Hours_per_Week", 99) < med.get("Study_Hours_per_Week", 18) * 0.9:
        add("Study hours are below the dataset median — try a fixed weekly timetable, even in smaller slots.")

    if row.get("Sleep_Hours_per_Night", 99) < med.get("Sleep_Hours_per_Night", 6.5) * 0.95:
        add("Sleep is on the low side — protecting rest usually supports focus and internals.")

    stress = row.get("Stress_Level (1-10)", 5)
    if isinstance(stress, (int, float)) and stress >= 7:
        add("Stress is high — balance workload with breaks; use campus wellness or peer support if needed.")

    if not tips:
        add("Keep your current balance; re-check after the next internals if anything slips.")

    return tips[:8]


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "acadpulse-dev-change-for-production"

    @app.route("/", methods=["GET", "POST"])
    def index():
        bundle = get_bundle()
        result = None
        error = None
        filled = request.form if request.method == "POST" else None

        if request.method == "POST":
            try:
                row = parse_form(request.form)
                X_one = row_to_feature_frame(bundle, row)
                proba = float(bundle.pipeline.predict_proba(X_one)[0][1])
                pred_pass = int(proba >= 0.5)
                risk_group = predict_risk_group(bundle, row)
                strength = academic_profile_strength_pct(bundle, row)
                recommendations = build_recommendations(row, bundle, risk_group, proba * 100)
                result = {
                    "pass_prob": round(proba * 100, 1),
                    "pred_pass": pred_pass,
                    "threshold": PASS_THRESHOLD,
                    "risk_group": risk_group,
                    "profile_strength_pct": round(strength, 1)
                    if np.isfinite(strength)
                    else None,
                    "recommendations": recommendations,
                }
            except FileNotFoundError as e:
                error = str(e)
            except ValueError as e:
                error = str(e)
            except Exception:
                error = "Something went wrong. Check your inputs and try again."

        return render_template(
            "index.html",
            result=result,
            error=error,
            filled=filled,
            choices=bundle.choices,
            defaults=bundle.defaults,
            ranges=bundle.ranges,
            department_options=DEPARTMENT_OPTIONS_UI,
            pass_threshold=PASS_THRESHOLD,
            data_file=str(find_data_path().name),
        )

    @app.route("/health")
    def health():
        try:
            find_data_path()
            return {"ok": True}, 200
        except FileNotFoundError:
            return {"ok": False, "error": "dataset missing"}, 503

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
