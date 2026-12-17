"""Lightweight web UI server for Facial Feature Analysis & Age Prediction.

Serves a static frontend from `ui/` and provides JSON API endpoints for:
- Project summary metrics and CSV benchmark tables from `data/processed/`
- Saved matplotlib visualization discovery from `visualizations/`
- Sample test records from `X_test.csv` / `y_test.csv`
- Live YuNet facial landmark extraction + geometric & full-model age/life-stage inference
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import threading
import warnings
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "processed"
VIZ_DIR = ROOT_DIR / "visualizations"
UI_DIR = ROOT_DIR / "ui"
YUNET_MODEL_PATH = ROOT_DIR / "models" / "face_detection_yunet_2023mar.onnx"

CONTINUOUS_COLS = [
    "eye_distance",
    "mouth_width",
    "face_width",
    "face_height",
    "face_aspect_ratio",
    "eye_to_face_ratio",
    "mouth_to_face_ratio",
]
ALL_DUMMY_COLS = [
    "gender_0",
    "gender_1",
    "race_0",
    "race_1",
    "race_2",
    "race_3",
    "race_4",
]
MLR_DUMMY_COLS = ["gender_1", "race_1", "race_2", "race_3", "race_4"]

AGE_BINS = [0, 12, 19, 39, 59, 200]
LIFE_STAGE_LABELS = ["0-12", "13-19", "20-39", "40-59", "60+"]

GENDER_LABELS = {0: "Male (0)", 1: "Female (1)"}
RACE_LABELS = {
    0: "White (Race_0)",
    1: "Black (Race_1)",
    2: "Asian (Race_2)",
    3: "Indian (Race_3)",
    4: "Others (Race_4)",
}

VIZ_CATALOG_META = {
    "01_age_distribution.png": ("CE1 · EDA", "Age Distribution"),
    "02_gender_distribution.png": ("CE1 · EDA", "Gender Distribution"),
    "03_race_distribution.png": ("CE1 · EDA", "Race Distribution"),
    "04_age_vs_features_scatter.png": ("CE1 · EDA", "Age vs. Top Geometric Features"),
    "05_feature_distributions.png": ("CE1 · EDA", "Feature Distributions & Skewness"),
    "06_simple_regression_fit.png": ("CE2 · Regression", "Simple Linear Regression Fit"),
    "07_actual_vs_predicted_linear.png": ("CE2 · Regression", "Actual vs. Predicted (Linear)"),
    "08_polynomial_single_feature_curves.png": ("CE2 · Polynomial", "Single-Feature Polynomial Curves"),
    "09_polynomial_degree_sweep.png": ("CE2 · Polynomial", "Polynomial Degree Sweep"),
    "10_actual_vs_predicted_polynomial.png": ("CE2 · Polynomial", "Actual vs. Predicted (Polynomial)"),
    "11_residual_analysis.png": ("CE2 · Evaluation", "Residual Analysis"),
    "12_error_by_age_group.png": ("CE2 · Evaluation", "Error by Age Group"),
    "13_cross_validation_comparison.png": ("CE2 · Evaluation", "5-Fold Cross-Validation Comparison"),
    "14_learning_curves.png": ("CE2 · Bias-Variance", "Learning Curves"),
    "15_complexity_curve.png": ("CE2 · Bias-Variance", "Model Complexity Curve"),
    "16_bias_variance_decomposition.png": ("CE2 · Bias-Variance", "Bias-Variance Decomposition"),
    "17_class_distribution.png": ("CE2 · Classification", "Life-Stage Class Distribution"),
    "18_confusion_matrix_best.png": ("CE2 · Classification", "Best Classifier Confusion Matrix"),
    "19_classification_comparison.png": ("CE2 · Classification", "Classification Benchmark Comparison"),
    "20_rf_feature_importance.png": ("CE2 · Classification", "Random Forest Feature Importance"),
    "21_pca_scree.png": ("CE2 · Clustering & PCA", "PCA Scree Plot"),
    "22_pca_projection.png": ("CE2 · Clustering & PCA", "PCA 2D Projection"),
    "23_kmeans_selection.png": ("CE2 · Clustering & PCA", "K-Means k Selection"),
    "24_kmeans_silhouette.png": ("CE2 · Clustering & PCA", "K-Means Silhouette Analysis"),
    "25_dendrogram.png": ("CE2 · Clustering & PCA", "Hierarchical Clustering Dendrogram"),
    "26_dbscan_kdistance.png": ("CE2 · Clustering & PCA", "DBSCAN k-Distance Graph"),
    "27_clustering_comparison.png": ("CE2 · Clustering & PCA", "Clustering Methods Comparison"),
    "28_subgroup_mae.png": ("CE2 · Fairness", "Subgroup MAE with 95% Bootstrap CI"),
    "29_subgroup_signed_error.png": ("CE2 · Fairness", "Subgroup Mean Signed Error"),
    "30_subgroup_full_vs_geometry_only.png": ("CE2 · Fairness", "Full Model vs. Geometry-Only Ablation"),
    "31_ce2_headline_results.png": ("CE2 · Summary", "CE2 Headline Results"),
}


class ModelBundle:
    """Holds fitted models matching the CE2 notebook pipelines and cached CSV summaries."""

    def __init__(self) -> None:
        self._yunet_lock = threading.Lock()
        self.yunet = self._init_yunet()

        self.X_train = pd.read_csv(DATA_DIR / "X_train.csv")
        self.X_test = pd.read_csv(DATA_DIR / "X_test.csv")
        self.y_train = pd.read_csv(DATA_DIR / "y_train.csv")["age"]
        self.y_test = pd.read_csv(DATA_DIR / "y_test.csv")["age"]

        self.scaler = StandardScaler().fit(self.X_train[CONTINUOUS_COLS])

        # Full models (Demographics + Geometry, dropping gender_0 & race_0 as in notebooks 13-14)
        self.full_mlr = self._fit_linear_regression(self.X_train, MLR_DUMMY_COLS)
        self.full_poly2 = self._fit_poly2_regression(self.X_train, MLR_DUMMY_COLS)

        # Geometry-only models (no protected demographic inputs)
        self.geom_mlr = self._fit_linear_regression(self.X_train, [])
        self.geom_poly2 = self._fit_poly2_regression(self.X_train, [])

        # Life-stage classifiers (Notebook 17)
        y_train_c = pd.cut(self.y_train, bins=AGE_BINS, labels=False).astype(int)
        self.full_svm_clf = self._fit_classifier(
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42),
            ALL_DUMMY_COLS,
            y_train_c,
        )
        self.full_rf_clf = self._fit_classifier(
            RandomForestClassifier(n_estimators=200, random_state=42),
            ALL_DUMMY_COLS,
            y_train_c,
        )
        self.geom_svm_clf = self._fit_classifier(
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42),
            [],
            y_train_c,
        )
        self.geom_rf_clf = self._fit_classifier(
            RandomForestClassifier(n_estimators=200, random_state=42),
            [],
            y_train_c,
        )

        self.feature_stats = self._compute_feature_stats()
        self.dashboard_data = self._load_dashboard_data()

    def _init_yunet(self) -> Any:
        if not YUNET_MODEL_PATH.exists():
            raise FileNotFoundError(f"Missing YuNet model weights at {YUNET_MODEL_PATH}")
        return cv2.FaceDetectorYN.create(
            model=str(YUNET_MODEL_PATH),
            config="",
            input_size=(200, 200),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
        )

    def _fit_linear_regression(self, X_df: pd.DataFrame, dummy_cols: list[str]) -> Pipeline:
        prep = ColumnTransformer(
            [
                ("scale", StandardScaler(), CONTINUOUS_COLS),
                ("dummies", "passthrough", dummy_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("reg", LinearRegression())])
        pipe.fit(X_df, self.y_train)
        return pipe

    def _fit_poly2_regression(self, X_df: pd.DataFrame, dummy_cols: list[str]) -> Pipeline:
        prep = ColumnTransformer(
            [
                (
                    "poly",
                    Pipeline(
                        [
                            ("scale", StandardScaler()),
                            ("poly2", PolynomialFeatures(degree=2, include_bias=False)),
                        ]
                    ),
                    CONTINUOUS_COLS,
                ),
                ("dummies", "passthrough", dummy_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("reg", LinearRegression())])
        pipe.fit(X_df, self.y_train)
        return pipe

    def _fit_classifier(self, estimator: Any, dummy_cols: list[str], y_train_c: pd.Series) -> Pipeline:
        prep = ColumnTransformer(
            [
                ("scale", StandardScaler(), CONTINUOUS_COLS),
                ("dummies", "passthrough", dummy_cols),
            ]
        )
        pipe = Pipeline([("prep", prep), ("clf", estimator)])
        pipe.fit(self.X_train, y_train_c)
        return pipe

    def _compute_feature_stats(self) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {}
        for col in CONTINUOUS_COLS:
            s = self.X_train[col]
            stats[col] = {
                "mean": float(s.mean()),
                "std": float(s.std()),
                "min": float(s.quantile(0.01)),
                "max": float(s.quantile(0.99)),
                "median": float(s.median()),
            }
        return stats

    def _read_csv_records(self, filename: str) -> list[dict[str, Any]]:
        path = DATA_DIR / filename
        if not path.exists():
            return []
        df = pd.read_csv(path)
        return json.loads(df.to_json(orient="records"))

    def _load_dashboard_data(self) -> dict[str, Any]:
        visualizations = []
        if VIZ_DIR.exists():
            for path in sorted(VIZ_DIR.glob("*.png")):
                section, title = VIZ_CATALOG_META.get(
                    path.name,
                    ("Visualization", path.stem.replace("_", " ").title()),
                )
                visualizations.append(
                    {
                        "filename": path.name,
                        "section": section,
                        "title": title,
                        "url": f"/visualizations/{path.name}",
                    }
                )

        sample_rows = []
        # Deterministic diverse sample rows from X_test/y_test across age groups
        test_df = self.X_test.copy()
        test_df["actual_age"] = self.y_test.values
        test_df["test_index"] = test_df.index
        for bin_idx, label in enumerate(LIFE_STAGE_LABELS):
            mask = pd.cut(test_df["actual_age"], bins=AGE_BINS, labels=False) == bin_idx
            subset = test_df[mask]
            if not subset.empty:
                row = subset.iloc[0]
                gender = 1 if int(row["gender_1"]) == 1 else 0
                race = next((r for r in range(5) if int(row[f"race_{r}"]) == 1), 0)
                sample_rows.append(
                    {
                        "label": f"Test #{int(row['test_index'])} · Actual {int(row['actual_age'])} yrs ({label})",
                        "actual_age": int(row["actual_age"]),
                        "life_stage": label,
                        "gender": gender,
                        "race": race,
                        "measurements": {col: round(float(row[col]), 4) for col in CONTINUOUS_COLS},
                    }
                )

        return {
            "overview": {
                "raw_images": 23708,
                "cleaned_rows": 23707,
                "extracted_sample": 3000,
                "final_rows": len(self.X_train) + len(self.X_test),
                "train_rows": len(self.X_train),
                "test_rows": len(self.X_test),
                "features_count": self.X_train.shape[1],
                "best_regression_model": "Multiple Linear Regression (1-SE selection)",
                "best_test_mae": 14.72,
                "best_test_r2": 0.1719,
                "poly2_test_mae": 14.65,
                "poly2_test_r2": 0.1785,
                "best_classifier_macro_f1": "SVM (RBF, balanced) · F1_macro = 0.3486",
                "best_classifier_acc": "Random Forest · Acc = 52.5%",
            },
            "regression_models": self._read_csv_records("ce2_model_results.csv"),
            "cv_results": self._read_csv_records("ce2_cv_results.csv"),
            "ablation": self._read_csv_records("ce2_ablation_results.csv"),
            "bias_variance": self._read_csv_records("ce2_bias_variance_results.csv"),
            "classification": self._read_csv_records("ce2_classification_results.csv"),
            "clustering": self._read_csv_records("ce2_clustering_results.csv"),
            "subgroup_fairness": self._read_csv_records("ce2_subgroup_results.csv"),
            "visualizations": visualizations,
            "feature_stats": self.feature_stats,
            "sample_records": sample_rows,
        }

    def extract_from_image_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image. Please upload a valid JPG, PNG, or WebP file.")

        img_h, img_w, _ = img.shape
        with self._yunet_lock:
            self.yunet.setInputSize((img_w, img_h))
            _, faces = self.yunet.detect(img)

        if faces is None or len(faces) == 0:
            return {"detected": False, "image_size": [img_w, img_h], "faces_count": 0}

        # Pick highest-confidence face (faces are already ordered, or sort by score at index 14)
        best_idx = int(np.argmax(faces[:, 14]))
        face = faces[best_idx]
        x, y, w, h = [float(v) for v in face[0:4]]
        re_px = (float(face[4]), float(face[5]))
        le_px = (float(face[6]), float(face[7]))
        nose_px = (float(face[8]), float(face[9]))
        rm_px = (float(face[10]), float(face[11]))
        lm_px = (float(face[12]), float(face[13]))
        confidence = float(face[14])

        eye_distance = float(np.hypot(le_px[0] - re_px[0], le_px[1] - re_px[1]))
        mouth_width = float(np.hypot(lm_px[0] - rm_px[0], lm_px[1] - rm_px[1]))
        face_width = max(w, 1e-6)
        face_height = max(h, 1e-6)

        measurements = {
            "eye_distance": eye_distance,
            "mouth_width": mouth_width,
            "face_width": face_width,
            "face_height": face_height,
            "face_aspect_ratio": face_height / face_width,
            "eye_to_face_ratio": eye_distance / face_width,
            "mouth_to_face_ratio": mouth_width / face_width,
        }

        annotated = self._draw_landmark_overlay(
            img,
            bbox=(x, y, w, h),
            re_px=re_px,
            le_px=le_px,
            nose_px=nose_px,
            rm_px=rm_px,
            lm_px=lm_px,
        )
        ok, buf = cv2.imencode(".png", annotated)
        if not ok:
            raise RuntimeError("Failed to encode annotated preview image.")
        annotated_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        return {
            "detected": True,
            "faces_count": int(len(faces)),
            "confidence": round(confidence, 4),
            "image_size": [img_w, img_h],
            "measurements": {k: round(v, 4) for k, v in measurements.items()},
            "annotated_image": f"data:image/png;base64,{annotated_b64}",
        }

    def _draw_landmark_overlay(
        self,
        img: np.ndarray,
        bbox: tuple[float, float, float, float],
        re_px: tuple[float, float],
        le_px: tuple[float, float],
        nose_px: tuple[float, float],
        rm_px: tuple[float, float],
        lm_px: tuple[float, float],
    ) -> np.ndarray:
        canvas = img.copy()
        img_h, img_w = canvas.shape[:2]
        scale = max(min(img_w, img_h) / 360.0, 0.75)
        line_w = max(int(round(2 * scale)), 2)
        dot_r = max(int(round(4.5 * scale)), 4)

        x, y, w, h = [int(round(v)) for v in bbox]
        # Bounding box (teal)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (180, 145, 20), line_w)

        # Eye distance line (amber) & mouth width line (coral)
        p_re = (int(round(re_px[0])), int(round(re_px[1])))
        p_le = (int(round(le_px[0])), int(round(le_px[1])))
        p_nose = (int(round(nose_px[0])), int(round(nose_px[1])))
        p_rm = (int(round(rm_px[0])), int(round(rm_px[1])))
        p_lm = (int(round(lm_px[0])), int(round(lm_px[1])))

        cv2.line(canvas, p_re, p_le, (40, 190, 255), line_w)
        cv2.line(canvas, p_rm, p_lm, (110, 115, 255), line_w)

        for pt, color in [
            (p_re, (40, 190, 255)),
            (p_le, (40, 190, 255)),
            (p_nose, (120, 230, 120)),
            (p_rm, (110, 115, 255)),
            (p_lm, (110, 115, 255)),
        ]:
            cv2.circle(canvas, pt, dot_r + 2, (20, 24, 30), -1)
            cv2.circle(canvas, pt, dot_r, color, -1)

        return canvas

    def predict(
        self,
        measurements: dict[str, float],
        gender: int | None = None,
        race: int | None = None,
    ) -> dict[str, Any]:
        # Recompute ratios if raw measurements provided cleanly, preserving exact ratios if positive
        eye_dist = float(measurements["eye_distance"])
        mouth_w = float(measurements["mouth_width"])
        face_w = max(float(measurements["face_width"]), 1e-6)
        face_h = max(float(measurements["face_height"]), 1e-6)
        face_aspect = float(measurements.get("face_aspect_ratio", face_h / face_w))
        eye_ratio = float(measurements.get("eye_to_face_ratio", eye_dist / face_w))
        mouth_ratio = float(measurements.get("mouth_to_face_ratio", mouth_w / face_w))

        row: dict[str, float] = {
            "gender_0": 1.0 if gender == 0 else 0.0,
            "gender_1": 1.0 if gender == 1 else 0.0,
            "race_0": 1.0 if race == 0 else 0.0,
            "race_1": 1.0 if race == 1 else 0.0,
            "race_2": 1.0 if race == 2 else 0.0,
            "race_3": 1.0 if race == 3 else 0.0,
            "race_4": 1.0 if race == 4 else 0.0,
            "eye_distance": eye_dist,
            "mouth_width": mouth_w,
            "face_width": face_w,
            "face_height": face_h,
            "face_aspect_ratio": face_aspect,
            "eye_to_face_ratio": eye_ratio,
            "mouth_to_face_ratio": mouth_ratio,
        }
        X_input = pd.DataFrame([row], columns=self.X_train.columns)

        geom_mlr_age = float(np.clip(self.geom_mlr.predict(X_input)[0], 1.0, 116.0))
        geom_poly2_age = float(np.clip(self.geom_poly2.predict(X_input)[0], 1.0, 116.0))
        geom_svm_probs = self.geom_svm_clf.predict_proba(X_input)[0]
        geom_svm_idx = int(np.argmax(geom_svm_probs))

        result: dict[str, Any] = {
            "computed_ratios": {
                "face_aspect_ratio": round(face_aspect, 4),
                "eye_to_face_ratio": round(eye_ratio, 4),
                "mouth_to_face_ratio": round(mouth_ratio, 4),
            },
            "geometry_only": {
                "mlr_age": round(geom_mlr_age, 1),
                "poly2_age": round(geom_poly2_age, 1),
                "mae_uncertainty": 15.53,
                "r2_test": 0.1152,
                "life_stage_svm": LIFE_STAGE_LABELS[geom_svm_idx],
                "life_stage_probs": [
                    {"stage": LIFE_STAGE_LABELS[i], "prob": round(float(p), 4)}
                    for i, p in enumerate(geom_svm_probs)
                ],
            },
            "full_model": None,
        }

        if gender is not None and race is not None:
            full_mlr_age = float(np.clip(self.full_mlr.predict(X_input)[0], 1.0, 116.0))
            full_poly2_age = float(np.clip(self.full_poly2.predict(X_input)[0], 1.0, 116.0))
            full_svm_probs = self.full_svm_clf.predict_proba(X_input)[0]
            full_rf_probs = self.full_rf_clf.predict_proba(X_input)[0]
            full_svm_idx = int(np.argmax(full_svm_probs))
            full_rf_idx = int(np.argmax(full_rf_probs))
            result["full_model"] = {
                "mlr_age": round(full_mlr_age, 1),
                "poly2_age": round(full_poly2_age, 1),
                "mae_uncertainty": 14.72,
                "r2_test": 0.1719,
                "life_stage_svm": LIFE_STAGE_LABELS[full_svm_idx],
                "life_stage_rf": LIFE_STAGE_LABELS[full_rf_idx],
                "life_stage_probs": [
                    {"stage": LIFE_STAGE_LABELS[i], "prob": round(float(p), 4)}
                    for i, p in enumerate(full_svm_probs)
                ],
                "demographics_used": {
                    "gender": GENDER_LABELS.get(gender, str(gender)),
                    "race": RACE_LABELS.get(race, str(race)),
                },
            }

        return result


BUNDLE: ModelBundle | None = None


class DashboardHandler(BaseHTTPRequestHandler):
    """Serves UI assets, visualizations, and inference JSON APIs."""

    server_version = "AIMLProjectUI/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep terminal logs concise
        pass

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        assert BUNDLE is not None
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self._send_json({"status": "ok"})
            return

        if path == "/api/dashboard":
            self._send_json(BUNDLE.dashboard_data)
            return

        if path.startswith("/visualizations/"):
            rel = unquote(path[len("/visualizations/") :])
            target = (VIZ_DIR / rel).resolve()
            if target.parent != VIZ_DIR.resolve():
                self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
                return
            self._send_file(target)
            return

        if path == "/" or path == "/index.html":
            self._send_file(UI_DIR / "index.html")
            return

        # Serve static files under ui/
        rel = unquote(path.lstrip("/"))
        target = (UI_DIR / rel).resolve()
        if UI_DIR.resolve() in target.parents:
            self._send_file(target)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        assert BUNDLE is not None
        parsed = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
            return

        if length <= 0 or length > 15 * 1024 * 1024:
            self._send_json({"error": "Request body missing or exceeds 15 MB limit."}, HTTPStatus.BAD_REQUEST)
            return

        body = self.rfile.read(length)
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "Invalid JSON payload."}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/predict-image":
            image_b64 = data.get("image_base64", "")
            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            if not image_b64:
                self._send_json({"error": "No image provided."}, HTTPStatus.BAD_REQUEST)
                return
            try:
                raw_bytes = base64.b64decode(image_b64)
                extracted = BUNDLE.extract_from_image_bytes(raw_bytes)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if not extracted["detected"]:
                self._send_json(extracted, HTTPStatus.OK)
                return

            gender = data.get("gender")
            race = data.get("race")
            gender_int = int(gender) if gender not in (None, "", "none") else None
            race_int = int(race) if race not in (None, "", "none") else None
            preds = BUNDLE.predict(extracted["measurements"], gender=gender_int, race=race_int)
            extracted["prediction"] = preds
            self._send_json(extracted, HTTPStatus.OK)
            return

        if parsed.path == "/api/predict-features":
            measurements = data.get("measurements")
            if not isinstance(measurements, dict):
                self._send_json({"error": "Missing measurements object."}, HTTPStatus.BAD_REQUEST)
                return
            try:
                gender = data.get("gender")
                race = data.get("race")
                gender_int = int(gender) if gender not in (None, "", "none") else None
                race_int = int(race) if race not in (None, "", "none") else None
                preds = BUNDLE.predict(measurements, gender=gender_int, race=race_int)
                self._send_json({"prediction": preds}, HTTPStatus.OK)
            except (KeyError, TypeError, ValueError) as exc:
                self._send_json({"error": f"Invalid feature values: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)


def main() -> None:
    global BUNDLE
    port = int(os.environ.get("PORT", "8501"))
    host = os.environ.get("HOST", "127.0.0.1")

    print("Loading datasets, YuNet weights, and fitting CE2 models...")
    BUNDLE = ModelBundle()
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"AIML Project UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
