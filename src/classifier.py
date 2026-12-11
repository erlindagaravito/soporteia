"""Clasificador de tickets (categoría y prioridad) con TF-IDF + Regresión Logística."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from src import config
from src.text_processing import preprocesar_ticket

logger = logging.getLogger(__name__)

TARGETS = ("categoria", "prioridad")


def construir_pipeline() -> Pipeline:
    """TF-IDF de palabras (1-2 gramas) + TF-IDF de caracteres (3-5) -> Regresión Logística."""
    features = FeatureUnion([
        ("palabras", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), preprocessor=preprocesar_ticket,
            sublinear_tf=True, min_df=2,
        )),
        ("caracteres", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), preprocessor=preprocesar_ticket,
            sublinear_tf=True, min_df=2,
        )),
    ])
    modelo = LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced")
    return Pipeline([("features", features), ("modelo", modelo)])


def entrenar(df: pd.DataFrame) -> tuple[dict[str, Pipeline], dict[str, Any]]:
    """Entrena un modelo por objetivo y devuelve (modelos, métricas de evaluación)."""
    modelos: dict[str, Pipeline] = {}
    metricas: dict[str, Any] = {
        "n_muestras": int(len(df)),
        "test_size": config.TEST_SIZE,
        "sklearn_version": sklearn.__version__,
    }
    for target in TARGETS:
        X_train, X_test, y_train, y_test = train_test_split(
            df["texto"], df[target], test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE, stratify=df[target],
        )
        pipe = construir_pipeline()

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
        cv_scores = cross_val_score(construir_pipeline(), X_train, y_train, cv=cv, scoring="f1_macro")

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        clases = list(pipe.classes_)

        metricas[target] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "cv_f1_macro_media": round(float(np.mean(cv_scores)), 4),
            "cv_f1_macro_std": round(float(np.std(cv_scores)), 4),
            "clases": clases,
            "matriz_confusion": confusion_matrix(y_test, y_pred, labels=clases).tolist(),
            "reporte": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        }
        # Modelo final reentrenado con todos los datos.
        final = construir_pipeline()
        final.fit(df["texto"], df[target])
        modelos[target] = final
        logger.info("%s -> accuracy=%.4f f1_macro=%.4f", target,
                    metricas[target]["accuracy"], metricas[target]["f1_macro"])
    return modelos, metricas


def guardar(modelos: dict[str, Pipeline], metricas: dict[str, Any],
            model_path: Path = config.MODEL_PATH, metrics_path: Path = config.METRICS_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelos": modelos, "sklearn_version": sklearn.__version__}, model_path)
    metrics_path.write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class Prediccion:
    categoria: str
    confianza_categoria: float
    prioridad: str
    confianza_prioridad: float
    probabilidades_categoria: dict[str, float]
    probabilidades_prioridad: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "categoria": self.categoria,
            "categoria_legible": config.ETIQUETAS_CATEGORIA.get(self.categoria, self.categoria),
            "confianza_categoria": round(self.confianza_categoria, 3),
            "prioridad": self.prioridad,
            "confianza_prioridad": round(self.confianza_prioridad, 3),
        }


class TicketClassifier:
    """Envuelve los dos modelos. Carga desde disco o reentrena si hace falta."""

    def __init__(self, modelos: dict[str, Pipeline]):
        self.modelos = modelos

    @classmethod
    def cargar_o_entrenar(cls, model_path: Path = config.MODEL_PATH,
                          data_path: Path = config.CLEAN_TICKETS) -> TicketClassifier:
        if model_path.exists():
            try:
                bundle = joblib.load(model_path)
                if bundle.get("sklearn_version") == sklearn.__version__:
                    return cls(bundle["modelos"])
                logger.warning("Versión de scikit-learn distinta; se reentrena el modelo.")
            except Exception as exc:  # pragma: no cover - depende del entorno
                logger.warning("No se pudo cargar el modelo (%s); se reentrena.", exc)
        df = pd.read_csv(data_path)
        modelos, metricas = entrenar(df)
        try:
            guardar(modelos, metricas, model_path)
        except OSError:  # p. ej. sistema de archivos de solo lectura en el despliegue
            logger.warning("No se pudo guardar el modelo reentrenado.")
        return cls(modelos)

    def _predecir(self, target: str, texto: str) -> tuple[str, float, dict[str, float]]:
        pipe = self.modelos[target]
        proba = pipe.predict_proba([texto])[0]
        clases = list(pipe.classes_)
        idx = int(np.argmax(proba))
        return clases[idx], float(proba[idx]), {c: float(p) for c, p in zip(clases, proba, strict=True)}

    def predecir(self, texto: str) -> Prediccion:
        if not texto or not texto.strip():
            raise ValueError("El texto del ticket está vacío.")
        cat, conf_c, prob_c = self._predecir("categoria", texto)
        pri, conf_p, prob_p = self._predecir("prioridad", texto)
        return Prediccion(cat, conf_c, pri, conf_p, prob_c, prob_p)

    def predecir_lote(self, textos: list[str]) -> pd.DataFrame:
        textos = [str(t) for t in textos]
        salida = pd.DataFrame({"texto": textos})
        for target in TARGETS:
            pipe = self.modelos[target]
            proba = pipe.predict_proba(textos)
            salida[target] = pipe.classes_[proba.argmax(axis=1)]
            salida[f"confianza_{target}"] = proba.max(axis=1).round(3)
        return salida
