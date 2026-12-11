"""
Entrena y evalúa los clasificadores de categoría y prioridad.

Entrada:  data/processed/tickets_clean.csv
Salida:   models/ticket_classifier.joblib, models/metrics.json

Uso:
    python scripts/train_classifier.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.classifier import entrenar, guardar  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = pd.read_csv(config.CLEAN_TICKETS)
    modelos, metricas = entrenar(df)
    guardar(modelos, metricas)
    for target in ("categoria", "prioridad"):
        m = metricas[target]
        print(f"[{target}] accuracy={m['accuracy']:.4f}  f1_macro={m['f1_macro']:.4f}  "
              f"cv_f1={m['cv_f1_macro_media']:.4f}±{m['cv_f1_macro_std']:.4f}")
    print(f"Modelo guardado en {config.MODEL_PATH.relative_to(config.ROOT_DIR)}")


if __name__ == "__main__":
    main()
