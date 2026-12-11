"""Configuración central del proyecto (rutas, hiperparámetros y variables de entorno)."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

# --- Rutas -----------------------------------------------------------------
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
KB_DIR = ROOT_DIR / "knowledge_base"
MODELS_DIR = ROOT_DIR / "models"

RAW_TICKETS = RAW_DIR / "tickets_raw.csv"
RAW_PEDIDOS = RAW_DIR / "pedidos_raw.csv"
CLEAN_TICKETS = PROCESSED_DIR / "tickets_clean.csv"
CLEAN_PEDIDOS = PROCESSED_DIR / "pedidos_clean.csv"
CLEANING_REPORT = PROCESSED_DIR / "reporte_limpieza.json"

MODEL_PATH = MODELS_DIR / "ticket_classifier.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# --- Machine Learning -------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CATEGORIAS = ["facturacion", "envios", "devoluciones", "soporte_tecnico", "cuenta"]
PRIORIDADES = ["alta", "media", "baja"]

ETIQUETAS_CATEGORIA = {
    "facturacion": "Facturación y pagos",
    "envios": "Envíos y entregas",
    "devoluciones": "Devoluciones y reembolsos",
    "soporte_tecnico": "Soporte técnico y garantía",
    "cuenta": "Cuenta y seguridad",
}

# --- RAG --------------------------------------------------------------------
CHUNK_MAX_CHARS = 700
CHUNK_OVERLAP_SENTENCES = 1
TOP_K = 4

# Documento de la base de conocimiento asociado a cada categoría del clasificador
# (se usa para reforzar la recuperación según la intención detectada por ML).
DOCUMENTO_POR_CATEGORIA = {
    "devoluciones": "01_politica_devoluciones.md",
    "envios": "02_envios_y_entregas.md",
    "facturacion": "03_facturacion_y_pagos.md",
    "soporte_tecnico": "04_garantia_y_soporte_tecnico.md",
    "cuenta": "05_cuenta_y_seguridad.md",
}

# --- Reglas de negocio (tienda simulada) ------------------------------------
# Los datos son simulados con una fecha de corte fija; se puede sobrescribir
# con la variable de entorno FECHA_REFERENCIA (formato AAAA-MM-DD).
FECHA_REFERENCIA = date.fromisoformat(os.getenv("FECHA_REFERENCIA", "2026-12-10"))
DIAS_RETRACTO = 5
DIAS_DEVOLUCION = 30
DIAS_GARANTIA = 365
DIAS_RETRASO_COMPENSACION = 3
PORCENTAJE_COMPENSACION = 0.10

# --- LLM (opcional) ---------------------------------------------------------
# Cualquier proveedor compatible con la API de OpenAI (Groq, OpenAI, OpenRouter,
# Together, Ollama, etc.). Sin API key la app funciona en modo local.
DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_LLM_MODEL = "llama-3.1-8b-instant"
LLM_TIMEOUT_S = 30
AGENT_MAX_STEPS = 5
