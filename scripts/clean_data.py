"""
Depura los datos crudos y genera los datasets procesados.

Entrada:  data/raw/tickets_raw.csv, data/raw/pedidos_raw.csv
Salida:   data/processed/tickets_clean.csv, data/processed/pedidos_clean.csv,
          data/processed/reporte_limpieza.json

Uso:
    python scripts/clean_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data_cleaning import limpiar_pedidos, limpiar_tickets  # noqa: E402


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    tickets_raw = pd.read_csv(config.RAW_TICKETS, dtype=str, keep_default_na=True)
    pedidos_raw = pd.read_csv(config.RAW_PEDIDOS, dtype=str, keep_default_na=True)

    tickets, rep_t = limpiar_tickets(tickets_raw)
    pedidos, rep_p = limpiar_pedidos(pedidos_raw)

    tickets.to_csv(config.CLEAN_TICKETS, index=False, encoding="utf-8")
    pedidos.to_csv(config.CLEAN_PEDIDOS, index=False, encoding="utf-8")

    reporte = {"tickets": rep_t, "pedidos": rep_p}
    config.CLEANING_REPORT.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(reporte, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
