import pandas as pd

from src import config
from src.data_cleaning import (
    limpiar_texto,
    normalizar_categoria,
    normalizar_fecha,
    normalizar_id_pedido,
    normalizar_moneda,
    normalizar_prioridad,
)


def test_limpiar_texto_quita_html_emojis_y_espacios():
    assert limpiar_texto("<p>Hola   mundo 🙏</p>\n") == "Hola mundo"


def test_limpiar_texto_nulos():
    assert limpiar_texto(None) is None
    assert limpiar_texto(float("nan")) is None
    assert limpiar_texto("   ") is None


def test_limpiar_texto_mayusculas_sostenidas():
    assert limpiar_texto("MI PEDIDO NO LLEGA") == "Mi pedido no llega"


def test_normalizar_etiquetas():
    assert normalizar_categoria(" Facturación ") == "facturacion"
    assert normalizar_categoria("Soporte Técnico") == "soporte_tecnico"
    assert normalizar_categoria("DEVOLUCION") == "devoluciones"
    assert normalizar_categoria("otra cosa") is None
    assert normalizar_prioridad("A") == "alta"
    assert normalizar_prioridad(" baja") == "baja"


def test_normalizar_fecha_formatos_mixtos():
    s = pd.Series(["2026-10-03", "03/10/2026", "2026/10/03", "03-10-2026", ""])
    r = normalizar_fecha(s)
    assert (r.iloc[:4].dt.strftime("%Y-%m-%d") == "2026-10-03").all()
    assert pd.isna(r.iloc[4])


def test_normalizar_moneda():
    assert normalizar_moneda("$1.299.000") == 1_299_000
    assert normalizar_moneda("COP 1,299,000") == 1_299_000
    assert normalizar_moneda("1299000.00") == 1_299_000
    assert normalizar_moneda(349000) == 349_000


def test_normalizar_id_pedido():
    assert normalizar_id_pedido("ped10025") == "PED-10025"
    assert normalizar_id_pedido("PED-10025") == "PED-10025"
    assert normalizar_id_pedido("XYZ") is None


def test_datasets_procesados_sin_nulos_ni_duplicados():
    tickets = pd.read_csv(config.CLEAN_TICKETS)
    pedidos = pd.read_csv(config.CLEAN_PEDIDOS)
    assert tickets[["texto", "categoria", "prioridad"]].notna().all().all()
    assert not tickets.duplicated(subset=["texto", "categoria", "prioridad"]).any()
    assert set(tickets["categoria"]) == set(config.CATEGORIAS)
    assert set(tickets["prioridad"]) == set(config.PRIORIDADES)
    assert pedidos["id_pedido"].is_unique
    assert pedidos["id_pedido"].str.fullmatch(r"PED-\d{5}").all()
