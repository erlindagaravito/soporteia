import json

import pytest

from src import config


def test_metricas_minimas():
    metricas = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    assert metricas["categoria"]["f1_macro"] >= 0.90
    assert metricas["prioridad"]["f1_macro"] >= 0.80


@pytest.mark.parametrize("texto, esperado", [
    ("Me cobraron dos veces la compra con la tarjeta", "facturacion"),
    ("Mi pedido no ha llegado y la guía no se mueve", "envios"),
    ("Quiero devolver el producto y que me reembolsen", "devoluciones"),
    ("El celular no enciende desde ayer", "soporte_tecnico"),
    ("Olvidé mi contraseña y no puedo iniciar sesión", "cuenta"),
])
def test_predice_categoria(sistema, texto, esperado):
    assert sistema.clasificador.predecir(texto).categoria == esperado


def test_prioridad_alta_con_urgencia(sistema):
    pred = sistema.clasificador.predecir("Alguien entró a mi cuenta sin autorización, ¡es urgente!")
    assert pred.prioridad == "alta"


def test_probabilidades_suman_uno(sistema):
    pred = sistema.clasificador.predecir("necesito la factura electrónica")
    assert abs(sum(pred.probabilidades_categoria.values()) - 1) < 1e-6
    assert abs(sum(pred.probabilidades_prioridad.values()) - 1) < 1e-6


def test_texto_vacio_lanza_error(sistema):
    with pytest.raises(ValueError):
        sistema.clasificador.predecir("   ")


def test_prediccion_por_lotes(sistema):
    df = sistema.clasificador.predecir_lote(["no prende", "me cobraron doble"])
    assert list(df["categoria"]) == ["soporte_tecnico", "facturacion"]
