import pytest


@pytest.mark.parametrize("consulta, seccion_esperada", [
    ("¿Cuántos días tengo para devolver un producto?", "Plazo para solicitar una devolución"),
    ("me cobraron dos veces", "Cobros dobles o cargos no reconocidos"),
    ("cuánto demora el envío", "Tiempos de entrega estimados"),
    ("la batería dura muy poco", "La batería se descarga rápido"),
    ("olvidé mi clave", "Recuperar la contraseña"),
    ("me arrepentí de la compra", "Derecho de retracto"),
    ("horario de atención por whatsapp", "Canales disponibles"),
])
def test_recuperacion_top1(sistema, consulta, seccion_esperada):
    resultados = sistema.base.buscar(consulta, k=3)
    assert resultados, "No se recuperó ningún fragmento"
    assert resultados[0].fragmento.seccion == seccion_esperada


def test_tolerancia_a_errores_ortograficos(sistema):
    resultados = sistema.base.buscar("debolucion de produto", k=3)
    assert any("devoluc" in r.fragmento.documento for r in resultados)


def test_consulta_fuera_de_dominio(sistema):
    r = sistema.rag.responder("¿venden comida para perros?")
    assert r.modo == "sin_contexto"
    assert r.fuentes == []


def test_respuesta_extractiva_cita_fuentes(sistema):
    r = sistema.rag.responder("¿Puedo pagar a cuotas?", usar_llm=False)
    assert r.modo == "extractivo"
    assert "[1]" in r.respuesta
    assert "cuotas" in r.respuesta.lower()


def test_refuerzo_por_categoria(sistema):
    """El refuerzo por la categoría que predice el clasificador reordena los resultados."""
    consulta = "no me ha llegado el reembolso"
    sin = sistema.base.buscar(consulta, k=1)[0].fragmento.documento
    con = sistema.base.buscar(consulta, k=1,
                              refuerzo_documentos={"02_envios_y_entregas.md": 1.0})[0].fragmento.documento
    assert sin == "01_politica_devoluciones.md"
    assert con == "02_envios_y_entregas.md"
