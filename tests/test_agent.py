import json

import pytest

from src.agent import AgenteSoporte
from src.llm import LLMClient


def _id_por_estado(sistema, estado):
    df = sistema.pedidos.df.reset_index()
    return df[df["estado"] == estado]["id_pedido"].iloc[0]


def test_herramienta_consultar_pedido(sistema):
    id_ = _id_por_estado(sistema, "Entregado")
    r = sistema.herramientas.ejecutar("consultar_pedido", {"id_pedido": id_.lower().replace("-", "")})
    assert r["encontrado"] and r["id_pedido"] == id_


def test_herramienta_inexistente(sistema):
    assert "error" in sistema.herramientas.ejecutar("borrar_todo", {})


def test_argumentos_invalidos(sistema):
    assert "error" in sistema.herramientas.ejecutar("consultar_pedido", {"otro": 1})


@pytest.mark.parametrize("estado, opcion", [
    ("En preparación", "cancelacion"),
    ("Retrasado", "cancelacion_o_compensacion"),
    ("Cancelado", "ya_cancelado"),
    ("Devuelto", "ya_devuelto"),
])
def test_reglas_de_reembolso(sistema, estado, opcion):
    r = sistema.herramientas.evaluar_reembolso(_id_por_estado(sistema, estado))
    assert r["opcion"] == opcion


def test_agente_local_encadena_herramientas(sistema):
    id_ = _id_por_estado(sistema, "Retrasado")
    r = sistema.agente.ejecutar(f"Mi pedido {id_} no llega, quiero que me devuelvan el dinero")
    nombres = [p.herramienta for p in r.pasos]
    assert nombres == ["clasificar_ticket", "consultar_pedido", "evaluar_reembolso", "buscar_politicas"]
    assert id_ in r.respuesta and r.modo == "local"


def test_agente_pide_id_si_falta(sistema):
    r = sistema.agente.ejecutar("Quiero devolver mi compra")
    assert "PED-XXXXX" in r.respuesta


def test_agente_usa_id_del_historial(sistema):
    id_ = _id_por_estado(sistema, "Retrasado")
    historial = [{"role": "user", "content": f"Hola, mi pedido es {id_}"},
                 {"role": "assistant", "content": "¿En qué te ayudo?"}]
    r = sistema.agente.ejecutar("¿me pueden devolver el dinero?", historial=historial)
    assert any(p.herramienta == "consultar_pedido" and p.argumentos["id_pedido"] == id_ for p in r.pasos)


class LLMFalso(LLMClient):
    """Simula un LLM con function calling: primero pide una herramienta y luego responde."""

    def __init__(self, id_pedido):
        super().__init__(api_key="falsa", base_url="http://localhost", model="falso")
        self.id_pedido = id_pedido
        self.llamadas = 0

    def chat(self, messages, tools=None, **kwargs):
        self.llamadas += 1
        if self.llamadas == 1:
            return {"content": "", "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "consultar_pedido",
                             "arguments": json.dumps({"id_pedido": self.id_pedido})}}]}
        resultado = json.loads(messages[-1]["content"])
        return {"content": f"Tu pedido está en estado {resultado['estado']}."}


def test_agente_modo_llm_function_calling(sistema):
    id_ = _id_por_estado(sistema, "En tránsito")
    agente = AgenteSoporte(sistema.herramientas, LLMFalso(id_))
    r = agente.ejecutar(f"¿Dónde está mi pedido {id_}?")
    assert r.modo == "llm"
    assert [p.herramienta for p in r.pasos] == ["consultar_pedido"]
    assert "En tránsito" in r.respuesta


def test_agente_respaldo_si_llm_falla(sistema):
    agente = AgenteSoporte(sistema.herramientas, LLMClient(api_key="x", base_url="http://127.0.0.1:9", timeout=2))
    r = agente.ejecutar("me cobraron dos veces")
    assert r.modo == "local" and r.aviso
