"""
Agente autónomo de soporte con ejecución de herramientas.

- Modo LLM: bucle ReAct con *function calling* (API compatible con OpenAI). El modelo
  decide qué herramientas invocar, observa los resultados y redacta la respuesta final.
- Modo local (sin API key o si el LLM falla): planificador determinista basado en la
  intención que predice el clasificador de ML, que encadena las mismas herramientas.

En ambos modos se registra la traza completa de pasos (herramienta, argumentos, resultado).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from src import config
from src.llm import LLMClient, LLMError
from src.tools import CajaHerramientas, extraer_id_pedido

PALABRAS_REEMBOLSO = re.compile(
    r"devol|reembols|cancel|retract|arrepent|cambi|dinero|plata|anular|compensa|retras",
    flags=re.IGNORECASE,
)

# Pistas para enfocar la búsqueda de políticas según el resultado de las herramientas.
PISTA_POR_OPCION = {
    "cancelacion": "cancelación de pedidos en preparación",
    "esperar_entrega": "seguimiento del pedido guía tiempos de entrega",
    "cancelacion_o_compensacion": "retrasos y compensación bono",
    "retracto": "derecho de retracto",
    "devolucion": "cómo solicitar una devolución",
    "garantia": "cómo hacer válida la garantía",
    "ya_cancelado": "tiempos de reembolso",
    "ya_devuelto": "tiempos de reembolso",
}
PISTA_POR_ESTADO_ENVIO = {
    "Entregado": "paquete marcado como entregado pero no recibido",
    "Retrasado": "retrasos y compensación",
    "En tránsito": "seguimiento del pedido guía",
    "Enviado": "seguimiento del pedido guía",
    "En preparación": "estados del pedido en preparación cambio de dirección",
}

SLA_POR_PRIORIDAD = {
    "alta": "menos de 4 horas hábiles",
    "media": "menos de 24 horas hábiles",
    "baja": "menos de 48 horas hábiles",
}

SYSTEM_PROMPT_AGENTE = f"""Eres Nova, el agente de atención al cliente de NovaTech (tienda de tecnología en Colombia).
Fecha actual del sistema: {config.FECHA_REFERENCIA.isoformat()}.

Herramientas disponibles:
- clasificar_ticket: identifica categoría y prioridad del caso (úsala primero).
- consultar_pedido: obtiene los datos de un pedido (formato PED-XXXXX).
- evaluar_reembolso: aplica las reglas de negocio para devoluciones, cancelaciones, garantía o compensación.
- buscar_politicas: busca en las políticas oficiales. Úsala antes de mencionar plazos, costos o condiciones.

Reglas:
1. Responde siempre en español, con tono cordial y profesional, en máximo 180 palabras.
2. Nunca inventes datos de pedidos, montos ni políticas: usa solo lo que devuelven las herramientas.
3. Si el caso requiere un pedido y el cliente no dio el ID, pídeselo.
4. Termina indicando el siguiente paso concreto para el cliente y el tiempo de respuesta según la prioridad
   (alta: <4 h hábiles, media: <24 h hábiles, baja: <48 h hábiles).
"""


@dataclass
class Paso:
    herramienta: str
    argumentos: dict[str, Any]
    resultado: dict[str, Any]
    duracion_ms: float


@dataclass
class ResultadoAgente:
    respuesta: str
    pasos: list[Paso] = field(default_factory=list)
    modo: str = "local"
    clasificacion: dict[str, Any] | None = None
    aviso: str | None = None


class AgenteSoporte:
    def __init__(self, herramientas: CajaHerramientas, llm: LLMClient | None = None,
                 max_pasos: int = config.AGENT_MAX_STEPS):
        self.herramientas = herramientas
        self.llm = llm or LLMClient()
        self.max_pasos = max_pasos

    # ----------------------------------------------------------------- común
    def _ejecutar(self, nombre: str, argumentos: dict[str, Any], pasos: list[Paso]) -> dict[str, Any]:
        t0 = time.perf_counter()
        resultado = self.herramientas.ejecutar(nombre, argumentos)
        pasos.append(Paso(nombre, argumentos, resultado, round((time.perf_counter() - t0) * 1000, 1)))
        return resultado

    def ejecutar(self, mensaje: str, historial: list[dict[str, str]] | None = None,
                 usar_llm: bool = True) -> ResultadoAgente:
        historial = historial or []
        if usar_llm and self.llm.disponible:
            try:
                return self._ejecutar_llm(mensaje, historial)
            except LLMError as exc:
                resultado = self._ejecutar_local(mensaje, historial)
                resultado.aviso = f"El LLM no respondió ({exc}). Se usó el modo local."
                return resultado
        return self._ejecutar_local(mensaje, historial)

    # -------------------------------------------------------------- modo LLM
    def _ejecutar_llm(self, mensaje: str, historial: list[dict[str, str]]) -> ResultadoAgente:
        mensajes: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT_AGENTE}]
        mensajes += [{"role": m["role"], "content": m["content"]} for m in historial[-6:]]
        mensajes.append({"role": "user", "content": mensaje})
        pasos: list[Paso] = []
        clasificacion = None

        for _ in range(self.max_pasos):
            respuesta = self.llm.chat(mensajes, tools=self.herramientas.schemas())
            llamadas = respuesta.get("tool_calls") or []
            if not llamadas:
                texto = (respuesta.get("content") or "").strip()
                if not texto:
                    raise LLMError("Respuesta vacía del modelo.")
                return ResultadoAgente(texto, pasos, "llm", clasificacion)

            mensajes.append({"role": "assistant", "content": respuesta.get("content") or "",
                             "tool_calls": llamadas})
            for llamada in llamadas:
                nombre = llamada["function"]["name"]
                try:
                    argumentos = json.loads(llamada["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    argumentos = {}
                resultado = self._ejecutar(nombre, argumentos, pasos)
                if nombre == "clasificar_ticket" and "categoria" in resultado:
                    clasificacion = resultado
                mensajes.append({"role": "tool", "tool_call_id": llamada["id"],
                                 "content": json.dumps(resultado, ensure_ascii=False, default=str)})

        # Se agotaron los pasos: se pide una respuesta final sin herramientas.
        mensajes.append({"role": "user", "content": "Redacta ahora la respuesta final al cliente."})
        final = self.llm.chat(mensajes)
        return ResultadoAgente((final.get("content") or "").strip(), pasos, "llm", clasificacion)

    # ------------------------------------------------------------ modo local
    def _ejecutar_local(self, mensaje: str, historial: list[dict[str, str]]) -> ResultadoAgente:
        pasos: list[Paso] = []

        # 1. Intención y prioridad con el modelo de ML.
        clasificacion = self._ejecutar("clasificar_ticket", {"texto": mensaje}, pasos)
        categoria = clasificacion.get("categoria")
        prioridad = clasificacion.get("prioridad", "media")

        # 2. Pedido: del mensaje actual o, si no hay, de los mensajes previos del usuario.
        id_pedido = extraer_id_pedido(mensaje)
        if id_pedido is None:
            for m in reversed(historial):
                if m["role"] == "user" and (id_pedido := extraer_id_pedido(m["content"])):
                    break

        pedido = evaluacion = None
        if id_pedido:
            pedido = self._ejecutar("consultar_pedido", {"id_pedido": id_pedido}, pasos)
            requiere_evaluacion = (
                categoria == "devoluciones"
                or PALABRAS_REEMBOLSO.search(mensaje) is not None
                or (pedido.get("encontrado") and pedido.get("estado") == "Retrasado")
            )
            if pedido.get("encontrado") and requiere_evaluacion:
                evaluacion = self._ejecutar("evaluar_reembolso", {"id_pedido": id_pedido}, pasos)

        # 3. Políticas relevantes (RAG), enfocadas con lo que devolvieron las herramientas.
        consulta = mensaje
        if evaluacion and evaluacion.get("encontrado") and categoria != "envios":
            consulta = PISTA_POR_OPCION.get(evaluacion.get("opcion"), mensaje)
        elif pedido and pedido.get("encontrado") and categoria == "envios":
            consulta = PISTA_POR_ESTADO_ENVIO.get(pedido["estado"], mensaje)
        politicas = self._ejecutar("buscar_politicas", {"consulta": consulta, "categoria": categoria}, pasos)

        # 4. Redacción de la respuesta.
        respuesta = self._redactar(clasificacion, id_pedido, pedido, evaluacion, politicas, prioridad)
        return ResultadoAgente(respuesta, pasos, "local", clasificacion)

    @staticmethod
    def _redactar(clasificacion: dict[str, Any], id_pedido: str | None, pedido: dict[str, Any] | None,
                  evaluacion: dict[str, Any] | None, politicas: dict[str, Any], prioridad: str) -> str:
        categoria = clasificacion.get("categoria")
        legible = clasificacion.get("categoria_legible", categoria)
        partes = [f"¡Hola! Revisé tu caso y lo registré como **{legible}** con prioridad **{prioridad}**."]

        if pedido is not None:
            if pedido.get("encontrado"):
                linea = (f"📦 **Pedido {pedido['id_pedido']}** — {pedido['producto']} "
                         f"(x{pedido['cantidad']}, {pedido['total_formateado']}). "
                         f"Estado: **{pedido['estado']}**. Compra: {pedido['fecha_compra']}; "
                         f"entrega estimada: {pedido['fecha_entrega_estimada']}")
                if pedido.get("fecha_entrega_real"):
                    linea += f"; entregado: {pedido['fecha_entrega_real']}"
                if pedido.get("transportadora") and pedido["transportadora"] != "Sin asignar":
                    linea += f"; transportadora: {pedido['transportadora']}"
                partes.append(linea + ".")
            else:
                partes.append(f"⚠️ No encontré el pedido **{id_pedido}**. Verifica que el número tenga el "
                              "formato PED-XXXXX (lo encuentras en el correo de confirmación).")

        if evaluacion and evaluacion.get("encontrado"):
            partes.append(f"💡 **Evaluación:** {evaluacion['detalle']}")

        if not id_pedido and categoria in ("envios", "devoluciones"):
            partes.append("Para revisar el estado exacto de tu compra, compárteme el número de pedido "
                          "(formato PED-XXXXX).")

        sintesis = politicas.get("respuesta_sintetizada")
        if sintesis:
            limpia = re.sub(r"\s*\[\d+\]", "", sintesis)
            partes.append(f"📘 **Según nuestras políticas:** {limpia}")

        partes.append(f"⏱️ Tiempo de respuesta para casos de prioridad {prioridad}: "
                      f"{SLA_POR_PRIORIDAD.get(prioridad, SLA_POR_PRIORIDAD['media'])}.")
        return "\n\n".join(partes)
