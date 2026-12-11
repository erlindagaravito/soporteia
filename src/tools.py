"""Herramientas que el agente puede ejecutar (function calling)."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.classifier import TicketClassifier
from src.rag import PipelineRAG

PATRON_PEDIDO = re.compile(r"\bPED[-_\s]?(\d{5})\b", flags=re.IGNORECASE)


def extraer_id_pedido(texto: str) -> str | None:
    m = PATRON_PEDIDO.search(texto or "")
    return f"PED-{m.group(1)}" if m else None


def formato_cop(valor: float) -> str:
    return "$" + f"{valor:,.0f}".replace(",", ".")


class RepositorioPedidos:
    """Acceso de solo lectura a los pedidos depurados (simula la API del ERP)."""

    def __init__(self, ruta: Path = config.CLEAN_PEDIDOS):
        self.df = pd.read_csv(ruta, dtype={"id_pedido": str}).set_index("id_pedido")

    def obtener(self, id_pedido: str) -> dict[str, Any] | None:
        id_norm = extraer_id_pedido(id_pedido) or id_pedido.strip().upper()
        if id_norm not in self.df.index:
            return None
        fila = self.df.loc[id_norm].to_dict()
        fila = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in fila.items()}
        fila = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in fila.items()}
        fila["id_pedido"] = id_norm
        return fila

    def __len__(self) -> int:
        return len(self.df)

    def ejemplos(self, n: int = 5) -> list[str]:
        """IDs de ejemplo con estados variados (útil para la demo)."""
        return (self.df.reset_index().groupby("estado").head(1)["id_pedido"].head(n).tolist())


def _fecha(valor: Any) -> date | None:
    return date.fromisoformat(valor) if isinstance(valor, str) and valor else None


def _dias_habiles(desde: date, hasta: date) -> int:
    return int(np.busday_count(desde, hasta))


@dataclass
class Herramienta:
    nombre: str
    descripcion: str
    parametros: dict[str, Any]
    funcion: Callable[..., dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.nombre, "description": self.descripcion, "parameters": self.parametros}}


class CajaHerramientas:
    """Registro de herramientas disponibles para el agente."""

    def __init__(self, clasificador: TicketClassifier, rag: PipelineRAG,
                 pedidos: RepositorioPedidos, fecha_referencia: date = config.FECHA_REFERENCIA):
        self.clasificador = clasificador
        self.rag = rag
        self.pedidos = pedidos
        self.hoy = fecha_referencia
        self.registro: dict[str, Herramienta] = {h.nombre: h for h in [
            Herramienta(
                "clasificar_ticket",
                "Clasifica el mensaje del cliente con el modelo de Machine Learning: devuelve la "
                "categoría (facturacion, envios, devoluciones, soporte_tecnico, cuenta) y la prioridad "
                "(alta, media, baja) con su confianza.",
                {"type": "object", "properties": {
                    "texto": {"type": "string", "description": "Mensaje completo del cliente."}},
                 "required": ["texto"]},
                self.clasificar_ticket,
            ),
            Herramienta(
                "buscar_politicas",
                "Busca en la base de conocimiento oficial de NovaTech (políticas de devoluciones, envíos, "
                "facturación, garantía, cuenta y canales de atención) y devuelve los fragmentos más "
                "relevantes con su fuente. Úsala siempre antes de afirmar plazos, costos o políticas.",
                {"type": "object", "properties": {
                    "consulta": {"type": "string", "description": "Pregunta o tema a buscar."},
                    "categoria": {"type": "string", "enum": config.CATEGORIAS,
                                  "description": "Categoría opcional para priorizar documentos."}},
                 "required": ["consulta"]},
                self.buscar_politicas,
            ),
            Herramienta(
                "consultar_pedido",
                "Consulta el estado, producto, valor, fechas y transportadora de un pedido por su ID "
                "(formato PED-XXXXX).",
                {"type": "object", "properties": {
                    "id_pedido": {"type": "string", "description": "ID del pedido, p. ej. PED-10025."}},
                 "required": ["id_pedido"]},
                self.consultar_pedido,
            ),
            Herramienta(
                "evaluar_reembolso",
                "Aplica las reglas de negocio de NovaTech a un pedido para determinar si aplica "
                "cancelación, retracto, devolución, garantía o compensación por retraso, y calcula el monto.",
                {"type": "object", "properties": {
                    "id_pedido": {"type": "string", "description": "ID del pedido, p. ej. PED-10025."}},
                 "required": ["id_pedido"]},
                self.evaluar_reembolso,
            ),
        ]}

    # ------------------------------------------------------------------ API
    def schemas(self) -> list[dict[str, Any]]:
        return [h.schema() for h in self.registro.values()]

    def ejecutar(self, nombre: str, argumentos: dict[str, Any] | str) -> dict[str, Any]:
        if isinstance(argumentos, str):
            try:
                argumentos = json.loads(argumentos or "{}")
            except json.JSONDecodeError:
                return {"error": "Argumentos con JSON inválido."}
        herramienta = self.registro.get(nombre)
        if herramienta is None:
            return {"error": f"La herramienta '{nombre}' no existe."}
        try:
            return herramienta.funcion(**argumentos)
        except TypeError as exc:
            return {"error": f"Argumentos inválidos para {nombre}: {exc}"}
        except Exception as exc:  # pragma: no cover - salvaguarda
            return {"error": f"Error ejecutando {nombre}: {exc}"}

    # ---------------------------------------------------------- herramientas
    def clasificar_ticket(self, texto: str) -> dict[str, Any]:
        return self.clasificador.predecir(texto).to_dict()

    def buscar_politicas(self, consulta: str, categoria: str | None = None) -> dict[str, Any]:
        refuerzo = None
        if categoria in config.DOCUMENTO_POR_CATEGORIA:
            refuerzo = {config.DOCUMENTO_POR_CATEGORIA[categoria]: 1.0}
        resultados = self.rag.base.buscar(consulta, refuerzo_documentos=refuerzo)
        return {
            "resultados": [
                {"fuente": r.fragmento.fuente, "relevancia": round(r.score, 3), "texto": r.fragmento.texto}
                for r in resultados
            ],
            "respuesta_sintetizada": self.rag._respuesta_extractiva(consulta, resultados) if resultados else "",
        }

    def consultar_pedido(self, id_pedido: str) -> dict[str, Any]:
        pedido = self.pedidos.obtener(id_pedido)
        if pedido is None:
            return {"encontrado": False, "id_pedido": id_pedido,
                    "mensaje": "No existe un pedido con ese ID. Verifique el formato PED-XXXXX."}
        pedido["total_formateado"] = formato_cop(pedido["total_cop"])
        return {"encontrado": True, **pedido}

    def evaluar_reembolso(self, id_pedido: str) -> dict[str, Any]:
        pedido = self.pedidos.obtener(id_pedido)
        if pedido is None:
            return {"encontrado": False, "id_pedido": id_pedido, "mensaje": "Pedido no encontrado."}

        estado = pedido["estado"]
        total = float(pedido["total_cop"])
        compra = _fecha(pedido["fecha_compra"])
        estimada = _fecha(pedido["fecha_entrega_estimada"])
        entrega = _fecha(pedido["fecha_entrega_real"])
        r: dict[str, Any] = {"encontrado": True, "id_pedido": pedido["id_pedido"], "estado": estado,
                             "fecha_referencia": self.hoy.isoformat(), "total": formato_cop(total)}

        if estado == "En preparación":
            r.update(opcion="cancelacion", elegible=True, monto_reembolso=formato_cop(total),
                     detalle="El pedido aún no se despacha: puede cancelarse sin costo con reembolso del 100 %.")
        elif estado in ("Enviado", "En tránsito"):
            r.update(opcion="esperar_entrega", elegible=False, monto_reembolso=formato_cop(0),
                     detalle="El pedido ya fue despachado y no puede cancelarse. Al recibirlo puede solicitar "
                             f"la devolución dentro de los {config.DIAS_DEVOLUCION} días siguientes.")
        elif estado == "Retrasado":
            dias_retraso = (self.hoy - estimada).days if estimada else 0
            compensa = dias_retraso > config.DIAS_RETRASO_COMPENSACION
            bono = total * config.PORCENTAJE_COMPENSACION if compensa else 0
            r.update(opcion="cancelacion_o_compensacion", elegible=True, dias_retraso=dias_retraso,
                     monto_reembolso=formato_cop(total), bono_compensacion=formato_cop(bono),
                     detalle=(f"El pedido lleva {dias_retraso} días de retraso. Puede cancelarse con reembolso "
                              "del 100 %" + (f" y tiene derecho a un bono del "
                                             f"{int(config.PORCENTAJE_COMPENSACION * 100)} % ({formato_cop(bono)})."
                                             if compensa else ".")))
        elif estado == "Entregado" and entrega:
            dias = (self.hoy - entrega).days
            habiles = _dias_habiles(entrega, self.hoy)
            r["dias_desde_entrega"] = dias
            if habiles <= config.DIAS_RETRACTO:
                r.update(opcion="retracto", elegible=True, monto_reembolso=formato_cop(total),
                         detalle=f"Han pasado {habiles} días hábiles desde la entrega: aplica el derecho de "
                                 "retracto con reembolso del 100 % (el cliente asume el envío de regreso).")
            elif dias <= config.DIAS_DEVOLUCION:
                r.update(opcion="devolucion", elegible=True, monto_reembolso=formato_cop(total),
                         detalle=f"Han pasado {dias} días desde la entrega (límite {config.DIAS_DEVOLUCION}): "
                                 "aplica la devolución si el producto está en su empaque original y sin uso indebido.")
            elif dias <= config.DIAS_GARANTIA:
                r.update(opcion="garantia", elegible=False, monto_reembolso=formato_cop(0),
                         detalle=f"Han pasado {dias} días desde la entrega: ya no aplica devolución, pero el "
                                 "producto está cubierto por la garantía de 12 meses ante fallas de fabricación.")
            else:
                r.update(opcion="sin_cobertura", elegible=False, monto_reembolso=formato_cop(0),
                         detalle="El producto superó el periodo de devolución y de garantía.")
        elif estado == "Cancelado":
            r.update(opcion="ya_cancelado", elegible=False, monto_reembolso=formato_cop(total),
                     detalle="El pedido ya fue cancelado; el reembolso se procesa según el medio de pago "
                             "(3 a 15 días hábiles).")
        elif estado == "Devuelto":
            r.update(opcion="ya_devuelto", elegible=False, monto_reembolso=formato_cop(total),
                     detalle="La devolución ya fue registrada; el reembolso se procesa tras la revisión de "
                             "calidad (máximo 3 días hábiles) más el tiempo del medio de pago.")
        else:
            r.update(opcion="revision_manual", elegible=False, monto_reembolso=formato_cop(0),
                     detalle="El caso requiere revisión de un asesor.")
        r["dias_desde_compra"] = (self.hoy - compra).days if compra else None
        return r
