"""Construcción de todos los componentes del sistema (inyección de dependencias)."""
from __future__ import annotations

from dataclasses import dataclass

from src.agent import AgenteSoporte
from src.classifier import TicketClassifier
from src.llm import LLMClient
from src.rag import BaseConocimiento, PipelineRAG
from src.tools import CajaHerramientas, RepositorioPedidos


@dataclass
class Sistema:
    clasificador: TicketClassifier
    base: BaseConocimiento
    rag: PipelineRAG
    pedidos: RepositorioPedidos
    herramientas: CajaHerramientas
    agente: AgenteSoporte
    llm: LLMClient


def construir_sistema(llm: LLMClient | None = None) -> Sistema:
    llm = llm or LLMClient()
    clasificador = TicketClassifier.cargar_o_entrenar()
    base = BaseConocimiento.desde_directorio()
    rag = PipelineRAG(base, llm)
    pedidos = RepositorioPedidos()
    herramientas = CajaHerramientas(clasificador, rag, pedidos)
    agente = AgenteSoporte(herramientas, llm)
    return Sistema(clasificador, base, rag, pedidos, herramientas, agente, llm)
