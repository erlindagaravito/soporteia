"""
Pipeline RAG (Retrieval-Augmented Generation) sobre la base de conocimiento.

1. Ingesta:     lee los documentos Markdown de `knowledge_base/`.
2. Chunking:    divide por secciones (##) y, si son largas, por oraciones con solapamiento.
3. Indexación:  BM25 sobre tokens normalizados con stemming (Snowball) + TF-IDF de
                n-gramas de caracteres.
4. Recuperación: expansión de la consulta con sinónimos del dominio, puntaje híbrido
                BM25 + coseno y refuerzo opcional por la categoría que predice el
                clasificador de ML (enrutamiento semántico). Devuelve el top-k.
5. Generación:  con LLM (si hay API key) o síntesis extractiva local de las oraciones
                más relevantes, siempre citando las fuentes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import config
from src.llm import LLMClient, LLMError
from src.text_processing import SINONIMOS, analizador_documento, normalizar, tokenizar

_SENT_SPLIT = re.compile(r"(?<=[.!?:])\s+(?=[A-ZÁÉÍÓÚÑ¿¡0-9\-])")

@dataclass
class Fragmento:
    id: int
    documento: str
    titulo_documento: str
    seccion: str
    texto: str

    @property
    def fuente(self) -> str:
        return f"{self.titulo_documento} › {self.seccion}"


@dataclass
class ResultadoBusqueda:
    fragmento: Fragmento
    score: float


@dataclass
class RespuestaRAG:
    respuesta: str
    fuentes: list[ResultadoBusqueda]
    modo: str  # "llm" | "extractivo" | "sin_contexto"
    detalles: dict[str, Any] = field(default_factory=dict)


def dividir_oraciones(texto: str) -> list[str]:
    lineas = [l.strip() for l in texto.split("\n") if l.strip()]
    oraciones: list[str] = []
    for linea in lineas:
        oraciones.extend(s.strip() for s in _SENT_SPLIT.split(linea) if s.strip())
    return oraciones


def cargar_fragmentos(kb_dir: Path = config.KB_DIR, max_chars: int = config.CHUNK_MAX_CHARS,
                      solapamiento: int = config.CHUNK_OVERLAP_SENTENCES) -> list[Fragmento]:
    fragmentos: list[Fragmento] = []
    for ruta in sorted(kb_dir.glob("*.md")):
        contenido = ruta.read_text(encoding="utf-8")
        m = re.search(r"^#\s+(.+)$", contenido, flags=re.MULTILINE)
        titulo_doc = m.group(1).strip() if m else ruta.stem
        secciones = re.split(r"^##\s+", contenido, flags=re.MULTILINE)[1:]
        for bloque in secciones:
            encabezado, _, cuerpo = bloque.partition("\n")
            cuerpo = cuerpo.strip()
            if not cuerpo:
                continue
            oraciones = dividir_oraciones(cuerpo)
            actual: list[str] = []
            for oracion in oraciones:
                if actual and len(" ".join(actual + [oracion])) > max_chars:
                    fragmentos.append(Fragmento(len(fragmentos), ruta.name, titulo_doc,
                                                encabezado.strip(), " ".join(actual)))
                    actual = actual[-solapamiento:] if solapamiento else []
                actual.append(oracion)
            if actual:
                fragmentos.append(Fragmento(len(fragmentos), ruta.name, titulo_doc,
                                            encabezado.strip(), " ".join(actual)))
    if not fragmentos:
        raise FileNotFoundError(f"No se encontraron documentos en {kb_dir}")
    return fragmentos


def expandir_consulta(consulta: str) -> str:
    """Añade al texto de la consulta los sinónimos del dominio (query expansion)."""
    extra = [SINONIMOS[t] for t in re.findall(r"[a-zñ0-9]+", normalizar(consulta)) if t in SINONIMOS]
    return consulta + (" " + " ".join(extra) if extra else "")


class BM25:
    """Implementación de Okapi BM25 sobre documentos ya tokenizados."""

    def __init__(self, documentos: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = documentos
        self.n = len(documentos)
        self.longitudes = np.array([len(d) for d in documentos], dtype=float)
        self.avgdl = float(self.longitudes.mean()) if self.n else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for doc in documentos:
            frec: dict[str, int] = {}
            for t in doc:
                frec[t] = frec.get(t, 0) + 1
            self.tf.append(frec)
            for t in frec:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: float(np.log((self.n - d + 0.5) / (d + 0.5) + 1.0)) for t, d in df.items()}

    def puntajes(self, consulta: list[str]) -> np.ndarray:
        scores = np.zeros(self.n)
        for t in set(consulta):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, frec in enumerate(self.tf):
                f = frec.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.longitudes[i] / self.avgdl)
                    scores[i] += idf * f * (self.k1 + 1) / denom
        return scores


class BaseConocimiento:
    """
    Índice híbrido sobre los fragmentos de la base de conocimiento:
    BM25 sobre tokens con stemming + similitud coseno TF-IDF de n-gramas de caracteres
    (robusta a errores ortográficos) + refuerzo opcional por categoría predicha por el
    clasificador de ML.
    """

    PESO_BM25 = 0.65
    PESO_CARACTERES = 0.35
    UMBRAL_BM25 = 1.0         # por debajo, no hay coincidencia léxica relevante
    UMBRAL_CARACTERES = 0.2   # similitud mínima de caracteres (tolerancia a errores de escritura)

    def __init__(self, fragmentos: list[Fragmento]):
        self.fragmentos = fragmentos
        corpus = [f"{f.titulo_documento}. {f.seccion}. {f.seccion}. {f.texto}" for f in fragmentos]
        self.bm25 = BM25([analizador_documento(c) for c in corpus])
        self.vec_palabras = TfidfVectorizer(analyzer=analizador_documento, sublinear_tf=True)
        self.vec_caracteres = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), strip_accents="unicode",
            lowercase=True, sublinear_tf=True,
        )
        self.vec_palabras.fit(corpus)
        self.matriz_caracteres = self.vec_caracteres.fit_transform(corpus)

    @classmethod
    def desde_directorio(cls, kb_dir: Path = config.KB_DIR) -> BaseConocimiento:
        return cls(cargar_fragmentos(kb_dir))

    def _vectorizar(self, textos: list[str]):
        """Vector híbrido (palabras con stemming + caracteres) para comparar oraciones."""
        return hstack([self.vec_palabras.transform(textos) * 0.7,
                       self.vec_caracteres.transform(textos) * 0.3]).tocsr()

    def buscar(self, consulta: str, k: int = config.TOP_K,
               refuerzo_documentos: dict[str, float] | None = None,
               peso_refuerzo: float = 0.4) -> list[ResultadoBusqueda]:
        if not consulta.strip():
            return []
        consulta_exp = expandir_consulta(consulta)
        bm25 = self.bm25.puntajes(tokenizar(consulta_exp))
        chars = cosine_similarity(self.vec_caracteres.transform([consulta]), self.matriz_caracteres)[0]
        hay_lexico = bm25.max() >= self.UMBRAL_BM25
        if not hay_lexico and chars.max() < self.UMBRAL_CARACTERES:
            return []  # consulta fuera del dominio de la base de conocimiento
        score = self.PESO_CARACTERES * chars / max(chars.max(), 1e-9)
        if hay_lexico:
            score = score + self.PESO_BM25 * bm25 / bm25.max()
        if refuerzo_documentos:
            score += peso_refuerzo * np.array(
                [refuerzo_documentos.get(f.documento, 0.0) for f in self.fragmentos])
        orden = np.argsort(-score)[:k]
        maximo = score[orden[0]]
        return [ResultadoBusqueda(self.fragmentos[i], float(score[i] / maximo))
                for i in orden if score[i] >= 0.35 * maximo]

    @property
    def documentos(self) -> list[str]:
        return sorted({f.titulo_documento for f in self.fragmentos})


SYSTEM_PROMPT_RAG = (
    "Eres el asistente virtual de atención al cliente de NovaTech, una tienda de tecnología en Colombia. "
    "Responde en español, de forma clara, amable y concisa (máximo 150 palabras). "
    "Usa EXCLUSIVAMENTE la información del CONTEXTO. Si el contexto no contiene la respuesta, dilo "
    "y sugiere contactar a soporte. No inventes plazos, montos ni políticas. "
    "Al final indica entre corchetes los números de las fuentes usadas, por ejemplo [1][3]."
)


class PipelineRAG:
    def __init__(self, base: BaseConocimiento, llm: LLMClient | None = None):
        self.base = base
        self.llm = llm or LLMClient()

    @staticmethod
    def construir_contexto(resultados: list[ResultadoBusqueda]) -> str:
        return "\n\n".join(f"[{i}] ({r.fragmento.fuente})\n{r.fragmento.texto}"
                           for i, r in enumerate(resultados, start=1))

    def _respuesta_extractiva(self, consulta: str, resultados: list[ResultadoBusqueda],
                              max_oraciones: int = 4) -> str:
        """
        Síntesis extractiva: toma las oraciones más similares a la consulta, solo de los
        fragmentos más relevantes, y las presenta en su orden original con su cita.
        """
        principales = [r for r in resultados if r.score >= 0.85] or resultados[:1]
        candidatas: list[tuple[str, int, int]] = []  # (oración, n_fuente, posición)
        for n, r in enumerate(principales, start=1):
            for j, oracion in enumerate(dividir_oraciones(r.fragmento.texto)):
                candidatas.append((oracion.lstrip("- ").strip(), n, j))
        if not candidatas:
            return ""
        vec = self.base._vectorizar([expandir_consulta(consulta)] + [c[0] for c in candidatas])
        sims = cosine_similarity(vec[0], vec[1:])[0]
        # Pequeña bonificación a las oraciones del fragmento mejor rankeado.
        puntaje = sims + np.array([0.05 if c[1] == 1 else 0.0 for c in candidatas])
        umbral = 0.25 * puntaje.max()
        ranking = [int(i) for i in np.argsort(-puntaje)]
        elegidas = [i for i in ranking[:max_oraciones] if puntaje[i] >= umbral]
        # Garantiza un mínimo de contexto: completa con oraciones del fragmento principal.
        for i in ranking:
            if len(elegidas) >= min(3, max_oraciones):
                break
            if i not in elegidas and candidatas[i][1] == 1:
                elegidas.append(i)
        elegidas.sort(key=lambda i: (candidatas[i][1], candidatas[i][2]))
        partes: list[str] = []
        for i in elegidas:
            oracion, n_fuente, _ = candidatas[i]
            if oracion not in partes:
                partes.append(f"{oracion} [{n_fuente}]")
        return " ".join(partes)

    def responder(self, consulta: str, k: int = config.TOP_K, usar_llm: bool = True,
                  refuerzo_documentos: dict[str, float] | None = None) -> RespuestaRAG:
        resultados = self.base.buscar(consulta, k=k, refuerzo_documentos=refuerzo_documentos)
        if not resultados:
            return RespuestaRAG(
                "No encontré información sobre ese tema en la base de conocimiento de NovaTech. "
                "Te recomiendo contactar a soporte por chat o WhatsApp.",
                [], "sin_contexto",
            )
        contexto = self.construir_contexto(resultados)
        if usar_llm and self.llm.disponible:
            try:
                texto = self.llm.completar(
                    SYSTEM_PROMPT_RAG,
                    f"CONTEXTO:\n{contexto}\n\nPREGUNTA DEL CLIENTE: {consulta}",
                )
                if texto:
                    return RespuestaRAG(texto, resultados, "llm", {"modelo": self.llm.model})
            except LLMError as exc:
                return RespuestaRAG(self._respuesta_extractiva(consulta, resultados), resultados,
                                    "extractivo", {"error_llm": str(exc)})
        return RespuestaRAG(self._respuesta_extractiva(consulta, resultados), resultados, "extractivo")
