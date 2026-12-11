"""Funciones de depuración y normalización de los datos crudos."""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

_HTML_TAG = re.compile(r"<[^>]+>")
_MULTI_SPACE = re.compile(r"\s+")
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F000-\U0001F02F\U00002600-\U000026FF]+",
    flags=re.UNICODE,
)
_ORDER_ID = re.compile(r"^\s*ped[-_\s]?(\d{5})\s*$", flags=re.IGNORECASE)

MIN_PALABRAS = 2


def quitar_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def limpiar_texto(texto: Any) -> str | None:
    """Elimina HTML, emojis y espacios redundantes; normaliza mayúsculas sostenidas."""
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return None
    texto = html.unescape(str(texto))
    texto = _HTML_TAG.sub(" ", texto)
    texto = _EMOJI.sub(" ", texto)
    texto = _MULTI_SPACE.sub(" ", texto).strip()
    if not texto:
        return None
    letras = [c for c in texto if c.isalpha()]
    if letras and sum(c.isupper() for c in letras) / len(letras) > 0.8:
        texto = texto.lower()
        texto = texto[0].upper() + texto[1:]
    return texto


def _clave(valor: Any) -> str:
    return quitar_tildes(str(valor)).strip().lower().replace(" ", "_")


_MAPA_CATEGORIA = {
    "facturacion": "facturacion", "factura": "facturacion",
    "envios": "envios", "envio": "envios",
    "devoluciones": "devoluciones", "devolucion": "devoluciones",
    "soporte_tecnico": "soporte_tecnico",
    "cuenta": "cuenta", "cuenta_usuario": "cuenta",
}
_MAPA_PRIORIDAD = {"alta": "alta", "a": "alta", "media": "media", "m": "media", "baja": "baja", "b": "baja"}
_MAPA_CANAL = {"web": "web", "app": "app", "correo": "correo", "email": "correo",
               "chat": "chat", "whatsapp": "whatsapp"}
_MAPA_ESTADO = {
    "en_preparacion": "En preparación", "preparando": "En preparación",
    "enviado": "Enviado",
    "en_transito": "En tránsito", "transito": "En tránsito",
    "entregado": "Entregado", "retrasado": "Retrasado",
    "cancelado": "Cancelado", "devuelto": "Devuelto",
}


def normalizar_categoria(valor: Any) -> str | None:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    return _MAPA_CATEGORIA.get(_clave(valor))


def normalizar_prioridad(valor: Any) -> str | None:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    return _MAPA_PRIORIDAD.get(_clave(valor))


def normalizar_fecha(serie: pd.Series) -> pd.Series:
    """Convierte fechas en formatos mixtos (ISO, dd/mm/aaaa, aaaa/mm/dd, dd-mm-aaaa)."""
    serie = serie.fillna("").astype(str).str.strip()
    resultado = pd.Series(pd.NaT, index=serie.index, dtype="datetime64[ns]")
    for formato in ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        faltantes = resultado.isna() & (serie != "")
        if not faltantes.any():
            break
        resultado.loc[faltantes] = pd.to_datetime(serie[faltantes], format=formato, errors="coerce")
    return resultado


def normalizar_moneda(valor: Any) -> float | None:
    """Convierte '$1.299.000', 'COP 1,299,000', '1299000.00' o 1299000 a float."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    if isinstance(valor, (int, float)):
        return float(valor)
    s = str(valor).upper().replace("COP", "").replace("$", "").strip()
    if re.fullmatch(r"\d+\.\d{2}", s):
        return float(s)
    s = s.replace(".", "").replace(",", "")
    return float(s) if s.isdigit() else None


def normalizar_id_pedido(valor: Any) -> str | None:
    if valor is None:
        return None
    m = _ORDER_ID.match(str(valor))
    return f"PED-{m.group(1)}" if m else None


def limpiar_tickets(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Pipeline de depuración del dataset de tickets. Devuelve (df_limpio, reporte)."""
    reporte: dict[str, Any] = {"filas_iniciales": int(len(df))}
    df = df.copy()

    df["texto"] = df["texto"].map(limpiar_texto)
    df["categoria"] = df["categoria"].map(normalizar_categoria)
    df["prioridad"] = df["prioridad"].map(normalizar_prioridad)
    df["canal"] = df["canal"].map(lambda v: _MAPA_CANAL.get(_clave(v), "otro") if pd.notna(v) else "otro")
    df["fecha_creacion"] = normalizar_fecha(df["fecha_creacion"])

    n = len(df)
    df = df.dropna(subset=["texto"])
    reporte["eliminadas_texto_nulo"] = n - len(df)

    n = len(df)
    df = df[df["texto"].str.split().str.len() >= MIN_PALABRAS]
    reporte["eliminadas_texto_corto"] = n - len(df)

    n = len(df)
    df = df.dropna(subset=["categoria", "prioridad"])
    reporte["eliminadas_etiqueta_invalida"] = n - len(df)

    n = len(df)
    df = df.drop_duplicates()
    reporte["eliminados_duplicados_exactos"] = n - len(df)

    n = len(df)
    df = df.drop_duplicates(subset=["texto", "categoria", "prioridad"])
    reporte["eliminados_duplicados_contenido"] = n - len(df)

    df["n_palabras"] = df["texto"].str.split().str.len()
    df = df.sort_values("fecha_creacion").reset_index(drop=True)
    df["fecha_creacion"] = df["fecha_creacion"].dt.strftime("%Y-%m-%d")

    reporte["filas_finales"] = int(len(df))
    reporte["distribucion_categoria"] = df["categoria"].value_counts().to_dict()
    reporte["distribucion_prioridad"] = df["prioridad"].value_counts().to_dict()
    columnas = ["ticket_id", "fecha_creacion", "canal", "texto", "n_palabras", "categoria", "prioridad"]
    return df[columnas], reporte


def limpiar_pedidos(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Pipeline de depuración del dataset de pedidos. Devuelve (df_limpio, reporte)."""
    reporte: dict[str, Any] = {"filas_iniciales": int(len(df))}
    df = df.copy()

    df["id_pedido"] = df["id_pedido"].map(normalizar_id_pedido)
    df["ciudad"] = df["ciudad"].astype(str).str.strip().str.title()
    df["estado"] = df["estado"].map(lambda v: _MAPA_ESTADO.get(_clave(v)))
    df["total_cop"] = df["total_cop"].map(normalizar_moneda)
    for col in ("fecha_compra", "fecha_entrega_estimada", "fecha_entrega_real"):
        df[col] = normalizar_fecha(df[col])
    df["transportadora"] = df["transportadora"].fillna("").astype(str).str.strip()
    df.loc[df["transportadora"] == "", "transportadora"] = "Sin asignar"

    n = len(df)
    df = df.dropna(subset=["id_pedido", "estado", "total_cop", "fecha_compra"])
    reporte["eliminadas_campos_invalidos"] = n - len(df)

    n = len(df)
    df = df.drop_duplicates(subset=["id_pedido"])
    reporte["eliminados_duplicados"] = n - len(df)

    df = df.sort_values("id_pedido").reset_index(drop=True)
    for col in ("fecha_compra", "fecha_entrega_estimada", "fecha_entrega_real"):
        df[col] = df[col].dt.strftime("%Y-%m-%d")
    df["total_cop"] = df["total_cop"].round(0).astype("int64")

    reporte["filas_finales"] = int(len(df))
    reporte["distribucion_estado"] = df["estado"].value_counts().to_dict()
    return df, reporte
