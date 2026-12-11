"""Preprocesamiento de texto en español: normalización, stopwords, stemming y expansión de consultas."""
from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem.snowball import SpanishStemmer

from src.data_cleaning import quitar_tildes

_TOKEN = re.compile(r"[a-zñ0-9]+")
_stemmer = SpanishStemmer()

STOPWORDS = {quitar_tildes(w) for w in """
a al algo algun alguna algunas alguno algunos ante antes aqui asi aun como con contra cual cuales
cuando de del desde donde dos e el ella ellas ellos en entre era eran es esa esas ese eso esos esta
estaba estan estar este esto estos fue fueron ha han hasta hay la las le les lo los me mi mis muy
nada ni no nos nuestra nuestro o os otra otro para pero poco por porque pues que se sea segun ser si
sido siempre sin sobre su sus tambien tan te tengo tiene tienen todo todos tu tus un una uno unos
usted ustedes y ya yo hola buenas buenos dias tardes noches gracias favor quiero queria necesito
saber puedo puede hacer hago hace estoy esta mio mia ayuda ayudar alguien
""".split()}

# Diccionario de sinónimos del dominio (expansión de consultas). Las claves y los
# valores se normalizan (minúsculas, sin tildes) antes de aplicar stemming.
SINONIMOS: dict[str, str] = {
    "demora": "tiempo entrega", "demoran": "tiempo entrega", "tarda": "tiempo entrega",
    "tardan": "tiempo entrega", "llega": "entrega", "llegado": "entrega", "llego": "entrega",
    "paquete": "pedido envio", "domicilio": "envio entrega", "transportadora": "envio",
    "cobraron": "cobro cargo", "cobro": "cargo pago", "descontaron": "cobro debitado",
    "doble": "dos cobros", "duplicado": "doble cobro", "veces": "doble",
    "plata": "dinero", "devolver": "devolucion", "regresar": "devolucion", "retornar": "devolucion",
    "reembolsen": "reembolso", "reembolsan": "reembolso", "arrepenti": "retracto",
    "cancelar": "cancelacion", "anular": "cancelacion",
    "clave": "contrasena", "password": "contrasena", "ingresar": "iniciar sesion",
    "entrar": "iniciar sesion", "login": "iniciar sesion", "hackearon": "acceso no autorizado",
    "prende": "enciende", "prender": "encender", "dano": "falla", "danado": "falla defecto",
    "roto": "falla defecto", "lento": "lentitud rendimiento", "pila": "bateria",
    "celular": "equipo", "portatil": "equipo", "computador": "equipo", "tablet": "equipo",
    "factura": "facturacion", "cuotas": "diferir cuotas tarjeta", "nit": "empresa factura",
    "cupon": "descuento", "codigo": "codigo verificacion", "sms": "codigo verificacion",
    "whatsapp": "canales atencion", "horario": "canales atencion", "queja": "pqr reclamo",
}


_PEDIDO = re.compile(r"\bPED[-_\s]?\d{5}\b", flags=re.IGNORECASE)


def preprocesar_ticket(texto: str) -> str:
    """Preprocesador del clasificador: minúsculas, sin tildes y sin IDs de pedido (ruido)."""
    return quitar_tildes(_PEDIDO.sub(" ", str(texto)).lower())


def normalizar(texto: str) -> str:
    return quitar_tildes(texto.lower())


@lru_cache(maxsize=20_000)
def stem(palabra: str) -> str:
    return _stemmer.stem(palabra)


def tokenizar(texto: str, expandir: bool = False) -> list[str]:
    """Tokeniza, elimina stopwords, (opcionalmente) expande sinónimos y aplica stemming."""
    tokens = [t for t in _TOKEN.findall(normalizar(texto)) if t not in STOPWORDS and len(t) > 1]
    if expandir:
        extra: list[str] = []
        for t in tokens:
            if t in SINONIMOS:
                extra.extend(w for w in SINONIMOS[t].split() if w not in STOPWORDS)
        tokens += extra
    return [stem(t) for t in tokens]


def analizador_documento(texto: str) -> list[str]:
    return tokenizar(texto, expandir=False)
