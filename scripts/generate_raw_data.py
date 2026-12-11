"""
Genera los datos CRUDOS (sin depurar) del proyecto.

Simula la exportación de un sistema de tickets y de un ERP de pedidos de la
tienda ficticia NovaTech. Los datos se generan con ruido intencional
(duplicados, nulos, etiquetas inconsistentes, HTML, formatos de fecha y
moneda mezclados) para que el script `clean_data.py` demuestre el proceso
de depuración.

Uso:
    python scripts/generate_raw_data.py
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
N_TICKETS = 3000
N_PEDIDOS = 400
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

rng = random.Random(SEED)

PRODUCTOS = [
    "portátil NovaBook 14", "portátil NovaBook Pro 16", "celular Nova X5",
    "celular Nova X7 Ultra", "audífonos NovaSound", "tablet NovaTab 11",
    "monitor NovaView 27", "teclado mecánico NovaKeys", "mouse inalámbrico NovaClick",
    "smartwatch NovaFit", "parlante NovaBoom", "cargador rápido NovaPower",
    "disco SSD NovaDrive 1TB", "router NovaNet AX3000", "cámara web NovaCam HD",
]

APERTURAS = [
    "Hola,", "Buenas tardes,", "Buenos días,", "Saludos.", "Hola equipo de soporte,",
    "", "", "Buenas noches,", "Qué tal,", "Estimados,",
]

CIERRES = [
    "Gracias.", "Quedo atento.", "Agradezco su ayuda.", "", "", "Muchas gracias por la atención.",
    "Espero respuesta.", "Gracias de antemano.", "Saludos.",
]

NUCLEOS = {
    "facturacion": [
        "me cobraron dos veces la compra del {p}",
        "necesito la factura electrónica de mi compra del {p}",
        "el valor cobrado en mi tarjeta no coincide con el precio del {p}",
        "no me llegó la factura al correo después de pagar el {p}",
        "quiero cambiar el NIT que aparece en la factura del {p}",
        "el pago por PSE quedó pendiente pero el dinero ya salió de mi cuenta",
        "me aparece un cargo que no reconozco en el extracto de la tarjeta",
        "quiero pagar el {p} a cuotas y no me aparece la opción",
        "el cupón de descuento no se aplicó al total de la compra",
        "necesito un certificado de pago para mi empresa",
        "me cobraron el IVA dos veces en la factura",
        "la transacción fue rechazada pero sí me descontaron el dinero",
        "quiero saber por qué me cobraron el envío si era gratis",
    ],
    "envios": [
        "mi pedido del {p} no ha llegado y ya pasó la fecha estimada",
        "la guía de seguimiento del {p} no muestra movimiento",
        "quiero cambiar la dirección de entrega del {p}",
        "el transportador dice que entregó el {p} pero no recibí nada",
        "¿cuánto se demora el envío a Pasto?",
        "el paquete del {p} llegó con la caja abierta",
        "necesito saber dónde está mi pedido",
        "el repartidor no vino en la franja acordada",
        "¿hacen envíos a zonas rurales del Huila?",
        "mi pedido aparece retenido en la bodega de la transportadora",
        "pedí envío express y el {p} lleva cinco días en tránsito",
        "quiero programar la entrega para el fin de semana",
        "el estado del pedido sigue en preparación desde hace días",
    ],
    "devoluciones": [
        "quiero devolver el {p} porque no cumple con lo que esperaba",
        "me llegó un {p} diferente al que compré y quiero cambiarlo",
        "solicito el reembolso del {p}",
        "¿cómo hago para devolver el {p} que compré hace una semana?",
        "quiero cancelar el pedido del {p} y que me devuelvan el dinero",
        "el {p} llegó con un rayón y quiero el cambio por uno nuevo",
        "hice la devolución del {p} hace días y no veo el reembolso",
        "me arrepentí de la compra del {p}, ¿aplica el derecho de retracto?",
        "quiero cambiar el {p} por otro color",
        "¿la devolución del {p} tiene algún costo?",
        "necesito la etiqueta de devolución para enviar el {p}",
        "ya entregué el {p} en el punto de devolución, ¿cuándo me reembolsan?",
    ],
    "soporte_tecnico": [
        "el {p} no enciende desde ayer",
        "el {p} se reinicia solo cada pocos minutos",
        "la batería del {p} se descarga muy rápido",
        "el {p} no se conecta al wifi",
        "la pantalla del {p} parpadea",
        "no logro emparejar el {p} por bluetooth",
        "el {p} se calienta demasiado al usarlo",
        "después de la actualización el {p} quedó muy lento",
        "¿cómo hago válida la garantía del {p}?",
        "el {p} hace un ruido extraño",
        "el {p} no reconoce el cargador",
        "necesito ayuda para configurar el {p}",
        "el sonido del {p} se escucha distorsionado",
    ],
    "cuenta": [
        "no puedo iniciar sesión en mi cuenta",
        "olvidé mi contraseña y no me llega el correo de recuperación",
        "quiero cambiar el correo electrónico asociado a mi cuenta",
        "mi cuenta aparece bloqueada",
        "quiero eliminar mi cuenta y mis datos personales",
        "no me llega el código de verificación por SMS",
        "alguien entró a mi cuenta sin autorización",
        "quiero actualizar mi número de celular en el perfil",
        "no veo mis compras anteriores en el historial de la cuenta",
        "quiero desuscribirme de los correos promocionales",
        "¿cómo activo la verificación en dos pasos?",
        "no puedo guardar mi dirección en el perfil",
    ],
}

# Formulaciones cortas e informales (como se escriben en chat o WhatsApp).
NUCLEOS_CORTOS = {
    "facturacion": [
        "me cobraron doble", "cobro duplicado en mi tarjeta", "no me llegó la factura",
        "necesito la factura", "me descontaron la plata y la compra no salió",
        "el pago no se refleja", "cobro que no reconozco", "quiero pagar a cuotas",
        "el descuento no se aplicó", "me cobraron de más",
    ],
    "envios": [
        "mi pedido no llega", "dónde está mi paquete", "no ha llegado mi compra",
        "el envío está demorado", "cuánto se demora el envío", "la guía no se actualiza",
        "no me han entregado", "mi pedido está retrasado", "el pedido sigue sin llegar",
        "quiero rastrear mi pedido", "cambiar dirección de envío",
    ],
    "devoluciones": [
        "quiero devolverlo", "quiero mi plata de vuelta", "necesito un reembolso",
        "quiero cancelar mi pedido", "cómo hago una devolución", "quiero cambiar el producto",
        "no me ha llegado el reembolso", "me arrepentí de la compra", "quiero que me devuelvan el dinero",
        "me llegó el producto equivocado",
    ],
    "soporte_tecnico": [
        "no prende", "no enciende", "se apagó y no vuelve a prender", "la batería no dura",
        "no conecta al wifi", "está muy lento", "se calienta mucho", "no carga",
        "la pantalla está fallando", "se daño el equipo", "quiero usar la garantía",
    ],
    "cuenta": [
        "no puedo entrar a mi cuenta", "olvidé la clave", "me hackearon la cuenta",
        "cuenta bloqueada", "no me llega el código", "cambiar mi correo", "borrar mi cuenta",
        "no puedo iniciar sesión", "alguien está usando mi cuenta", "no recuerdo mi contraseña",
    ],
}

# Núcleos que por su naturaleza suelen ser urgentes o simples consultas.
PATRONES_URGENTES = ("cobraron dos veces", "cobro duplicado", "cobraron doble", "no reconozco",
                     "sin autorización", "hackearon", "usando mi cuenta", "no enciende", "no prende",
                     "no vuelve a prender", "no recibí nada", "descontaron", "bloqueada",
                     "retenido", "retrasado", "no llega", "no ha llegado", "sin llegar")
PATRONES_CONSULTA = ("¿", "cómo", "cuánto", "quiero saber", "necesito la factura", "certificado",
                     "desuscribirme", "otro color", "programar", "configurar", "rastrear")

DETALLES = [
    "", "", "", "Ya intenté varias veces.", "Es la segunda vez que escribo.",
    "Adjunto el número de pedido.", "Lo compré por la página web.", "Lo compré en la app.",
    "Necesito una solución.", "No he recibido respuesta del chat.",
]

MARCADORES_PRIORIDAD = {
    "alta": [
        "Es urgente.", "¡Necesito solución inmediata!", "Lo necesito para trabajar hoy.",
        "Voy a poner una queja ante la SIC si no responden.", "URGENTE por favor.",
        "Es una emergencia.", "Ya pasaron varios días y nadie responde, es urgente.",
        "Estoy muy molesto con el servicio.",
    ],
    "media": [
        "Agradecería una respuesta pronto.", "Por favor revisen mi caso.",
        "Espero que lo puedan solucionar esta semana.", "Me gustaría saber qué opciones tengo.",
        "Por favor ayúdenme con esto.",
    ],
    "baja": [
        "No es urgente.", "Cuando puedan me responden.", "Es solo una consulta.",
        "Sin afán.", "Solo quería saber.", "Es una duda general.",
    ],
}

VARIANTES_CATEGORIA = {
    "facturacion": ["facturacion", "Facturación", "FACTURACION", " facturación ", "Facturacion", "factura"],
    "envios": ["envios", "Envíos", "ENVIOS", " envio ", "Envios", "envíos"],
    "devoluciones": ["devoluciones", "Devoluciones", "DEVOLUCION", " devolución", "devoluciones "],
    "soporte_tecnico": ["soporte_tecnico", "Soporte Técnico", "soporte tecnico", "SOPORTE_TECNICO", "Soporte tecnico "],
    "cuenta": ["cuenta", "Cuenta", "CUENTA", " cuenta ", "Cuenta usuario"],
}

VARIANTES_PRIORIDAD = {
    "alta": ["alta", "Alta", "ALTA", " alta", "A"],
    "media": ["media", "Media", "MEDIA", "media ", "M"],
    "baja": ["baja", "Baja", "BAJA", " baja", "B"],
}

CANALES = ["web", "Web", "app", "APP", "correo", "Email", "chat", "whatsapp", "WhatsApp"]

CIUDADES = ["Bogotá", "Medellín", "Cali", "Barranquilla", "Cartagena", "Bucaramanga",
            "Pereira", "Manizales", "Neiva", "Pasto", "Cúcuta", "Ibagué", "Santa Marta"]
TRANSPORTADORAS = ["Servientrega", "Coordinadora", "Interrapidisimo", "Envía", "TCC"]
PRECIOS = {
    "portátil NovaBook 14": 2_899_000, "portátil NovaBook Pro 16": 5_499_000,
    "celular Nova X5": 1_299_000, "celular Nova X7 Ultra": 3_799_000,
    "audífonos NovaSound": 349_000, "tablet NovaTab 11": 1_649_000,
    "monitor NovaView 27": 1_199_000, "teclado mecánico NovaKeys": 289_000,
    "mouse inalámbrico NovaClick": 119_000, "smartwatch NovaFit": 699_000,
    "parlante NovaBoom": 459_000, "cargador rápido NovaPower": 99_000,
    "disco SSD NovaDrive 1TB": 429_000, "router NovaNet AX3000": 549_000,
    "cámara web NovaCam HD": 239_000,
}
NOMBRES = ["Ana", "Luis", "María", "Carlos", "Laura", "Andrés", "Valentina", "Juan",
           "Camila", "Santiago", "Daniela", "Felipe", "Sofía", "Mateo", "Paula", "Diego"]
APELLIDOS = ["Gómez", "Rodríguez", "Martínez", "López", "García", "Hernández", "Ramírez",
             "Torres", "Vargas", "Moreno", "Castro", "Rojas", "Ortiz", "Jiménez"]

FECHA_REFERENCIA = date(2026, 12, 10)


def _capitalizar(texto: str) -> str:
    return texto[0].upper() + texto[1:] if texto else texto


def _ensuciar_texto(texto: str) -> str:
    """Introduce ruido realista en el texto del ticket."""
    r = rng.random()
    if r < 0.06:
        texto = f"<p>{texto}</p>"
    elif r < 0.10:
        texto = texto.replace(" ", "  ", 2)
    elif r < 0.14:
        texto = texto + " 🙏"
    elif r < 0.17:
        texto = "   " + texto + "\n\n"
    if rng.random() < 0.05:
        texto = texto.upper()
    return texto


def _fecha_aleatoria(inicio: date, fin: date) -> date:
    return inicio + timedelta(days=rng.randint(0, (fin - inicio).days))


def _formato_fecha_sucio(d: date) -> str:
    formatos = ["%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y"]
    pesos = [0.6, 0.25, 0.1, 0.05]
    return d.strftime(rng.choices(formatos, weights=pesos)[0])


def generar_tickets() -> pd.DataFrame:
    filas = []
    categorias = list(NUCLEOS.keys())
    for i in range(N_TICKETS):
        cat = rng.choice(categorias)
        producto = rng.choice(PRODUCTOS)
        corto = rng.random() < 0.3
        nucleo = rng.choice(NUCLEOS_CORTOS[cat] if corto else NUCLEOS[cat]).format(p=producto)
        # La prioridad depende del contenido del caso y de los marcadores de urgencia.
        if any(pat in nucleo.lower() for pat in PATRONES_URGENTES):
            pesos = [0.65, 0.3, 0.05]
        elif any(pat in nucleo.lower() for pat in PATRONES_CONSULTA):
            pesos = [0.05, 0.3, 0.65]
        else:
            pesos = [0.3, 0.4, 0.3]
        prioridad = rng.choices(["alta", "media", "baja"], weights=pesos)[0]
        partes = [
            rng.choice(APERTURAS) if not corto else "",
            _capitalizar(nucleo) + ("" if nucleo.endswith("?") else "."),
            rng.choice(DETALLES) if not corto else "",
        ]
        # Ruido semántico: algunos tickets mencionan otro tema de forma secundaria.
        if not corto and rng.random() < 0.12:
            otra = rng.choice([c for c in categorias if c != cat])
            partes.append("Además " + rng.choice(NUCLEOS[otra]).format(p=producto) + ".")
        # El marcador de prioridad no siempre aparece (ruido de etiqueta).
        if rng.random() < (0.85 if not corto else 0.5):
            partes.append(rng.choice(MARCADORES_PRIORIDAD[prioridad]))
        partes.append(rng.choice(CIERRES) if not corto else "")
        texto = " ".join(p for p in partes if p).strip()
        if rng.random() < 0.10:
            pedido = f"PED-{rng.randint(10001, 10000 + N_PEDIDOS)}"
            texto += f" Pedido {pedido}."
        texto = _ensuciar_texto(texto)

        fecha = _fecha_aleatoria(date(2026, 6, 1), FECHA_REFERENCIA)
        filas.append({
            "ticket_id": f"TK-{100000 + i}",
            "fecha_creacion": _formato_fecha_sucio(fecha),
            "canal": rng.choice(CANALES),
            "texto": texto,
            "categoria": rng.choice(VARIANTES_CATEGORIA[cat]),
            "prioridad": rng.choice(VARIANTES_PRIORIDAD[prioridad]),
        })

    df = pd.DataFrame(filas)
    # Nulos y textos vacíos
    idx_nulos = rng.sample(range(len(df)), 45)
    df.loc[idx_nulos[:25], "texto"] = None
    df.loc[idx_nulos[25:35], "texto"] = "   "
    df.loc[idx_nulos[35:], "categoria"] = None
    # Textos demasiado cortos / basura
    for j in rng.sample(range(len(df)), 15):
        df.loc[j, "texto"] = rng.choice(["ok", "hola", "???", "...", "test"])
    # Duplicados exactos y duplicados con distinto ID
    dups = df.sample(n=110, random_state=SEED)
    dups_id = df.sample(n=40, random_state=SEED + 1).copy()
    dups_id["ticket_id"] = [f"TK-{900000 + k}" for k in range(len(dups_id))]
    df = pd.concat([df, dups, dups_id], ignore_index=True)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def _formato_moneda_sucio(valor: int) -> str | int | float:
    r = rng.random()
    if r < 0.5:
        return valor
    if r < 0.75:
        return f"${valor:,.0f}".replace(",", ".")
    if r < 0.9:
        return f"{valor:.2f}"
    return f"COP {valor:,}"


def generar_pedidos() -> pd.DataFrame:
    filas = []
    estados_sucios = {
        "En preparación": ["En preparación", "en preparacion", "EN PREPARACION", "Preparando"],
        "Enviado": ["Enviado", "enviado", "ENVIADO "],
        "En tránsito": ["En tránsito", "en transito", "EN TRANSITO", "Transito"],
        "Entregado": ["Entregado", "entregado", "ENTREGADO", " Entregado"],
        "Retrasado": ["Retrasado", "retrasado", "RETRASADO"],
        "Cancelado": ["Cancelado", "cancelado", "CANCELADO"],
        "Devuelto": ["Devuelto", "devuelto", "DEVUELTO"],
    }
    for i in range(N_PEDIDOS):
        compra = _fecha_aleatoria(date(2026, 8, 1), FECHA_REFERENCIA - timedelta(days=1))
        dias_desde_compra = (FECHA_REFERENCIA - compra).days
        estimada = compra + timedelta(days=rng.randint(2, 6))
        if dias_desde_compra <= 1:
            estado = "En preparación"
        elif estimada > FECHA_REFERENCIA:
            estado = rng.choice(["Enviado", "En tránsito", "En preparación"])
        else:
            estado = rng.choices(
                ["Entregado", "Retrasado", "Cancelado", "Devuelto", "En tránsito"],
                weights=[0.68, 0.1, 0.08, 0.07, 0.07],
            )[0]
            if estado in ("Retrasado", "En tránsito") and dias_desde_compra > 20:
                estado = "Entregado"
        entrega = None
        if estado in ("Entregado", "Devuelto"):
            entrega = min(estimada + timedelta(days=rng.randint(-1, 3)), FECHA_REFERENCIA)
            entrega = max(entrega, compra + timedelta(days=1))
        producto = rng.choice(PRODUCTOS)
        cantidad = rng.choices([1, 2, 3], weights=[0.85, 0.12, 0.03])[0]
        total = PRECIOS[producto] * cantidad
        filas.append({
            "id_pedido": f"PED-{10001 + i}" if rng.random() > 0.08 else f"ped{10001 + i}",
            "cliente": f"{rng.choice(NOMBRES)} {rng.choice(APELLIDOS)}",
            "ciudad": rng.choice(CIUDADES) if rng.random() > 0.03 else rng.choice(CIUDADES).lower() + " ",
            "producto": producto,
            "cantidad": cantidad,
            "total_cop": _formato_moneda_sucio(total),
            "fecha_compra": _formato_fecha_sucio(compra),
            "fecha_entrega_estimada": _formato_fecha_sucio(estimada),
            "fecha_entrega_real": _formato_fecha_sucio(entrega) if entrega else "",
            "estado": rng.choice(estados_sucios[estado]),
            "transportadora": rng.choice(TRANSPORTADORAS) if estado != "En preparación" else "",
        })
    df = pd.DataFrame(filas)
    df = pd.concat([df, df.sample(n=12, random_state=SEED)], ignore_index=True)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tickets = generar_tickets()
    pedidos = generar_pedidos()
    tickets.to_csv(RAW_DIR / "tickets_raw.csv", index=False, encoding="utf-8")
    pedidos.to_csv(RAW_DIR / "pedidos_raw.csv", index=False, encoding="utf-8")
    print(f"tickets_raw.csv: {len(tickets)} filas")
    print(f"pedidos_raw.csv: {len(pedidos)} filas")


if __name__ == "__main__":
    main()
