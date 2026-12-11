# Diccionario de datos

Los datos son **sintéticos** y representan a la tienda ficticia NovaTech. Se generan con
`scripts/generate_raw_data.py` (semilla fija `42`, por lo que son reproducibles) y se depuran con
`scripts/clean_data.py`.

## `processed/tickets_clean.csv` — 2.588 filas

Dataset de entrenamiento del clasificador.

| Columna | Tipo | Descripción |
|---|---|---|
| `ticket_id` | texto | Identificador del ticket (`TK-XXXXXX`). |
| `fecha_creacion` | fecha ISO | Fecha de creación del ticket. |
| `canal` | categórica | `web`, `app`, `correo`, `chat`, `whatsapp`. |
| `texto` | texto | Mensaje del cliente, limpio (sin HTML, emojis ni espacios redundantes). |
| `n_palabras` | entero | Número de palabras del mensaje. |
| `categoria` | categórica (objetivo) | `facturacion`, `envios`, `devoluciones`, `soporte_tecnico`, `cuenta`. |
| `prioridad` | categórica (objetivo) | `alta`, `media`, `baja`. |

## `processed/pedidos_clean.csv` — 400 filas

Fuente de la herramienta `consultar_pedido` del agente.

| Columna | Tipo | Descripción |
|---|---|---|
| `id_pedido` | texto | Identificador único (`PED-XXXXX`). |
| `cliente` | texto | Nombre ficticio del cliente. |
| `ciudad` | texto | Ciudad de entrega. |
| `producto` | texto | Producto comprado. |
| `cantidad` | entero | Unidades. |
| `total_cop` | entero | Valor total en pesos colombianos. |
| `fecha_compra` | fecha ISO | Fecha de la compra. |
| `fecha_entrega_estimada` | fecha ISO | Fecha prometida de entrega. |
| `fecha_entrega_real` | fecha ISO / vacío | Fecha real de entrega (solo pedidos entregados o devueltos). |
| `estado` | categórica | `En preparación`, `Enviado`, `En tránsito`, `Entregado`, `Retrasado`, `Cancelado`, `Devuelto`. |
| `transportadora` | texto | Empresa de transporte o `Sin asignar`. |

## `processed/reporte_limpieza.json`

Cantidad de filas eliminadas en cada paso de la depuración y distribución final de las clases.

## `raw/`

Exportaciones crudas con los problemas originales: etiquetas inconsistentes, HTML, emojis,
mayúsculas sostenidas, nulos, textos basura, duplicados, fechas en 4 formatos, moneda en
distintos formatos, IDs de pedido mal escritos y estados sin normalizar.

## Fecha de referencia

Las reglas de negocio (días desde la entrega, días de retraso) se calculan contra la fecha de
corte del dataset, **2026-12-10**, definida en `src/config.py`. Se puede cambiar con la variable
de entorno `FECHA_REFERENCIA` (formato `AAAA-MM-DD`).
