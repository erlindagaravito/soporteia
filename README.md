# 🤖 SoporteIA — Asistente inteligente de atención al cliente

**Machine Learning + RAG + Agente autónomo con herramientas, desplegado en Streamlit**

[![CI](https://github.com/erlindagaravito/soporteia/actions/workflows/ci.yml/badge.svg)](https://github.com/erlindagaravito/soporteia/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://h4hj57fbdcpyloykeymub5.streamlit.app)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/licencia-MIT-green)

> 🔗 **Demo en vivo:** https://h4hj57fbdcpyloykeymub5.streamlit.app
> 📂 **Repositorio:** https://github.com/erlindagaravito/soporteia

---

## 📌 Tabla de contenido

1. [Descripción del problema](#-descripción-del-problema)
2. [Solución propuesta](#-solución-propuesta)
3. [Funcionalidades de la aplicación](#-funcionalidades-de-la-aplicación)
4. [Arquitectura](#-arquitectura)
5. [Componente de Machine Learning](#-componente-de-machine-learning)
6. [Pipeline RAG](#-pipeline-rag)
7. [Agente autónomo con herramientas](#-agente-autónomo-con-herramientas)
8. [Datos y proceso de depuración](#-datos-y-proceso-de-depuración)
9. [Estructura del repositorio](#-estructura-del-repositorio)
10. [Instalación y ejecución local](#-instalación-y-ejecución-local)
11. [Despliegue público](#-despliegue-público)
12. [Pruebas y calidad de código](#-pruebas-y-calidad-de-código)
13. [Resultados](#-resultados)
14. [Limitaciones y trabajo futuro](#-limitaciones-y-trabajo-futuro)
15. [Tecnologías](#-tecnologías)

---

## 🎯 Descripción del problema

Las áreas de servicio al cliente del comercio electrónico reciben a diario cientos de mensajes por chat, correo y WhatsApp. Un asesor humano debe:

1. **Entender de qué trata el caso** (facturación, envío, devolución, falla técnica o cuenta) y **qué tan urgente es**.
2. **Consultar el sistema de pedidos** para conocer el estado de la compra.
3. **Aplicar las políticas de la empresa** (plazos de devolución, retracto, garantía, compensaciones).
4. **Redactar una respuesta correcta y consistente** con esas políticas.

Hacerlo a mano es lento, costoso y propenso a errores: se dan plazos equivocados y la prioridad de los casos depende de quién los lea.

## 💡 Solución propuesta

**SoporteIA** es un prototipo funcional para la tienda de tecnología ficticia **NovaTech** (Colombia) que automatiza ese flujo combinando tres técnicas de IA:

| Técnica | ¿Qué resuelve? |
|---|---|
| **Machine Learning supervisado** | Clasifica cada mensaje por **categoría** (5 clases) y **prioridad** (alta, media, baja). |
| **RAG (Retrieval-Augmented Generation)** | Responde preguntas con base **únicamente** en las políticas oficiales y cita las fuentes. |
| **Agente autónomo con herramientas** | Decide qué herramientas usar (clasificar, consultar pedido, evaluar reembolso, buscar políticas), las ejecuta y redacta la respuesta final. |

La aplicación funciona **sin ninguna API key** (modo local) y, de forma opcional, se conecta a un **LLM compatible con la API de OpenAI** (Groq, OpenAI, OpenRouter, Ollama…) para generar respuestas en lenguaje natural y usar *function calling* nativo.

## 🖥️ Funcionalidades de la aplicación

La interfaz web (Streamlit) tiene cinco pestañas:

| Pestaña | Descripción |
|---|---|
| **🤖 Agente de soporte** | Chat con memoria de conversación. Cada respuesta muestra la categoría y prioridad detectadas, el modo (LLM o local) y la **traza completa del agente**: herramientas llamadas, argumentos, resultados y tiempo de ejecución. |
| **📚 Consulta RAG** | Preguntas libres sobre las políticas. Muestra la respuesta, los fragmentos recuperados con su relevancia y el documento de origen. Permite activar el enrutamiento con el clasificador ML y ajustar el *top-k*. |
| **🏷️ Clasificador ML** | Inferencia en tiempo real sobre un ticket con gráficos de probabilidad por clase, y **clasificación por lotes** desde un CSV con descarga de resultados. |
| **📊 Datos y modelo** | Métricas del modelo, matriz de confusión interactiva, reporte de clasificación, trazabilidad de la depuración de datos y exploración de los datasets y de la base de conocimiento. |
| **🧩 Arquitectura** | Diagrama del flujo de la solución y tabla de componentes. |

**Ejemplos para probar en el agente:**

- `Mi pedido PED-10002 no ha llegado, ¡es urgente!` → pedido retrasado: ofrece cancelación con reembolso del 100 % y bono del 10 %.
- `Quiero devolver mi compra, el pedido es PED-10001` → calcula los días desde la entrega y aplica la política de devoluciones.
- `quiero cancelar el pedido PED-10154` → pedido en preparación: cancelación sin costo.
- `Me cobraron dos veces con la tarjeta de crédito` → caso de facturación con la política de cobros dobles.
- `¿y me pueden devolver la plata?` (después de mencionar un pedido) → el agente recupera el ID del historial.

## 🏗️ Arquitectura

```mermaid
flowchart LR
    U([Cliente<br/>Streamlit UI]) -->|mensaje| A{{Agente de soporte<br/>LLM function calling<br/>o planificador local}}
    A --> T1[clasificar_ticket<br/>TF-IDF + Reg. Logística]
    A --> T2[consultar_pedido<br/>Repositorio de pedidos]
    A --> T3[evaluar_reembolso<br/>Reglas de negocio]
    A --> T4[buscar_politicas<br/>RAG híbrido]
    T1 -. enrutamiento por categoría .-> T4
    T4 --> KB[(Base de conocimiento<br/>6 documentos .md)]
    T2 --> D[(Pedidos depurados)]
    T3 --> T2
    T1 -. entrenado con .-> DT[(Tickets depurados)]
    A --> G[Generación<br/>LLM o síntesis extractiva]
    G -->|respuesta + traza| U
```

Diseño modular con **inyección de dependencias** (`src/factory.py`): cada componente se puede probar y reemplazar de forma independiente. La documentación técnica ampliada está en [`docs/arquitectura.md`](docs/arquitectura.md).

## 🧠 Componente de Machine Learning

**Objetivo:** dado el texto de un ticket, predecir su `categoria` y su `prioridad`.

**Pipeline (`src/classifier.py`):**

```
texto → preprocesamiento (minúsculas, sin tildes, sin IDs de pedido)
      → FeatureUnion[ TF-IDF palabras (1-2 gramas) , TF-IDF caracteres (3-5 gramas, char_wb) ]
      → LogisticRegression(C=4, class_weight="balanced")
```

- Los n-gramas de **caracteres** dan robustez frente a errores de ortografía y lenguaje informal ("no prende", "debolucion").
- Los IDs de pedido se eliminan en el preprocesamiento para que el modelo no aprenda ruido.
- **Evaluación:** partición estratificada 80/20 y **validación cruzada estratificada de 5 folds** sobre el conjunto de entrenamiento. El modelo final se reentrena con todos los datos.
- **Persistencia:** `models/ticket_classifier.joblib` + `models/metrics.json`. Si la versión de scikit-learn del entorno no coincide, la app reentrena el modelo automáticamente (≈ 8 s).

**Uso del modelo dentro de la solución:**
1. Clasificación directa (pestaña *Clasificador ML*).
2. Primera herramienta del agente, que define el flujo a seguir.
3. **Enrutamiento semántico del RAG:** las probabilidades por categoría refuerzan los documentos correspondientes durante la recuperación.

## 📚 Pipeline RAG

Implementado en `src/rag.py` y `src/text_processing.py`:

| Etapa | Implementación |
|---|---|
| **Ingesta** | 6 documentos Markdown de políticas en `knowledge_base/`. |
| **Chunking** | División por secciones (`##`); las secciones largas se subdividen por oraciones (máx. 700 caracteres) con solapamiento de 1 oración. Resultado: 42 fragmentos con metadatos (documento, sección). |
| **Preprocesamiento** | Normalización, stopwords en español y **stemming Snowball** (NLTK). |
| **Expansión de consultas** | Diccionario de sinónimos del dominio ("plata" → dinero, "no prende" → enciende, "clave" → contraseña…). |
| **Recuperación híbrida** | `0.65 · BM25 (implementación propia)` + `0.35 · coseno TF-IDF de caracteres` + `refuerzo por categoría ML`. |
| **Detección fuera de dominio** | Si no hay coincidencia léxica ni de caracteres suficiente, responde que no tiene información (sin alucinar). |
| **Generación** | **Con LLM:** *prompt* restringido al contexto, con citas `[n]`. **Sin LLM:** síntesis extractiva que selecciona las oraciones más relevantes de los fragmentos principales y las cita. |

Si el LLM falla (cuota, red, credenciales), el sistema cae automáticamente al modo extractivo y lo informa en la interfaz.

## 🛠️ Agente autónomo con herramientas

Implementado en `src/agent.py` y `src/tools.py`. Herramientas disponibles (con esquema JSON para *function calling*):

| Herramienta | Función |
|---|---|
| `clasificar_ticket(texto)` | Llama al modelo de ML y devuelve categoría, prioridad y confianza. |
| `consultar_pedido(id_pedido)` | Consulta el repositorio de pedidos (simula la API del ERP). Acepta formatos como `ped10025`. |
| `evaluar_reembolso(id_pedido)` | Motor de reglas de negocio: cancelación, retracto (5 días hábiles), devolución (30 días), garantía (12 meses) o compensación por retraso (> 3 días → bono del 10 %). |
| `buscar_politicas(consulta, categoria?)` | Ejecuta la recuperación RAG con refuerzo por categoría. |

**Modos de ejecución:**

- **Modo LLM (ReAct / function calling):** el modelo recibe los esquemas de las herramientas, decide cuáles llamar y en qué orden, observa los resultados y redacta la respuesta. Límite de 5 iteraciones y memoria de los últimos 6 mensajes.
- **Modo local (planificador determinista):** si no hay API key o el LLM falla, un planificador guiado por la predicción del clasificador encadena las herramientas: `clasificar → consultar pedido → evaluar reembolso → buscar políticas` (enfocando la búsqueda según el resultado de las herramientas anteriores) y compone la respuesta.

En ambos modos se registra una **traza auditable** de cada paso, visible en la interfaz.

## 🧹 Datos y proceso de depuración

> ⚠️ Los datos son **sintéticos**: simulan exportaciones de un sistema de tickets y de un ERP de una tienda ficticia. Se generan con ruido intencional para demostrar el proceso de depuración. No contienen datos personales reales.

| Archivo | Descripción |
|---|---|
| `data/raw/tickets_raw.csv` | 3.150 tickets crudos (`scripts/generate_raw_data.py`). |
| `data/raw/pedidos_raw.csv` | 412 pedidos crudos. |
| `data/processed/tickets_clean.csv` | **2.588 tickets depurados** (dataset de entrenamiento). |
| `data/processed/pedidos_clean.csv` | **400 pedidos depurados** (fuente de la herramienta `consultar_pedido`). |
| `data/processed/reporte_limpieza.json` | Trazabilidad de cada paso de la depuración. |

**Problemas detectados y tratamiento (`src/data_cleaning.py`):**

| Problema | Tratamiento | Filas afectadas |
|---|---|---|
| Etiquetas inconsistentes (`Facturación`, `FACTURACION`, ` factura `, `A`, `M`…) | Normalización con diccionarios de mapeo | todas |
| HTML, emojis, espacios y saltos de línea | Limpieza con expresiones regulares | ≈ 17 % |
| Texto en MAYÚSCULAS sostenidas | Conversión a minúsculas | ≈ 5 % |
| Texto nulo o vacío | Eliminación | 37 |
| Texto basura o demasiado corto (`ok`, `???`) | Eliminación (< 2 palabras) | 15 |
| Etiqueta faltante o inválida | Eliminación | 10 |
| Duplicados exactos | Eliminación | 108 |
| Duplicados de contenido con distinto ID | Eliminación | 392 |
| Fechas en 4 formatos distintos | Conversión a ISO 8601 | todas |
| Moneda como `$1.299.000`, `COP 1,299,000`, `1299000.00` | Conversión a entero (COP) | ≈ 50 % de pedidos |
| IDs de pedido como `ped10273` | Normalización a `PED-10273` | ≈ 8 % de pedidos |
| Estados como `en transito`, `Preparando` | Normalización a un catálogo de 7 estados | todas |

Distribución final de los tickets: facturación 543, cuenta 523, envíos 513, soporte técnico 508, devoluciones 501 · prioridad media 934, baja 875, alta 779 (clases balanceadas).

El diccionario de datos completo está en [`data/README.md`](data/README.md).

## 📁 Estructura del repositorio

```
soporteia/
├── app.py                       # Aplicación Streamlit (interfaz web)
├── src/
│   ├── config.py                # Rutas, hiperparámetros y reglas de negocio
│   ├── data_cleaning.py         # Funciones de depuración
│   ├── text_processing.py       # Normalización, stemming y expansión de consultas
│   ├── classifier.py            # Entrenamiento, evaluación e inferencia del modelo ML
│   ├── rag.py                   # Chunking, BM25 híbrido, recuperación y generación
│   ├── llm.py                   # Cliente LLM opcional (API compatible con OpenAI)
│   ├── tools.py                 # Herramientas del agente y motor de reglas
│   ├── agent.py                 # Agente (modo LLM y modo local)
│   └── factory.py               # Construcción del sistema (inyección de dependencias)
├── scripts/
│   ├── generate_raw_data.py     # Genera los datos crudos simulados
│   ├── clean_data.py            # Depura los datos crudos
│   └── train_classifier.py      # Entrena y evalúa el modelo
├── data/
│   ├── raw/                     # Datos crudos
│   ├── processed/               # Datos depurados + reporte de limpieza
│   └── README.md                # Diccionario de datos
├── knowledge_base/              # Documentos de políticas (fuente del RAG)
├── models/                      # Modelo entrenado y métricas
├── tests/                       # 41 pruebas automatizadas (pytest)
├── docs/                        # Documentación técnica y guía de despliegue
├── .streamlit/                  # Tema y ejemplo de secretos
├── .github/workflows/ci.yml     # Integración continua (lint + pipeline + tests)
├── Dockerfile                   # Despliegue en contenedor
├── Makefile                     # Atajos de comandos
├── pyproject.toml               # Configuración de pytest y ruff
├── requirements.txt             # Dependencias de producción (versiones fijadas)
└── requirements-dev.txt         # Dependencias de desarrollo
```

## ⚙️ Instalación y ejecución local

**Requisitos:** Python 3.11 o superior.

```bash
git clone https://github.com/erlindagaravito/soporteia.git
cd soporteia

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

La app se abre en `http://localhost:8501`. El modelo entrenado y los datos depurados ya vienen en el repositorio, por lo que no hace falta ejecutar nada más.

**Reproducir todo el pipeline desde cero (opcional):**

```bash
pip install -r requirements-dev.txt
python scripts/generate_raw_data.py   # 1. datos crudos
python scripts/clean_data.py          # 2. depuración
python scripts/train_classifier.py    # 3. entrenamiento y evaluación
pytest                                # 4. pruebas
# o simplemente: make all
```

**Activar el LLM (opcional):** copia `.streamlit/secrets.toml.example` como `.streamlit/secrets.toml` y escribe tu API key. Con [Groq](https://console.groq.com/keys) se puede obtener una clave gratuita. También funciona con OpenAI (`LLM_BASE_URL = "https://api.openai.com/v1"`, `LLM_MODEL = "gpt-4o-mini"`) u Ollama local (`LLM_BASE_URL = "http://localhost:11434/v1"`).

## 🌐 Despliegue público

### Opción A — Streamlit Community Cloud (recomendada, gratuita)

1. Sube este repositorio a GitHub (público).
2. Entra a [share.streamlit.io](https://share.streamlit.io) e inicia sesión con GitHub.
3. **Create app** → selecciona el repositorio, rama `main` y archivo `app.py`.
4. En **Advanced settings** elige **Python 3.12**.
5. *(Opcional)* En **Secrets** pega el contenido de `.streamlit/secrets.toml.example` con tu API key.
6. **Deploy**. Copia la URL pública y reemplázala en este README.

### Opción B — Hugging Face Spaces (Docker)

Crea un Space de tipo **Docker**, sube el repositorio (incluye `Dockerfile`) y, en *Settings*, define `app_port: 8501` en el encabezado del README del Space. Las variables `LLM_API_KEY`, `LLM_BASE_URL` y `LLM_MODEL` se configuran como *Secrets*.

### Opción C — Docker en cualquier servidor

```bash
docker build -t soporteia .
docker run -p 8501:8501 -e LLM_API_KEY=tu_api_key soporteia
```

Guía detallada: [`docs/despliegue.md`](docs/despliegue.md).

## ✅ Pruebas y calidad de código

```bash
pytest        # 41 pruebas
ruff check .  # linter
```

| Archivo | Qué valida |
|---|---|
| `tests/test_data_cleaning.py` | Limpieza de texto, normalización de etiquetas, fechas, moneda e IDs; integridad de los datasets procesados. |
| `tests/test_classifier.py` | Métricas mínimas (F1 ≥ 0,90 en categoría), predicciones esperadas, probabilidades válidas, manejo de errores y predicción por lotes. |
| `tests/test_rag.py` | Recuperación correcta (top-1) en 7 consultas, tolerancia a errores ortográficos, detección de consultas fuera de dominio, citas y enrutamiento por categoría. |
| `tests/test_agent.py` | Herramientas, reglas de reembolso por estado, encadenamiento de herramientas, memoria de conversación, *function calling* con un LLM simulado y respaldo automático cuando el LLM falla. |

El flujo de **GitHub Actions** (`.github/workflows/ci.yml`) ejecuta en cada *push*: lint, reproducción del pipeline de datos y modelo, y pruebas.

## 📈 Resultados

**Clasificador (conjunto de prueba, 518 tickets):**

| Objetivo | Accuracy | F1 macro | F1 macro CV (5 folds) |
|---|---|---|---|
| Categoría (5 clases) | **95,4 %** | **95,4 %** | 97,2 % ± 0,8 % |
| Prioridad (3 clases) | **87,6 %** | **87,6 %** | 86,6 % ± 1,6 % |

| Categoría | Precisión | Recall | F1 |
|---|---|---|---|
| Cuenta | 0,944 | 0,962 | 0,953 |
| Devoluciones | 0,960 | 0,970 | 0,965 |
| Envíos | 0,951 | 0,951 | 0,951 |
| Facturación | 0,927 | 0,936 | 0,932 |
| Soporte técnico | 0,990 | 0,950 | 0,970 |

La prioridad es más difícil de predecir porque depende de señales sutiles (tono, urgencia explícita) que no siempre aparecen en el texto.

**RAG:** las 7 consultas de referencia de las pruebas recuperan la sección correcta en la primera posición, incluidas consultas informales y con errores ortográficos.

**Rendimiento:** la inferencia del clasificador tarda ≈ 5 ms y una búsqueda RAG ≈ 5 ms en CPU. La respuesta del agente en modo local es prácticamente instantánea.

## 🚧 Limitaciones y trabajo futuro

- Los datos son sintéticos: en un entorno real se debe reentrenar con tickets históricos etiquetados.
- La recuperación es léxica-híbrida (BM25 + caracteres). Una mejora natural es agregar **embeddings densos** (p. ej. `sentence-transformers` multilingüe) y un *re-ranker*.
- El repositorio de pedidos es un CSV de solo lectura; en producción sería una API autenticada.
- Posibles extensiones: herramientas con escritura (crear casos o devoluciones) con confirmación humana, evaluación sistemática del RAG (RAGAS) y monitoreo del *drift* del clasificador.

## 🧰 Tecnologías

Python · Streamlit · scikit-learn · NLTK · NumPy · pandas · SciPy · Altair · Requests · pytest · Ruff · GitHub Actions · Docker

## 📄 Licencia

Distribuido bajo licencia MIT. Ver [`LICENSE`](LICENSE).
