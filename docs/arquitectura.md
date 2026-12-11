# Documentación técnica

## 1. Visión general

SoporteIA se organiza en capas desacopladas:

| Capa | Módulos | Responsabilidad |
|---|---|---|
| Presentación | `app.py` | Interfaz Streamlit, estado de sesión, visualizaciones. |
| Orquestación | `src/agent.py`, `src/factory.py` | Agente de soporte y construcción del sistema. |
| Servicios de IA | `src/classifier.py`, `src/rag.py`, `src/llm.py` | Clasificación, recuperación y generación. |
| Dominio | `src/tools.py`, `src/config.py` | Herramientas, reglas de negocio y parámetros. |
| Datos | `src/data_cleaning.py`, `src/text_processing.py`, `scripts/` | Depuración, preprocesamiento y entrenamiento. |

`construir_sistema()` crea todos los componentes una sola vez; en Streamlit se guarda con
`@st.cache_resource`, de modo que el modelo y el índice se cargan solo al iniciar la app.

## 2. Flujo de una consulta en el agente

```mermaid
sequenceDiagram
    actor C as Cliente
    participant UI as Streamlit
    participant AG as Agente
    participant ML as Clasificador
    participant PE as Pedidos
    participant RE as Reglas
    participant RAG as RAG
    C->>UI: "Mi pedido PED-10002 no llega"
    UI->>AG: ejecutar(mensaje, historial)
    AG->>ML: clasificar_ticket
    ML-->>AG: envios · alta
    AG->>PE: consultar_pedido(PED-10002)
    PE-->>AG: estado = Retrasado
    AG->>RE: evaluar_reembolso(PED-10002)
    RE-->>AG: cancelación 100 % + bono 10 %
    AG->>RAG: buscar_politicas("retrasos y compensación", envios)
    RAG-->>AG: fragmentos + síntesis
    AG-->>UI: respuesta + traza de 4 pasos
    UI-->>C: respuesta con categoría, prioridad y traza
```

En **modo LLM**, el orden de las herramientas lo decide el modelo mediante *function calling*;
el agente ejecuta cada `tool_call`, añade el resultado como mensaje `role="tool"` y repite hasta
que el modelo devuelve una respuesta final (máximo 5 iteraciones). Si el LLM falla, se ejecuta el
modo local y la interfaz muestra un aviso.

## 3. Clasificador

- **Preprocesamiento:** `preprocesar_ticket` (minúsculas, sin tildes, sin IDs de pedido).
- **Representación:** `FeatureUnion` de dos `TfidfVectorizer` (palabras 1-2 gramas y caracteres
  3-5 gramas, `sublinear_tf=True`, `min_df=2`).
- **Modelo:** `LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000)`, un modelo por objetivo.
- **Evaluación:** *hold-out* estratificado 80/20, validación cruzada estratificada 5-fold
  (F1 macro), matriz de confusión y reporte por clase en `models/metrics.json`.
- **Robustez del despliegue:** el bundle guarda la versión de scikit-learn; si no coincide con la del
  entorno, se reentrena al iniciar.

## 4. Recuperación híbrida

Para una consulta `q`:

1. `q' = q + sinónimos(q)` (expansión con el diccionario del dominio).
2. `bm25_i = BM25(stem(tokens(q')), fragmento_i)` con `k1 = 1.4`, `b = 0.75`.
3. `char_i = coseno(TF-IDF_char(q), TF-IDF_char(fragmento_i))`.
4. `score_i = 0.65 · bm25_i / max(bm25) + 0.35 · char_i / max(char) + 0.4 · refuerzo(documento_i)`, donde el
   refuerzo es la probabilidad que el clasificador asigna a la categoría del documento (pestaña RAG) o 1 para
   el documento de la categoría detectada (herramienta del agente).
5. Se devuelven los `k` mejores con `score ≥ 0.35 · score_max`, y la relevancia se normaliza respecto
   al primero.
6. Si `max(bm25) < 1.0` y `max(char) < 0.2`, la consulta se considera fuera de dominio.

Los fragmentos se indexan con el título del documento y el encabezado de la sección (repetido
para darle más peso), porque los encabezados resumen muy bien el tema.

**Síntesis extractiva (sin LLM):** se calculan las similitudes entre la consulta y cada oración de
los fragmentos principales (relevancia ≥ 0.85), se eligen hasta 4 oraciones por encima del 25 % de
la mejor y se presentan en su orden original con la cita `[n]`.

## 5. Motor de reglas (`evaluar_reembolso`)

| Estado del pedido | Condición | Resultado |
|---|---|---|
| En preparación | — | Cancelación sin costo (100 %). |
| Enviado / En tránsito | — | No se puede cancelar; devolución después de recibirlo. |
| Retrasado | > 3 días de retraso | Cancelación con reembolso del 100 % + bono del 10 %. |
| Retrasado | ≤ 3 días de retraso | Cancelación con reembolso del 100 %. |
| Entregado | ≤ 5 días hábiles | Derecho de retracto (100 %). |
| Entregado | ≤ 30 días | Devolución (100 %, producto sin uso). |
| Entregado | ≤ 365 días | Sin devolución; aplica garantía. |
| Cancelado / Devuelto | — | Informa los tiempos del reembolso en curso. |

Los parámetros están en `src/config.py` y coinciden con los documentos de la base de conocimiento.

## 6. Decisiones de diseño

- **Funciona sin API key:** la evaluación y la demo no dependen de servicios externos ni de cuotas.
- **LLM intercambiable:** cualquier proveedor compatible con la API de OpenAI, configurable con tres variables.
- **Modelos ligeros:** sin GPU ni descargas pesadas; arranque en pocos segundos dentro del límite de memoria de Streamlit Community Cloud.
- **Trazabilidad:** cada respuesta del agente expone sus pasos, lo que permite auditar las decisiones.
- **Reproducibilidad:** semillas fijas, versiones fijadas en `requirements.txt` y CI que regenera datos y modelo.
