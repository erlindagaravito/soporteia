"""
SoporteIA · Asistente inteligente de atención al cliente
Aplicación Streamlit que integra:
  • Clasificador de Machine Learning (categoría y prioridad de tickets)
  • Pipeline RAG sobre la base de conocimiento de la empresa
  • Agente autónomo con ejecución de herramientas (function calling)

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from src import config
from src.factory import Sistema, construir_sistema

st.set_page_config(
    page_title="SoporteIA · NovaTech",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 2rem;}
      .hero {padding: 1.1rem 1.4rem; border-radius: 14px;
             background: linear-gradient(120deg, #0f3d5e 0%, #1b6b8f 55%, #22a39f 100%);
             color: #fff; margin-bottom: 1rem;}
      .hero h1 {font-size: 1.75rem; margin: 0 0 .25rem 0; color: #fff;}
      .hero p {margin: 0; opacity: .92; font-size: .98rem;}
      .chip {display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .8rem;
             font-weight: 600; margin-right: .35rem; border: 1px solid rgba(0,0,0,.08);}
      .chip-cat {background: #e6f2fb; color: #0f3d5e;}
      .chip-alta {background: #fde8e8; color: #9b1c1c;}
      .chip-media {background: #fef3c7; color: #92400e;}
      .chip-baja {background: #def7ec; color: #03543f;}
      .chip-modo {background: #f3f4f6; color: #374151;}
      .fuente {font-size: .85rem; color: #4b5563;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------- carga
@st.cache_resource(show_spinner="Cargando modelos e índice de conocimiento…")
def cargar_sistema() -> Sistema:
    return construir_sistema()


@st.cache_data(show_spinner=False)
def cargar_metricas() -> dict:
    return json.loads(config.METRICS_PATH.read_text(encoding="utf-8")) if config.METRICS_PATH.exists() else {}


@st.cache_data(show_spinner=False)
def cargar_reporte_limpieza() -> dict:
    ruta = config.CLEANING_REPORT
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}


@st.cache_data(show_spinner=False)
def cargar_csv(ruta: str) -> pd.DataFrame:
    return pd.read_csv(ruta)


sistema = cargar_sistema()


def chip(texto: str, clase: str) -> str:
    return f'<span class="chip {clase}">{texto}</span>'


def chips_clasificacion(c: dict | None, modo: str | None = None) -> str:
    if not c or "categoria" not in c:
        return chip(f"modo: {modo}", "chip-modo") if modo else ""
    html = chip(f"📂 {c['categoria_legible']} · {c['confianza_categoria']:.0%}", "chip-cat")
    html += chip(f"⚡ prioridad {c['prioridad']} · {c['confianza_prioridad']:.0%}", f"chip-{c['prioridad']}")
    if modo:
        html += chip("🧠 LLM" if modo == "llm" else "⚙️ local", "chip-modo")
    return html


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🤖 SoporteIA")
    st.caption("Asistente de atención al cliente de **NovaTech** (tienda simulada).")

    st.markdown("### Motor de generación")
    if sistema.llm.disponible:
        st.success(f"LLM conectado: `{sistema.llm.model}`")
        usar_llm = st.toggle("Usar LLM para redactar respuestas", value=True)
    else:
        st.info("Modo local: respuestas extractivas y agente determinista. "
                "Configura `LLM_API_KEY` en *Secrets* para activar el LLM.")
        usar_llm = False

    st.markdown("### Parámetros RAG")
    top_k = st.slider("Fragmentos a recuperar (top-k)", 1, 8, config.TOP_K)
    enrutar_ml = st.toggle("Enrutar búsqueda con el clasificador ML", value=True,
                           help="Refuerza los documentos de la categoría que predice el modelo.")

    st.markdown("### Pedidos de ejemplo")
    df_ped = sistema.pedidos.df.reset_index()
    ejemplos = df_ped.groupby("estado").head(1)[["id_pedido", "estado"]]
    st.dataframe(ejemplos, hide_index=True, width="stretch")

    st.divider()
    st.caption(f"📅 Fecha de referencia del sistema: **{config.FECHA_REFERENCIA.isoformat()}**")
    st.caption(f"📚 {len(sistema.base.fragmentos)} fragmentos · {len(sistema.base.documentos)} documentos")
    st.caption(f"📦 {len(sistema.pedidos)} pedidos · 🏷️ 2 modelos de ML")

st.markdown(
    """
    <div class="hero">
      <h1>SoporteIA · Asistente inteligente de atención al cliente</h1>
      <p>Machine Learning para clasificar casos · RAG sobre políticas oficiales ·
         Agente autónomo que consulta pedidos y aplica reglas de negocio.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_agente, tab_rag, tab_ml, tab_datos, tab_arq = st.tabs(
    ["🤖 Agente de soporte", "📚 Consulta RAG", "🏷️ Clasificador ML", "📊 Datos y modelo", "🧩 Arquitectura"]
)

# ==================================================================== AGENTE
with tab_agente:
    st.markdown("Escribe como lo haría un cliente. El agente decide qué herramientas usar: "
                "**clasificar_ticket**, **consultar_pedido**, **evaluar_reembolso** y **buscar_politicas**.")

    if "chat" not in st.session_state:
        st.session_state.chat = []

    sugerencias = [
        "Mi pedido PED-10002 no ha llegado, ¡es urgente!",
        "Quiero devolver mi compra, el pedido es PED-10001",
        "Me cobraron dos veces con la tarjeta de crédito",
        "Creo que alguien entró a mi cuenta sin autorización",
    ]
    cols = st.columns(len(sugerencias))
    for col, texto in zip(cols, sugerencias, strict=True):
        if col.button(texto, width="stretch"):
            st.session_state.pendiente = texto

    c1, c2 = st.columns([6, 1])
    if c2.button("🗑️ Limpiar", width="stretch"):
        st.session_state.chat = []
        st.rerun()

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
            if msg["role"] == "assistant":
                st.markdown(chips_clasificacion(msg.get("clasificacion"), msg.get("modo")),
                            unsafe_allow_html=True)
            st.markdown(msg["content"])
            if msg.get("aviso"):
                st.caption(f"⚠️ {msg['aviso']}")
            if msg.get("pasos"):
                with st.expander(f"🔧 Traza del agente ({len(msg['pasos'])} herramientas)"):
                    for i, paso in enumerate(msg["pasos"], start=1):
                        st.markdown(f"**{i}. `{paso['herramienta']}`** · {paso['duracion_ms']} ms")
                        st.code(json.dumps(paso["argumentos"], ensure_ascii=False, indent=2), language="json")
                        st.json(paso["resultado"], expanded=False)

    entrada = st.chat_input("Describe tu caso (ej.: «Mi pedido PED-10002 está retrasado»)")
    mensaje = entrada or st.session_state.pop("pendiente", None)

    if mensaje:
        historial = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
        st.session_state.chat.append({"role": "user", "content": mensaje})
        with st.spinner("El agente está analizando el caso…"):
            resultado = sistema.agente.ejecutar(mensaje, historial=historial, usar_llm=usar_llm)
        st.session_state.chat.append({
            "role": "assistant",
            "content": resultado.respuesta,
            "modo": resultado.modo,
            "aviso": resultado.aviso,
            "clasificacion": resultado.clasificacion,
            "pasos": [{"herramienta": p.herramienta, "argumentos": p.argumentos,
                       "resultado": p.resultado, "duracion_ms": p.duracion_ms} for p in resultado.pasos],
        })
        st.rerun()

# ======================================================================= RAG
with tab_rag:
    st.markdown("Pregunta sobre las políticas de NovaTech. El sistema recupera los fragmentos más relevantes "
                "y genera la respuesta citando sus fuentes.")
    pregunta = st.text_input("Pregunta", placeholder="¿Cuántos días tengo para devolver un producto?",
                             key="pregunta_rag")
    ejemplos_rag = ["¿Cuánto se demora un envío a Pasto?", "¿Puedo pagar a cuotas?",
                    "¿Qué cubre la garantía?", "Me arrepentí de la compra, ¿qué hago?"]
    cols = st.columns(len(ejemplos_rag))
    for col, texto in zip(cols, ejemplos_rag, strict=True):
        if col.button(texto, key=f"rag_{texto}", width="stretch"):
            st.session_state.consulta_rag = texto
    consulta = pregunta or st.session_state.get("consulta_rag")

    if consulta:
        refuerzo, pred = None, None
        if enrutar_ml:
            pred = sistema.clasificador.predecir(consulta)
            refuerzo = {config.DOCUMENTO_POR_CATEGORIA[c]: p
                        for c, p in pred.probabilidades_categoria.items()
                        if c in config.DOCUMENTO_POR_CATEGORIA}
        with st.spinner("Recuperando y generando…"):
            r = sistema.rag.responder(consulta, k=top_k, usar_llm=usar_llm, refuerzo_documentos=refuerzo)

        st.markdown(f"**Consulta:** {consulta}")
        etiquetas = chip({"llm": "🧠 generado por LLM", "extractivo": "⚙️ síntesis extractiva",
                          "sin_contexto": "❔ sin contexto"}[r.modo], "chip-modo")
        if pred:
            etiquetas += chip(f"🧭 enrutado a: {config.ETIQUETAS_CATEGORIA[pred.categoria]}", "chip-cat")
        st.markdown(etiquetas, unsafe_allow_html=True)
        st.markdown("#### Respuesta")
        st.info(r.respuesta)
        if r.detalles.get("error_llm"):
            st.caption(f"⚠️ LLM no disponible: {r.detalles['error_llm']}")

        if r.fuentes:
            st.markdown("#### Fuentes recuperadas")
            for i, res in enumerate(r.fuentes, start=1):
                with st.expander(f"[{i}] {res.fragmento.fuente} — relevancia {res.score:.2f}", expanded=i == 1):
                    st.progress(min(res.score, 1.0))
                    st.markdown(res.fragmento.texto)
                    st.markdown(f'<span class="fuente">📄 {res.fragmento.documento}</span>',
                                unsafe_allow_html=True)

# ================================================================ CLASIFICADOR
with tab_ml:
    st.markdown("Modelo **TF-IDF (palabras + n-gramas de caracteres) + Regresión Logística** entrenado con "
                "tickets históricos depurados. Predice la **categoría** y la **prioridad** del caso.")
    col_a, col_b = st.columns([3, 2])
    with col_a:
        texto = st.text_area("Texto del ticket", height=130,
                             value="Hola, el portátil NovaBook 14 se reinicia solo cada pocos minutos. "
                                   "Lo necesito para trabajar hoy.")
        clasificar = st.button("Clasificar ticket", type="primary")
    if clasificar and texto.strip():
        pred = sistema.clasificador.predecir(texto)
        with col_b:
            st.metric("Categoría", config.ETIQUETAS_CATEGORIA[pred.categoria], f"{pred.confianza_categoria:.1%} confianza",
                      delta_color="off")
            st.metric("Prioridad", pred.prioridad.capitalize(), f"{pred.confianza_prioridad:.1%} confianza",
                      delta_color="off")
        g1, g2 = st.columns(2)
        dfc = pd.DataFrame({"clase": [config.ETIQUETAS_CATEGORIA[c] for c in pred.probabilidades_categoria],
                            "probabilidad": list(pred.probabilidades_categoria.values())})
        dfp = pd.DataFrame({"clase": list(pred.probabilidades_prioridad),
                            "probabilidad": list(pred.probabilidades_prioridad.values())})
        for col, df_plot, titulo in ((g1, dfc, "Probabilidad por categoría"), (g2, dfp, "Probabilidad por prioridad")):
            chart = (alt.Chart(df_plot).mark_bar(cornerRadiusEnd=4, color="#1b6b8f")
                     .encode(x=alt.X("probabilidad:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                             y=alt.Y("clase:N", sort="-x", title=None),
                             tooltip=["clase", alt.Tooltip("probabilidad:Q", format=".1%")])
                     .properties(title=titulo, height=200))
            col.altair_chart(chart, width="stretch")

    st.divider()
    st.markdown("#### Clasificación por lotes")
    st.caption("Sube un CSV con una columna `texto` para clasificar muchos tickets a la vez.")
    plantilla = pd.DataFrame({"texto": ["No me llegó la factura electrónica",
                                        "El celular no carga desde ayer, es urgente",
                                        "¿Cómo cambio el correo de mi cuenta?"]})
    st.download_button("⬇️ Descargar plantilla CSV", plantilla.to_csv(index=False).encode("utf-8"),
                       "plantilla_tickets.csv", "text/csv")
    archivo = st.file_uploader("Archivo CSV", type=["csv"])
    if archivo is not None:
        try:
            lote = pd.read_csv(archivo)
            if "texto" not in lote.columns:
                st.error("El archivo debe tener una columna llamada `texto`.")
            else:
                lote = lote.dropna(subset=["texto"])
                resultado = sistema.clasificador.predecir_lote(lote["texto"].astype(str).tolist())
                st.dataframe(resultado, hide_index=True, width="stretch")
                st.download_button("⬇️ Descargar resultados", resultado.to_csv(index=False).encode("utf-8"),
                                   "tickets_clasificados.csv", "text/csv")
        except Exception as exc:
            st.error(f"No se pudo procesar el archivo: {exc}")

# ===================================================================== DATOS
with tab_datos:
    metricas = cargar_metricas()
    reporte = cargar_reporte_limpieza()
    tickets = cargar_csv(str(config.CLEAN_TICKETS))

    st.markdown("### Desempeño del modelo (conjunto de prueba, 20 %)")
    if metricas:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy · categoría", f"{metricas['categoria']['accuracy']:.1%}")
        m2.metric("F1 macro · categoría", f"{metricas['categoria']['f1_macro']:.1%}",
                  f"CV {metricas['categoria']['cv_f1_macro_media']:.1%}", delta_color="off")
        m3.metric("Accuracy · prioridad", f"{metricas['prioridad']['accuracy']:.1%}")
        m4.metric("F1 macro · prioridad", f"{metricas['prioridad']['f1_macro']:.1%}",
                  f"CV {metricas['prioridad']['cv_f1_macro_media']:.1%}", delta_color="off")

        objetivo = st.radio("Matriz de confusión", ["categoria", "prioridad"], horizontal=True)
        info = metricas[objetivo]
        filas = [{"real": r, "predicho": p, "n": info["matriz_confusion"][i][j]}
                 for i, r in enumerate(info["clases"]) for j, p in enumerate(info["clases"])]
        df_cm = pd.DataFrame(filas)
        base = alt.Chart(df_cm).encode(x=alt.X("predicho:N", title="Predicho"), y=alt.Y("real:N", title="Real"))
        heat = base.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=None),
                                       tooltip=["real", "predicho", "n"])
        txt = base.mark_text(fontSize=13).encode(
            text="n:Q", color=alt.condition(alt.datum.n > df_cm["n"].max() / 2, alt.value("white"), alt.value("#111")))
        c1, c2 = st.columns([3, 2])
        c1.altair_chart((heat + txt).properties(height=320), width="stretch")
        rep = pd.DataFrame(info["reporte"]).T.drop(index=["accuracy"], errors="ignore")
        c2.dataframe(rep[["precision", "recall", "f1-score", "support"]].round(3), width="stretch")

    st.markdown("### Depuración de datos")
    if reporte:
        rt = reporte["tickets"]
        pasos = pd.DataFrame({
            "Paso": ["Filas iniciales", "Texto nulo o vacío", "Texto demasiado corto", "Etiqueta inválida",
                     "Duplicados exactos", "Duplicados de contenido", "Filas finales"],
            "Filas": [rt["filas_iniciales"], -rt["eliminadas_texto_nulo"], -rt["eliminadas_texto_corto"],
                      -rt["eliminadas_etiqueta_invalida"], -rt["eliminados_duplicados_exactos"],
                      -rt["eliminados_duplicados_contenido"], rt["filas_finales"]],
        })
        c1, c2 = st.columns(2)
        c1.markdown("**Tickets**")
        c1.dataframe(pasos, hide_index=True, width="stretch")
        rp = reporte["pedidos"]
        c2.markdown("**Pedidos**")
        c2.dataframe(pd.DataFrame({
            "Paso": ["Filas iniciales", "Campos inválidos", "Duplicados", "Filas finales"],
            "Filas": [rp["filas_iniciales"], -rp["eliminadas_campos_invalidos"],
                      -rp["eliminados_duplicados"], rp["filas_finales"]],
        }), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    dist_c = tickets["categoria"].map(config.ETIQUETAS_CATEGORIA).value_counts().reset_index()
    dist_c.columns = ["categoria", "tickets"]
    c1.altair_chart(alt.Chart(dist_c).mark_bar(color="#1b6b8f", cornerRadiusEnd=4)
                    .encode(x="tickets:Q", y=alt.Y("categoria:N", sort="-x", title=None))
                    .properties(title="Tickets por categoría", height=230), width="stretch")
    dist_p = tickets["prioridad"].value_counts().reindex(config.PRIORIDADES).reset_index()
    dist_p.columns = ["prioridad", "tickets"]
    c2.altair_chart(alt.Chart(dist_p).mark_bar(cornerRadiusEnd=4)
                    .encode(x="tickets:Q", y=alt.Y("prioridad:N", sort=config.PRIORIDADES, title=None),
                            color=alt.Color("prioridad:N", legend=None,
                                            scale=alt.Scale(domain=config.PRIORIDADES,
                                                            range=["#c0392b", "#d68910", "#1e8449"])))
                    .properties(title="Tickets por prioridad", height=230), width="stretch")

    with st.expander("Ver muestra de tickets depurados"):
        st.dataframe(tickets.sample(min(50, len(tickets)), random_state=1), hide_index=True, width="stretch")
    with st.expander("Ver pedidos depurados"):
        st.dataframe(sistema.pedidos.df.reset_index(), hide_index=True, width="stretch")
    with st.expander("Ver base de conocimiento (fragmentos indexados)"):
        st.dataframe(pd.DataFrame([{"documento": f.documento, "sección": f.seccion, "caracteres": len(f.texto)}
                                   for f in sistema.base.fragmentos]), hide_index=True, width="stretch")

# ============================================================== ARQUITECTURA
with tab_arq:
    st.markdown("### Flujo de la solución")
    st.graphviz_chart(
        """
        digraph G {
          rankdir=LR; bgcolor="transparent";
          node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#1b6b8f", fillcolor="#e6f2fb"];
          edge [color="#4b5563", fontname="Helvetica", fontsize=9];
          U [label="Cliente\\n(Streamlit UI)", fillcolor="#fff7e6", color="#d68910"];
          A [label="Agente de soporte\\n(LLM function calling\\no planificador local)", fillcolor="#e8f8f5", color="#22a39f"];
          C [label="clasificar_ticket\\nTF-IDF + Reg. Logística"];
          P [label="consultar_pedido\\nRepositorio de pedidos"];
          R [label="evaluar_reembolso\\nReglas de negocio"];
          B [label="buscar_politicas\\nRAG híbrido BM25 + TF-IDF"];
          K [label="Base de conocimiento\\n6 documentos Markdown", shape=folder];
          D [label="Datos depurados\\n(tickets / pedidos)", shape=cylinder];
          G [label="Generación\\nLLM o síntesis extractiva"];
          U -> A [label="mensaje"]; A -> C; A -> P; A -> R; A -> B;
          C -> B [label="enrutamiento", style=dashed];
          B -> K; P -> D; C -> D [label="entrenamiento", style=dashed]; R -> P;
          A -> G; G -> U [label="respuesta + traza"];
        }
        """,
        width="stretch",
    )
    st.markdown(
        """
| Componente | Técnica | Archivo |
|---|---|---|
| Depuración de datos | Normalización de texto, etiquetas, fechas y moneda; eliminación de nulos y duplicados | `src/data_cleaning.py` |
| Clasificador ML | TF-IDF (1-2 gramas + n-gramas de caracteres 3-5) + Regresión Logística, validación cruzada 5-fold | `src/classifier.py` |
| Recuperación (RAG) | Chunking por secciones, stemming Snowball, expansión de consultas, BM25 + coseno de caracteres, refuerzo por categoría | `src/rag.py` |
| Generación | LLM compatible con OpenAI (Groq/OpenAI/Ollama) o síntesis extractiva con citas | `src/rag.py`, `src/llm.py` |
| Agente | Bucle de *function calling* con 4 herramientas y traza; planificador local de respaldo | `src/agent.py`, `src/tools.py` |
        """
    )
