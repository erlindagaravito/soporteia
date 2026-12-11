# Guía de despliegue

## 1. Subir el proyecto a GitHub

```bash
cd soporteia
git init
git add .
git commit -m "SoporteIA: clasificador ML + RAG + agente con herramientas"
git branch -M main
git remote add origin https://github.com/erlindagaravito/soporteia.git
git push -u origin main
```

Después, reemplaza `URL-DE-TU-APP` en el `README.md` por la dirección de tu app.

## 2. Streamlit Community Cloud

1. Ingresa a <https://share.streamlit.io> con tu cuenta de GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repositorio: `erlindagaravito/soporteia` · Rama: `main` · Archivo principal: `app.py`.
4. **Advanced settings → Python version: 3.12**.
5. *(Opcional)* **Secrets**:
   ```toml
   LLM_API_KEY = "tu_api_key"
   LLM_BASE_URL = "https://api.groq.com/openai/v1"
   LLM_MODEL = "llama-3.1-8b-instant"
   ```
6. **Deploy**. La primera instalación tarda unos minutos.

Si el proveedor retira el modelo configurado, basta con cambiar `LLM_MODEL` en *Secrets* por uno
vigente del mismo proveedor; no hay que tocar el código.

## 3. Hugging Face Spaces (Docker)

1. Crea un Space nuevo con SDK **Docker**.
2. Agrega al inicio del `README.md` del Space:
   ```yaml
   ---
   title: SoporteIA
   emoji: 🤖
   sdk: docker
   app_port: 8501
   ---
   ```
3. Sube los archivos del repositorio y configura las variables `LLM_*` en **Settings → Secrets**.

## 4. Docker

```bash
docker build -t soporteia .
docker run -p 8501:8501 soporteia
# con LLM:
docker run -p 8501:8501 -e LLM_API_KEY=tu_api_key soporteia
```

## 5. Verificación después del despliegue

- La barra lateral indica **Modo local** o **LLM conectado**.
- En *Agente de soporte*, el botón «Mi pedido PED-10002 no ha llegado…» debe mostrar una traza de 4 herramientas.
- En *Datos y modelo* deben verse las métricas y la matriz de confusión.
