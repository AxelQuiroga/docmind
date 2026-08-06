"""
app.py - Interfaz web de DocMind (Streamlit)
Depende de core.py para toda la lógica RAG.
"""

import os
import tempfile
import streamlit as st
from core import ingest_file, query

# ── Configuración de la página ──
st.set_page_config(page_title="DocMind", page_icon="🧠", layout="wide")

st.title("🧠 DocMind")
st.caption("Subí documentos y hacé preguntas en lenguaje natural")

# ── Inicializar historial de chat ──
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar: subida de archivos ──
with st.sidebar:
    st.header("📄 Documentos")

    uploaded_files = st.file_uploader(
        "Subí tus documentos (.md, .txt, .pdf)",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        total_chunks = 0
        for uploaded in uploaded_files:
            # Guardar el archivo subido en un temporal
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(uploaded.name)[1],
            ) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name

            # Procesarlo con core.ingest_file
            chunks = ingest_file(tmp_path)
            total_chunks += chunks

            # Limpiar temporal
            os.unlink(tmp_path)

            st.success(f"✅ {uploaded.name} — {chunks} chunks")

        st.info(f"📊 Total: {total_chunks} chunks indexados")
        st.rerun()

    st.divider()
    if st.button("🧹 Limpiar conversación"):
        st.session_state.messages = []
        st.rerun()

# ── Área principal: chat ──
st.subheader("💬 Preguntá sobre tus documentos")

# Mostrar historial
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            st.caption(f"📎 Fuentes: {', '.join(set(msg['sources']))}")

# Input del usuario
if question := st.chat_input("Escribí tu pregunta..."):
    # Mostrar pregunta del usuario
    st.chat_message("user").markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Consultar el RAG
    with st.chat_message("assistant"):
        with st.spinner("🤖 Buscando en tus documentos..."):
            answer, sources = query(question)

        st.markdown(answer)
        if sources:
            st.caption(f"📎 Fuentes: {', '.join(set(sources))}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
