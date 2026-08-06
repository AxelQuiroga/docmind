"""
core.py - Lógica RAG central (reutilizable)
Separada de la interfaz para poder usarla desde Streamlit, CLI o API.

Funciones:
  - ingest_file(path): procesa un archivo y lo guarda en ChromaDB
  - get_vectorstore(): conecta a la base existente
  - query(question): busca contexto y genera respuesta con Gemma
  - get_sources(question): devuelve los chunks recuperados
"""

import os
from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ── Configuración ──
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "gemma3:4b"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def get_embeddings():
    """Devuelve el objeto de embeddings (nomic-embed-text via Ollama)."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def get_llm():
    """Devuelve el LLM configurado (Gemma 3 4B, temperature=0 para respuestas fieles)."""
    return ChatOllama(model=LLM_MODEL, temperature=0)


def ingest_file(file_path):
    """
    Procesa UN archivo y lo agrega a ChromaDB.
    Soporta: .md, .txt, .pdf
    """
    # 1. Elegir el loader según la extensión
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")

    # 2. Cargar el texto
    documents = loader.load()

    # 3. Trozar en chunks respetando la estructura del documento
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(documents)

    # 4. Agregar metadata: nombre del archivo a cada chunk
    file_name = os.path.basename(file_path)
    for chunk in chunks:
        chunk.metadata["fuente"] = file_name

    # 5. Guardar en ChromaDB (agrega a la colección existente)
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=get_embeddings(),
    )
    vectorstore.add_documents(chunks)

    return len(chunks)


def get_retriever(k=3):
    """Devuelve un buscador que encuentra los k chunks más relevantes."""
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=get_embeddings(),
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def query(question, k=3):
    """
    Flujo RAG completo:
      1. Busca los chunks más relevantes en ChromaDB
      2. Arma el prompt con contexto + pregunta
      3. Gemma genera la respuesta basándose en el contexto
    Devuelve: (respuesta, lista_de_fuentes)
    """
    # 1. Retrieval
    retriever = get_retriever(k)
    docs = retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in docs])

    # 2. Prompt
    prompt = ChatPromptTemplate.from_template(
        """Sos un asistente experto. Respondé SOLO basándote en el contexto proporcionado.
Si la respuesta no está en el contexto, decí "No tengo información sobre eso en los documentos."

CONTEXTO:
{context}

PREGUNTA: {question}

RESPUESTA:"""
    )

    # 3. Generación
    chain = prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    # 4. Fuentes usadas
    sources = [doc.metadata.get("fuente", "desconocida") for doc in docs]

    return answer, sources
