"""
query.py - Hace preguntas sobre los documentos indexados
Paso a paso:
  1. Carga el vector store desde ChromaDB
  2. Busca los chunks más relevantes
  3. Le pasa el contexto a Gemma
  4. Gemma responde basándose en tus documentos
"""

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Configuración
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "gemma3:4b"

# PASO 1: Conectar al vector store
print("Cargando base de datos vectorial...")
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# PASO 2: Configurar el LLM
llm = ChatOllama(model=LLM_MODEL, temperature=0)

# PASO 3: Crear el prompt
prompt = ChatPromptTemplate.from_template(
    """Sos un asistente experto en React. Respondé SOLO basándote en el contexto proporcionado.
Si la respuesta no está en el contexto, decí "No tengo información sobre eso en los documentos."

CONTEXTO:
{context}

PREGUNTA: {question}

RESPUESTA:"""
)

# PASO 4: Armar la cadena RAG
chain = prompt | llm | StrOutputParser()

# PASO 5: Bucle de preguntas
print("\n" + "=" * 50)
print("DocMind - Preguntá sobre tus documentos")
print("Escribí 'salir' para terminar")
print("=" * 50)

while True:
    question = input("\n💬 Tu pregunta: ")
    if question.lower() in ["salir", "exit", "quit"]:
        print("¡Hasta luego!")
        break

    # Buscar contexto relevante
    docs = retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in docs])

    # Generar respuesta
    print("\n🤖 Pensando...")
    response = chain.invoke({"context": context, "question": question})

    print(f"\n📝 Respuesta: {response}")
    print(f"📎 Fuentes: {len(docs)} chunks recuperados")
