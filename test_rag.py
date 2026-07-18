"""
DocMind - Sesión 1: Hello World con LangChain + Ollama + ChromaDB
Test completo del pipeline RAG básico
"""
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

print("=" * 60)
print("DocMind - Sesión 1: Test del Pipeline")
print("=" * 60)

# ── PASO 1: Test del LLM (Gemma 3 4B) ──
print("\n[1/4] Probando LLM (Gemma 3 4B)...")
llm = ChatOllama(model="gemma3:4b", temperature=0)
response = llm.invoke("¿Qué es RAG en una frase corta?")
print(f"  Respuesta: {response.content}")

# ── PASO 2: Test de Embeddings ──
print("\n[2/4] Probando Embeddings (nomic-embed-text)...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector = embeddings.embed_query("Hola mundo")
print(f"  Dimensión del vector: {len(vector)}")
print(f"  Primeros 5 valores: {vector[:5]}")

# ── PASO 3: Test de Vector Store ──
print("\n[3/4] Probando Vector Store (InMemoryVectorStore)...")
docs = [
    Document(page_content="Python es un lenguaje de programación interpretado", metadata={"fuente": "doc1"}),
    Document(page_content="LangChain es un framework para construir aplicaciones con LLMs", metadata={"fuente": "doc2"}),
    Document(page_content="ChromaDB es una base de datos vectorial open source", metadata={"fuente": "doc3"}),
    Document(page_content="React es un framework de JavaScript para interfaces de usuario", metadata={"fuente": "doc4"}),
]
vectorstore = InMemoryVectorStore.from_documents(docs, embedding=embeddings)
results = vectorstore.similarity_search("¿Qué es LangChain?", k=2)
print(f"  Busqué: '¿Qué es LangChain?'")
for i, doc in enumerate(results):
    print(f"  Resultado {i+1}: {doc.page_content} (fuente: {doc.metadata['fuente']})")

# ── PASO 4: Test de RAG completo ──
print("\n[4/4] Probando RAG completo (Retrieval + Generation)...")
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

prompt = ChatPromptTemplate.from_template(
    """Respondé SOLO basándote en el contexto proporcionado.
Si la respuesta no está en el contexto, decí "No tengo información sobre eso."

CONTEXTO:
{context}

PREGUNTA: {question}

RESPUESTA:"""
)

chain = prompt | llm | StrOutputParser()

# Simular retrieval
query = "¿Qué es LangChain?"
retrieved_docs = retriever.invoke(query)
context = "\n".join([doc.page_content for doc in retrieved_docs])

response = chain.invoke({"context": context, "question": query})
print(f"  Pregunta: {query}")
print(f"  Contexto recuperado: {len(retrieved_docs)} documentos")
print(f"  Respuesta RAG: {response}")

print("\n" + "=" * 60)
print("✅ ¡Todo funciona! Pipeline RAG listo para la Sesión 2")
print("=" * 60)
