"""
ingest.py - Procesa documentos y los guarda en ChromaDB
Paso a paso:
  1. Lee el archivo markdown
  2. Lo troza en chunks
  3. Genera embeddings con Ollama
  4. Los guarda en ChromaDB
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Configuración
DOCS_DIR = "docs"
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500      # Cada chunk tendrá ~500 caracteres
CHUNK_OVERLAP = 50    # 50 caracteres de superposición entre chunks

print("=" * 50)
print("DocMind - Ingesta de documentos")
print("=" * 50)

# PASO 1: Cargar documentos
print("\n[1/4] Cargando documentos...")
loader = TextLoader(f"{DOCS_DIR}/ejemplo.md")
documents = loader.load()
print(f"  Documentos cargados: {len(documents)}")

# PASO 2: Trozar en chunks
print("\n[2/4] Trozando en chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n## ", "\n### ", "\n\n", "\n", " "]
)
chunks = splitter.split_documents(documents)
print(f"  Chunks generados: {len(chunks)}")
for i, chunk in enumerate(chunks):
    preview = chunk.page_content[:60].replace("\n", " ")
    print(f"    Chunk {i+1}: '{preview}...'")

# PASO 3: Generar embeddings
print("\n[3/4] Generando embeddings con nomic-embed-text...")
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

# PASO 4: Guardar en ChromaDB
print("\n[4/4] Guardando en ChromaDB...")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_DIR
)
print(f"  Vector store creado en: {DB_DIR}/")
print(f"  Total vectores guardados: {vectorstore._collection.count()}")

print("\n" + "=" * 50)
print("✅ Ingesta completada. Ya podés hacer preguntas.")
print("=" * 50)
