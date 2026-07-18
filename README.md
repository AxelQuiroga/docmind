# DocMind

Sistema RAG (Retrieval-Augmented Generation) para consultar documentación mediante lenguaje natural.

## Descripción

DocMind permite subir documentos (PDFs, Markdown) y hacer preguntas en lenguaje natural. El sistema busca la respuesta en tus documentos y la devuelve con la fuente.

## Stack

- **LLM:** Gemma 3 4B (via Ollama)
- **Embeddings:** nomic-embed-text (via Ollama)
- **Framework:** LangChain
- **Vector DB:** ChromaDB
- **UI:** Streamlit
- **Entorno:** Ubuntu WSL

## Requisitos

- Python 3.12+
- Ollama instalado
- Ubuntu WSL (recomendado)

## Instalación

```bash
# Clonar el repositorio
git clone https://github.com/TU_USUARIO/docmind.git
cd docmind

# Crear entorno virtual
python3 -m venv venv
source venv/bin/activate

# Instalar dependencias
pip install langchain langchain-ollama langchain-community chromadb streamlit pymupdf

# Descargar modelos de Ollama
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

## Uso

```bash
# Ejecutar test del pipeline
python test_rag.py

# Ejecutar la aplicación (próximamente)
streamlit run app.py
```

## Estructura del Proyecto

```
docmind/
├── .vscode/
│   └── settings.json    # Configuración VS Code (ignora venv)
├── test_rag.py          # Test del pipeline RAG
├── requirements.txt     # Dependencias Python
├── .gitignore           # Archivos ignorados por git
└── README.md            # Este archivo
```

## Licencia

MIT
