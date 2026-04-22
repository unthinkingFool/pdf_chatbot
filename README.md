# PDF Chat: Enterprise-Grade RAG Assistant

An advanced Retrieval-Augmented Generation (RAG) platform built to facilitate high-performance querying of unstructured PDF documentation. This application integrates state-of-the-art Large Language Models (LLMs) with high-efficiency vector indexing to provide precise, context-aware responses within a streamlined, professional interface.

[![Build Status](https://img.shields.io/badge/Status-Stable-success?style=flat-square)](https://github.com/yourusername/pdf_chat)
[![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io/)

---

##  System Architecture

The system utilizes a modular architecture designed for scalability and low-latency response times:

- **Orchestration Layer**: [LangChain](https://www.langchain.com/) manages the interaction between the document loaders, vector stores, and the LLM.
- **Inference Engine**: Powered by [Groq](https://groq.com/) using the **Llama 3.3 70B** model for near-instantaneous natural language processing.
- **Vector Indexing**: [ChromaDB](https://www.trychroma.com/) serves as the persistent vector store, utilizing high-dimensional embeddings for semantic retrieval.
- **Embedding Model**: [Hugging Face](https://huggingface.co/) `all-MiniLM-L6-v2` generates efficient, localized sentence embeddings.
- **UI/UX Layer**: A custom-engineered **Streamlit** interface featuring glassmorphism design principles and real-time state management.

##  Key Capabilities

- **Contextual Intelligence**: Analyzes up to 5 concurrent PDF documents to provide cross-referenced insights.
- **Transparent Retrieval**: Implements a dedicated source attribution system, allowing users to verify responses against specific document snippets and page numbers.
- **Real-time Observability**: Integrated telemetry providing live console logs for process monitoring (chunking, indexing, and LLM invocation).
- **Responsive Design**: High-fidelity dark mode interface optimized for professional workflows.
- **Data Integrity**: Secure, localized processing of vector embeddings with clear session management.

##  Project Structure

```text
pdf_chat/
├── app.py             # Application Entry Point & UI Logic
├── logic.py           # Core RAG Pipeline & LLM Integration
├── requirements.txt   # Dependency Specifications
├── .env               # Environment Configuration (Local Only)
└── data/              # Persistent Storage for Vector Database
```

##  Installation & Deployment

### 1. Environment Preparation
Ensure you have Python 3.9+ installed. It is recommended to use a virtual environment to manage dependencies.

```bash
# Initialise virtual environment
python -m venv .venv

# Activate environment (Windows)
.venv\Scripts\activate

# Activate environment (macOS/Linux)
source .venv/bin/activate
```

### 2. Dependency Resolution
Install the required packages using the provided specifications:

```bash
pip install -r requirements.txt
```

### 3. Configuration
The application requires a valid API key from Groq. Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_secured_api_key
```

##  Operational Guide

1. **Launch**: Execute `streamlit run app.py` from the project root.
2. **Ingestion**: Upload the target PDF documents via the secure sidebar uploader.
3. **Execution**: Initialize the processing pipeline to build the vector index.
4. **Interaction**: Engage with the assistant through the chat interface once the "Ready" status is indicated.

##  License

Distributed under the MIT License. See `LICENSE` for more information.

---

**Developed by Swapnil Das**
