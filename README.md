# PydanticAI RAG Agent with Local Tools

An intelligent agent built with **Pydantic AI** that combines a Retrieval-Augmented Generation (RAG) pipeline with dynamic local tool calling. The entire architecture is designed to run **completely locally** on your machine.
The agent understands natural language requests to inspect and analyze local documents without any data leaving your local environment.

---

## Features

* **Local Execution:** All operations including LLM generation, vector embeddings, database storage, and document processing run entirely on local hardware.
* **Dynamic Tool Routing:** Automatically decides whether to answer from internal knowledge, search local documents (RAG),
*  or read local files.
* **Natural Language Document Mapping:** The agent scans a local folder and maps vague user descriptions to the exact local PDF filename.
* **Advanced Hybrid Search:** Combines dense local vector embeddings (via Qdrant) with sparse keyword matching (BM25Okapi) for high-precision local retrieval.
* **Reranking Integration:** Optimizes local document context retrieval utilizing a reranking method.
* **Strict Schema Validation:** Powered by Pydantic validation to ensure the local LLM provides structured, error-free arguments to local tools.

---

## Prerequisites

Before running the project, ensure you have the following services installed and running **locally**:

1. **Ollama:** Running locally with a tool-calling compatible model (such as Qwen 2.5 or Llama 3.1).
2. **Qdrant Server:** Running locally (e.g., via Docker) on port `6333` to host and manage the vector collections on your machine.

---

## Project Architecture

* **`ingestion.py`**: Processes local PDF files, splits them into text chunks, generates embeddings locally, and populates the local Qdrant database.
* **`retrieval.py`**: Manages the local RAG core. Extracts points from the local Qdrant instance, builds the BM25 index, tokenizes content, and performs hybrid search combined with reranking.
* **`Pydantic_Agent.py`**: Configures the agent's system prompt with a dynamic list of existing local PDFs, enforces the Pydantic schema validation for tools, and defines local tool executions.
* **`main.py`**: Entry point to initialize the local terminal interface and handle user queries synchronously.

