# Telangana Government Schemes RAG Chatbot

This project is a web-based conversational AI (chatbot) built to answer questions about Telangana government schemes. It uses a Retrieval-Augmented Generation (RAG) architecture, ensuring that all answers are based *only* on the content of the documents (PDFs or websites) provided by the user.

The application is built with Streamlit, LangChain, Ollama, and ChromaDB, allowing it to run entirely on a local machine.

## Features

* **Document Upload:** Ingest information from one or more PDF files.
* **Web URL Ingestion:** Scrape and ingest content directly from a website URL.
* **Local-First:** Uses the local Ollama service for all LLM and embedding tasks, ensuring data privacy.
* **Source-Grounded Answers:** Uses a RAG pipeline to retrieve relevant text chunks and generate an answer based *only* on that context.
* **Irrelevant Question Handling:** A custom prompt explicitly instructs the LLM to decline answering questions that are off-topic or not covered in the provided documents.
* **Source Citation:** Displays the source documents that were used to generate the answer.
* **Database Management:** Allows the user to reset and clear the vector database to start fresh.

## Technology Stack

* **Web Framework:** Streamlit
* **LLM Orchestration:** LangChain
* **LLM & Embedding Server:** Ollama
* **Models:** `mistral:7b` (LLM), `nomic-embed-text` (Embeddings)
* **Vector Database:** ChromaDB
* **Document Loaders:** `PyPDFLoader`, `WebBaseLoader`


```bash
ollama pull mistral:7b
ollama pull nomic-embed-text
