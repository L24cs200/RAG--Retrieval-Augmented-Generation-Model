# 🚀 Retrieval-Augmented Generation (RAG) Model

A Retrieval-Augmented Generation (RAG) system built using **Python, Google Gemini, and ChromaDB** to enhance LLM responses with real-time, context-specific knowledge.

---

## 📌 Overview

Large Language Models (LLMs) are trained on vast datasets but struggle with:
- ❌ Outdated knowledge
- ❌ Lack of domain-specific context
- ❌ Hallucinated responses

This project solves these problems using **RAG architecture**, where:
- Relevant data is retrieved from a **vector database (ChromaDB)**
- Combined with **LLM (Gemini)** to generate accurate, context-aware responses

---

## ⚙️ Tech Stack

- **Language:** Python  
- **LLM:** Google Gemini  
- **Vector Database:** ChromaDB  
- **Libraries:** LangChain (if used), PyPDF, Embeddings  
- **Environment:** Virtual Environment (venv)

---

## 🏗️ Architecture

1. Load document (PDF)
2. Split into chunks
3. Convert into embeddings
4. Store in ChromaDB
5. Retrieve relevant chunks
6. Pass context + query to Gemini
7. Generate accurate response

---

### Clone the Repository
```bash
git clone https://github.com/L24cs200/RAG--Retrieval-Augmented-Generation-Model.git
cd RAG--Retrieval-Augmented-Generation-Model
```
##contact
Srinivasa Manikanta manikantasrinivas1729@gmail.com

```bash
git clone https://github.com/L24cs200/RAG--Retrieval-Augmented-Generation-Model.git
cd RAG--Retrieval-Augmented-Generation-Model
