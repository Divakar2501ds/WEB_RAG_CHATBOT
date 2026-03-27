# 🧠 RAG Chatbot Pipeline

An end-to-end **Retrieval-Augmented Generation (RAG)** system that extracts content from web sources, processes it into embeddings, stores it in a vector database, and enables context-aware question answering with source citations.

---

## 🚀 Features

* 🌐 Web content extraction (text, tables, images)
* 🔍 OCR support for images using EasyOCR
* ✂️ Smart text chunking
* 🧮 Embedding generation using OpenAI
* 📦 Vector storage using Pinecone
* 💬 Chatbot with source-aware answers
* 📎 Source citation (`file_url`) included in responses

---

## 🏗️ Project Structure

```
.
├── extractor.py        # Extracts content from URLs (text, images, tables)
├── store_embed.py      # Chunks + generates embeddings + stores in Pinecone
├── chat.py             # Chatbot using RAG pipeline
├── all_content_extracted.json   # Intermediate extracted data
```

---

## ⚙️ How It Works

### 1. Extract Content

* Scrapes web pages
* Extracts:

  * Text
  * Tables (converted to JSON)
  * Images (OCR applied)

```
python extractor.py
```

---

### 2. Generate Embeddings & Store

* Splits content into chunks
* Generates embeddings using OpenAI
* Stores vectors in Pinecone

```
python store_embed.py
```

---

### 3. Run Chatbot

* Takes user query
* Retrieves relevant chunks
* Builds context-aware prompt
* Generates answer with citations

```
python chat.py
```

---

## 🧪 Example

**Input:**

```
What is supervised learning?
```

**Output:**

```
Supervised learning is a type of machine learning where the model is trained on labeled data...
Source: https://www.geeksforgeeks.org/machine-learning/supervised-machine-learning/
```

---

## 🔑 Environment Variables

Create a `.env` file:

```
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
```

---

## 🛠️ Tech Stack

* Python
* OpenAI API (Embeddings + LLM)
* Pinecone (Vector DB)
* BeautifulSoup (Web scraping)
* EasyOCR (Image text extraction)
* LangChain Text Splitters

---

## 📌 Key Concepts

* Retrieval-Augmented Generation (RAG)
* Vector Search
* Semantic Embeddings
* Context Injection
* Source Attribution

---

## ⚠️ Limitations

* Depends on structure of target websites
* OCR accuracy varies for complex images

---

## 🔮 Future Improvements

* Add reranking (Pinecone / Cohere)
* Add FastAPI layer for production API
* Add caching (Redis)
* UI interface (Streamlit / React)
* Rate limiting & authentication

---

## 👨‍💻 Author

Built as a practical implementation of a production-style RAG pipeline.

---
