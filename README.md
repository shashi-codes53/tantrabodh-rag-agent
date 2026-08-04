# OrbitDesk Support Agent — RAG Implementation

An intelligent, local Retrieval-Augmented Generation (RAG) support agent built with **LangGraph** and **Ollama**. The system classifies, routes, and answers user queries using the official OrbitDesk product knowledge base and historical support cases while ensuring strict source precedence and fallback handling.

---

## 🏗️ Architecture & Workflow

The core logic uses a three-path routing state graph built on LangGraph:

1. **Answerable Path:** User query is grounded in current documentation (`knowledge_base/`) or active resolved cases (`resolved_cases.json`). Answers include direct document/case citations.
2. **Clarification Path:** Triggers when the user query is ambiguous or missing critical technical details.
3. **Fallback Path:** Triggers when information is completely missing, ungrounded, or if a superseded case conflicts with active guidance.

![System Architecture](graph.png)

---

## 🛠️ Hardware & Model Details

* **Execution Environment:** Windows 11 (CPU-only execution)
* **LLM Engine:** [Ollama](https://ollama.com/) running locally
* **Primary LLM Model:** `llama3.2` (or specify your exact model, e.g., `llama3:8b`)
* **Embedding Model:** Local HuggingFace / Ollama Embeddings (e.g., `all-minilm`)
* **Frameworks:** LangGraph, LangChain, Python 3.10+

---

## 🤖 AI Assistance Disclosure

In compliance with assignment requirements, AI tools (**ChatGPT / Gemini / Cursor**) were utilized during development for:
* Synthesizing boilerplate setup code and schema validation routines.
* Debugging state transitions within the LangGraph routing logic.
* Formatting documentation and structuring the repository setup.

---

## 📹 Video Demonstration

Watch the complete demonstration showing local model execution, route verification, and handling of superseded cases:

* **Demo Video Link:** [(https://drive.google.com/file/d/1YzykojG3yuUghEFX1mmsoUaa7GjfVUgm/view?usp=sharing)]

---
## 🚀 Quick Start & Installation

1. **Clone the Repository:**
   ```bash
   git clone [https://github.com/shashi-codes53/tantrabodh-rag-agent](https://github.com/shashi-codes53/tantrabodh-rag-agent)
   cd tantrabodh-rag-agent