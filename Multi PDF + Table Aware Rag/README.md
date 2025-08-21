
# CrossDocRAG – Multi-Document Q&A with Text & Table Extraction

**CrossDocRAG** is a multi-document Q&A system using LangChain, FAISS, HuggingFace embeddings, and DeepSeek LLM. 
It processes multiple PDFs, extracts text and tables, stores them in a vector database, and provides natural language answers across all documents.

---

## Features
- Multi-PDF support for cross-document querying.
- Table extraction using Camelot.
- Hybrid retrieval combining text and tables.
- LLM-powered answers with DeepSeek.

---

## Installation

### 1. Clone Repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Setup Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Configuration
Create a `.env` file in project root:
```ini
DEEPSEEK_API_KEY=your_deepseek_api_key_here
```

---

## Usage
1. Add your PDFs to the project directory and list them in `main.py`:
   ```python
   pdf_files = ["companyA.pdf", "companyB.pdf"]
   ```
2. Run the script:
   ```bash
   python main.py
   ```
3. Ask questions in the terminal and get AI-powered answers.

---

## Requirements
See `requirements.txt` for dependencies.

---

## License
Open-source for personal and educational use.
