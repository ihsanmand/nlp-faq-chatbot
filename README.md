# NLP FAQ Chatbot

An intelligent, lightweight **FAQ Chatbot** built with **Python**, **NLTK**, **scikit-learn**, and **Flask**. It preprocesses user questions with natural language processing, ranks them against a structured FAQ knowledge base using **TF-IDF vectorization** and **Cosine Similarity**, and serves answers through both a modern web chat interface and a terminal CLI.

---

## Key Features

- **NLP Text Preprocessing**: Lowercasing, punctuation/noise removal, tokenization (`word_tokenize`), English stopword filtering, and WordNet lemmatization (`WordNetLemmatizer`), with automatic offline fallbacks.
- **Semantic Similarity Matching**: Converts preprocessed FAQ questions and user queries into TF-IDF vectors and computes cosine similarity to identify the best-matching answer.
- **Confidence Threshold & Fallback**: Returns a helpful fallback response when a query falls below the similarity threshold (`0.15` by default) instead of forcing an irrelevant answer.
- **Dual Interaction Modes**:
  - **Web Chat UI**: Responsive dark-themed chat interface built with Flask + HTML/CSS/JS, featuring quick-question chips, category tags, and match confidence scores.
  - **CLI Mode**: Fast terminal chat loop for quick testing and scripting.
- **Easy Customization**: Swap or expand `faqs.json` for any product, company, or domain without changing Python code.

---

## How It Works

1. **Knowledge Base Loading**: Reads question-answer pairs and categories from `faqs.json`.
2. **Preprocessing**: Cleans, tokenizes, removes stopwords, and lemmatizes every FAQ question.
3. **Indexing**: Fits `TfidfVectorizer` on the processed FAQ corpus to build a sparse feature matrix.
4. **Query Matching**: Applies the identical NLP pipeline to each incoming user question, computes `cosine_similarity` against the FAQ matrix, and returns the highest-scoring answer (along with its matched FAQ, category, and confidence score).

---

## Project Structure

```text
nlp-faq-chatbot/
├── chatbot.py              # Core FAQChatbot engine, CLI runner, and Flask server
├── faqs.json               # Curated FAQ dataset (21 Q&A pairs across 6 categories)
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Interactive web chat UI
└── README.md
```

---

## Installation & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Web Chat UI (Default)
```bash
python chatbot.py
```
Open **http://127.0.0.1:5000** in your browser.

Optional flags:
```bash
python chatbot.py --port 8080 --threshold 0.20 --faqs custom_faqs.json
```

### 3. Run in Terminal CLI Mode
```bash
python chatbot.py --cli
```

---

## REST API Endpoints

- `GET /` — Serves the interactive web chat UI.
- `POST /api/chat` — Accepts `{"message": "How do I get an API key?"}` and returns:
  ```json
  {
    "answer": "Log into your dashboard, navigate to Settings -> API Keys...",
    "matched_question": "How do I get an API key?",
    "confidence": 1.0,
    "category": "API & Integration"
  }
  ```
- `GET /api/faqs` — Returns all loaded FAQ entries.

---

## Tech Stack

- **Python 3.11+**
- **NLTK** (Tokenization, Stopwords, WordNet Lemmatization)
- **scikit-learn** (`TfidfVectorizer`, `cosine_similarity`)
- **Flask** (Web UI & REST API)
