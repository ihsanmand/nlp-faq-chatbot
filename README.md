# Task 2: Chatbot for FAQs

An NLP-powered FAQ chatbot that preprocesses text with **NLTK** (tokenization, stopword removal, WordNet lemmatization) and matches user queries to the most relevant FAQ using **TF-IDF vectorization + Cosine Similarity**.

## Files
- `faqs.json` — Curated dataset of 21 product/platform FAQs across 6 categories.
- `chatbot.py` — Core `FAQChatbot` class with both CLI and Flask Web UI modes.
- `templates/index.html` — Interactive web chat interface.

## How to Run

### Web Chat UI (Default)
```powershell
..\.venv\Scripts\python.exe chatbot.py
```
Then open `http://127.0.0.1:5000` in your browser.

### Terminal CLI Mode
```powershell
..\.venv\Scripts\python.exe chatbot.py --cli
```
