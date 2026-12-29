"""
Task 2: FAQ Chatbot using NLTK preprocessing + TF-IDF Cosine Similarity.
Supports both interactive CLI mode and a Flask Web Chat UI.
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or",
    "our", "the", "there", "this", "to", "what", "when", "where", "which",
    "who", "why", "will", "with", "you", "your",
}


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora/tokenizers if not already present."""
    if hasattr(nltk, "pathsec") and hasattr(nltk.pathsec, "ALLOW_PROXIED_FETCH"):
        nltk.pathsec.ALLOW_PROXIED_FETCH = True

    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path_name, pkg_name in resources:
        try:
            nltk.data.find(path_name)
        except LookupError:
            try:
                nltk.download(pkg_name, quiet=True)
            except Exception:
                pass


class FAQChatbot:
    """NLP-powered FAQ Chatbot using NLTK + TF-IDF cosine similarity."""

    def __init__(self, faq_path: str | Path, threshold: float = 0.15) -> None:
        ensure_nltk_resources()
        self.faq_path = Path(faq_path)
        self.threshold = threshold
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words("english"))
        except LookupError:
            self.stop_words = set(FALLBACK_STOPWORDS)

        self.faqs: List[Dict[str, str]] = self._load_faqs()
        self.vectorizer = TfidfVectorizer()
        self.faq_matrix = self._build_index()

    def _load_faqs(self) -> List[Dict[str, str]]:
        with open(self.faq_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not data:
            raise ValueError(f"FAQ file {self.faq_path} must be a non-empty JSON list.")
        return data

    def preprocess(self, text: str) -> str:
        """Clean, tokenize, remove stopwords, and lemmatize input text."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        try:
            tokens = word_tokenize(text)
        except LookupError:
            tokens = text.split()

        cleaned = []
        for tok in tokens:
            if tok not in self.stop_words and len(tok) > 1:
                try:
                    tok = self.lemmatizer.lemmatize(tok)
                except LookupError:
                    pass
                cleaned.append(tok)
        return " ".join(cleaned)

    def _build_index(self):
        processed_questions = [self.preprocess(item["question"]) for item in self.faqs]
        return self.vectorizer.fit_transform(processed_questions)

    def get_response(self, user_query: str) -> Tuple[str, str, float, str]:
        """
        Return (answer, matched_question, confidence, category) for a user query.
        """
        if not user_query or not user_query.strip():
            return (
                "Please type a question so I can help you!",
                "",
                0.0,
                "System",
            )

        processed_query = self.preprocess(user_query)
        if not processed_query:
            return (
                "I couldn't find any meaningful keywords in your question. Could you rephrase it?",
                "",
                0.0,
                "Fallback",
            )

        query_vec = self.vectorizer.transform([processed_query])
        similarities = cosine_similarity(query_vec, self.faq_matrix).flatten()
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])

        if best_score < self.threshold:
            return (
                "I'm sorry, I don't have an exact answer for that in my FAQ database. "
                "Try asking about pricing, API keys, security, account setup, or support.",
                "",
                best_score,
                "Fallback",
            )

        best_faq = self.faqs[best_idx]
        return (
            best_faq["answer"],
            best_faq["question"],
            best_score,
            best_faq.get("category", "General"),
        )


def run_cli(bot: FAQChatbot) -> None:
    print("=" * 60)
    print("  NovaCloud AI - FAQ Chatbot (CLI Mode)")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60)
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Bot: Goodbye! Have a great day.")
            break

        answer, matched_q, score, category = bot.get_response(user_input)
        print(f"Bot [{category} | confidence={score:.2f}]: {answer}")
        if matched_q:
            print(f"    (Matched FAQ: \"{matched_q}\")")


def create_app(bot: FAQChatbot):
    from flask import Flask, jsonify, render_template, request

    template_dir = Path(__file__).parent / "templates"
    app = Flask(__name__, template_folder=str(template_dir))

    @app.route("/")
    def index():
        sample_questions = [item["question"] for item in bot.faqs[:5]]
        return render_template("index.html", sample_questions=sample_questions)

    @app.route("/api/chat", methods=["POST"])
    def chat():
        payload = request.get_json(silent=True) or {}
        message = payload.get("message", "")
        answer, matched_q, score, category = bot.get_response(message)
        return jsonify(
            {
                "answer": answer,
                "matched_question": matched_q,
                "confidence": round(score, 3),
                "category": category,
            }
        )

    @app.route("/api/faqs", methods=["GET"])
    def list_faqs():
        return jsonify(bot.faqs)

    return app


def main() -> None:
    default_faq = Path(__file__).parent / "faqs.json"
    parser = argparse.ArgumentParser(description="Task 2: NLP FAQ Chatbot")
    parser.add_argument("--faqs", type=str, default=str(default_faq), help="Path to FAQs JSON file")
    parser.add_argument("--threshold", type=float, default=0.15, help="Cosine similarity threshold")
    parser.add_argument("--cli", action="store_true", help="Run in terminal CLI mode instead of web UI")
    parser.add_argument("--port", type=int, default=5000, help="Port for Flask web UI")
    args = parser.parse_args()

    bot = FAQChatbot(args.faqs, threshold=args.threshold)
    if args.cli:
        run_cli(bot)
    else:
        app = create_app(bot)
        print(f"Starting FAQ Chatbot Web UI at http://127.0.0.1:{args.port}")
        app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
