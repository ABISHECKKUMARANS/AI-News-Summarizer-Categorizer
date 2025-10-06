from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
import requests
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# ---------------------------
# FastAPI app setup
# ---------------------------
app = FastAPI(title="AI News Summarizer & Categorizer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# API Keys and Models
# ---------------------------
NEWS_API_KEY = "**************************"

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
qa_pipeline = pipeline(
    "question-answering",
    model="distilbert/distilbert-base-cased-distilled-squad",
    tokenizer="distilbert/distilbert-base-cased-distilled-squad"
)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------
# FAISS Setup
# ---------------------------
dimension = 384  
index = faiss.IndexFlatL2(dimension)
context_store = []  

@app.get("/")
def home():
    return {"message": "✅ AI News Summarizer Running"}

# ---------------------------
# Fetch and Summarize News
# ---------------------------
@app.get("/news")
def get_news(q: str = Query(..., description="Keyword to search news")):
    """Fetch news by keyword and summarize"""
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": q,
        "apiKey": NEWS_API_KEY,
        "language": "en",
        "pageSize": 10,
        "sortBy": "publishedAt"
    }
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return {"error": f"Failed to fetch news: {response.status_code}"}

    articles = response.json().get("articles", [])
    summarized_news = []
    context_store.clear()
    index.reset()

    for idx, article in enumerate(articles[:5], start=1):
        content = article.get("description") or article.get("content") or ""
        try:
            summary = summarizer(content, max_length=120, min_length=30, do_sample=False)
            summary = summary[0]['summary_text']
        except:
            summary = content

        summarized_news.append({
            "number": idx,
            "title": article.get("title", "No Title"),
            "summary": summary,
            "source": article.get("source", {}).get("name", "Unknown"),
            "url": article.get("url", "#"),
            "content": content
        })

        if content.strip():
            embedding = embedder.encode(content)
            index.add(np.array([embedding]))
            context_store.append(content)

    return {"news": summarized_news}

# ---------------------------
# Follow-up Question Answering
# ---------------------------
@app.get("/ask")
def ask_question(question: str = Query(...)):
    """Answer a follow-up question using semantic search + QA"""
    try:
        q_emb = embedder.encode(question)
        D, I = index.search(np.array([q_emb]), k=1)
        best_context = context_store[I[0][0]] if len(context_store) > 0 else ""
        result = qa_pipeline(question=question, context=best_context)
        answer = result.get('answer', "Sorry, no answer found.")
    except Exception as e:
        answer = f"QA failed: {e}"
    return {"answer": answer}
