import os
import re
import requests
from flask import Flask, jsonify, request, send_from_directory
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder=".")

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

# Search is restricted to established public-health and medical information sites.
TRUSTED_DOMAINS = [
    "who.int",
    "nhs.uk",
    "medlineplus.gov",
    "cdc.gov",
    "health.gov",
    "health.gov.in",
    "mohfw.gov.in",
    "ncdc.mohfw.gov.in",
    "mayoclinic.org",
]

SYSTEM_PROMPT = """You are HealAura, an educational health-information assistant.
Use ONLY the supplied web search results for current or factual medical claims.
Do not diagnose, prescribe, recommend a personal medication dose, or claim certainty.
Do not replace a clinician. Explain uncertainty and encourage the user to involve
a parent/guardian or qualified healthcare professional when appropriate.
If the sources do not answer the question, say that clearly rather than guessing.
For emergency warning signs, advise contacting local emergency services promptly.
Write in clear, calm, age-appropriate language. Never invent sources or URLs.
Mention that your answer is general information, not a medical diagnosis.
"""

def search_web(question):
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY is not configured on the server.")

    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": TAVILY_API_KEY,
            "query": question,
            "search_depth": "advanced",
            "max_results": 6,
            "include_domains": TRUSTED_DOMAINS,
            "include_answer": False
        },
        timeout=25
    )
    response.raise_for_status()
    results = response.json().get("results", [])

    clean_results = []
    for item in results:
        url = item.get("url", "")
        # Only retain HTTPS URLs from the trusted domain list.
        if not url.startswith("https://"):
            continue
        host = re.sub(r"^https://", "", url).split("/")[0].lower()
        if not any(host == domain or host.endswith("." + domain) for domain in TRUSTED_DOMAINS):
            continue
        clean_results.append({
            "title": item.get("title", "Health information source"),
            "url": url,
            "content": item.get("content", "")[:5000]
        })
    return clean_results

def generate_answer(question, sources):
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not configured on the server.")
    if not sources:
        raise RuntimeError("No suitable trusted sources were found for this question.")

    source_text = "\n\n".join(
        f"TITLE: {s['title']}\nURL: {s['url']}\nCONTENT: {s['content']}"
        for s in sources
    )

    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": OPENAI_MODEL,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content":
                    f"Question: {question}\n\nTrusted web search results:\n{source_text}\n\n"
                    "Answer using the supplied results. Do not make unsupported claims."
                }
            ]
        },
        timeout=45
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()

@app.get("/")
def home():
    return send_from_directory(".", "HealAura_PLUS.html")

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "web_search_configured": bool(TAVILY_API_KEY),
        "ai_configured": bool(OPENAI_API_KEY)
    })

@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("message", "")).strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400
    if len(question) > 1500:
        return jsonify({"error": "Please keep your question under 1,500 characters."}), 400

    # Greetings don't need a web search.
    if re.fullmatch(r"(hi|hello|hey|good morning|good afternoon|good evening)[!. ]*", question, re.I):
        return jsonify({
            "answer": "Hello! I'm HealAura. Ask me a health or wellbeing question and I'll look for current information from trusted sources.",
            "sources": []
        })

    try:
        sources = search_web(question)
        answer = generate_answer(question, sources)
        return jsonify({
            "answer": answer,
            "sources": [{"title": s["title"], "url": s["url"]} for s in sources]
        })
    except requests.Timeout:
        return jsonify({"error": "A search or AI service timed out. Please try again."}), 504
    except requests.RequestException:
        app.logger.exception("External API request failed")
        return jsonify({"error": "A connected search or AI service is temporarily unavailable."}), 502
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        app.logger.exception("Unexpected chat error")
        return jsonify({"error": "HealAura could not create an answer right now."}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
