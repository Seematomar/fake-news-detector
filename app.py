import re
from flask import Flask, render_template, request, jsonify
from transformers import pipeline
from ddgs import DDGS
import requests

class GoogleTranslater:
    def__init__(self, source='auto' , target='en'):
                self.source = source
                self.target = target 
    def translate(self , text):
        url = "https://googleapis.com"
        params = {"client": "gtx", "sl": self.source, "tl": self.target, "dt": "t", "q": text}
        res = requests.get(url, params=params, timeout=10).json()
        return "".join([item[0] for item in res[0] if item[0]])

app = Flask(__name__)

# Ultra-Fast & Reliable Fact-Checking NLI Model (no tiktoken/spm issues)
MODEL_NAME = "cross-encoder/nli-distilroberta-base"

print("Loading Fast Fact-Checking AI Model...")
nli_checker = pipeline(
    "text-classification",
    model=MODEL_NAME,
    device=-1
)
print("Fast Fact-Checking AI Model Successfully Loaded!")

TRUSTED_DOMAINS = (
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "thehindu.com",
    "indianexpress.com", "ndtv.com", "hindustantimes.com", "indiatimes.com",
    "livemint.com", "pib.gov.in", "aniin.com", "ptinews.com", "wikipedia.org",
    "britannica.com", "who.int", "nasa.gov", "isro.gov.in", "altnews.in",
    "boomlive.in", "factchecker.in", "snopes.com", "politifact.com",
    "aljazeera.com", "cnn.com", "nytimes.com", "theguardian.com",
    "bollywoodhungama.com", "koimoi.com", "pinkvilla.com", "imdb.com", "variety.com"
)

DEBUNK_KEYWORDS = (
    "fact check", "fake news", "false claim", "hoax", "misleading",
    "debunked", "not true", "viral claim is false", "rumour", "fabricated"
)

HINGLISH_REPLACEMENTS = [
    (r"\bko\b", "on"),
    (r"\bme\b|\bmein\b", "in"),
    (r"\bka\b|\bki\b|\bke\b", "of"),
    (r"\bhui thi\b|\bhua tha\b|\bhue the\b|\bhuwa tha\b", "was"),
    (r"\bhogi\b|\bhoga\b|\bhonge\b", "will be"),
    (r"\bhai\b|\bhain\b", "is"),
    (r"\bnhi\b|\bnahi\b", "not"),
    (r"\brelease hui\b|\brelease hua\b", "released"),
]

def clean_and_translate(text):
    cleaned = text.strip()
    temp = cleaned
    for pattern, repl in HINGLISH_REPLACEMENTS:
        temp = re.sub(pattern, repl, temp, flags=re.IGNORECASE)

    try:
        translated = GoogleTranslator(source="auto", target="en").translate(temp)
        if translated:
            return translated
    except Exception:
        pass
    return temp

def extract_date_tokens(text):
    months = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)"
    matches = re.findall(rf"\b(?:\d{{1,2}}\s+{months}|{months}\s+\d{{1,2}}|\d{{4}})\b", text.lower())
    return set(matches)

def extract_keywords(text):
    stop = {
        "the", "is", "was", "were", "are", "on", "in", "at", "of", "and", "or",
        "to", "a", "an", "that", "this", "for", "with", "by", "from", "as",
        "released", "release", "news", "true", "false", "fact", "check", "india"
    }
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())
    return [w for w in words if w not in stop]

def fetch_fast_evidence(claim_en):
    evidence_list = []
    seen = set()

    keywords = extract_keywords(claim_en)
    short_query = " ".join(keywords[:7]) if keywords else claim_en[:120]

    try:
        with DDGS() as ddgs:
            try:
                news_results = list(ddgs.news(short_query, region="in-en", max_results=4))
                for item in news_results:
                    title = item.get("title", "").strip()
                    body = item.get("body", "").strip()
                    url = item.get("url", "").lower()
                    combined = f"{title}. {body}".strip()
                    if len(combined) > 20 and combined not in seen:
                        seen.add(combined)
                        evidence_list.append({
                            "text": combined[:400],
                            "title": title,
                            "trusted": any(d in url for d in TRUSTED_DOMAINS),
                            "debunk": any(w in combined.lower() for w in DEBUNK_KEYWORDS)
                        })
            except Exception:
                pass

            web_results = list(ddgs.text(claim_en[:150], region="in-en", max_results=4))
            for item in web_results:
                title = item.get("title", "").strip()
                body = item.get("body", "").strip()
                href = item.get("href", "").lower()
                combined = f"{title}. {body}".strip()
                if len(combined) > 20 and combined not in seen:
                    seen.add(combined)
                    evidence_list.append({
                        "text": combined[:400],
                        "title": title,
                        "trusted": any(d in href for d in TRUSTED_DOMAINS),
                        "debunk": any(w in combined.lower() for w in DEBUNK_KEYWORDS)
                    })
    except Exception as e:
        print("Search Error:", e)

    evidence_list.sort(key=lambda x: x["trusted"], reverse=True)
    return evidence_list[:5]

def verify_claim(claim_en, evidence_list):
    if not evidence_list:
        return "FAKE", 60.0, "No live sources found confirming this claim."

    claim_dates = extract_date_tokens(claim_en)
    claim_keywords = set(extract_keywords(claim_en))

    best_support = 0.0
    best_contradict = 0.0
    support_title = evidence_list[0]["title"]
    contradict_title = evidence_list[0]["title"]
    debunk_hits = 0

    # RoBERTa NLI expects text pair format {"text": premise, "text_pair": hypothesis}
    pairs = [{"text": ev["text"], "text_pair": claim_en[:300]} for ev in evidence_list]
    batch_outputs = nli_checker(pairs, top_k=None, truncation=True, max_length=384)

    for ev, scores in zip(evidence_list, batch_outputs):
        weight = 1.15 if ev["trusted"] else 1.0
        if ev["debunk"]:
            debunk_hits += 1

        score_map = {s["label"].lower(): float(s["score"]) for s in scores}
        entail = score_map.get("entailment", 0.0) * weight
        contra = score_map.get("contradiction", 0.0) * weight

        ev_lower = ev["text"].lower()
        ev_dates = extract_date_tokens(ev_lower)
        keyword_overlap = sum(1 for kw in claim_keywords if kw in ev_lower)

        if claim_dates and (claim_dates & ev_dates) and keyword_overlap >= max(1, len(claim_keywords) // 2):
            if not ev["debunk"]:
                entail = max(entail, 0.88)

        if entail > best_support:
            best_support = entail
            support_title = ev["title"]

        if contra > best_contradict:
            best_contradict = contra
            contradict_title = ev["title"]

    if debunk_hits >= 2 and best_contradict >= 0.45:
        return "FAKE", round(min(98.5, max(78.0, best_contradict * 85)), 2), f"Debunked by fact-check sources ({contradict_title})."

    if best_support >= 0.58:
        conf = round(min(99.0, max(68.0, (best_support / 1.15) * 100)), 2)
        return "REAL", conf, f"Verified with live sources: {support_title}"

    if best_contradict > best_support and best_contradict >= 0.58:
        conf = round(min(99.0, max(66.0, (best_contradict / 1.15) * 100)), 2)
        return "FAKE", conf, f"Contradicted by sources: {contradict_title}"

    if best_support >= best_contradict:
        return "REAL", round(min(74.0, max(55.0, best_support * 75)), 2), f"Matched with web results: {support_title}"
    else:
        return "FAKE", round(min(74.0, max(55.0, best_contradict * 75)), 2), f"Conflicting with web results: {contradict_title}"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    news = str(data.get("news", "")).strip()

    if len(news) < 8:
        return jsonify({
            "error": "Please enter at least 8 characters to check."
        }), 400

    if len(news) > 10000:
        return jsonify({
            "error": "News is too long. Maximum 10000 characters."
        }), 400

    try:
        claim_en = clean_and_translate(news)
        evidence = fetch_fast_evidence(claim_en)
        prediction, confidence, reason = verify_claim(claim_en, evidence)

        return jsonify({
            "success": True,
            "prediction": prediction,
            "confidence": confidence,
            "message": reason
        })

    except Exception as error:
        print("Fact-Check Error:", error)
        return jsonify({
            "error": "Unable to verify news right now. Check your internet connection."
        }), 500

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
