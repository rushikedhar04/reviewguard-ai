"""
ReviewGuard AI - Core Agent Logic
Powered by Amazon Nova 2 Lite via Amazon Bedrock

Agents:
  Agent 2: Language Expert    - Detects fake language patterns via Nova 2 Lite
  Agent 4: Reviewer Profiler  - Analyzes reviewer metadata for suspicious behavior
  Orchestrator                - Combines agent scores into a final decision
"""

import boto3
import json
import os
import re

# ─── Configuration ───────────────────────────────────────────────────────────

AWS_REGION   = os.environ.get("AWS_REGION", "us-east-1")
NOVA_MODEL   = "us.amazon.nova-2-lite-v1:0"  # Amazon Nova 2 Lite (required for hackathon)
MOCK_MODE    = os.environ.get("MOCK_MODE", "true").lower() == "true"

# ─── Bedrock Client ──────────────────────────────────────────────────────────

def get_bedrock_client():
    """Return a Bedrock Runtime client using env credentials or ~/.aws config."""
    return boto3.client(
        service_name="bedrock-runtime",
        region_name=AWS_REGION,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
    )


def call_nova(prompt: str, max_tokens: int = 600, temperature: float = 0.3) -> str:
    """
    Call Amazon Nova Lite via the Bedrock Converse API.
    Falls back to mock responses when MOCK_MODE=true.
    """
    if MOCK_MODE:
        return _mock_nova_response(prompt)

    client = get_bedrock_client()
    response = client.converse(
        modelId=NOVA_MODEL,
        messages=[
            {"role": "user", "content": [{"text": prompt}]}
        ],
        inferenceConfig={
            "maxTokens": max_tokens,
            "temperature": temperature,
        },
    )
    return response["output"]["message"]["content"][0]["text"]


def _score_text_algorithmically(review: str) -> dict:
    """
    NLP-lite heuristic scorer used in mock mode for any review not
    matched by the preset patterns.  Produces realistic scores across
    the full 0-100 range without calling AWS.
    """
    text   = review.lower()
    words  = text.split()
    wcount = len(words)
    score  = 30          # neutral baseline
    signals = []

    # ── FAKE SIGNALS (push score up) ──────────────────────────────────────────

    # Exclamation marks — hallmark of bot / incentivised reviews
    excl = review.count("!")
    if excl >= 6:
        score += 40
        signals.append(f"{excl} exclamation marks — strong bot-writing indicator")
    elif excl >= 3:
        score += 25
        signals.append(f"{excl} exclamation marks — template writing pattern")
    elif excl >= 1:
        score += 10

    # Generic hollow superlatives
    fake_phrases = [
        "amazing", "incredible", "best ever", "best purchase", "life changing",
        "highly recommend", "must buy", "love love", "absolutely love",
        "excellent quality", "fantastic", "best thing", "best product",
        "order again", "buy now", "buy it now", "best seller",
    ]
    hits = [p for p in fake_phrases if p in text]
    if len(hits) >= 3:
        score += 35
        signals.append(f"Multiple hollow superlatives: '{hits[0]}', '{hits[1]}'")
    elif len(hits) == 2:
        score += 20
        signals.append(f"Generic praise detected: '{hits[0]}', '{hits[1]}'")
    elif len(hits) == 1:
        score += 10

    # Shipping speed mentioned in a product review (off-topic = bot signal)
    if any(p in text for p in ("fast shipping", "quick delivery", "arrived fast", "quick shipping")):
        score += 10
        signals.append("Shipping speed mentioned instead of product quality — bot pattern")

    # Star rating written out in text body
    if "5 stars" in text or "five stars" in text:
        score += 15
        signals.append("Star rating written in review body — common automated-review pattern")

    # Very short reviews with no substance
    if wcount < 8:
        score += 25
        signals.append(f"Extremely short review ({wcount} words) — no product detail")
    elif wcount < 15:
        score += 10

    # ── LEGITIMATE SIGNALS (push score down) ──────────────────────────────────

    # Long detailed review (genuine buyers write more)
    if wcount > 80:
        score -= 25
        signals.append(f"Detailed review ({wcount} words) — genuine usage experience")
    elif wcount > 40:
        score -= 12

    # Specific time references ("3 months", "5 days", "2 weeks")
    if re.search(r"\d+\s*(months?|weeks?|days?|years?)", text):
        score -= 15
        signals.append("Specific time reference — indicates real-world usage")

    # Nuanced language — real buyers acknowledge downsides
    nuance = ["but", "however", "although", "despite", "unfortunately", "except"]
    if any(re.search(r"\b" + w + r"\b", text) for w in nuance):
        score -= 10

    # Mentions of specific problems or complaints
    complaint_words = [
        "issue", "problem", "con:", "cons:", "downside", "disappointed",
        "returned", "broken", "defective", "disconnecting", "stopped working",
        "peeling", "loose", "drips", "annoying",
    ]
    if any(w in text for w in complaint_words):
        score -= 15
        signals.append("Specific complaint mentioned — genuine reviewer signal")

    # Product comparisons (real buyers reference previous products)
    if any(p in text for p in ("replaced my", "compared to", "better than my", "upgrade from")):
        score -= 10

    score = max(5, min(95, score))

    if not signals:
        signals.append("No strong authenticity signals — borderline case")

    return {
        "risk_score": score,
        "is_fake":    score > 60,
        "reason":     " | ".join(signals[:2]),
    }


def _mock_nova_response(prompt: str) -> str:
    """
    Mock responses for demo mode (no AWS needed).
    Known preset reviews get deterministic scores; everything else
    is scored by the algorithmic heuristic above.
    """
    match  = re.search(r'Review to analyze:\s*"""(.*?)"""', prompt, re.DOTALL | re.IGNORECASE)
    review = match.group(1).strip() if match else prompt
    rl     = review.lower()

    # ── Preset 1: Obvious fake ──────────────────────────────────────────────
    if rl.count("!") >= 3 and any(w in rl for w in ("amazing", "best", "incredible", "awesome")):
        return json.dumps({
            "risk_score": 92,
            "is_fake":    True,
            "reason":     "Excessive exclamation marks, generic superlatives ('Amazing', 'Best ever'), "
                          "no product-specific details — classic bot-writing pattern.",
        })

    # ── Preset 2: Suspicious ────────────────────────────────────────────────
    if "good product" in rl or "works as described" in rl or "happy with purchase" in rl:
        return json.dumps({
            "risk_score": 52,
            "is_fake":    False,
            "reason":     "Generic phrasing with no specific product details ('works as described', "
                          "'happy with purchase'). Moderate risk — could be real but lacks authenticity signals.",
        })

    # ── Preset 3: Legitimate ────────────────────────────────────────────────
    if any(w in rl for w in ("charger", "iphone", "fast charging", "durable", "cable")):
        return json.dumps({
            "risk_score": 12,
            "is_fake":    False,
            "reason":     "Contains specific product details (model, usage duration, minor complaint). "
                          "Balanced sentiment is consistent with a genuine verified purchase.",
        })

    # ── All other reviews → algorithmic scoring (used for batch mode) ───────
    return json.dumps(_score_text_algorithmically(review))


# ─── Agent 2: Language Expert ────────────────────────────────────────────────

def analyze_review_language(review_text: str) -> dict:
    """
    Agent 2 — Language Expert
    Sends the review to Amazon Nova 2 Lite and asks it to score fake language patterns.

    Returns:
        {
            "risk_score":  int   0-100,
            "is_fake":     bool,
            "reason":      str,
            "agent":       "Language Expert"
        }
    """
    prompt = f"""You are an expert at detecting fake Amazon product reviews.

Analyze the review below and determine whether it is FAKE or REAL based on:
- Generic language with no specific product details
- Template patterns (e.g., "Amazing product!!!", "Best thing ever!!!")
- Unusual sentiment vs. star-rating mismatch
- Bot-like writing: repetitive phrasing, excessive punctuation, hollow praise
- Overly formal or unnatural English

Review to analyze:
\"\"\"{review_text}\"\"\"

Respond with ONLY a valid JSON object, no extra text:
{{
  "risk_score": <integer 0-100, where 100 = definitely fake>,
  "is_fake": <true or false>,
  "reason": "<one or two sentences explaining the key signals>"
}}"""

    raw = call_nova(prompt)

    # Safely extract the JSON block in case Nova adds prose around it
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
        else:
            result = {"risk_score": 50, "is_fake": False, "reason": "Could not parse response."}

    result["agent"] = "Language Expert"
    result["model"] = "Amazon Nova 2 Lite (mock)" if MOCK_MODE else f"Amazon Nova 2 Lite ({NOVA_MODEL})"
    return result


# ─── Agent 4: Reviewer Profiler ──────────────────────────────────────────────

def analyze_reviewer_profile(reviewer_data: dict) -> dict:
    """
    Agent 4 — Reviewer Profiler
    Rule-based analysis of reviewer metadata.  No LLM call needed for this agent.

    reviewer_data keys:
        account_age_days    (int)  — days since account creation
        total_reviews       (int)  — lifetime review count
        five_star_percentage (int) — % of all reviews that are 5-star
        verified_purchases  (int)  — number of verified purchase reviews

    Returns:
        {
            "risk_score":  int   0-100,
            "is_fake":     bool,
            "reason":      str,
            "agent":       "Reviewer Profiler"
        }
    """
    score   = 0
    reasons = []

    age    = reviewer_data.get("account_age_days",      365)
    total  = reviewer_data.get("total_reviews",           1)
    pct5   = reviewer_data.get("five_star_percentage",   70)
    vp     = reviewer_data.get("verified_purchases",      1)

    # Signal 1 — Brand-new account with abnormally high review velocity
    if age < 30 and total > 50:
        score += 40
        reasons.append(f"New account ({age}d old) with {total} reviews — suspicious velocity")
    elif age < 60 and total > 100:
        score += 25
        reasons.append(f"Young account ({age}d old) with {total} reviews — elevated velocity")

    # Signal 2 — Near-perfect 5-star record
    if pct5 >= 98:
        score += 30
        reasons.append(f"{pct5}% five-star rating — statistically improbable for genuine reviewer")
    elif pct5 >= 90:
        score += 15
        reasons.append(f"{pct5}% five-star rating — unusually high positivity")

    # Signal 3 — Many reviews but almost no verified purchases
    if total > 10 and vp == 0:
        score += 30
        reasons.append(f"{total} reviews with 0 verified purchases — unverified review farm pattern")
    elif total > 20 and vp / total < 0.1:
        score += 15
        reasons.append(f"Only {vp}/{total} reviews are verified purchases — low trust ratio")

    score = min(score, 100)

    return {
        "risk_score": score,
        "is_fake":    score > 60,
        "reason":     " | ".join(reasons) if reasons else "No suspicious patterns detected.",
        "agent":      "Reviewer Profiler",
        "model":      "Rule-based heuristics (no LLM)",
    }


# ─── Master Orchestrator ─────────────────────────────────────────────────────

def detect_fake_review(review_text: str, reviewer_data: dict) -> dict:
    """
    Master Orchestrator — combines Agent 2 and Agent 4 into one decision.

    Returns full analysis dict suitable for JSON serialisation.
    """
    lang_result     = analyze_review_language(review_text)
    reviewer_result = analyze_reviewer_profile(reviewer_data)

    lang_score     = lang_result["risk_score"]
    reviewer_score = reviewer_result["risk_score"]

    # Weighted combination: language carries slightly more weight for text analysis
    final_score = round(lang_score * 0.55 + reviewer_score * 0.45, 1)

    if final_score < 30:
        decision = "LEGITIMATE"
        action   = "✅ APPROVE — Publish review"
        color    = "green"
        badge    = "low"
    elif final_score < 60:
        decision = "SUSPICIOUS"
        action   = "⚠️ HOLD — Route to human reviewer"
        color    = "orange"
        badge    = "medium"
    else:
        decision = "FAKE"
        action   = "🚫 REJECT — Remove review immediately"
        color    = "red"
        badge    = "high"

    return {
        "final_score": final_score,
        "decision":    decision,
        "action":      action,
        "color":       color,
        "risk_badge":  badge,
        "mock_mode":   MOCK_MODE,
        "agents": {
            "language_expert": {
                "score":  lang_score,
                "fake":   lang_result["is_fake"],
                "reason": lang_result["reason"],
                "model":  lang_result.get("model", ""),
            },
            "reviewer_profiler": {
                "score":  reviewer_score,
                "fake":   reviewer_result["is_fake"],
                "reason": reviewer_result["reason"],
                "model":  reviewer_result.get("model", ""),
            },
        },
    }


# ─── Batch Processor ────────────────────────────────────────────────────────

def analyze_reviews_batch(reviews: list) -> dict:
    """
    Run every review in the list through the full detection pipeline.

    Each item in `reviews` must have:
        review_text, account_age_days, total_reviews,
        five_star_percentage, verified_purchases
        (plus any extra fields that are passed through unchanged)

    Returns:
        {
            "results": [ { ...original fields + analysis fields } ],
            "summary": { "total", "fake", "suspicious", "legitimate" }
        }
    """
    results = []
    for row in reviews:
        reviewer_data = {
            "account_age_days":     int(row.get("account_age_days",    365)),
            "total_reviews":        int(row.get("total_reviews",         1)),
            "five_star_percentage": int(row.get("five_star_pct",        70)),
            "verified_purchases":   int(row.get("verified_purchases",    1)),
        }
        analysis = detect_fake_review(row["review_text"], reviewer_data)
        results.append({
            "id":               row.get("id", ""),
            "product":          row.get("product", ""),
            "review_text":      row["review_text"],
            "final_score":      analysis["final_score"],
            "decision":         analysis["decision"],
            "color":            analysis["color"],
            "risk_badge":       analysis["risk_badge"],
            "language_score":   analysis["agents"]["language_expert"]["score"],
            "reviewer_score":   analysis["agents"]["reviewer_profiler"]["score"],
            "language_reason":  analysis["agents"]["language_expert"]["reason"],
            "reviewer_reason":  analysis["agents"]["reviewer_profiler"]["reason"],
        })

    fake_count       = sum(1 for r in results if r["decision"] == "FAKE")
    suspicious_count = sum(1 for r in results if r["decision"] == "SUSPICIOUS")
    legit_count      = sum(1 for r in results if r["decision"] == "LEGITIMATE")

    return {
        "results": results,
        "summary": {
            "total":      len(results),
            "fake":       fake_count,
            "suspicious": suspicious_count,
            "legitimate": legit_count,
        },
    }


# ─── Quick CLI test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    SAMPLES = [
        {
            "label": "OBVIOUS FAKE",
            "review": "Amazing product!!! Best thing ever!!! Highly recommend!!! 5 stars!!!",
            "reviewer": {"account_age_days": 3, "total_reviews": 150,
                         "five_star_percentage": 100, "verified_purchases": 0},
        },
        {
            "label": "SUSPICIOUS",
            "review": "Good product, works as described. Happy with purchase.",
            "reviewer": {"account_age_days": 15, "total_reviews": 50,
                         "five_star_percentage": 90, "verified_purchases": 10},
        },
        {
            "label": "LEGITIMATE",
            "review": ("I bought this charger for my iPhone 13 Pro. It charges fast and the "
                       "cable is durable. Had it for 3 months, still working great. Only issue "
                       "is it gets slightly warm during fast charging but that seems normal. "
                       "Would buy again."),
            "reviewer": {"account_age_days": 730, "total_reviews": 12,
                         "five_star_percentage": 60, "verified_purchases": 12},
        },
    ]

    for sample in SAMPLES:
        result = detect_fake_review(sample["review"], sample["reviewer"])
        print(f"\n{'='*60}")
        print(f"Sample : {sample['label']}")
        print(f"Score  : {result['final_score']}/100")
        print(f"Decision: {result['decision']}")
        print(f"Action : {result['action']}")
        print(f"  Language Expert  ({result['agents']['language_expert']['score']}/100): "
              f"{result['agents']['language_expert']['reason']}")
        print(f"  Reviewer Profiler ({result['agents']['reviewer_profiler']['score']}/100): "
              f"{result['agents']['reviewer_profiler']['reason']}")
