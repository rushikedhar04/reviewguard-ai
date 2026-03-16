"""
ReviewGuard AI — Flask Web Application
Run:  python app.py
Then open: http://localhost:5000
"""

import os
import csv
import json
from flask import Flask, render_template, request, jsonify

# Import our agents (same directory)
from agents import detect_fake_review, analyze_reviews_batch, MOCK_MODE, NOVA_MODEL

app = Flask(__name__)


@app.route("/")
def home():
    return render_template(
        "dashboard.html",
        mock_mode=MOCK_MODE,
        nova_model=NOVA_MODEL,
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    POST /analyze
    Body (JSON):
    {
        "review_text": "...",
        "reviewer_data": {
            "account_age_days":      int,
            "total_reviews":         int,
            "five_star_percentage":  int,
            "verified_purchases":    int
        }
    }
    Returns full analysis dict as JSON.
    """
    try:
        data          = request.get_json(force=True)
        review_text   = data.get("review_text", "").strip()
        reviewer_data = data.get("reviewer_data", {})

        if not review_text:
            return jsonify({"error": "review_text is required"}), 400

        result = detect_fake_review(review_text, reviewer_data)
        return jsonify(result)

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/analyze-batch", methods=["POST"])
def analyze_batch():
    """
    POST /analyze-batch
    Loads sample_reviews.csv, runs all 25 reviews through both agents,
    and returns a full results list plus summary statistics.
    """
    try:
        csv_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), "sample_reviews.csv")
        rows = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append(row)

        result = analyze_reviews_batch(rows)
        return jsonify(result)

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "mock_mode": MOCK_MODE, "model": NOVA_MODEL})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n{'='*55}")
    print("  🛡️  ReviewGuard AI is starting...")
    print(f"  Mode  : {'MOCK (demo mode)' if MOCK_MODE else 'LIVE (AWS Bedrock)'}")
    print(f"  Model : {NOVA_MODEL}")
    print(f"  URL   : http://127.0.0.1:{port}")
    print(f"{'='*55}\n")
    app.run(debug=True, host="0.0.0.0", port=port)
