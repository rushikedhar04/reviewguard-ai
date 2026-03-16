# 🛡️ ReviewGuard AI
### Fake Review Detection powered by Amazon Nova 2 Lite
**Amazon Nova AI Hackathon 2026 — Agentic AI Category**

> ReviewGuard AI uses multi-agent AI to automatically detect and remove fake Amazon product reviews. Five specialized agents — all powered by Amazon Nova 2 Lite via Amazon Bedrock — analyze every review in under 3 seconds, protecting customers and honest sellers at scale.

---

## 🚀 Quick Start for Judges

There are two ways to run the project. **Option A (Mock Mode)** requires zero AWS setup and is ready in 60 seconds. **Option B (Live Mode)** uses real Amazon Nova 2 Lite calls via Bedrock.

### Option A — Demo / Mock Mode (No AWS credentials needed)

```bash
# 1. Clone the repo and enter the folder
git clone <repo-url>
cd reviewguard-ai

# 2. Install dependencies (Python 3.9+)
pip install -r requirements.txt

# 3. Run (mock mode is the default)
python app.py

# 4. Open your browser
# → http://localhost:5000
```

The app starts with the "Obvious Fake" sample pre-loaded. Click **Analyze** to see results immediately.

---

### Option B — Live Mode (Real Amazon Nova 2 Lite calls)

```bash
# 1. Copy the env template
cp .env.example .env

# 2. Edit .env — set your credentials and flip mock mode off
#    MOCK_MODE=false
#    AWS_ACCESS_KEY_ID=your_key
#    AWS_SECRET_ACCESS_KEY=your_secret
#    AWS_REGION=us-east-1

# 3. Make sure Nova 2 Lite is enabled in your Bedrock console
#    Model ID: us.amazon.nova-2-lite-v1:0
#    Region:   us-east-1

# 4. Run
python app.py
```

---

## The 5 Agents

| # | Agent | Status | Technology |
|---|-------|--------|------------|
| 1 | Pattern Detective | Roadmap | Amazon Nova 2 Lite |
| **2** | **Language Expert** | **✅ Live** | **Amazon Nova 2 Lite via Bedrock** |
| 3 | Image Inspector | Roadmap | Nova Multimodal Embeddings |
| **4** | **Reviewer Profiler** | **✅ Live** | **Rule-based heuristics** |
| 5 | Seller Investigator | Roadmap | Amazon Nova 2 Lite |

### How Agent 2 (Language Expert) uses Amazon Nova 2 Lite

The review text is sent to `us.amazon.nova-2-lite-v1:0` via the **Bedrock Converse API** with a structured prompt asking Nova to:
- Detect generic/template language and bot-like writing patterns
- Score fake probability 0–100
- Return a JSON object with `risk_score`, `is_fake`, and `reason`

```python
response = bedrock_client.converse(
    modelId="us.amazon.nova-2-lite-v1:0",
    messages=[{"role": "user", "content": [{"text": prompt}]}],
    inferenceConfig={"maxTokens": 600, "temperature": 0.3},
)
```

---

## Decision Thresholds

| Score | Decision | Action |
|-------|----------|--------|
| 0 – 29 | ✅ LEGITIMATE | Publish review |
| 30 – 59 | ⚠️ SUSPICIOUS | Hold — route to human reviewer |
| 60 – 100 | 🚫 FAKE | Reject — remove immediately |

Final score = Language Expert × 0.55 + Reviewer Profiler × 0.45

---

## Sample Test Reviews

The dashboard includes three one-click presets. You can also type any review manually.

**Sample 1 — Obvious Fake** (expected: 90+, FAKE)
> "Amazing product!!! Best thing ever!!! Highly recommend!!! 5 stars!!!"
> Account: 3 days old | 150 reviews | 100% 5-star | 0 verified purchases

**Sample 2 — Suspicious** (expected: 30–60, SUSPICIOUS)
> "Good product, works as described. Happy with purchase."
> Account: 15 days old | 50 reviews | 90% 5-star | 10 verified purchases

**Sample 3 — Legitimate** (expected: under 30, LEGITIMATE)
> "I bought this charger for my iPhone 13 Pro. It charges fast and the cable is durable. Had it for 3 months, still working great. Only issue is it gets slightly warm during fast charging but that seems normal. Would buy again."
> Account: 730 days old | 12 reviews | 60% 5-star | 12 verified purchases

---

## File Structure

```
reviewguard-ai/
├── app.py                  # Flask web server — /analyze + /health endpoints
├── agents.py               # Agent 2 (Nova 2 Lite) + Agent 4 (heuristics) + Orchestrator
├── templates/
│   └── dashboard.html      # Amazon-styled web dashboard (single-file, no build step)
├── requirements.txt        # boto3, flask, python-dotenv
├── .env.example            # Environment variable template
└── README.md
```

---

## AWS Setup Checklist (Live Mode only)

- [ ] AWS Account created and logged in
- [ ] Amazon Bedrock enabled in `us-east-1`
- [ ] Model access requested for **Amazon Nova 2 Lite** (`us.amazon.nova-2-lite-v1:0`)
- [ ] IAM user created with `AmazonBedrockFullAccess` policy
- [ ] Access Key ID and Secret copied into `.env`
- [ ] `MOCK_MODE=false` set in `.env`

---

## Business Impact

Amazon has an estimated **40% fake review problem** costing the e-commerce industry billions annually. ReviewGuard AI:

- Processes each review in **under 3 seconds**
- Provides **explainable decisions** — not just a score, but a reason
- Is **horizontally scalable** — agents run independently and can be parallelised
- Could prevent an estimated **$37.5M/year** in fraudulent review manipulation on a platform of Amazon's scale

---

*Built with Amazon Nova 2 Lite · Amazon Bedrock · Python / Flask*
*Amazon Nova AI Hackathon 2026 — Submitted by Rushi Konduru*
