# Daily Strategic News Brief Agent

A **\$0/month**, automated AI agent powered by **Google Gemini (`gemini-4-hydrogen` free tier)** that pulls real-time global news from curated **RSS feeds** (no NewsAPI key required), strips subjective opinion and filler, connects the dots across 6 domains for a technology company strategist, renders an executive **PDF**, and emails it every morning via **Gmail SMTP + GitHub Actions**.

## How It Works

1. **Real-Time RSS Ingestion (`src/news_brief/sources/rss.py`)**
   - Pulls live articles from curated wire, tech, finance, security, and policy RSS feeds across 6 strategic domains (`config/brief_config.yaml`).
   - Also includes an optional `NewsAPISource` adapter if you ever choose to add a NewsAPI.org key later.
2. **Deduplication & Corroboration Clustering (`src/news_brief/pipeline/dedup.py`)**
   - Strips tracking parameters, removes duplicates, and clusters multi-outlet coverage of the same event.
   - Deterministically tags stories confirmed by 2+ independent outlets as `CORROBORATED` and preserves canonical source links.
3. **Two-Pass Google Gemini Analysis (`src/news_brief/agent/analyzer.py`)**
   - **Pass 1 (`gemini-2.5-flash`) — Fact Extraction & Neutralization**: Strips loaded adjectives, partisan framing, speculation, and filler; extracts concrete, attributable business facts and rates impact (`HIGH`, `MEDIUM`, `MONITOR`).
   - **Pass 2 (`gemini-2.5-flash`) — Cross-Domain Strategic Synthesis**: Connects non-obvious links *across* stories and domains into an **Executive Snapshot (BLUF)**, **Connecting the Dots** takeaways, **Domain Bottom Lines**, and a **Forward Catalysts & Watchlist**.
   - Enforces strict Pydantic structured outputs (`response_schema`) and automatic retry backoff for free-tier rate limits.
4. **Executive PDF & Email Rendering (`src/news_brief/render/`)**
   - Generates a print-ready US Letter PDF via Jinja2 + WeasyPrint plus an HTML/plain-text inbox summary.
5. **Automated Daily Delivery (`.github/workflows/daily_brief.yml`)**
   - Emails the PDF every morning via SMTP (`STARTTLS` port 587) on GitHub Actions free tier and archives each PDF for 30 days.

## \$0 Setup Guide (5 Minutes)

### Step 1: Get a Free Google Gemini API Key (No Credit Card Needed)
1. Go to https://aistudio.google.com/apikey and sign in with your Google account.
2. Click **Create API key** and copy it.

### Step 2: Create a Gmail App Password (for Sending the Daily PDF)
1. Enable **2-Step Verification** on your Google Account if not already enabled.
2. Visit https://myaccount.google.com/apppasswords.
3. Create an app password named `Daily News Brief` and copy the 16-character password.

### Step 3: Run Locally (Optional Test)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Paste your GEMINI_API_KEY, SMTP_USER, SMTP_PASSWORD, EMAIL_FROM, EMAIL_TO into .env

# Test live RSS + Gemini PDF generation without sending email:
news-brief --no-email

# Test live RSS + Gemini + Gmail delivery:
news-brief
```

### Step 4: Automate Daily Web Page + Emails on GitHub Actions (\$0/Month)
1. Push this folder to a **Public** GitHub repository (GitHub's free plan requires a public repo for GitHub Pages; all API keys and email addresses stay encrypted in GitHub Secrets and are never exposed in the repo or web page, and the page includes `noindex, nofollow` to hide it from search engines).
2. In your repo, go to **Settings → Secrets and variables → Actions → New repository secret** and add:
   - `GEMINI_API_KEY`: Your free Google AI Studio key
   - `SMTP_USER`: Your Gmail address (e.g., `you@gmail.com`)
   - `SMTP_PASSWORD`: Your 16-character Gmail App Password
   - `EMAIL_TO`: Recipient email address(es), comma-separated
3. Open **Actions → Daily Strategic News Brief → Run workflow** to trigger your first run. This automatically creates the `gh-pages` branch with your web edition and daily archive.
4. Enable GitHub Pages (one-time setup): Go to **Settings → Pages** → under **Build and deployment**, set **Source** to **Deploy from a branch**, select **`gh-pages`** and **`/ (root)`**, and click **Save**.
5. Within ~30 seconds, your daily brief web app is live anywhere at `https://<your-username>.github.io/<your-repo-name>/` — and every morning email includes a **"Read Today's Brief Online →"** button plus the PDF attached as backup!
6. To change the daily delivery time, edit the `cron` line in `.github/workflows/daily_brief.yml` (default: `0 11 * * *` = 6:00 AM EST / 7:00 AM EDT).

## Customizing Your Brief
Edit `config/brief_config.yaml` to:
- Tailor `audience_role` and `audience_focus` (e.g., add specific competitors, verticals, or strategic initiatives).
- Add or swap RSS feeds per domain.
- Upgrade `synthesis_model` to `gemini-2.5-pro` if you ever enable pay-as-you-go billing.

## Running Tests
```bash
pytest -v
```
