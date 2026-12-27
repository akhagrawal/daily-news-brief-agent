# How Your Daily Strategic Intelligence Brief Works

Think of this system as **an automated morning newsroom that lives in the cloud**. Every morning at **11:17 UTC** (6:17 AM EST / 7:17 AM EDT), a virtual computer spins up automatically, gathers hundreds of news articles and podcast episodes, cross-checks overlapping stories, reads the full text, writes a neutral executive brief using Google's **`gemini-4-helium`** AI model, builds a searchable website and PDF, audits its own writing for bias, and emails you the result — all in about **4 to 5 minutes**, with zero manual work on your laptop.

This guide explains how every piece works in plain English, why each engineering decision exists, and what real-world impact it has on the brief you read every morning.

---

## The Big Picture: 6 Stages from Raw News to Your Inbox

```mermaid
flowchart TD
    Trigger["Morning Alarm: GitHub Actions (11:17 UTC)"] --> Restore["Restore Previous Website Archive (gh-pages)"]
    Restore --> S1["Stage 1: Gather Raw News, Podcasts, and Broadcast Corroboration"]
    S1 --> S2["Stage 2: Deduplicate, Cluster, Attach Broadcasts, and Read Full Text"]
    S2 --> S3["Stage 3: Two-Pass AI Analyst (Pass 1 LOW, Dedup, Pass 2 MEDIUM)"]
    S3 --> S4["Stage 4: Build Website, PDF, and Search Index"]
    S4 --> S5["Stage 5: Automated Quality and Bias Audit"]
    S5 --> S6["Stage 6: Publish to GitHub Pages and Send Email"]
```

| Stage | Newsroom Analogy | What Happens | Typical Result |
|---|---|---|---|
| **1. Ingest** | Wire desk & reporters | Pulls articles from 5 independent sources, 7 podcasts, and NPR News Now broadcast headlines | ~270+ raw items |
| **2. Clean & Group** | Assignment editor | Strips duplicates, clusters overlapping coverage, attaches broadcast corroboration, fetches full articles | ~90 clusters (~29+ corroborated) |
| **3. Analyze** | Senior analysts | Pass 1 extracts neutral facts, cross-section dedup removes repeats, Pass 2 connects dots across domains | ~47–50 deep stories |
| **4. Render** | Print & web desk | Generates the responsive website (with cloud sync), search index, and executive PDF | Multi-day archive + PDF |
| **5. Evaluate** | Copy editor | Checks domain coverage, depth, corroboration, and loaded language | PASS / WARN scorecard |
| **6. Deliver** | Distribution | Publishes live website and emails summary with quick-jump links | Inbox + live web app |

---

## How Automation & Hosting Work (Zero Local Computer Needed)

You never have to leave your laptop running or install software to receive the brief. Two free GitHub features handle everything:

1. **GitHub Actions (the scheduler & worker):** Defined in [daily_brief.yml](../.github/workflows/daily_brief.yml). On schedule (`17 11 * * *` UTC) — or whenever you trigger a manual run — GitHub rents a temporary Ubuntu Linux computer, installs Python and PDF libraries, runs the entire brief pipeline, and shuts the computer down when finished.
2. **GitHub Secrets (the locked safe):** Sensitive keys (`GEMINI_API_KEY`, `EXA_API_KEY`, `GUARDIAN_API_KEY`, and email SMTP credentials) are stored encrypted inside your GitHub repository settings. They are injected into the temporary computer only while the job runs and never saved in the code.
3. **GitHub Pages (the bookshelf):** After each run, the updated website and historical daily JSON files are pushed to a separate branch called `gh-pages`. At the start of the *next* day's run, the pipeline downloads that archive first so past days — and the podcast episode cache — are never lost.
4. **Built-in Retry Safety Net:** If a temporary cloud hiccup (such as a brief Gemini `503` overload) crashes the run, the workflow automatically waits **4 minutes** and retries once before giving up.

> [!TIP]
> **Outcome & Impact:** Your daily brief is completely hands-off, self-healing on temporary outages, keeps a permanent searchable archive across days, and runs at **\$0 hosting cost** on GitHub.

---

## Stage 1 — Gathering the Raw Material (6 Live Inputs → 11 Sections)

Relying on one news feed creates blind spots and paywall gaps. Stage 1 (orchestrated by [base.py](../src/news_brief/sources/base.py)) pulls from **five primary sources plus broadcast corroboration** and routes them into **four distinct section types** so objective news, vendor announcements, deep-dive topics, and opinion podcasts never get mixed together.

```mermaid
flowchart LR
    RSS["Curated RSS Feeds (71 Feeds)"] --> Core["Core News (6 Sections)"]
    RSS --> Blogs["Frontier Labs Tech Blogs (1 Section)"]
    RSS --> Ded["Dedicated Deep-Dives (3 Sections)"]
    Guard["The Guardian Open API"] --> Core
    GSearch["Gemini Google Search"] --> Core
    GSearch --> Ded
    Exa["Exa News Search API"] --> Core
    Exa --> Ded
    Pod["Podcast RSS and Transcripts (7 Shows)"] --> Podcasts["News Podcasts (1 Section)"]
    NPR["NPR News Now Broadcast"] --> Corrob["Corroboration Only (No Standalone Cards)"]
```

### The Data Sources Explained

| Source | How It Works (Plain English) | Text Limit | Outcome & Impact |
|---|---|---:|---|
| **Curated RSS Feeds** ([rss.py](../src/news_brief/sources/rss.py)) | Reads 71 hand-picked headline feeds (Reuters/FT/Bloomberg/CNBC/BBC/NPR/Fed/SEC/local papers) using **round-robin interleaving** — taking 1 story from each feed in turns. | Snippet (enriched in Stage 2) | Prevents noisy high-volume sites from drowning out slower official releases like Federal Reserve or SEC announcements. |
| **The Guardian Open API** ([guardian.py](../src/news_brief/sources/guardian.py)) | Uses your free Guardian API key to fetch complete, clean article bodies directly from The Guardian's database, then skips duplicate Guardian RSS entries. | **8,000 chars** | Delivers full, paywall-free international and tech journalism with zero messy web scraping. |
| **Gemini Google Search** ([gemini_search.py](../src/news_brief/sources/gemini_search.py)) | Uses Gemini's Interactions API with Google Search grounding and plain-text `### STORY` blocks so Google attaches verified inline `url_citation` links to every story. Resolves Google redirect links back to the real publisher URL. | Grounded summary | Replaced flaky GDELT (which frequently blocked GitHub runners with HTTP `429` errors). Surfaces breaking global stories outside static RSS feeds, with **0 unverified links**. |
| **Exa News Search API** ([exa.py](../src/news_brief/sources/exa.py)) | Sends natural-language topic queries to Exa's AI-native news search index, returning recent articles plus clean extracted full text. | **8,000 chars** | Dramatically boosts multi-source corroboration (jumped from **9–10** to **29** corroborated stories) and skips redundant scraping because clean text is already attached. |
| **News Podcasts** ([podcast.py](../src/news_brief/sources/podcast.py)) | Checks 7 news podcast feeds using a 3-tier waterfall (transcript → MP3 audio → show notes) with persistent episode caching. | Up to **180,000 chars** transcript | Captures concrete takeaways, arguments, and specific examples from audio shows that never appear in print wires. |
| **Broadcast Corroboration** ([podcast.py](../src/news_brief/sources/podcast.py)) | Extracts 1–2 sentence headline bulletins from **NPR News Now** and attaches them only as corroborating sources onto matching news clusters (never standalone stories). | Short bulletin items | Adds fast, high-breadth broadcast verification without cluttering your Podcast section with 5-minute headline recaps. |

### How Podcasts Are Processed (3-Tier Waterfall + Cache)

Processing an hour-long podcast every day would be slow and expensive if done blindly. Instead, [podcast.py](../src/news_brief/sources/podcast.py) follows this decision tree:

```mermaid
flowchart TD
    Ep["New Podcast Episode Found in RSS"] --> Cache{"Seen Episode GUID in podcast_cache.json?"}
    Cache -- "Yes (and same prompt version)" --> Reuse["Reuse Saved Takeaways (0 AI Calls)"]
    Cache -- "No" --> T1{"Has Written Transcript Tag?"}
    T1 -- "Yes" --> ReadTr["Download SRT/VTT/Plain Transcript (up to 180k chars)"]
    T1 -- "No" --> T2{"Has MP3 Audio File?"}
    T2 -- "Yes" --> Listen["Upload MP3 to Gemini to Listen Directly"]
    T2 -- "No" --> T3["Fallback: Use Episode Show Notes"]
    ReadTr --> Digest["Extract Up to 8 Concrete Takeaways (gemini-4-helium)"]
    Listen --> Digest
    T3 --> Digest
    Digest --> Save["Save to podcast_cache.json for Future Runs"]
```

- **Why `prompt_version` matters:** When we upgraded the podcast instructions to demand *concrete takeaways* instead of generic descriptions ("they discussed trade-offs"), bumping `prompt_version` automatically forced old summaries to regenerate once, then stay cached afterward.

### Which News Sources & Podcasts Follow Which Path?

Understanding which path each source typically takes helps you gauge the depth behind each story card:

#### News Outlets (Verified from Live Run Logs)

| Path | Typical Outlets | Data Quality |
|---|---|---|
| **A. Clean Official / Neural Full-Text API (up to 8,000 chars)** | **The Guardian** (Guardian API) + **Exa results** across Reuters, AP, CNBC, Yahoo Finance, and local outlets | **Highest** — clean full article text, zero scraping noise, skips HTML fetch |
| **B. Open RSS + Full HTML Scrape (`200 OK`, up to 6,000 chars)** | **BBC**, **NPR**, **Al Jazeera**, **TechCrunch**, **Ars Technica**, **The Hacker News**, **BleepingComputer**, **SecurityWeek**, **The Register**, **OpenAI / DeepMind / AWS / Azure / Cloudflare blogs**, **SEC / Fed / EU Press**, **Gothamist**, **THE CITY**, **NY1**, **CP24**, **CTV News**, **CityNews Toronto** | **Very high** — full article body extracted cleanly |
| **C. Grounded Search Summaries (verified citations)** | **Gemini Google Search** (citing Reuters, FT, WSJ, AP, and regional outlets) | **Medium–High** — factual summary anchored to verified canonical URL (and scraped via Path B if open) |
| **D. Paywalled / Bot-Blocked (`403` on scrape → snippet only)** | **Bloomberg**, **The Hill**, **Forbes**, direct **AP News** scrapes, and most **FT / NYT** links | **Headline + RSS summary only** unless corroborated in the same cluster by Exa, Gemini Search, or an open Path B outlet |

#### Podcasts & Broadcasts

| Show | Section Role | Typical Path Taken | Data Quality |
|---|---|---|---|
| **Breaking Points** | News Podcasts | **Tier 1:** Written RSS transcript (up to 180k chars) | Full episode (cleanest & fastest) |
| **The Daily (NYT)** | News Podcasts | **Tier 2:** Full MP3 audio upload → Gemini listens directly | Full episode (native audio) |
| **The a16z Show** | News Podcasts | **Tier 2:** Full MP3 audio upload → Gemini listens directly | Full episode |
| **Tech Brew Ride Home** | News Podcasts | **Tier 2:** Full MP3 audio upload → Gemini listens directly | Full episode |
| **Mehdi Unfiltered** | News Podcasts | **Tier 2:** Full MP3 audio upload → Gemini listens directly | Full episode |
| **Pivot** | News Podcasts | **Tier 2:** Full MP3 audio upload → Gemini listens directly | Full episode |
| **Andrew Yang Podcast** | News Podcasts | **Tier 2:** Full MP3 audio upload → Gemini listens directly | Full episode |
| **NPR News Now** | Broadcast Corroboration | **Tier 2:** Short ~5-min MP3 → headline bullets attached to matching news clusters | High-breadth corroboration only (no standalone card) |

### Editorial Guardrails & All 11 Sections

Three simple rules protect quality before AI ever reads a word:
- **Section Isolation:** `Frontier Labs Tech Blogs` and `News Podcasts` stay completely isolated so first-party marketing claims and opinion commentary are never mixed with objective third-party reporting.
- **Keyword Gatekeeping:** `Palo Alto Networks News` checks every candidate against a `required_keywords` list (`panw`, `pan-os`, `unit 42`, `prisma`, `cortex`, etc.) so unrelated news about the city of Palo Alto never sneaks in.
- **Domain Exclusion:** Low-signal tabloids and sites that spoof daily timestamps on old reprints (`dailymail.co.uk`, `nypost.com`, `breitbart.com`, `buzzfeed.com`, `tmz.com`, `ddnews.gov.in`) are automatically filtered out across search and news sources.
- **Multi-Layer Freshness Checks ([freshness.py](../src/news_brief/sources/freshness.py)):** Exa sends both `startPublishedDate` and `endPublishedDate`, and both Exa and Gemini Search validate every article's `published_at` timestamp, URL date slug (e.g., `/2025/10/31/`), and leading header dateline (e.g., `29/05/26 | 10:49 am`) before accepting it. Pass 1 also receives the `Brief Date` to reject any archival stories that slip through.

| Section | Type | Max Stories | Lookback | RSS Feeds | Search / Exa | Guardian API |
|---|---|---:|---:|---:|:---:|:---:|
| **AI, Cloud & Compute Infrastructure** | Core news | 6 | 24h | 6 | Yes | Yes |
| **Semiconductors & Global Supply Chains** | Core news | 3 | 24h | 5 | Yes | — |
| **Geopolitics, Trade & Tech Regulation** | Core news | 6 | 24h | 6 | Yes | Yes |
| **Macroeconomics, Markets & M&A** | Core news | 6 | 24h | 7 | Yes | — |
| **Cybersecurity & Enterprise Software** | Core news | 6 | 24h | 5 | Yes | — |
| **US & International Politics** | Core news | 6 | 24h | 6 | Yes | Yes |
| **Frontier Labs Tech Blogs** | First-party blog | 3 | 72h | 8 | — | — |
| **New York City News** | Dedicated topic | 6 | 24h | 7 | Yes | — |
| **Toronto News** | Dedicated topic | 3 | 24h | 7 | Yes | — |
| **Palo Alto Networks News** | Dedicated topic | 3 | 72h | 8 | Yes | — |
| **News Podcasts** | Podcast | 7 | 72h | 7 | — | — |

---

## Stage 2 — Deduplication, Clustering & Full-Text Enrichment

After Stage 1 returns ~270+ raw items, Stage 2 acts like a smart assignment editor so the AI isn't reading the same story five times — and isn't stuck judging big news from a one-sentence headline.

1. **Exact URL Cleanup ([dedup.py](../src/news_brief/pipeline/dedup.py)):** Strips tracking tags (`utm_source`, `fbclid`, `gclid`, `ref`, etc.) and `www.` prefixes so two links to the same article collapse into one — keeping whichever version has the longest, richest text.
2. **Anchor-Weighted Story Clustering:** Compares articles using words from the headline, description, and lead text, giving **extra weight to specific anchors** — numbers, dollar figures, security flaw codes like `CVE-2026-...`, and acronyms (like `TSMC` or `FTC`). When two independent outlets share enough weighted anchors, they are bundled into a single **Story Cluster** and tagged as **Corroborated (2+ sources)**.
3. **Smart Cross-Section Ownership:** `Frontier Labs` and `Podcasts` remain strictly isolated. Dedicated topic sections (`NYC News`, `Toronto News`, `Palo Alto Networks News`) cluster in the shared pool with core news so overlapping stories merge cleanly into **one** cluster — and the dedicated section gets **first claim** on matching stories so namesake sections keep their coverage without repeating in core news.
4. **Broadcast Corroboration Attachment:** After clusters are formed, **NPR News Now** headline items attach onto matching news clusters (raising corroboration without ever creating standalone cards or self-corroborating an existing NPR print story).
5. **Smart Full-Text Scraping ([fetcher.py](../src/news_brief/pipeline/fetcher.py)):** For articles that only came with a short RSS snippet (fewer than **1,200 characters**), the system fetches up to 8 web pages at a time in parallel, strips menus/ads/scripts, and keeps up to **6,000 characters** of clean body paragraphs.
   - Because **Exa** and **The Guardian API** already supply clean text up to **8,000 characters**, they automatically skip redundant scraping.
   - If a publisher blocks scraping (e.g., a paywall returning HTTP `403`), the system gracefully keeps the original headline/snippet instead of failing.
6. **Cluster Headroom Cap:** Each section passes up to `min(10, max_stories * 2)` top clusters (prioritizing corroborated and freshest stories) into Stage 3 so the AI can choose the best stories without blowing up cost or latency.

---

## Stage 3 — The Two-Pass AI Analyst (`gemini-4-helium`)

Asking an AI to read 90 story clusters, stay strictly objective, preserve every link, and write executive strategy all in one giant prompt leads to shortcuts, bias, and hallucinated URLs. Instead, [analyzer.py](../src/news_brief/agent/analyzer.py) splits the thinking into **two focused passes** plus strict Python guardrails:

```mermaid
sequenceDiagram
    participant Runner as Pipeline Orchestrator
    participant P1 as Pass 1: Fact Extractor (LOW thinking)
    participant Dedup as Cross-Section Dedup + URL Verifier
    participant P2 as Pass 2: Chief Strategist (MEDIUM thinking)

    Runner->>P1: Send Core Batch 1 (Tech, Semis, Cyber)
    Runner->>P1: Send Core Batch 2 (Geopolitics, Macro, Politics)
    Runner->>P1: Send Dedicated and Frontier Blog Batches
    Note over Runner,P1: Podcasts already extracted in Stage 1 (0 extra Pass 1 calls)
    P1-->>Dedup: Structured neutral facts + cluster_id (NO URLs generated)
    Dedup->>Dedup: Drop same-event repeats across sections + attach verified URLs
    Dedup->>P2: Send unique verified stories across all 11 domains
    P2-->>Runner: Executive Snapshot, Cross-Domain Links, Section Bottom Lines, Watchlist
```

### Why Every Design Choice Here Matters
- **Pass 1 — Neutral Fact Extraction (`ThinkingLevel.LOW`):** Reads up to **8,000 characters** of each cluster's lead article plus **1,400 characters** from up to 2 corroborating outlets. Uses **Structured Outputs (Pydantic)** — essentially a strict digital form — forcing every story to return a neutral headline, concrete facts, 3-paragraph analysis, strategic implication, and impact rating (`HIGH`, `MEDIUM`, `MONITOR`). `LOW` thinking keeps extraction fast and inexpensive without sacrificing fidelity.
- **Split Core Batches + Cross-Section Dedup:** Core news is divided into **2 smaller batches** (`AI/Semis/Cyber` and `Geopolitics/Macro/Politics`) so the AI never rushes or gets fatigued. Right after Pass 1 finishes, a deterministic Python deduplication pass compares headlines, key facts, and source URLs across all core and dedicated-topic stories so the same major event (like a single piece of legislation) appears **once** in its single best-fit section instead of repeating across both *Semis* and *Geopolitics*.
- **Zero-Hallucination URL Guardrail (and How Facts Are Protected):**
  - The AI is **never allowed to type a URL**. It simply references the `cluster_id` it analyzed, and Python deterministically attaches the real, verified links from Stage 2 — guaranteeing **zero fabricated URLs**.
  - **What about facts?** That guardrail cannot mathematically *prove* zero factual hallucinations, so factual accuracy is protected by four layered controls: strict source-only Pass 1 prompts, 8,000-character full-text context (fewer gaps to guess across), multi-outlet corroboration, and low temperature (`0.1`) to minimize creative drift.
- **Pass 2 — Cross-Domain Synthesis (`ThinkingLevel.MEDIUM`):** With every unique verified story side-by-side, a single daily synthesis call runs at **`MEDIUM`** thinking — giving the Chief Strategist pass deeper reasoning headroom to connect dots across domains, write each section's **Bottom Line**, and populate the **Watchlist** for only a few extra cents per day.
- **Failover Chain:** If a model hits a rate limit, `404`, or `504` timeout, it automatically fails over through `gemini-4-helium` → `gemini-3.8-flash` → `gemini-3.5-flash-lite` and remembers any degraded model in `demoted_models` for the rest of the run so time isn't wasted retrying it.

---

## Stages 4, 5 & 6 — Publishing, Auditing & Delivery

### Stage 4: Three Outputs from One Source of Truth
Once analysis finishes, the brief is saved as structured JSON (`Executive_Daily_Brief_YYYY-MM-DD.json`) and rendered into:
- **Interactive Web Edition ([site_generator.py](../src/news_brief/render/site_generator.py)):**
  - Multi-day archive picker and sticky mobile category bar so jumping sections works comfortably with one thumb.
  - **Cross-day Search** (`/` keyboard shortcut) powered by a prebuilt `search_index.json` covering every archived day.
  - **4-Way Filters:** `All`, `High Impact`, `Unread`, and `Saved`.
  - **Cloud Sync (Private GitHub Gist):** Bookmarks, read tracking, theme, and text size save locally right away in `localStorage` and can optionally sync across all your devices via one private GitHub Gist — just click **Sync** in the top bar and paste a GitHub token scoped only to `gist`. Your token stays strictly in your browser and talks directly to GitHub (zero backend servers, **\$0** cost).
  - Publication dates on every story and adjustable reading font size.
- **Executive PDF ([pdf_renderer.py](../src/news_brief/render/pdf_renderer.py)):** Clean print-ready edition built with WeasyPrint, attached to your email as backup and stored as a 30-day downloadable artifact on GitHub.
- **Morning Email ([email_sender.py](../src/news_brief/delivery/email_sender.py)):** Concise executive digest featuring **Section Bottom Lines** and **Quick-Jump** deep links that open directly to that section on the live website.

### Stage 5: Automated Quality & Bias Audit ([evaluator.py](../src/news_brief/eval/evaluator.py))
Every single run automatically grades itself with zero extra AI cost:
- Checks domain coverage (all 11 sections present?), average paragraphs and word count per story, corroboration ratio, and cross-domain connections.
- Scans the entire brief against a **20-term bias detector** (loaded words like *shocking*, *slammed*, *blasted*, *bombshell*, *skyrocketed*, *disastrous*).
- Optional **Gemini-as-a-Judge** mode (`run_llm_eval=true` on manual runs) scores neutrality, depth, synthesis, and actionability from 1–5 and suggests prompt or source tweaks.

### Stage 6: Delivery & Archive Update
The workflow pushes the updated website and `search_index.json` to the `gh-pages` branch, sends your morning email via SMTP, and archives the PDF and JSON outputs on GitHub for 30 days.

---

## Costs, Speed & Reliability at a Glance

| Component | Monthly Cost Estimate | Why It's Priced That Way |
|---|---|---|
| **GitHub Actions, Pages & Gist Sync** | **\$0** | Free tier easily covers ~4–5 minutes/day of cloud runtime, static hosting, and one private Gist. |
| **RSS Feeds (71) & Guardian API** | **\$0** | Free public feeds and free developer key. |
| **Gemini Google Search Grounding** | **\$0** | Paid Gemini tier includes **5,000 free grounded searches/month** (brief uses ~270–540/mo). |
| **Exa News Search API** | **\$0** *(free credits)* | Starter plan includes **\$10/month recurring credits**; ~270 searches/mo × \$0.007 ≈ **~\$1.89/mo** usage. |
| **`gemini-4-helium` AI Tokens** | **~\$7–\$15 / mo** *(~\$0.23–\$0.50/day)* | Covers 7 podcasts + NPR corroboration (cached after first read), Pass 1 (`LOW`, up to 8,000 chars lead text), and Pass 2 (`MEDIUM`). |

- **End-to-end runtime:** ~**4 to 5 minutes** from alarm to inbox.
- **Fault tolerance:** Individual feed timeouts, scraper `403` paywalls, Exa billing/auth errors (circuit breaker), and transient Gemini spikes never crash the whole brief — every layer degrades gracefully.

---

## Plain-English Glossary (10 Terms You'll See)

- **API (Application Programming Interface):** A structured "ordering window" that lets one program request clean data directly from another service (like asking The Guardian or Exa for articles in computer-readable form instead of viewing a webpage).
- **RSS Feed:** A standardized, lightweight XML list of a website's latest articles or podcast episodes — like a digital newspaper ticker that publishes updates automatically.
- **JSON:** A simple, human-readable text format made of labeled key-value pairs (e.g., `"title": "..."`, `"url": "..."`), used to pass structured data cleanly between stages and power the website archive.
- **Structured Output / Pydantic:** A strict blueprint ("form") that forces an AI model to return exact fields and types (like requiring a list of 2–8 takeaways and an impact label of `HIGH`, `MEDIUM`, or `MONITOR`) rather than messy free-form paragraphs.
- **Grounding:** Anchoring an AI's claims directly to verified external search results and real links so it reports what actually happened instead of guessing from memory.
- **Clustering & Corroboration:** Grouping multiple articles about the same real-world event together so one story gets one rich brief card backed by multiple independent outlets ("corroborated").
- **Caching:** Saving the result of expensive work (like analyzing a 45-minute podcast episode) so future runs can reuse the saved answer instantly for free.
- **Circuit Breaker:** An automatic safety switch that stops calling a broken or out-of-credits external service after a clear failure (such as HTTP `401`/`402`) so the rest of the pipeline keeps running fast.
- **CI/CD Workflow:** A recipe (here, [daily_brief.yml](../.github/workflows/daily_brief.yml)) telling a cloud service like GitHub Actions what steps to run automatically on a schedule or when code changes.
- **`localStorage`:** A small notebook built into your web browser that remembers your preferences (text size, read stories, saved bookmarks) privately on your device — and optionally backs them up to your private GitHub Gist.

---

## Where Everything Lives (If You Ever Want to Peek)

- **Main control panel (sections, feeds, models, story counts):** [brief_config.yaml](../config/brief_config.yaml)
- **Morning schedule & secrets wiring:** [daily_brief.yml](../.github/workflows/daily_brief.yml)
- **Pipeline conductor (runs Stages 1–6 in order):** [runner.py](../src/news_brief/runner.py)
- **Source connectors (RSS, Guardian, Gemini Search, Exa, Podcasts & Broadcasts):** [sources/](../src/news_brief/sources/)
- **Dedup, clustering & full-text scraper:** [pipeline/](../src/news_brief/pipeline/)
- **Two-pass AI analyst & prompts:** [agent/](../src/news_brief/agent/)
- **Website (with Gist sync), PDF & date formatting:** [render/](../src/news_brief/render/)
- **Email delivery:** [email_sender.py](../src/news_brief/delivery/email_sender.py)
- **Quality & bias scorecard:** [evaluator.py](../src/news_brief/eval/evaluator.py)
