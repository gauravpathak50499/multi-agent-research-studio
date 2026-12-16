# multi-agent-research-studio
Autonomous 4-stage Multi-Agent Research pipeline built with LangChain, LangGraph, Gemini, Tavily Search, and Streamlit. Orchestrates specialized Search, Reader, Writer, and Critic agents to gather live web sources, extract deep content, draft structured reports, and score output quality.

# 🔬 Multi-Agent Research Studio (MAR)

An autonomous 4-stage Multi-Agent Research application built with **LangChain**, **LangGraph**, **Google Gemini**, **Tavily Search**, and **Streamlit**. Given any research topic, specialized AI agents search live web sources, extract full-page content, synthesize a structured Markdown report, and evaluate the final draft with an objective quality scorecard.

---

## ✨ Key Features

- **4-Stage Autonomous Pipeline:** Separates information retrieval, deep reading, synthesis, and quality critique into dedicated agent steps.
- **Live Real-Time Progress UI:** Displays step-by-step execution updates and per-stage latency inside Streamlit without blocking the interface.
- **Resilient Model Fallbacks:** Configured with automatic Gemini fallback chains and rate limiting to handle temporary API spikes gracefully.
- **Critic Quality Scorecard:** Automatically evaluates generated reports with a `1–10` score, strengths, actionable improvement areas, and a one-line verdict.
- **Export & Session History:** Download reports directly as `.md` files and revisit previous research runs within the active session.

---

## 🏗️ System Architecture

```text
User Topic
   │
   ▼
1. 🔍 Search Agent   ──► Queries Tavily Web Search for recent, reliable sources & URLs
   │
   ▼
2. 📖 Reader Agent   ──► Selects the most relevant URL and scrapes deeper page content
   │
   ▼
3. ✍️ Writer Chain   ──► Synthesizes search snippets + scraped text into a cited report
   │
   ▼
4. ⚖️ Critic Chain   ──► Audits the draft and outputs a structured score & critique



## 📂 Project Structure

multi-agent-research-studio/
├── agents.py          # Agent builders, LLM configs, fallback chains, and prompt templates
├── pipeline.py        # CLI runner for executing the 4-step pipeline in the terminal
├── tools.py           # Custom Tavily web_search and URL scraping tools
├── app.py             # Streamlit web interface with live status tracking & report tabs
├── requirements.txt   # Python dependencies
└── .gitignore         # Excludes .env, .venv, and __pycache__

