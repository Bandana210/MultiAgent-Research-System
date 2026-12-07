# ResearchMind — Multi-Agent AI Research Assistant

**Live Demo:** [https://researchmind-agent-ig0k.onrender.com](https://researchmind-agent-ig0k.onrender.com)  
*(Hosted on Render's free tier — initial load may take ~30–50 seconds if the instance has spun down due to inactivity.)*

---

## Overview

**ResearchMind** is a multi-agent AI research assistant built with **LangChain v1**, **LangGraph**, **Tavily Search**, **BeautifulSoup**, **Groq**, and **Streamlit**. Given any topic, four specialized stages collaborate to retrieve live web sources, extract full-page content, synthesize a structured Markdown report, and audit the output against a strict rubric for factual accuracy and source grounding.

---

## Architecture & Workflow

1. **Search Retrieval (`Tavily Advanced Search`):** Fetches the top 4 authoritative web results with exact titles, URLs, and snippets.
2. **Reader Agent (`LangChain v1 Agent` · `openai/gpt-oss-20b`):** Selects the most reputable source URL and scrapes clean body text via BeautifulSoup with graceful fallback handling.
3. **Writer Chain (`LCEL` · `openai/gpt-oss-120b`):** Synthesizes an evidence-grounded research report (Introduction, Key Findings, Conclusion, and verbatim Sources).
4. **Critic Chain (`LCEL` · `qwen/qwen3.8-27b`):** Audits the generated report directly against the retrieved research using a strict point-deduction rubric.

### Engineering Highlights
* **Multi-Model Rate-Limit Routing (24,000 TPM Effective Capacity):** Splits execution across three independent Groq free-tier model buckets (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, and `qwen/qwen3.8-27b`) to bypass single-model `8,000 TPM` rate limits without paid tiers.
* **Lossless Evidence Grounding:** Passes raw Tavily snippets and URLs directly to both the Writer and Critic chains without intermediate paraphrasing, preventing URL distortion and unsupported claims.
* **Resilient Tool Execution:** Bounded agent recursion limits (`recursion_limit=10`), desktop browser headers, and `GraphRecursionError` fallbacks prevent scrape-protected or slow websites from crashing the pipeline.

---

## Tech Stack

* **Agent Orchestration:** LangChain v1 (`create_agent`, LCEL), LangGraph
* **LLM Inference:** Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`)
* **Search & Scraping:** Tavily Python SDK, Requests, BeautifulSoup4
* **Frontend & Export:** Streamlit (live pipeline progress cards, raw source expanders, one-click `.md` report download)

---

## Project Structure

```text
MultiAgent-Research-Assistant/
├── app.py               # Streamlit web interface and pipeline runner
├── agents.py            # Agent builders (Reader) and LCEL chains (Writer, Critic)
├── tools.py             # Tavily search retrieval and BeautifulSoup scraper tools
├── pipeline.py          # Standalone CLI script for terminal execution
├── requirements.txt     # Project dependencies
├── .gitignore           # Excludes .env, .venv/, __pycache__/, and logs
└── README.md            # Documentation