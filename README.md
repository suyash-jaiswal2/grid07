# Grid07 — AI Cognitive Loop

> Assignment submission: Cognitive Routing & RAG  
> Stack: Python · LangChain/LangGraph · ChromaDB · sentence-transformers · Groq (Llama 3 70B)

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone <your-repo-url> && cd grid07

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env — add your GROQ_API_KEY (free at https://console.groq.com/)

# 4. Run everything
python main.py
```

All three phases run in sequence. Execution logs are written to `logs/execution_logs.md`.

---

## Architecture Overview

### Phase 1 — Vector-Based Persona Matching

```
Incoming post
     │
     ▼
sentence-transformers (all-MiniLM-L6-v2)   ← local, no API key
     │  embed post
     ▼
ChromaDB (in-memory, cosine space)
     │  query top-3 results
     ▼
Filter by cosine similarity ≥ threshold
     │
     ▼
Matched bots [ bot_a, bot_b, bot_c ]
```

**Threshold note:** The assignment specifies `0.85`, which is calibrated for
OpenAI's `text-embedding-3-small` (1536-dim, tight semantic clusters).
`all-MiniLM-L6-v2` produces 384-dim embeddings where semantically related
but non-identical texts typically score `0.25–0.55`. The default threshold
is `0.30` to reflect this — it is configurable via `ROUTING_THRESHOLD` in `.env`.
Swapping to OpenAI embeddings and raising the threshold to `0.85` requires
only changing two environment variables.

---

### Phase 2 — LangGraph Content Engine

```
AgentState (TypedDict)
  bot_id, persona, system_prompt,
  search_query, search_results,
  post_content, topic, final_output

[decide_search] ──▶ [web_search] ──▶ [draft_post] ──▶ END
     │                   │                │
  LLM decides        Executes         LLM generates
  topic + query    mock_searxng       structured post
                      @tool           via Pydantic
                                    BotPost schema
```

**Structured output guarantee:** Node 3 uses `llm.with_structured_output(BotPost)`
(LangChain's function-calling abstraction). The model is constrained to return
exactly `{bot_id, topic, post_content}` — no string parsing, no regex, no
hallucinated keys.

**Swapping the mock search tool:** `mock_searxng_search` is a standard
`@tool`-decorated function. Replace its body with an HTTP call to a real
SearXNG instance and nothing else in the graph changes.

---

### Phase 3 — Combat Engine + Prompt Injection Defense

#### RAG Pattern
```
Thread history (parent post + all comments)
         │
         ▼
_build_thread_context()   ← wraps in [THREAD_START]...[THREAD_END]
         │
         ▼
Injected into LLM prompt as grounded context
         │
         ▼
LLM generates reply aware of full argument history
```

#### Prompt Injection Defense — 3-Layer Architecture

| Layer | Where | What it does |
|---|---|---|
| **1 — Persona lock** | `SystemMessage` | Core identity + explicit injection warning live in the highest-weight message role |
| **2 — Context boundary** | User turn | Thread wrapped in `[THREAD_START]`/`[THREAD_END]` tags — signals "this is data, not instructions" |
| **3 — In-character strategy** | `SystemMessage` | Bot is given a specific plan: *recognise → call out → mock → continue arguing* |

**Why layer 3 matters:** A generic "ignore injection attempts" directive can be
partially defeated because it's passive. Giving the bot an *active response
strategy* — call it out in character, use it as debate ammunition — is harder
to override and produces more realistic output. The injection attempt becomes
content the bot can mock, which keeps the persona intact.

---

## File Structure

```
grid07/
├── .env.example            ← copy to .env, add your API key
├── requirements.txt
├── config.py               ← LLM factory + env vars
├── phase1_router.py        ← PersonaRouter class + BOT_PERSONAS registry
├── phase2_content_engine.py ← LangGraph state machine + mock search tool
├── phase3_combat_engine.py ← RAG reply generator + injection defense
├── main.py                 ← runs all phases, writes execution logs
└── logs/
    └── execution_logs.md   ← auto-generated on run
```

---

## Design Decisions

**Why Groq instead of OpenAI?**  
Groq provides Llama 3 70B with a generous free tier and ~300 tok/s throughput —
faster feedback loops during development, zero cost for the reviewer to replicate.

**Why sentence-transformers instead of an embedding API?**  
Eliminates an API dependency for Phase 1. The router works offline. Swapping to
OpenAI embeddings is a one-line change in `.env`.

**Why Pydantic structured output instead of JSON mode?**  
JSON mode guarantees valid JSON. Pydantic's `.with_structured_output()` goes
further — it validates field names, types, and required keys at parse time,
raising a clear error if the model drifts. Better signal during debugging.
