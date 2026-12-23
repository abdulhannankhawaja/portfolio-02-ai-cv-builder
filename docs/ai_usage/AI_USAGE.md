# AI Usage Documentation (Section 9 Compliance)

Per Portfolio 02 Section 9, this folder transparently records AI assistance used
during planning, development, and debugging. All code, design decisions, prompts,
and evaluation outputs are reviewed and understood by the author.

## Tools & Models Used
- **Planning & Coding Assistant:** Google Antigravity IDE/App (Gemini Helium — XHigh)
- **Runtime Application LLMs (Free Tiers, configured via `.env`):**
  - Primary extraction / interviewing / writing: Google AI Studio (Gemini API free tier)
  - Independent Fact-Checker / Judge / Prompt Guard: Groq API (free tier)
  - Eval overflow / fallback: Cerebras Inference (free tier)

## Relevant Configuration Files
- `.env.example` (runtime env variable names, no secrets)
- `app/config.py` (timeouts, retries, loop caps, model settings)
- `app/prompts/<agent>/v1.md` (versioned agent prompts)

## Prompt Log
| Date | Phase | Summary of Prompt / Task | Outcome Reviewed |
|---|---|---|---|
| 2026-12-24 | Planning | Deeply analyze 14-page PDF brief & Excel rubric; design realistic $0 free-tier plan | Reviewed & adjusted to Dec 31 deadline |
| 2026-12-24 | Publishing Q | Clarify publishing options on Google AI Studio vs Google Antigravity Cloud Run | Kept Dockerized FastAPI portable (Render Free primary) |
| 2026-12-24 | Planning | Re-plan sprint realistically for 31 December 2026 deadline | Approved |
| 2026-12-24 | Day 1 Setup | Connect GitHub (`abdulhannankhawaja`), create public repo, scaffold Day 1 (`config`, `schemas`, `parsing`, `guardrails`, Notebook 01, tests) | In progress |

## Chat History Export
*(Export full conversation transcript into `docs/ai_usage/chat_history.md` or link before final submission on Dec 31.)*
