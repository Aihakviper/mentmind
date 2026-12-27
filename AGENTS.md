# MentMinds Workspace Guidelines

## Git Workflow
- After completing and verifying requested changes, commit and push directly to `origin main` immediately.
- Before committing, confirm no `.env` files, API keys, or secrets are staged (`git diff --cached --name-only` and secret pattern scan).
- Never force-push if `main` has diverged from `origin/main`; inspect and resolve/merge cleanly first.

## Frontend Conventions (`mentmind/frontend/`)
- Keep the UI clean and human-crafted: **no decorative emojis**, no rainbow/purple gradients (`#667eea`/`#764ba2`). Use the brand ocean-blue/slate palette defined in `css/theme.css`.
- Always reuse `css/theme.css`, `js/config.js` (`window.MENTMINDS_API_URL`), and `js/nav.js` (shared collapsible role-aware sidebar) instead of duplicating per-page sidebars or hardcoding API URLs.
- Use crisp labels (`PDF`, `VID`, `DOC`, `Show`/`Hide`, `AI`, etc.) or monochrome stroke SVGs instead of emojis or blank placeholder boxes.
- Do not redirect mentors away from `classrooms.html`; skip mentee-only calls like `/api/classrooms/my` for mentor accounts.
- Format FastAPI `422` validation errors (`Array.isArray(data.detail)`) instead of displaying `[object Object]`.

## Backend, ML & Auth Invariants (`mentmind/backend/`)
- Never use reserved TLDs like `.test` in sample/seed user emails—Pydantic `EmailStr` rejects them with HTTP `422`. Use `@mentminds.com`.
- `mentor_matching_modelv2.pkl` (`XGBClassifier`) was trained on **19 unscaled features** with `mentor_acceptance_rate` in `[0, 1]` (normalize `0–100` inputs). Do not apply `StandardScaler` to tree models, and keep `bio_goal_sbert_sim = bio_goal_tfidf_sim` when SBERT is disabled.
- `ai_mentor.py` uses OpenAI-compatible Chat Completions (defaulting to Groq free tier via `GROQ_API_KEY`/`GROQ_MODEL`, with `xai` and `openai` supported). Keep error logging enabled and never print API keys.
- Run a quick syntax/smoke check and live verification after backend or UI changes.
