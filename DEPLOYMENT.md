# Deployment

This project is designed to be **deployable for free** to several platforms. Recommended order:

1. **Hugging Face Spaces** — best for ML demos, free CPU tier, paid GPU upgrade.
2. **Streamlit Community Cloud** — simplest, free, auto-redeploys from GitHub.
3. **Fly.io / Render / Railway** — for the FastAPI service when you want a real API endpoint.
4. **GitHub Pages** — for static result pages (architecture diagrams, evaluation reports).

---

## 1 · Hugging Face Spaces (recommended)

**Why HF Spaces:** native ML ecosystem, free CPU tier, easy GPU upgrade, good for showing in interviews.

```bash
# 1. Create a new Space (Streamlit SDK)
#    Go to https://huggingface.co/new-space
#    SDK: Streamlit · Python 3.11 · CPU basic (free)

# 2. Push the project root (NOT the hf_space subfolder)
cd finops-agent
git init
git remote add space https://huggingface.co/spaces/<your-user>/finops-agent

# 3. Make sure the HF readme is at the root the Space sees
cp hf_space/README.md README_HF.md  # back up your repo README first
# OR maintain dual READMEs:
#   - GitHub: README.md (the polished one)
#   - HF Space: hf_space/README.md (with frontmatter)
# and set HF Space "app file" = hf_space/app.py via the Space UI

# 4. Push
git add -A && git commit -m "Initial deploy"
git push space main
```

**Set Space Secrets** (Space settings → Secrets):

- `HF_TOKEN` (required for any gated model)
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` (optional — needed only if you toggle backend)

**GPU upgrade** (paid): for Phase 2+ when you run real LoRA-fine-tuned inference, upgrade to T4 / A10G in the Space settings. ~$0.40–0.60/hr for T4.

---

## 2 · Streamlit Community Cloud

**Why:** zero-config, free, auto-redeploys on GitHub push.

```bash
# 1. Push this project to GitHub (must be public for free tier)
# 2. Go to https://share.streamlit.io/
# 3. Click "New app" → connect your GitHub
# 4. Settings:
#    Repository:    <your-user>/finops-agent
#    Branch:        main
#    Main file path: dashboard/app.py
#    Python version: 3.11
# 5. Add secrets in Streamlit Cloud's Secrets UI (TOML format):
#       HF_TOKEN = "..."
#       OPENAI_API_KEY = "..."
```

**Caveats:**
- The free tier hibernates after inactivity (cold start ~30s).
- 1 GB RAM cap — fine for the mock backend, tight for real model inference.
- For real model inference, prefer HF Spaces.

---

## 3 · FastAPI service (Fly.io / Render / Railway)

**Why:** when you want a real API endpoint (e.g. for a separate frontend, or recruiters' programmatic eval).

### Fly.io

```bash
# Install the Fly CLI: https://fly.io/docs/hands-on/install-flyctl/
fly launch --name finops-agent-api --no-deploy
# Edit fly.toml — set internal_port = 8000

# Set secrets
fly secrets set HF_TOKEN=hf_... OPENAI_API_KEY=sk-... FINOPS_BACKEND=mock

# Deploy
fly deploy
```

Add this minimal `Dockerfile`:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -e .
EXPOSE 8000
CMD ["uvicorn", "finops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Render

Similar — connect a GitHub repo, set build command `pip install -e .` and start command `uvicorn finops.api.main:app --host 0.0.0.0 --port 10000`. Free tier has cold starts and a 750 hr/month cap.

### Railway

Easiest of the three: `railway init`, `railway up`. ~$5/month free credit.

---

## 4 · Static result pages — GitHub Pages

For the EVALUATION_REPORT.md, architecture diagram, and per-phase result tables. After Phase 6, you'll have real ablation tables — host them as a static GitHub Pages site so recruiters can read without cloning.

```bash
# Move the report to docs/
mv docs/EVALUATION_REPORT.md docs/index.md
# Settings → Pages → Source: docs/ on main → save
# Site lives at https://<user>.github.io/finops-agent/
```

---

## Recommended deployment by phase

| Phase | What to deploy | Where |
|---|---|---|
| Phase 1 (now) | Streamlit dashboard with mock backend | HF Spaces (CPU free) |
| Phase 2 (LoRA) | Real LoRA inference demo | HF Spaces (T4 paid) |
| Phase 3 (DPO) | Same — but with citation toggle | HF Spaces (T4) |
| Phase 4 (quant) | Pareto plot dashboard | Streamlit Cloud (static result viewer) |
| Phase 5 (vec quant) | Same | Streamlit Cloud |
| Phase 6 (final) | Polished demo + EVALUATION_REPORT | HF Space + GitHub Pages |

---

## Quick smoke test on the deployed Space

After deployment, validate:

```bash
# Health
curl https://<your-user>-finops-agent.hf.space/health

# Extract
curl -X POST https://<your-user>-finops-agent.hf.space/v1/extract \
    -H "Content-Type: application/json" \
    -d '{"text":"Apple lowered margin guidance.","source_id":"smoke"}'
```

If you only have the Streamlit dashboard deployed (not the FastAPI service), use the dashboard URL directly.

---

## Cost notes

- HF Spaces CPU basic: **free**
- HF Spaces T4: ~$0.60/hr — pause when not running
- Streamlit Community Cloud: **free**
- Fly.io: **free** for small apps with < 256 MB RAM (auto-stop on idle)
- Render: **free** with 750 hr/month
- Railway: **$5/month** free credit
- GitHub Pages: **free**

**Default for portfolio demos:** HF Spaces CPU + Streamlit Cloud — both free, both polished.
