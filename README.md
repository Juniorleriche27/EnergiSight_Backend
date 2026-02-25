---
title: phase2-energy-co2-api
emoji: ?
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# Phase2 Energy/CO2 API (Docker Space)

Endpoints:
- `GET /health`
- `GET /sample-input`
- `POST /predict/energy`
- `POST /predict/co2`
- `POST /predict/both`

Use JSON body with all required features from `/sample-input`.

## CORS

Use `ALLOWED_ORIGINS` (comma-separated) to authorize your frontend domains.

Examples:
- `ALLOWED_ORIGINS=https://energisight.vercel.app`
- `ALLOWED_ORIGINS=https://energisight.vercel.app,https://energisight-git-main.vercel.app`

If not set, the API defaults to `*` for quick testing.

## Push to Hugging Face Space

Create a Docker Space, then push:

```bash
git remote add hf https://huggingface.co/spaces/<your-username>/<your-space-name>
git push hf main
```

Recommended Space Variables:
- `ALLOWED_ORIGINS=https://<your-vercel-domain>`
