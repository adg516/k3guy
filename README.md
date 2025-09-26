This repo contains:
- `app/` — Python CLI that extracts restaurant names from TikTok links via a 3-stage cascade:
  1) Caption → LLM
  2) Audio (download/music → mp3 → gpt-4o-transcribe) → LLM
  3) POI/Author fallback (scored in Stage 1)
- `k8s/pihole/` — Pi-hole on k3s manifests/values (hostNetwork, nodeSelector, PVC, etc.)
- `docs/` — Notes and operational guides.

> **Prototype note:** API keys are currently hardcoded in `app/extractor_llm_rapidapi.py`. Before sharing, move them to env/Secrets.
