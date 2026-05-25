# Prism

Self-hosted web service for detecting likely AI-generated text using GPT-2 perplexity and burstiness heuristics. Prism wraps the core detector in a Django app, serves a simple browser UI, exposes a JSON API, and ships with Docker for production deployment on your own server.

## How it works

Prism analyzes input text sentence by sentence with a local GPT-2 model:

1. **Perplexity** — how predictable each sentence is to the language model. Very uniform, “smooth” text often scores lower perplexity.
2. **Burstiness** — variation in perplexity across sentences. Human writing tends to be more uneven.
3. **Verdict** — a heuristic threshold compares average perplexity and burstiness against configurable limits.

This is **not** a trained classifier and should not be treated as definitive proof of AI authorship. Commercial detectors typically use supervised models; Prism is designed for transparent, self-hosted experimentation.

## Project layout

```text
prism/
├── checker/              # Django app (views, URLs, UI)
├── prism/                # Core detection library
│   └── detector.py
├── prism_site/           # Django project settings
├── templates/            # Web UI
├── manage.py
├── prism.py              # CLI demo script
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Quick start with Docker

Recommended for production and the fastest path to a running server.

```bash
cd prism
cp .env.example .env
# Edit .env — set DJANGO_SECRET_KEY and DJANGO_ALLOWED_HOSTS

docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000).

To reach Prism from another device on your LAN, add your machine's IP to `DJANGO_ALLOWED_HOSTS` in `.env` (for example `192.168.1.11`), then restart the container with `make down && make up`. Django returns **400 Bad Request** if the Host header is not listed there.

The first build downloads GPT-2 (~500 MB) and may take several minutes. Model weights are cached in a Docker volume.

### Health check

```bash
curl http://localhost:8000/health/
```

## Local development (without Docker)

Requirements: Python 3.12+, ~2 GB disk for PyTorch and GPT-2.

```bash
cd prism
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
export $(grep -v '^#' .env | xargs)

python manage.py migrate
python manage.py runserver
```

Run the standalone CLI demo:

```bash
python prism.py
```

## API

### `POST /api/analyze/`

Analyze text and return metrics plus a heuristic verdict.

**Request**

```bash
curl -X POST http://localhost:8000/api/analyze/ \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here..."}'
```

**Success response (`200`)**

```json
{
  "avg_perplexity": 72.15,
  "burstiness": 28.4,
  "sentence_count": 4,
  "verdict": "Likely AI-Generated",
  "confidence_note": "Heuristic result based on perplexity and burstiness. Not a definitive classifier."
}
```

**Error response (`400`)**

```json
{
  "error": "Text is too short to analyze."
}
```

You can also pass text via `GET /api/analyze/?text=...` for quick tests.

## Configuration

Environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `DJANGO_SECRET_KEY` | *(required in prod)* | Django secret key |
| `DJANGO_DEBUG` | `false` | Enable debug mode |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Comma-separated hostnames |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | *(empty)* | HTTPS origins for CSRF (e.g. `https://prism.example.com`) |
| `PRISM_MODEL_NAME` | `gpt2` | Hugging Face model id |
| `PRISM_PERPLEXITY_THRESHOLD` | `80` | Below this avg perplexity suggests AI |
| `PRISM_BURSTINESS_THRESHOLD` | `40` | Below this burstiness suggests AI |
| `PRISM_MIN_SENTENCE_LENGTH` | `5` | Minimum characters per sentence |
| `PRISM_MAX_TEXT_LENGTH` | `50000` | Maximum input size |
| `PRISM_PRELOAD_MODEL` | `true` | Load model at startup |
| `LOG_LEVEL` | `INFO` | Python log level |

## Production deployment

### Docker on a VPS

1. Clone the repo onto your server.
2. Copy `.env.example` to `.env` and set:
   - A strong `DJANGO_SECRET_KEY`
   - `DJANGO_ALLOWED_HOSTS` to your domain
   - `DJANGO_CSRF_TRUSTED_ORIGINS` if using HTTPS
3. Run `docker compose up -d --build`.
4. Put a reverse proxy (nginx, Caddy, Traefik) in front of port 8000 with TLS.

Example Caddy snippet:

```text
prism.example.com {
    reverse_proxy localhost:8000
}
```

### Resource notes

- **Memory**: GPT-2 plus PyTorch typically needs **2–4 GB RAM**.
- **Workers**: The Docker image runs Gunicorn with **1 worker** because the model is loaded per process. Scale vertically rather than adding many workers unless you use a shared model server.
- **CPU**: Analysis is CPU-bound unless you configure CUDA-enabled PyTorch and GPU hardware.
- **Timeouts**: Long texts can take tens of seconds; Gunicorn timeout is set to 120s in the Dockerfile.

### Security checklist

- [ ] Set a unique `DJANGO_SECRET_KEY`
- [ ] Set `DJANGO_DEBUG=false`
- [ ] Restrict `DJANGO_ALLOWED_HOSTS`
- [ ] Terminate TLS at your reverse proxy
- [ ] Rate-limit `/api/analyze/` at the proxy if exposed publicly
- [ ] Do not commit `.env` to version control

## Limitations

- Heuristic thresholds can produce false positives and false negatives.
- Short texts may not have enough sentences for reliable metrics.
- Non-English or heavily edited text may behave unpredictably.
- GPT-2 is an older baseline; newer LLM outputs may not match expected patterns.

## License

Add your license here.
