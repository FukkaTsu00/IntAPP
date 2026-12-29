# React UI

React migration of the Streamlit UI with feature parity:

- **Risk queue**: DataCo validation orders scored locally with `models/dataco`
  (item probabilities averaged per order); filter by order date, customer state
  and risk score threshold (default `0.45`); download flagged orders as CSV.
- **Order detail**: inspect one order's averaged score and its item/order input
  features.
- **Upload**: score a prepared CSV or Parquet file (max 10 MB) with `order_id`
  (or `Order Id`) plus the 21 DataCo item features; probabilities are averaged
  per order.
- **Score order**: score a single order through the prediction API.
- **Order map**: approximate line from an order's coordinates to its
  destination country center (deck.gl + MapLibre; the Carto basemap tiles
  require internet access).
- **Assistant**: local non-agentic RAG chat. The BFF retrieves passages from
  `report.md`, `README.md`, and `frontend/README.md`, builds a context prompt,
  and calls Ollama with `qwen2.5:3b`. No browsing, tools, or outside knowledge
  are used.

The Streamlit app remains the backup UI and shares the same DataCo model, data
loading, and upload scoring helpers.

- React frontend: `frontend/` (Vite + React)
- Server-side BFF: `app/ui_server.py` (FastAPI)
- Prediction API: `app/api.py` (unchanged)

The browser only talks to the BFF. `CONTRACT_API_KEY`, `UI_PASSWORD_HASH`, and
`UI_SESSION_SECRET` stay in server-side environment variables and are never sent
to or embedded in the React bundle. Login uses an HttpOnly, SameSite=Lax signed
session cookie; login lockout and the API rate limit are preserved.

## Prerequisites

- Python environment with `requirements-api.txt` and `requirements-ui.txt`
  installed (e.g. the existing `Projet/ProjetInt/.venv`). `requirements-ui.txt`
  includes `itsdangerous` (session signing) and `python-multipart` (uploads).
- DataCo validation data at `data/processed/dataco/val.parquet` (without it the
  UI falls back to clearly labelled synthetic demo data).
- Node.js / npm.
- Internet access for the Order map basemap tiles. The other pages work
  offline.
- Ollama running locally with the model configured by `RAG_MODEL`
  (`qwen2.5:3b` by default): `ollama pull qwen2.5:3b`.
- A local `.env` (ignored by Git) containing at least:

```dotenv
CONTRACT_API_KEY=<at least 32 characters>
MODEL_DIR=models/dataco
API_BASE_URL=http://127.0.0.1:8000
UI_USERNAME=<username>
UI_PASSWORD_HASH=<bcrypt hash>
UI_SESSION_SECRET=<at least 32 random characters>
UI_COOKIE_SECURE=false
OLLAMA_BASE_URL=http://127.0.0.1:11434
RAG_MODEL=qwen2.5:3b
```

Generate `UI_SESSION_SECRET` with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

The Python server does not load `.env` itself. In PowerShell, load it into the
session before starting the servers:

```powershell
Get-Content .env | ForEach-Object {
  if ($_ -match '^([^#=]+)=(.*)$') { Set-Item "Env:$($Matches[1])" $Matches[2] }
}
```

## Run locally

All commands are run from `Projet/ProjetInt/`.

1. Start the prediction API (port 8000):

```powershell
.venv\Scripts\python.exe -m uvicorn app.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

2. Start the UI BFF (port 8502):

```powershell
.venv\Scripts\python.exe -m uvicorn app.ui_server:create_app --factory --host 127.0.0.1 --port 8502 --no-access-log
```

3. Start the React dev server (port 5173, proxies `/ui` to port 8502):

```powershell
cd frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173> and log in with `UI_USERNAME` and the password
whose bcrypt hash is in `UI_PASSWORD_HASH`.

Alternative without the Vite dev server: build once and let the BFF serve the
bundle on port 8502:

```powershell
cd frontend
npm install
npm run build
# then open http://127.0.0.1:8502/
```

## Tests

From `Projet/ProjetInt/`:

```powershell
.venv\Scripts\python.exe -m pytest -q
cd frontend
npm test
npm run build
```

## Streamlit backup

Streamlit still runs independently on port 8501:

```powershell
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```
