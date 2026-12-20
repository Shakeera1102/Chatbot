# Small AI Chatbot — Vercel + OpenRouter

A lightweight Flask + HTML/CSS/JavaScript chatbot powered by OpenRouter's hosted free models. No GPU, PyTorch, or large model downloads are needed.

Default model: `liquid/lfm-3-1.7b:free` (fast and free on OpenRouter).  
Fallback option: `openrouter/free` (OpenRouter's auto-router that picks an available free model automatically).

> **Security note:** Never put your real API key in `.env.example` or commit `.env` to GitHub. `.gitignore` already ignores `.env`.

## Project structure

```text
qwen_chatbot_vercel/
├── app.py
├── requirements.txt
├── .python-version
├── vercel.json
├── .env.example
├── .gitignore
├── README.md
└── templates/
    └── index.html
```

## 1. Get an OpenRouter API key

1. Sign in at https://openrouter.ai/
2. Go to https://openrouter.ai/keys
3. Create a new API key and copy it somewhere private.

## 2. Run locally (Windows PowerShell)

1. Activate your virtual environment (or create one if you do not have `venv/`):

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Copy `.env.example` to `.env` and add your real key inside `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
OPENROUTER_API_KEY=your_new_openrouter_api_key
OPENROUTER_MODEL=liquid/lfm-3-1.7b:free
APP_URL=http://127.0.0.1:5000
```

`app.py` automatically loads `.env` locally (without overriding Vercel environment variables in production).

3. Start the server:

```powershell
python app.py
```

4. Open in your browser:
- App: http://127.0.0.1:5000
- Health check: http://127.0.0.1:5000/health — confirm `"api_key_configured": true`

## 3. Push to GitHub

1. Create an empty repository on GitHub.
2. Verify `.env` and `venv/` will NOT be committed (they are already in `.gitignore`).
3. Run these commands from the project folder:

```powershell
git init
git add .
git status
git commit -m "Deploy small AI chatbot"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Before committing, double-check `git status` does not list `.env` or `venv/`.

## 4. Deploy to Vercel

1. Sign in at https://vercel.com/
2. Click **Add New → Project** and import your GitHub repository.
3. Keep the **Root Directory** as the folder that contains `app.py`, `requirements.txt`, `vercel.json`, and `templates/`.
4. Open **Environment Variables** and add:
   - `OPENROUTER_API_KEY` = your real OpenRouter API key
   - `OPENROUTER_MODEL` = `liquid/lfm-3-1.7b:free` (or `openrouter/free`)
5. Click **Deploy**.
6. After deployment finishes, test:
   - `https://YOUR-APP.vercel.app/health` — should return `"status": "ok"` and `"api_key_configured": true`
   - `https://YOUR-APP.vercel.app/` — send a message to verify chat replies stream back.

If you change environment variables later, trigger a **Redeploy** in Vercel so the new values take effect.

## Troubleshooting

- **`OPENROUTER_API_KEY is not configured`**: On local, make sure `.env` exists (not only `.env.example`) and has your real key. On Vercel, add `OPENROUTER_API_KEY` under **Project Settings → Environment Variables** and redeploy.
- **HTTP 401**: Your API key is invalid or revoked. Generate a new key at https://openrouter.ai/keys.
- **HTTP 402 / 404 / empty response**: That free model may be temporarily unavailable. Set `OPENROUTER_MODEL=openrouter/free` and restart/redeploy.
- **HTTP 429**: Free-tier rate limit reached. Wait a moment and try again.
- **Template not found**: Make sure `templates/index.html` is committed to Git and Vercel's Root Directory points to the folder containing `app.py`.
