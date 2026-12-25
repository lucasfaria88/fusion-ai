# Fusion AI

A local, privacy-first multi-model LLM web interface built with Python and Flask. Fusion AI queries multiple frontier models in parallel, tracks thinking time and token usage, and synthesizes a final verdict using an anonymized **Blind Judge**.

## Features

- **Parallel Multi-Model Execution:** Query OpenAI (GPT), Anthropic (Claude), Google (Gemini), and Kimi side by side with real-time streaming.
- **Anonymized Blind Judge:** Evaluates and synthesizes model outputs without knowing which provider generated which response.
- **PDF & Image Support:** Drag and drop images or PDFs into the prompt (supports native document handling and `pypdf` text extraction fallback).
- **Instant Stream Control:** Cancel active generations across all backends at once using the **Stop** button or the **`Esc`** key.
- **Adaptive Reasoning Handling:** Automatically scales timeouts based on reasoning effort (`low` / `medium` / `high` / `max`) and surfaces live status updates during silent reasoning phases.
- **Local Persistence:** Saves conversation history, settings, and usage locally in an uncluttered off-white web UI.

## Quick Start

### 1. Clone the repository
~~~bash
git clone https://github.com/lucasfaria88/fusion-ai.git
cd fusion-ai
~~~

### 2. Create a virtual environment and install dependencies
~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

### 3. Configure API keys
~~~bash
cp .env.example .env
~~~
Edit `.env` with your provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, etc.).

### 4. Run the app
~~~bash
python app.py
~~~
Open **`http://127.0.0.1:8765`** in your browser.

## Project Structure

- `app.py` — Flask server, streaming endpoints, PDF/image handling, provider clients, and Blind Judge pipeline.
- `fusion.py` — Core CLI / multi-model utility logic.
- `templates/` — Frontend HTML/CSS/JS interface.
- `requirements.txt` — Python dependencies.
- `.env.example` — Template of required environment variables (no keys included).

## Privacy & Security

Local secrets and personal data (`.env`, `chats/`, `uploads/`, `leads/`, `memory.md`, `settings.json`, `usage.json`, `quotas.json`) are excluded via `.gitignore` and never committed to the repository.
