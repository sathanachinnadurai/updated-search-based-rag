# Margin 2.0

## Features
- General AI chat using Groq
- Existing document RAG using FastEmbed embeddings and hybrid semantic/keyword retrieval
- PDF, DOCX, TXT, Markdown, CSV, Python and Jupyter Notebook uploads
- Web search using Tavily
- Website URL reading
- OpenAI GPT Image generation
- Conversation history during the active Streamlit session
- Original burgundy, dusty rose, pink and cream theme

## Setup in Antigravity (Windows PowerShell)

1. Open this folder in Antigravity.
2. Open Terminal.
3. Create a virtual environment:

   `py -m venv .venv`

4. Activate it:

   `.\.venv\Scripts\Activate.ps1`

5. Install packages:

   `pip install -r requirements.txt`

6. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
7. Add your own Groq, Tavily and OpenAI API keys to `secrets.toml`.
8. Start the app:

   `streamlit run app.py`

## API keys
- Groq: https://console.groq.com/keys
- Tavily: https://app.tavily.com/
- OpenAI: https://platform.openai.com/api-keys

Keep `.streamlit/secrets.toml` private. Never commit API keys to GitHub.

## Notes
- General chat requires a working Groq API key.
- Web search requires a Tavily API key.
- Image generation requires an OpenAI API key, API billing/access, and an available GPT Image model.
- First document upload downloads/initializes the embedding model; the first run can take longer.
- Scanned PDFs need OCR before their text can be indexed.
- This is a multi-feature assistant, not a full ChatGPT replica. It does not include built-in voice, video, user accounts, or cloud-synced memory.
