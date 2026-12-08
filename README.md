# Nepal Law Project

Nepal Law Project is an English-language chatbot that helps people look up and
understand Nepalese laws. You can ask a legal question in the terminal, and the
chatbot finds relevant text from Nepalese statutes and uses it to prepare an
answer.

The chatbot is for legal information and research support, not a substitute for
advice from a qualified legal professional. Always check important answers
against current official legal sources.

## How it works

When you ask a question, the chatbot:

1. Separates the question into smaller requests when it contains more than one.
2. Identifies relevant Acts and search terms, including any section or article
   references in the question.
3. Looks for the relevant statute in its verified local PDF cache, curated
   sources, and the web. It reads the document and selects provisions related
   to your question.
4. Searches the web for requests it could not answer from the statute text.
5. Gives the retrieved legal text to an AI model, which writes an answer based
   on that information and indicates when the available sources are not enough.

The chatbot runs as a command-line application and uses LangGraph to manage
these steps. It retrieves statutes directly from the web and cache; the
separate legal-document ingestion scripts are not part of the chatbot's
current question-answering flow.

## Set up

You need Python 3.10 or newer, internet access, and API keys for OpenRouter and
Tavily. PyTorch is also required by the chatbot.

From the repository root, install the packages:

```powershell
python -m pip install -r chatbot/requirements.txt
python -m pip install torch
```

Create a `.env` file in the repository root:

```dotenv
OPENROUTER_API_KEY=your-openrouter-api-key
TAVILY_API_KEY=your-tavily-api-key
APP_URL=http://localhost:3000
```

`APP_URL` is optional. Do not commit your API keys.

## Run

From the repository root:

```powershell
python -m chatbot.main
```

Enter an English legal question at the prompt. Type `exit` or `quit` to end the
session.

## Tests

Run the chatbot tests from the repository root:

```powershell
python -m unittest discover -s chatbot/tests -v
```

## Separate document ingestion

The repository also includes scripts for building an English legal-document
index. This index is separate from the chatbot's current retrieval flow.

To ingest the Constitution, place it at
`data/raw_pdfs/en/constitution.pdf`, then run:

```powershell
python -m scraping.ingest_en_hybrid.ingest_constitution
```

To ingest other PDFs, run:

```powershell
python -m scraping.ingest_en_hybrid.ingest_other --path data/raw_pdfs/en
```

Use `--help` to see the ingestion options.
