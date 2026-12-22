# Conversational RAG Movie Recommender

A conversational movie recommender built on the MovieLens dataset using Retrieval-Augmented Generation (RAG), ChromaDB, an agentic LangGraph workflow, input/output guardrails, and a Streamlit chat UI.

> > Originally developed as a group project for the *Object-Oriented Analysis and Design (OAD)* course at TU Graz (WS 2026) together with Xavier Herzog, Aleksandar Čelić, and Stefan Stojšin.


## Features

- **Conversational Agent (`src/agents/`):** LangGraph state machine (`graph.py`, `nodes.py`, `state.py`) that tracks user preferences across turns and explains each recommendation.
- **RAG Pipeline (`src/rag/`):** Indexes the MovieLens catalog into a persistent ChromaDB vector store (`indexing.py`) and retrieves relevant candidates (`retriever.py`).
- **Input & Output Guardrails (`src/guardrails/`):** Prompt injection detection, profanity filtering, domain relevance checking, deterministic validation, and catalog grounding verification.
- **Streamlit UI (`src/ui/`):** Multi-conversation chat interface with live preference tracking, mock mode for testing without API calls, and optional TMDB movie posters (`posters.py`).
- **Documentation & Tests (`docs/`, `src/tests/`):** Requirement specification, UML class diagram, system architecture description, and pytest suite covering guardrails, preferences, and mock UI behavior.

## Project Structure

```text
RAG-Movie-Recommender/
├── .env.example                 # Environment variables template
├── .streamlit/config.toml       # Streamlit theme/UI configuration
├── requirements.txt             # Python dependencies
├── data/
│   ├── README.md                # Dataset instructions
│   ├── raw/                     # Place MovieLens CSV files here (gitignored)
│   └── vectorstore/             # Persisted ChromaDB index (gitignored)
├── docs/
│   ├── requirement_specification.md
│   ├── class_diagram.md
│   └── system_description.md
├── injection_test.csv           # Evaluation data for injection guardrails
├── relevenace_test.csv          # Evaluation data for relevance guardrails
├── threshold_test.csv           # Evaluation data for guardrail thresholds
└── src/
    ├── agents/                  # LangGraph workflow, prompts, schemas, preferences
    ├── guardrails/              # Input/output validation and classifiers
    ├── rag/                     # Indexing and retrieval pipeline
    ├── ui/                      # Streamlit app, mock agent, agent provider, posters
    ├── utils/                   # Configuration and env loader
    ├── tests/                   # Unit and integration tests
    ├── find_threshold.py        # Threshold tuning script for guardrails
    └── try_guardrails.py        # Manual guardrail testing script
```

## Getting Started

### Prerequisites

- Python 3.10+
- An OpenAI-compatible LLM and embedding API endpoint (configured for TU Graz LLMDuckt by default, or any compatible endpoint)
- *(Optional)* A free [TMDB](https://www.themoviedb.org/) API key to display movie posters

### Installation

1. Clone the repository and create a virtual environment:

   ```bash
   git clone [https://github.com/AlejoGomez40/RAG-Movie-Recommender.git](https://github.com/AlejoGomez40/RAG-Movie-Recommender.git)
   cd RAG-Movie-Recommender
   python -m venv .venv
   # Windows (PowerShell): .\.venv\Scripts\Activate.ps1
   # macOS/Linux:          source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in your values:

   ```env
   LLMDUCKT_API_KEY="your-api-key"
   LLMDUCKT_API_BASE_URL="[https://llm.tugraz.at/llmapi/v1](https://llm.tugraz.at/llmapi/v1)"
   LLM_MODEL_NAME="azure/gpt-5-mini"
   EMBEDDING_MODEL_NAME="azure/text-embedding-ada-002"

   # "mock" (no LLM calls) or "real" (LangGraph agent via LLM endpoint)
   UI_AGENT_MODE="real"

   # Optional: movie posters on recommendation cards
   TMDB_API_KEY=""
   ```

   You can also override the default guardrail judge instructions via `INPUT_GUARDRAIL_PROMPT` in `.env`.

4. Download a [MovieLens dataset](https://grouplens.org/datasets/movielens/) and place the CSV files in `data/raw/`:

   - `movies.csv`
   - `ratings.csv`
   - `tags.csv`
   - `links.csv` *(required for TMDB poster lookup)*

## Usage

1. **Run tests:**

   ```bash
   pytest
   ```

2. **Build the vector store (first run only):**

   ```bash
   python -m src.rag.indexing
   ```

3. **Launch the Streamlit app:**

   ```bash
   streamlit run src/ui/app.py
   ```

   Open `http://localhost:8501` in your browser. By default, `UI_AGENT_MODE="mock"` lets you explore the UI without calling an LLM; set `UI_AGENT_MODE="real"` to run the full agent. The first request in real mode downloads the injection and profanity classifiers.

## Known Notes

- Some MovieLens entries are TV miniseries/documentaries (e.g., *Planet Earth*). If poster lookup only queries TMDB's movie endpoint, those cards render without posters.
- Raw datasets and generated ChromaDB files are excluded from version control via `.gitignore`.
