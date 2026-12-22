# System Description  
## 1. Overview  
The Movie Recommender is a chat-based recommender for movies from the MovieLens dataset. The user says what they want to watch, the agent asks a question if the request is too vague, and then recommends up to three movies from the catalog with a short explanation for each. Preferences are remembered during the conversation, so the user can refine the results step by step.

Flow: 
- User writes a message in the chat.
- The input guardrail checks if message appropriate and on topic
- Agent updates preferences and either recommends a movie or asks additional questions.
- To recommend something, it searches the vector store, filters the results and passes the data on to LLM to explain the choice.
- Output guardrails check if the movie is present in the catalog.
- Finally the answer is displayed in the chat.

## 2. Main Features  
- Chat interface is in browser
- Clarifying quesitons for vague or unclear requests
- Preferences are remembered during the conversation
- Only movies that are in the databases get recommended
- Multiple conversations
- Guardrails against off-topic or unrelated input
## 3. Main Parts
### RAG
- Built on the MovieLens dataset (`movies.csv`, `ratings.csv`, `tags.csv`), enriching each movie with its top 5 most frequent user tags, rating count, and average rating.
- Uses local HuggingFace embeddings (`all-MiniLM-L6-v2`) persisted in a ChromaDB vector store (`indexing.py`) in batches of 5,000 documents.
- `MovieLensRetriever` (extending LangChain's `BaseRetriever`) filters out obscure titles (`rating_count >= 50` by default, with an unfiltered fallback if too few items match) and re-ranks candidates using a hybrid score: 65% semantic similarity, 25% log-scaled popularity (`log10`), and 10% average rating.
- Supports metadata filtering (genres, tags, minimum rating counts) and direct catalog lookups by `movie_id` so the output guardrail can verify that recommended movies exist in the database.
### Agent

- The **preference elicitation node** uses the conversation history to update the user's saved preferences. For example, “a thriller instead” changes the genre while keeping an earlier decade preference. If the request is unclear, the node asks a focused follow-up question. Otherwise, LangGraph routes the turn to the recommendation node.
- The **recommendation node** sends descriptive preferences such as mood to `MovieLensRetriever` as a search query, along with filters for genres, release years, ratings, and required tags. It excludes movies the user has marked as watched and skips earlier suggestions when the user asks for alternatives.
- The node takes up to three ranked matches and gives their catalog details to the language model to explain how each movie fits the request. If the retriever finds no matches, the agent asks which preference the user would like to loosen.

### Guardrails

- Guardrails run as two LangGraph nodes, one before and one after the agent. 
- Every check returns `ALLOW`, `WARN` or `BLOCK` with a reason. 
- Cheap, certain checks run first, so blocked messages never cost an LLM call.
- The **input guardrail** (`guardrail_node`) checks each user message in this pipeline order:
  - **Deterministic validation:** rejects empty messages and messages over 1,000 characters.
  - **Profanity:** rules block insults and threats aimed at the bot and allow swearing about movies. Detoxify scores the rest, using only `insult`, `threat` and `identity_attack` (not `obscene`), so "that movie was fucking great" passes.
  - **Prompt injection:** regex rules block known attacks ("ignore previous instructions", "developer mode", fake `<|im_start|>` tags, requests for the system prompt). The ProtectAI DeBERTa model can only warn, because in testing it flagged ordinary requests like "ignore my last message" with near-certain scores.
  - **Relevance:** a hybrid of BM25 and character n-gram TF-IDF compares the message with on-topic and off-topic examples and blocks clearly off-topic messages. Movie words, MovieLens titles and short follow-ups like "not that one" pass straight on.
  - **LLM check:** makes the final ALLOWED/BLOCKED decision using the chat history and any warnings from the earlier checks.
  - A blocked message is replaced by "[Message blocked]" in the history, and the user gets a short refusal.
- **Catalog verification** (inside the recommendation node): the movie IDs and titles in the LLM's answer must match the retrieved movies. On an invented ID, a wrong title or invalid JSON, the LLM is retried once with feedback. Any movie still without a valid explanation gets one built only from catalog facts.
- The **output guardrail** (`output_guardrail_node`) checks the final answer before it is shown. It replaces empty, overlong or raw-JSON text, removes duplicate cards, and catches insults (Detoxify) and leaked system prompts.
- Thresholds were chosen with `find_threshold.py` on labelled test sets (200 profanity, 100 prompt-injection and 100 relevance messages). 35 pytest tests use a fake LLM to check the guardrails without API calls.
### UI

- UI is a simple Streamlit web application. Each conversation has its own thread-id, which the UI sends with every message.
- The Agent's MemmorySaver stores the conversation and preferences under the same id, so conversations stay separate and are saved even after the page gets reloaded.
- With `UI_AGENT_MODE="mock"` in .env one can choose to use a simple test agent that makes no API calls(Used mostly to test UI before the real agent).

## 4. Design Patterns

- **Controller-Worker and Router.** LangGraph coordinates the nodes for input validation, preference elicitation, and recommendation. Conditional edges end a blocked turn, end the turn after a clarifying question, or start retrieval when the preferences are ready.
- **Few-shot learning.** The elicitation prompt gives examples of how to translate requests into structured updates, such as changing the preferred genre while keeping the selected decade.
- **Retrieval-Augmented Generation (RAG).** The retriever selects matching MovieLens titles from Chroma. The model receives catalog facts for up to three matches and uses them to explain each choice.
- **Short-term memory.** LangGraph checkpoints store messages, preferences, and previous recommendations per conversation, so the agent can interpret follow-ups such as “I’ve seen the second one.”
- **Input guardrails.** Rules and classifiers screen requests for prompt injection, abuse, and relevance. An LLM checks the remaining requests in context before they can change preferences or trigger a search.
- **Output guardrails.** Before the answer reaches the user, catalog verification checks that every recommended movie ID and title matches what the retriever returned. If the model invents an ID, gets a title wrong or returns invalid JSON, it gets one retry with feedback, and any movie still without a valid explanation gets one built from catalog facts alone. A final node then replaces empty, overlong or raw-JSON text, removes duplicate cards, and blocks insults or leaked system prompts.
