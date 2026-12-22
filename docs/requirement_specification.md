## 1. Overview

The Movie Recommender is a chat-based recommender system,  where a user describes in a chat what kind of movie they would like to see. The system asks additional questions until an answer clarifies itself and movie is found. The system also has the ability to store preferences during the session, getting better with each answer. Our Movie Recommender uses an existing movie database from Movie Lens, a local embedding model for searching, and a connection to the LLMDuckt API for the conversation.

## 2. Business Case

A streaming platform could use the system to help users who don't know what to watch to find their pick. Instead of scrolling through long lists, users would find a movie in a short conversation with the chat-bot. Since only movies from the catalog are recommended, users never get suggestions that don't exist.

## 3. Glossary

| Term         | Description                                                                                |
| ------------ | ------------------------------------------------------------------------------------------ |
| Embedding    | List of numbers representing the meaning of some text (similar text get similar embedding) |
| Guardrail    | Check after user input that blocks off-topic or unrelated content                          |
| MemorySaver  | LangGraph component that stores conversation states per thread-id                          |
| RAG          | Retrieval-Augmented Generation: LLM answers based on movies from the movie catalog         |
| Session      | One conversation from start until finish, each having a unique thread-id                   |
| Vector Store | Database storing the embeddings which is also used for query processing                    |

## 4. System Functions

| ID  | requirement                                        | type    | priority |
| --- | -------------------------------------------------- | ------- | -------- |
| 1.1 | accept a movie request in the chat                 | evident | high     |
| 1.2 | ask a clarifying question when a request is vague  | evident | high     |
| 1.3 | store user preferences during the session          | hidden  | high     |
| 2.1 | search the movie catalog for matching movies       | hidden  | high     |
| 2.2 | show title, year and genres of recommended movies  | evident | high     |
| 2.3 | explain why each movie was recommended             | evident | high     |
| 3.1 | reject off-topic or inappropriate input            | evident | high     |
| 3.2 | check that recommended movies exist in the catalog | hidden  | high     |
| 4.1 | start a new session or switch to a previous one    | evident | average  |

## 5. System Attributes

| attribute           | constraint                                                         | priority |
| ------------------- | ------------------------------------------------------------------ | -------- |
| response time       | an answer must be shown within 10 seconds                          | high     |
| grounding precision | 100% of recommended movies must exist in the movie catalog         | high     |
| explainability     | every recommended movie must come with an explanation              | high     |
| cost per query      | a user message must use at most 3 LLM calls (1000 prompts / month) | high     |

## 6. Conceptual Model

```mermaid
flowchart LR
    User --> Guardrail --> Agent --> MovieCatalog
```

User sends a message to the Guardrail → Guardrail passes it to the Agent → Agent searches the Movie Catalog

A lightweight sketch of the key concepts and their relationships.

## 7. Constraints & Interfaces

| type               | example                                                                        |
| ------------------ | ------------------------------------------------------------------------------ |
| external interface | LLMDuckt API (LLM for the conversation)                                        |
| external interface | MovieLens dataset                                                              |
| external interface | local embedding model                                                          |
| constraint         | each team member gets 1000 prompts per month to LLMDuckt                       |
| constraint         | preferences are only kept for the active session                               |
| constraint         | the MovieLens dataset and the vector store are not committed to the repository |

## 8. Use Cases

Actor: User, a person looking for a movie

| id  | name                  | description                                                      |
| --- | --------------------- | ---------------------------------------------------------------- |
| 1   | GetRecommendation     | user describes what they want and receives movie recommendations |
| 2   | AskClarifyingQuestion | system asks for more input when the request is too vague         |
| 3   | CheckCatalog          | every suggested movie is verified against the movie catalog      |
| 4   | RefineRecommendation  | user rejects or adjusts the request, system tries again          |
| 5   | RejectInvalidInput    | system declines off-topic or unrelated input                     |
| 6   | StartNewSession       | user starts a new conversation or switches to a previous one     |
