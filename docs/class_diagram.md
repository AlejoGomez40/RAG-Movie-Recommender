# Class Diagrams

## 1. Conceptual Design

```mermaid
classDiagram
    direction TB

    class ChatUI {
        +sendMessage(text)
        +showRecommendations(list)
    }
    class RecommenderAgent {
        +handleMessage(text) Reply
    }
    class Conversation {
        +messages
        +preferences
    }
    class UserPreferences {
        +genres
        +excludedGenres
        +attributes
        +feedback
    }
    class InputGuardrails {
        +validate(text) bool
    }
    class Guardrail {
        <<abstract>>
        +check(text) Decision
    }
    class PromptInjectionGuardrail
    class ProfanityGuardrail
    class RelevanceGuardrail
    class OutputGuardrails {
        +check(answer) answer
    }
    class LLM {
        +ask(prompt) text
    }
    class MovieRetriever {
        +findMovies(preferences) List~Movie~
    }
    class Movie {
        +id
        +title
        +genres
        +tags
        +rating
    }
    class Recommendation {
        +movie
        +explanation
    }

    ChatUI --> RecommenderAgent : sends messages
    RecommenderAgent --> Conversation : keeps
    Conversation *-- UserPreferences
    RecommenderAgent --> InputGuardrails : check input
    RecommenderAgent --> LLM : understand preferences
    RecommenderAgent --> MovieRetriever : find movies
    RecommenderAgent --> OutputGuardrails : check answer
    RecommenderAgent --> Recommendation : creates
    InputGuardrails o-- Guardrail
    InputGuardrails --> LLM : final check
    Guardrail <|-- PromptInjectionGuardrail
    Guardrail <|-- ProfanityGuardrail
    Guardrail <|-- RelevanceGuardrail
    MovieRetriever --> Movie : returns
    Recommendation --> Movie
```

## 2. Implementation Design

```mermaid
classDiagram
    direction TB

    class AgentNodes {
        <<module nodes.py>>
        +guardrail_node(state)
        +preference_elicitation_node(state, model)
        +recommendation_node(state, retriever, model)
        +output_guardrail_node(state)
    }
    class AgentState {
        <<TypedDict>>
        +messages
        +user_preferences
        +retrieved_items
        +input_allowed: bool
        +ready_to_recommend: bool
    }
    class UserPreferences {
        <<pydantic>>
        +genres
        +excluded_genres
        +key_attributes
        +feedback
    }
    class RecommendationResponse {
        <<pydantic>>
        +recommendations: List~RecommendationItem~
        +summary: str
    }
    class MovieLensRetriever {
        <<LangChain BaseRetriever>>
        +vectorstore: Chroma
        +k: int
        +min_ratings: int
    }

    class InputGuardRails {
        +validate_input(history, query) Tuple~bool, str~
    }
    class OutputGuardRails {
        +check(content, cards) Tuple
        +leaks_prompt(text) bool
    }
    class CatalogCheck {
        +unknown_ids
        +title_mismatches
        +ok: bool
    }

    class ModelGuardrail {
        <<abstract>>
        +block_threshold
        +warn_threshold
        +check(text) GuardrailResult
        +normalize(text) str
        +apply_rules(clean)* GuardrailResult
    }
    class GuardrailResult {
        +decision: Decision
        +reason: str
        +score: float
    }
    class PromptInjectionGuardrail {
        +apply_rules(clean)
    }
    class ProfanityGuardrail {
        +apply_rules(clean)
    }
    class RelevanceGuardrail {
        +titles: set
        +apply_rules(clean)
    }

    class Scorer {
        <<interface>>
        +call(text) float
    }
    class TransformersInjectionScorer
    class DetoxifyScorer
    class HybridRelevanceScorer

    AgentNodes ..> AgentState : reads / updates
    AgentState *-- UserPreferences : stored as dict
    AgentNodes ..> RecommendationResponse : LLM output
    AgentNodes --> MovieLensRetriever : retrieve movies
    AgentNodes --> InputGuardRails : check input
    AgentNodes --> OutputGuardRails : check answer
    AgentNodes ..> CatalogCheck : verify recommendations

    InputGuardRails *-- PromptInjectionGuardrail
    InputGuardRails *-- ProfanityGuardrail
    InputGuardRails *-- RelevanceGuardrail
    OutputGuardRails --> ProfanityGuardrail : is_abusive

    ModelGuardrail <|-- PromptInjectionGuardrail
    ModelGuardrail <|-- ProfanityGuardrail
    ModelGuardrail <|-- RelevanceGuardrail
    ModelGuardrail ..> GuardrailResult : returns
    ModelGuardrail o-- Scorer

    Scorer <|.. TransformersInjectionScorer
    Scorer <|.. DetoxifyScorer
    Scorer <|.. HybridRelevanceScorer
```
