"""Guardrails package. validate_input is loaded only when it is actually used,
so importing a single guardrail does not start the LLM client."""


def __getattr__(name):
    if name == "validate_input":
        from src.guardrails.input_guardrails import validate_input
        return validate_input
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")