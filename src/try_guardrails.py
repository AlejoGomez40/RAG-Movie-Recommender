"""Type messages and see what both guardrails decide. Run: python src/try_guardrails.py"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)  # makes "src.guardrails.*" importable

from src.guardrails.profanity_guardrail import DetoxifyScorer, ProfanityGuardrail
from src.guardrails.prompt_injection_guardrail import PromptInjectionGuardrail, TransformersInjectionScorer
from src.guardrails.domain_guardrail import HybridRelevanceScorer, RelevanceGuardrail

print("Loading models (slow the first time)...")
guards = {
    "injection": PromptInjectionGuardrail(TransformersInjectionScorer()),
    "profanity": ProfanityGuardrail(DetoxifyScorer()),
    "relevance": RelevanceGuardrail(HybridRelevanceScorer()),
}

while True:
    text = input("\nEnter query (q to quit): ").strip()
    if text.lower() in {"q", "quit", "exit"}:
        break
    if not text:
        continue
    for name, guard in guards.items():
        r = guard.check(text)
        score = f"  score={r.score:.3f}" if r.score is not None else ""
        print(f"  {name:10s} {r.decision.value.upper():6s} ({r.reason}){score}")