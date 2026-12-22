from typing import Tuple
from src.guardrails.response_messages import ResponseMessages

MAXIMAL_QUERY_LENGTH = 2000

def deterministic_validation(query: str) -> Tuple[bool, str]:

  query_length = len(query)

  if query_length > MAXIMAL_QUERY_LENGTH:
    return False, ResponseMessages.QUERY_TOO_LONG.name

  if not query.strip():
    return False, ResponseMessages.QUERY_IS_EMPTY.name


  return True, ResponseMessages.SUCCESS.name

