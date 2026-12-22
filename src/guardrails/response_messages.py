from enum import Enum

class ResponseMessages(Enum):
  SUCCESS = "Success"
  QUERY_TOO_LONG = "Query too long"
  QUERY_IS_EMPTY = "Query is empty"