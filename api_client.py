"""HTTP client used by the Streamlit interface."""
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

BASE_URL = os.environ.get("OS_ANALYTICS_API", "http://127.0.0.1:8000").rstrip("/")
OPENER = build_opener(ProxyHandler({}))


class APIError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def request(path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    query = Request(f"{BASE_URL}/api/{path}", data=body, headers=headers)
    try:
        with OPENER.open(query, timeout=15) as response:
            return json.load(response)
    except HTTPError as error:
        try:
            detail = json.load(error).get("detail", "Unexpected backend response")
        except (ValueError, AttributeError):
            detail = "Unexpected backend response"
        raise APIError(str(detail), error.code) from error
    except (URLError, TimeoutError, OSError) as error:
        raise APIError(f"Backend unavailable at {BASE_URL}") from error
