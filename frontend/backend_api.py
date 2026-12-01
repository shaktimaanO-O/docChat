import requests


class DocChatAPIError(Exception):
    """A user-facing error from a DocChat request."""


def _post_json(url, *, timeout, **payload):
    try:
        response = requests.post(url, timeout=timeout, **payload)
    except requests.Timeout:
        raise DocChatAPIError("The request took too long. Please try again.") from None
    except requests.RequestException:
        raise DocChatAPIError("DocChat could not connect to its backend. Please try again.") from None

    try:
        data = response.json()
    except ValueError:
        data = None

    if response.ok and isinstance(data, dict):
        return data
    detail = data.get("detail") if isinstance(data, dict) else None
    if isinstance(detail, str):
        raise DocChatAPIError(detail)
    raise DocChatAPIError("DocChat could not complete the request. Please try again.")


def upload_document_to_backend(fastapi_base_url, uploaded_file, session_id=None):
    return _post_json(
        f"{fastapi_base_url}/upload-document/",
        files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
        data={"session_id": session_id} if session_id else None,
        timeout=120,
    )


def chat_with_backend_agent(fastapi_base_url, session_id, query, enable_web_search):
    data = _post_json(
        f"{fastapi_base_url}/chat/",
        json={"session_id": session_id, "query": query, "enable_web_search": enable_web_search},
        timeout=90,
    )
    return data.get("response", "DocChat did not return an answer."), data.get("trace_events", [])
