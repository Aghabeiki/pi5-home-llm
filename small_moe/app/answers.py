"""The app's own short answer when the model writes nothing after an action."""
import json
import re

# A tool result with one of these words in a text of it is not a success.
BAD_WORDS = re.compile(r"error|fail|not found|unable|could not|cannot|can't|unavailable|invalid|denied"
                       r"|not supported|no such", re.IGNORECASE)


def _has_error(value, depth=0):
    if depth > 8:
        return True
    if isinstance(value, str):
        return bool(BAD_WORDS.search(value))
    if isinstance(value, dict):
        for key, v in value.items():
            name = str(key).lower()
            if (name.startswith("error") or name in ("is_error", "iserror", "failed", "exception")) and v:
                return True
            if name in ("success", "ok") and v is False:
                return True
            if name in ("response_type", "status") and str(v).lower() in ("error", "failed", "failure"):
                return True
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return any(_has_error(v, depth + 1) for v in items)


def succeeded(content):
    """False if a tool result says that something went wrong, or is empty."""
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if not isinstance(content, str) or not content.strip():
        return False
    try:
        value = json.loads(content)
    except (ValueError, RecursionError):
        value = content
    return value is not False and not _has_error(value)


def confirmation(messages, sentence="Done."):
    """`sentence` if it fits when the model says nothing now, else "".

    Only when the last messages are tool results and all of them succeeded.
    An empty sentence means the model's own answer is kept.
    """
    results = []
    for m in reversed(messages):
        if m.get("role") != "tool":
            break
        results.append(m.get("content"))
    if not results or not all(succeeded(c) for c in results):
        return ""
    return sentence
