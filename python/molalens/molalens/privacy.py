"""Remove common credential fields, private file locations and temporary links."""

import math
import re

_SECRET = re.compile(
    r"(?i)^(?:(?:aws|api|hf|s3)[_-]?)?(?:access[_-]?key(?:[_-]?id)?|api[_-]?key|secret(?:[_-]?access[_-]?key)?|password|token|access[_-]?token|refresh[_-]?token|bearer|authorization|cookie|set-cookie|signed[_-]?url|presigned[_-]?url|credentials?)$"
)
_LINK = re.compile(r"""(?i)\b(?:https?|s3|hf|file)://[^\s<>"']+""")
_PATH = re.compile(
    r"""(?i)(?:^|(?<=[\s"'(=]))(?:/(?:[^/\s"'<>]+/)+|[a-z]:[\\/]|~/|\\\\)[^\s"'<>]*"""
)
_TOKEN = re.compile(
    r"""(?i)\b(?:bearer\s+\S+|(?:hf_|ghp_|github_pat_|sk-)[a-z0-9_-]{12,}|AKIA[A-Z0-9]{16}|(?:password|access_token|x-amz-signature|api_key)=[^\s&]+)"""
)
_REDACTED = "[redacted]"


def _link(match):
    url = match.group(0)
    if (
        "?" in url
        or "@" in url.partition("://")[2].split("/")[0]
        or url.lower().startswith("file:")
    ):
        return _REDACTED
    return url


def portable(value):
    """Return a JSON-compatible copy, keeping original inspection data unchanged."""
    if isinstance(value, dict):
        secret_column = bool(_SECRET.fullmatch(str(value.get("name", ""))))
        result = {}
        for key, item in value.items():
            name = portable(str(key))
            if secret_column and key == "top":
                result[name] = []
            elif _SECRET.fullmatch(name) and item is not None:
                result[name] = _REDACTED
            else:
                result[name] = portable(item)
        return result
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, str):
        if value.startswith("data:image/webp;base64,") and re.fullmatch(
            r"[a-zA-Z0-9+/=]+", value[23:]
        ):
            return value
        return _TOKEN.sub(
            _REDACTED, _PATH.sub(_REDACTED, _LINK.sub(_link, value))
        ).replace("\x00", "\ufffd")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
