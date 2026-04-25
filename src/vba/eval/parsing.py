import ast
import json
from typing import Any, Dict


def _literal_dict_parse(text: str) -> Dict[str, Any]:
    cleaned = text.replace('\\"', '"').replace("\\'", "'")
    parsed = ast.literal_eval(cleaned)
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"Literal parse did not return a dict: {text}")


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return _literal_dict_parse(candidate)

    return _literal_dict_parse(text)
