from pathlib import Path
from typing import Any, Dict

import yaml


def load_paths_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)

