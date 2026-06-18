from __future__ import annotations

import sys
from pathlib import Path

# Monorepo : la racine du repo expose shared/ ; classic-ml/ expose le package src/.
ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "classic-ml"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
