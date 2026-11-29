"""REVELIO-LLM: failure-mode discovery over compositions of multi-turn jailbreak tactics.

The search algorithms come from the REVELIO framework (``scenic_builder``), included as the git submodule
``Revelio`` with the small fixes in ``patches/framework-fixes.patch``.
"""

import sys
from pathlib import Path

_FRAMEWORK = Path(__file__).resolve().parent.parent / "Revelio"
_SEARCH = _FRAMEWORK / "scenic_builder" / "search.py"

if not _SEARCH.is_file():
    raise ImportError("REVELIO framework not found in Revelio/. From the repository root run: git submodule update --init Revelio")
if "max_attempts = 200" not in _SEARCH.read_text(encoding="utf-8"):
    raise ImportError("The framework fixes are not applied. From the repository root run: "
                      "git -C Revelio apply ../patches/framework-fixes.patch")

sys.path.append(str(_FRAMEWORK))
