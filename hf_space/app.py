"""Hugging Face Spaces entrypoint.

This file is the `app_file` declared in hf_space/README.md frontmatter.
It defers to the real dashboard at ../dashboard/app.py via dynamic import.

To deploy, push the repo root to a Space; HF
will treat hf_space/app.py as the entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project's src/ and dashboard/ importable when running on Spaces.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))

# Execute the real dashboard module
import runpy  # noqa: E402

runpy.run_path(str(ROOT / "dashboard" / "app.py"), run_name="__main__")
