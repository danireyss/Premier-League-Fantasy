"""Run every page of the app headless and report exceptions.

    uv run python scripts/smoke_check.py              # every page in ui/views
    uv run python scripts/smoke_check.py projection   # just these

AppTest never settles a fragment with run_every, so st.fragment is replaced
with a pass-through before the app loads; the live pages then render once.
"""

import sys
from pathlib import Path

import streamlit

streamlit.fragment = lambda *a, **k: (lambda f: f)

from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
views = sys.argv[1:] or sorted(
    p.stem for p in (ROOT / "ui" / "views").glob("*.py") if p.stem != "__init__"
)
failed = False
for page in views:
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    at.switch_page(f"ui/views/{page}.py").run()
    errors = [e.value[:300] for e in at.exception]
    failed |= bool(errors)
    print(f"{page:12} exceptions: {errors} frames: {len(at.dataframe)}", flush=True)
sys.exit(1 if failed else 0)
