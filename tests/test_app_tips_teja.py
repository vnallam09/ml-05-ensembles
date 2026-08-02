# ============================================================
# tests/test_app_tips_teja.py
# ============================================================
# WHY: Smoke test my Phase 5 custom project module.
#
# Run:
#   uv run python -m pytest

from mlstudio import app_tips_teja


def test_app_tips_teja_has_main() -> None:
    """Verify my custom project module exposes a main function."""
    assert callable(app_tips_teja.main)
