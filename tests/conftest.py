"""Shared test setup. Window tests close windows with unsaved edits; the real "Save changes?" prompt would block, so
it is answered "Discard" unless a test opts in with @pytest.mark.real_prompts (test_project_session covers it)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# The reference voice and its approved recordings are private and not published. Test files marked
# "needs: private-voice" and tests marked @pytest.mark.private_voice are skipped without them. Standalone scripts
# ("Run: envs\\qwen3tts...") are started by scripts/dev/run_suite.py, not collected by pytest.
ROOT = Path(__file__).resolve().parents[1]
HAVE_PRIVATE_VOICE = ((ROOT / "voice_samples/owner/signature/styles/signature_podcast_pro.json").is_file()
                      and (ROOT / "src/zerovoice/style_presets.json").is_file())
collect_ignore = [] if HAVE_PRIVATE_VOICE else [
    p.name for p in Path(__file__).parent.glob("test_*.py") if "needs: private-voice" in p.read_text(encoding="utf-8")]


def pytest_configure(config):
    config.addinivalue_line("markers", "real_prompts: keep the real unsaved-changes prompt")
    config.addinivalue_line("markers", "private_voice: needs the unpublished reference voice")
    config.addinivalue_line("markers", "auto_workflow: keep automatic mastering after generation (app default)")


def pytest_collection_modifyitems(items):
    if not HAVE_PRIVATE_VOICE:
        for it in items:
            if "private_voice" in it.keywords:
                it.add_marker(pytest.mark.skip(reason="needs the unpublished reference voice"))


@pytest.fixture(autouse=True, scope="session")
def _private_workspace(tmp_path_factory):
    """Phase 7: project work folders (crash recovery) go to a temporary folder, never into the real
    cache\\workspace, unless a test sets paths/workspace itself."""
    try:
        from zerovoice.app import workspace as ws
    except Exception:          # suites that run in other environments (no Qt)
        yield
        return
    old = ws.CACHE
    ws.CACHE = tmp_path_factory.mktemp("zv_cache")
    yield
    ws.CACHE = old


@pytest.fixture(autouse=True)
def _no_blocking_save_prompt(request, monkeypatch):
    if "real_prompts" in request.keywords:
        return
    try:
        from zerovoice.app.session import Session
    except Exception:          # suites that run in other environments (no Qt)
        return
    monkeypatch.setattr(Session, "confirm_discard", lambda self, what: True)


@pytest.fixture(autouse=True)
def _no_auto_master(request, monkeypatch):
    """Automatic mastering after generation is the app default (Phase 6A). Older tests assert exact job sequences, so
    it is off for them; tests marked auto_workflow exercise it."""
    if "auto_workflow" in request.keywords:
        return
    try:
        from zerovoice.app import settings
    except Exception:
        return
    monkeypatch.setitem(settings.DEFAULTS, "workflow/auto_master", False)
