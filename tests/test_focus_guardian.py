"""Focus Guardian: distraction tracking, nudges, cooldown, daily score and config wiring."""

from __future__ import annotations

import json
import stat

from perla.config import load_config
from perla.proactive.focus_guardian import FocusGuardian

DAY = "2026-12-24"


def _fg(tmp_path, **kw):
    kw.setdefault("enabled", True)
    kw.setdefault("nudge_after_seconds", 60)
    kw.setdefault("nudge_cooldown_seconds", 300)
    return FocusGuardian(stats_path=tmp_path / "focus.json", **kw)


def test_disabled_guardian_never_tracks(tmp_path):
    fg = _fg(tmp_path, enabled=False)
    assert fg.tick("Google Chrome", "YouTube", now=0, today=DAY) is None
    assert fg.tick("Google Chrome", "YouTube", now=100, today=DAY) is None
    assert not (tmp_path / "focus.json").exists()


def test_match_uses_app_and_tab_title(tmp_path):
    fg = _fg(tmp_path)
    assert fg.match_distraction("Google Chrome", "Lofi beats - YouTube") == "youtube"
    assert fg.match_distraction("Instagram", "") == "instagram"
    assert fg.match_distraction("Cursor", "live_pty.py - perla-live") == ""


def test_nudge_after_streak_then_cooldown(tmp_path):
    fg = _fg(tmp_path)
    assert fg.tick("Chrome", "YouTube", now=0, today=DAY) is None  # first tick only primes the clock
    assert fg.tick("Chrome", "YouTube", now=30, today=DAY) is None  # 30s streak
    nudge = fg.tick("Chrome", "YouTube", now=60, today=DAY)  # 60s streak -> nudge
    assert nudge and "Youtube" in nudge
    for t in range(90, 360, 30):
        assert fg.tick("Chrome", "YouTube", now=t, today=DAY) is None  # cooldown
    assert fg.tick("Chrome", "YouTube", now=360, today=DAY)  # cooldown over


def test_switching_back_to_work_resets_streak(tmp_path):
    fg = _fg(tmp_path)
    fg.tick("Chrome", "YouTube", now=0, today=DAY)
    fg.tick("Chrome", "YouTube", now=30, today=DAY)
    fg.tick("Cursor", "perla-live", now=60, today=DAY)
    assert fg.tick("Chrome", "YouTube", now=90, today=DAY) is None  # new streak, only 30s


def test_sleep_gap_is_not_counted(tmp_path):
    fg = _fg(tmp_path)
    fg.tick("Cursor", "code", now=0, today=DAY)
    fg.tick("Cursor", "code", now=3600, today=DAY)  # laptop slept for an hour
    assert fg.score(DAY) is None  # nothing counted


def test_score_report_and_private_stats_file(tmp_path):
    fg = _fg(tmp_path)
    t = 0
    fg.tick("Cursor", "code", now=t, today=DAY)
    for _ in range(6):  # 180s focused
        t += 30
        fg.tick("Cursor", "code", now=t, today=DAY)
    for _ in range(2):  # 60s on YouTube
        t += 30
        fg.tick("Chrome", "YouTube", now=t, today=DAY)
    assert fg.score(DAY) == 75
    report = fg.report(DAY)
    assert "75 percent" in report and "Youtube" in report and "1 baar" in report

    path = tmp_path / "focus.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    saved = json.loads(path.read_text())
    assert saved[DAY]["nudges"] == 1
    # Stats survive a restart
    assert _fg(tmp_path).score(DAY) == 75


def test_custom_site_list(tmp_path):
    fg = _fg(tmp_path, distracting_sites=["Cricbuzz"])
    assert fg.match_distraction("Chrome", "Live score - Cricbuzz") == "cricbuzz"
    assert fg.match_distraction("Chrome", "YouTube") == ""


def test_config_section_defaults_and_yaml(tmp_path):
    assert load_config(None).focus_guardian.enabled is False
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("focus_guardian:\n  enabled: true\n  nudge_after_seconds: 120\n")
    fg_cfg = load_config(cfg_file).focus_guardian
    assert fg_cfg.enabled is True and fg_cfg.nudge_after_seconds == 120
