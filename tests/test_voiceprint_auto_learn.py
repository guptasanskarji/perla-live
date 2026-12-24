"""Owner voiceprint auto-learn: EMA update, anchor drift guard, persistence and reset on re-enroll."""

from __future__ import annotations

import json

import numpy as np

from perla.audio.voiceprint import OwnerVoiceprintVerifier
from perla.config import load_config


class _FakeExtractor:
    """Maps each clip to a deterministic embedding stored in its first sample (seeded RNG)."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def create_stream(self):
        return _FakeStream()

    def compute(self, stream):
        rng = np.random.default_rng(int(stream.seed))
        return rng.normal(size=self.dim)


class _FakeStream:
    seed = 0

    def accept_waveform(self, sr, sig):
        self.seed = int(round(float(sig[0]) * 1000))

    def input_finished(self):
        pass


def _clip(seed: int) -> np.ndarray:
    sig = np.full(16000, 0.01, dtype=np.float32)
    sig[0] = seed / 1000.0
    return sig


def _verifier(tmp_path):
    return OwnerVoiceprintVerifier(
        voiceprint_path=tmp_path / "vp.npy",
        enabled=True,
        threshold=0.3,
        sherpa_model_path=__file__,  # any existing file; the fake factory ignores it
        extractor_factory=lambda _p: _FakeExtractor(),
    )


def test_verify_exposes_embedding_and_adapt_moves_centroid(tmp_path):
    vp = _verifier(tmp_path)
    vp.enroll_from_samples([_clip(1)], sr=16000)
    assert (tmp_path / "vp_anchor.npy").is_file()
    res = vp.verify(_clip(1), sr=16000)
    assert res.matched and res.embedding is not None

    other = vp.verify(_clip(2), sr=16000).embedding
    before = float(np.dot(vp._centroid, other))
    assert vp.adapt(other, rate=0.05, min_anchor_similarity=0.5)
    assert float(np.dot(vp._centroid, other)) > before
    meta = json.loads((tmp_path / "vp.json").read_text())
    assert meta["adapted_count"] == 1
    assert vp.status_summary()["adapted_count"] == 1
    # Persisted: a fresh verifier loads the adapted centroid
    assert np.allclose(_verifier(tmp_path)._centroid, vp._centroid, atol=1e-6)


def test_drift_guard_blocks_takeover(tmp_path):
    vp = _verifier(tmp_path)
    vp.enroll_from_samples([_clip(1)], sr=16000)
    stranger = vp.verify(_clip(7), sr=16000).embedding
    applied = sum(vp.adapt(stranger, rate=0.2, min_anchor_similarity=0.8) for _ in range(50))
    anchor = np.load(tmp_path / "vp_anchor.npy")
    assert applied < 50
    assert float(np.dot(vp._centroid, anchor)) >= 0.8


def test_reenroll_resets_anchor_and_clear_removes_it(tmp_path):
    vp = _verifier(tmp_path)
    vp.enroll_from_samples([_clip(1)], sr=16000)
    vp.adapt(vp.verify(_clip(2), sr=16000).embedding, min_anchor_similarity=0.0)
    vp.enroll_from_samples([_clip(3)], sr=16000)
    assert np.allclose(np.load(tmp_path / "vp_anchor.npy"), vp._centroid, atol=1e-6)
    assert "adapted_count" not in json.loads((tmp_path / "vp.json").read_text())
    vp.clear_voiceprint()
    assert not (tmp_path / "vp_anchor.npy").exists()


def test_adapt_rejects_wrong_shape_and_unenrolled(tmp_path):
    vp = _verifier(tmp_path)
    assert vp.adapt(np.ones(16)) is False  # not enrolled
    vp.enroll_from_samples([_clip(1)], sr=16000)
    assert vp.adapt(np.ones(8)) is False


def test_auto_learn_config_defaults(tmp_path):
    wake = load_config(None).wake
    assert wake.voiceprint_auto_learn is False and wake.voiceprint_learn_min_score == 0.45
    f = tmp_path / "c.yaml"
    f.write_text("wake:\n  voiceprint_auto_learn: true\n  voiceprint_learn_min_score: 0.6\n")
    wake = load_config(f).wake
    assert wake.voiceprint_auto_learn is True and wake.voiceprint_learn_min_score == 0.6


# ---------- Multi-user VoiceprintRegistry ----------

from perla.audio.voiceprint import VoiceprintRegistry, resolve_voiceprints_dir  # noqa: E402


def _registry(tmp_path, **kw):
    return VoiceprintRegistry(
        tmp_path / "voiceprints",
        legacy_path=tmp_path / "vp.npy",
        legacy_name=kw.pop("legacy_name", "sanskar"),
        enabled=True,
        threshold=kw.pop("threshold", 0.9),
        sherpa_model_path=__file__,
        extractor_factory=lambda _p: _FakeExtractor(),
        **kw,
    )


def test_registry_identifies_each_speaker_and_blocks_strangers(tmp_path):
    reg = _registry(tmp_path)
    reg.enroll("Sanskar", [_clip(1)])
    reg.enroll("raman", [_clip(2)])
    assert reg.speakers() == ["raman", "sanskar"]
    r1, r2, stranger = reg.verify(_clip(1)), reg.verify(_clip(2)), reg.verify(_clip(9))
    assert r1.matched and r1.speaker == "sanskar"
    assert r2.matched and r2.speaker == "raman"
    assert not stranger.matched


def test_registry_adapt_touches_only_that_speaker(tmp_path):
    reg = _registry(tmp_path)
    reg.enroll("sanskar", [_clip(1)])
    reg.enroll("raman", [_clip(2)])
    raman_before = np.load(tmp_path / "voiceprints" / "raman.npy")
    emb = reg.verify(_clip(3)).embedding
    assert reg.adapt(emb, "sanskar", min_anchor_similarity=0.0)
    assert np.allclose(np.load(tmp_path / "voiceprints" / "raman.npy"), raman_before)
    st = {sp["name"]: sp for sp in reg.status_summary()["speakers"]}
    assert st["sanskar"]["adapted_count"] == 1 and st["raman"]["adapted_count"] == 0
    assert reg.adapt(emb, "nobody") is False


def test_registry_migrates_legacy_owner_once_and_clears(tmp_path):
    legacy = _verifier(tmp_path)  # writes tmp_path/vp.npy
    legacy.enroll_from_samples([_clip(1)])
    reg = _registry(tmp_path, legacy_name="Sanskar")
    assert reg.speakers() == ["sanskar"]
    assert reg.verify(_clip(1)).speaker == "sanskar"
    assert (tmp_path / "vp.npy").is_file()  # legacy kept
    reg.enroll("raman", [_clip(2)])
    assert reg.clear("raman") == ["raman"] and reg.speakers() == ["sanskar"]
    assert reg.clear() == ["sanskar"] and not reg.is_enrolled()
    assert not (tmp_path / "vp.npy").exists()  # not re-migrated next start
    assert _registry(tmp_path).speakers() == []


def test_registry_picks_up_profiles_enrolled_by_another_process(tmp_path):
    live = _registry(tmp_path)
    assert not live.is_enrolled()
    _registry(tmp_path).enroll("raman", [_clip(2)])  # e.g. perla-doctor while Perla runs
    assert live.verify(_clip(2)).speaker == "raman"


def test_registry_rejects_bad_names_and_resolves_default_dir(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        _registry(tmp_path).enroll("../evil", [_clip(1)])
    assert resolve_voiceprints_dir("", tmp_path / "vp.npy") == tmp_path / "voiceprints"
    assert resolve_voiceprints_dir("~/x", "/a/b.npy").name == "x"
