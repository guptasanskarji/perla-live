"""Comprehensive unmocked tests for V3-1: Neural Model Provisioner, KWS BPE Compiler,
~/.perla/models/ Auto-Discovery, `perla-doctor --setup-models`, and Dashboard Model Manager.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.machinery
import io
import json
import re
import sys
import tarfile
import threading
import time
import types
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from perla.audio.sherpa_kws import (
    SherpaKWSDetector,
    _compile_runtime_keywords_file,
    _tokenize_phrase_for_model,
)
from perla.audio.voiceprint import OwnerVoiceprintVerifier
from perla.audio.wake_word import StreamingWakeWordDetector
from perla.config import load_config
from perla.doctor import _check_kws_and_voiceprint, _check_smart_turn, _setup_models_cli
from perla.stt.smart_turn import SmartTurnDetector
from perla.utils import model_provisioner
from perla.utils.model_provisioner import (
    NEURAL_MODELS,
    NeuralModelSpec,
    discover_kws_model_dir,
    discover_smart_turn_model_path,
    discover_voiceprint_model_path,
    get_models_status,
    normalize_model_keys,
    provision_models,
    safe_extract_tar,
    validate_download_url,
)
from perla.web.dashboard import DashboardPaths, DashboardServer


def _build_valid_kws_tar_bz2(root_name: str = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01") -> bytes:
    buf = io.BytesIO()
    files = {
        f"{root_name}/tokens.txt": b"<blk> 0\n\xe2\x96\x81HEY 1\n\xe2\x96\x81PER 2\nLA 3\n\xe2\x96\x81SLEEP 4\n\xe2\x96\x81STOP 5\n",
        f"{root_name}/bpe.model": b"dummy-bpe-model",
        f"{root_name}/encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx": b"encoder-onnx-bytes",
        f"{root_name}/decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx": b"decoder-onnx-bytes",
        f"{root_name}/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx": b"joiner-onnx-bytes",
    }
    with tarfile.open(fileobj=buf, mode="w:bz2") as tf:
        dir_info = tarfile.TarInfo(name=root_name)
        dir_info.type = tarfile.DIRTYPE
        dir_info.mode = 0o755
        tf.addfile(dir_info)
        for name, data in files.items():
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


class _LocalArtifactServer:
    """In-process localhost HTTP server serving exact byte payloads & counting hits."""

    def __init__(
        self,
        routes: dict[str, bytes],
        *,
        redirects: dict[str, str] | None = None,
        delay_s: float = 0.0,
        gate: threading.Event | None = None,
        entered: threading.Event | None = None,
    ) -> None:
        self.routes = dict(routes)
        self.redirects = dict(redirects or {})
        self.delay_s = float(delay_s)
        self.gate = gate
        self.entered = entered
        self.hits: dict[str, int] = {}
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_LocalArtifactServer":
        srv = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):  # noqa: N802
                if srv.entered is not None:
                    srv.entered.set()
                if srv.gate is not None:
                    srv.gate.wait(timeout=3.0)
                if srv.delay_s > 0:
                    time.sleep(srv.delay_s)
                redirect_to = srv.redirects.get(self.path)
                if redirect_to is not None:
                    with srv._lock:
                        srv.hits[self.path] = srv.hits.get(self.path, 0) + 1
                    self.send_response(302)
                    self.send_header("Location", redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                payload = srv.routes.get(self.path)
                with srv._lock:
                    srv.hits[self.path] = srv.hits.get(self.path, 0) + 1
                if payload is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _make_test_specs(base_url: str, kws_bytes: bytes, vp_bytes: bytes, st_bytes: bytes) -> dict[str, NeuralModelSpec]:
    return {
        "kws": NeuralModelSpec(
            key="kws",
            cli_key="kws",
            name="Test KWS",
            url=f"{base_url}/kws.tar.bz2",
            filename="sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
            target_name="sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01",
            size_bytes=len(kws_bytes),
            sha256=hashlib.sha256(kws_bytes).hexdigest(),
            archive=True,
            license="Apache-2.0",
            description="Test KWS archive",
        ),
        "voiceprint": NeuralModelSpec(
            key="voiceprint",
            cli_key="voiceprint",
            name="Test Voiceprint",
            url=f"{base_url}/vp.onnx",
            filename="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
            target_name="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
            size_bytes=len(vp_bytes),
            sha256=hashlib.sha256(vp_bytes).hexdigest(),
            archive=False,
            license="Apache-2.0",
            description="Test CAM++ ONNX",
        ),
        "smart_turn": NeuralModelSpec(
            key="smart_turn",
            cli_key="smart-turn",
            name="Test Smart Turn",
            url=f"{base_url}/smart_turn.onnx",
            filename="smart-turn-v3.2-cpu.onnx",
            target_name="smart-turn-v3.2-cpu.onnx",
            size_bytes=len(st_bytes),
            sha256=hashlib.sha256(st_bytes).hexdigest(),
            archive=False,
            license="BSD-2-Clause",
            description="Test Smart Turn ONNX",
        ),
    }


class TestManifestAndURLSecurity:
    def test_verified_manifest_integrity(self):
        assert set(NEURAL_MODELS.keys()) == {"kws", "voiceprint", "smart_turn"}
        hex64 = re.compile(r"^[0-9a-f]{64}$")
        for key, spec in NEURAL_MODELS.items():
            assert spec.key == key
            assert spec.url.startswith("https://")
            assert validate_download_url(spec.url) == spec.url
            assert hex64.match(spec.sha256), f"Invalid SHA-256 for {key}: {spec.sha256}"
            assert spec.size_bytes > 1_000_000
            assert spec.filename
            assert spec.target_name

        assert NEURAL_MODELS["kws"].archive is True
        assert NEURAL_MODELS["kws"].sha256 == "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a"
        assert NEURAL_MODELS["voiceprint"].archive is False
        assert NEURAL_MODELS["voiceprint"].sha256 == "357a834f702b80161e5b981182c038e18553c1f2ca752ed6cec2052365d4129b"
        assert NEURAL_MODELS["smart_turn"].archive is False
        assert NEURAL_MODELS["smart_turn"].sha256 == "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"

    def test_url_validation_rejects_non_https_and_non_localhost_http(self):
        with pytest.raises(ValueError):
            validate_download_url("http://example.com/model.onnx")
        with pytest.raises(ValueError):
            validate_download_url("file:///etc/passwd")
        with pytest.raises(ValueError):
            validate_download_url("http://127.0.0.1:8080/model.onnx", allow_http_localhost=False)
        with pytest.raises(ValueError):
            validate_download_url("http://example.com/model.onnx", allow_http_localhost=True)
        assert (
            validate_download_url("http://127.0.0.1:8080/model.onnx", allow_http_localhost=True)
            == "http://127.0.0.1:8080/model.onnx"
        )

    def test_normalize_model_keys_aliases_and_errors(self):
        assert normalize_model_keys(None) == ["kws", "voiceprint", "smart_turn"]
        assert normalize_model_keys(["smart-turn", "kws"]) == ["smart_turn", "kws"]
        assert normalize_model_keys(["kws,voiceprint"]) == ["kws", "voiceprint"]
        with pytest.raises(ValueError):
            normalize_model_keys(["nonexistent-model"])


class TestProvisionerE2EAndSecurity:
    def test_local_http_download_sha256_verify_extract_and_idempotent_skip(self, tmp_path: Path):
        kws_bytes = _build_valid_kws_tar_bz2()
        vp_bytes = b"CAMPP_ONNX_MODEL_PAYLOAD_BYTES" * 16
        st_bytes = b"SMART_TURN_ONNX_MODEL_PAYLOAD_BYTES" * 16

        routes = {
            "/kws.tar.bz2": kws_bytes,
            "/vp.onnx": vp_bytes,
            "/smart_turn.onnx": st_bytes,
        }
        models_dir = tmp_path / "models"
        progress_events: list[dict] = []

        with _LocalArtifactServer(routes) as srv:
            specs = _make_test_specs(srv.base_url, kws_bytes, vp_bytes, st_bytes)
            results = provision_models(
                models_dir=models_dir,
                specs=specs,
                allow_http_localhost=True,
                on_progress=progress_events.append,
            )
            assert len(results) == 3
            assert all(r.ok and r.status == "installed" for r in results)
            assert srv.hits["/kws.tar.bz2"] == 1
            assert srv.hits["/vp.onnx"] == 1
            assert srv.hits["/smart_turn.onnx"] == 1

            # Verify extracted KWS directory and ONNX files exist with exact content
            assert discover_kws_model_dir(models_dir) == models_dir / specs["kws"].target_name
            assert discover_voiceprint_model_path(models_dir) == models_dir / specs["voiceprint"].target_name
            assert discover_smart_turn_model_path(models_dir) == models_dir / specs["smart_turn"].target_name
            assert (models_dir / specs["voiceprint"].target_name).read_bytes() == vp_bytes
            assert (models_dir / specs["smart_turn"].target_name).read_bytes() == st_bytes

            # Zero leftover .tmp or .stage artifacts
            leftovers = [p.name for p in models_dir.iterdir() if p.name.startswith(".")]
            assert leftovers == []
            assert any(ev["stage"] == "done" for ev in progress_events)

            # Re-run without force -> idempotent skip with ZERO HTTP hits
            results2 = provision_models(
                models_dir=models_dir,
                specs=specs,
                allow_http_localhost=True,
            )
            assert all(r.ok and r.status == "skipped" and r.bytes_downloaded == 0 for r in results2)
            assert srv.hits["/kws.tar.bz2"] == 1
            assert srv.hits["/vp.onnx"] == 1
            assert srv.hits["/smart_turn.onnx"] == 1

            # Re-run with force=True -> downloads again cleanly
            results3 = provision_models(
                ["smart-turn"],
                models_dir=models_dir,
                force=True,
                specs=specs,
                allow_http_localhost=True,
            )
            assert len(results3) == 1
            assert results3[0].ok and results3[0].status == "installed"
            assert srv.hits["/smart_turn.onnx"] == 2

    def test_sha256_mismatch_rejected_and_cleans_tmp(self, tmp_path: Path):
        bad_payload = b"corrupted-onnx-bytes"
        models_dir = tmp_path / "models"
        with _LocalArtifactServer({"/smart_turn.onnx": bad_payload}) as srv:
            bad_spec = {
                "smart_turn": NeuralModelSpec(
                    key="smart_turn",
                    cli_key="smart-turn",
                    name="Corrupt Smart Turn",
                    url=f"{srv.base_url}/smart_turn.onnx",
                    filename="smart-turn-v3.2-cpu.onnx",
                    target_name="smart-turn-v3.2-cpu.onnx",
                    size_bytes=len(bad_payload),
                    sha256="0" * 64,  # wrong hash
                    archive=False,
                    license="BSD-2-Clause",
                    description="test",
                )
            }
            results = provision_models(
                ["smart-turn"],
                models_dir=models_dir,
                specs=bad_spec,
                allow_http_localhost=True,
            )
            assert len(results) == 1
            assert results[0].ok is False
            assert results[0].status == "failed"
            assert "sha-256 mismatch" in results[0].message.lower()
            assert not (models_dir / "smart-turn-v3.2-cpu.onnx").exists()
            assert list(models_dir.iterdir()) == []

    def test_max_size_cap_and_cancel_event(self, tmp_path: Path):
        big_payload = b"A" * 4096
        models_dir = tmp_path / "models"
        with _LocalArtifactServer({"/big.onnx": big_payload}) as srv:
            spec = {
                "smart_turn": NeuralModelSpec(
                    key="smart_turn",
                    cli_key="smart-turn",
                    name="Big Smart Turn",
                    url=f"{srv.base_url}/big.onnx",
                    filename="smart-turn-v3.2-cpu.onnx",
                    target_name="smart-turn-v3.2-cpu.onnx",
                    size_bytes=len(big_payload),
                    sha256=hashlib.sha256(big_payload).hexdigest(),
                    archive=False,
                    license="BSD-2-Clause",
                    description="test",
                )
            }
            # Exceed max_download_bytes -> rejected & cleaned
            res_cap = provision_models(
                ["smart-turn"],
                models_dir=models_dir,
                specs=spec,
                allow_http_localhost=True,
                max_download_bytes=512,
            )
            assert res_cap[0].ok is False
            assert "maximum allowed size" in res_cap[0].message.lower()
            assert list(models_dir.iterdir()) == []

            # Pre-cancelled event -> cancelled cleanly
            cancel = threading.Event()
            cancel.set()
            res_cancel = provision_models(
                ["smart-turn"],
                models_dir=models_dir,
                specs=spec,
                allow_http_localhost=True,
                cancel_event=cancel,
            )
            assert res_cancel[0].ok is False
            assert res_cancel[0].status == "cancelled"

    def test_tar_slip_symlink_hardlink_and_fifo_rejected(self, tmp_path: Path):
        def _make_tar(builder) -> Path:
            p = tmp_path / f"evil_{builder.__name__}.tar.bz2"
            with tarfile.open(p, "w:bz2") as tf:
                builder(tf)
            return p

        def traversal(tf: tarfile.TarFile):
            data = b"pwned"
            ti = tarfile.TarInfo(name="../../evil.txt")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        def absolute_path(tf: tarfile.TarFile):
            data = b"pwned"
            ti = tarfile.TarInfo(name="/tmp/evil_abs.txt")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        def symlink_member(tf: tarfile.TarFile):
            ti = tarfile.TarInfo(name="dir/link_to_etc")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)

        def hardlink_member(tf: tarfile.TarFile):
            ti = tarfile.TarInfo(name="dir/hard_link")
            ti.type = tarfile.LNKTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)

        def fifo_member(tf: tarfile.TarFile):
            ti = tarfile.TarInfo(name="dir/pipe")
            ti.type = tarfile.FIFOTYPE
            tf.addfile(ti)

        for builder in (traversal, absolute_path, symlink_member, hardlink_member, fifo_member):
            archive = _make_tar(builder)
            dest = tmp_path / f"dest_{builder.__name__}"
            with pytest.raises(ValueError):
                safe_extract_tar(archive, dest)
            assert not (tmp_path / "evil.txt").exists()
            assert not (tmp_path.parent / "evil.txt").exists()

    def test_http_302_redirect_downgrade_rejected_and_empty_sha256_fail_closed(self, tmp_path: Path):
        payload = b"SMART_TURN_REAL_BYTES" * 8
        models_dir = tmp_path / "models_sec"
        with _LocalArtifactServer(
            {"/good.onnx": payload},
            redirects={"/downgrade.onnx": "http://evil.example/model.onnx"},
        ) as srv:
            # 1) Real 302 redirect downgrade -> http://evil.example/model.onnx is hard-rejected
            redirect_spec = {
                "smart_turn": NeuralModelSpec(
                    key="smart_turn",
                    cli_key="smart-turn",
                    name="Redirect Smart Turn",
                    url=f"{srv.base_url}/downgrade.onnx",
                    filename="smart-turn-v3.2-cpu.onnx",
                    target_name="smart-turn-v3.2-cpu.onnx",
                    size_bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    archive=False,
                    license="BSD-2-Clause",
                    description="302 downgrade test",
                )
            }
            res_redir = provision_models(
                ["smart-turn"],
                models_dir=models_dir,
                specs=redirect_spec,
                allow_http_localhost=True,
            )
            assert srv.hits.get("/downgrade.onnx") == 1
            assert len(res_redir) == 1
            assert res_redir[0].ok is False
            assert res_redir[0].status == "failed"
            assert "non-https" in res_redir[0].message.lower()
            assert list(models_dir.iterdir()) == []

            # 2) Empty expected_sha256 fails closed (never skips SHA-256 verification)
            empty_sha_spec = {
                "smart_turn": NeuralModelSpec(
                    key="smart_turn",
                    cli_key="smart-turn",
                    name="No-Hash Smart Turn",
                    url=f"{srv.base_url}/good.onnx",
                    filename="smart-turn-v3.2-cpu.onnx",
                    target_name="smart-turn-v3.2-cpu.onnx",
                    size_bytes=len(payload),
                    sha256="",
                    archive=False,
                    license="BSD-2-Clause",
                    description="fail-closed sha256 test",
                )
            }
            res_empty = provision_models(
                ["smart-turn"],
                models_dir=models_dir,
                specs=empty_sha_spec,
                allow_http_localhost=True,
            )
            assert len(res_empty) == 1
            assert res_empty[0].ok is False
            assert res_empty[0].status == "failed"
            assert "sha-256" in res_empty[0].message.lower()
            assert list(models_dir.iterdir()) == []

        # 3) doctor._check_kws_and_voiceprint() validates explicit sherpa_kws_model_dir via is_valid_kws_model_dir
        empty_kws_dir = tmp_path / "empty_kws_dir"
        empty_kws_dir.mkdir()
        cfg_path = tmp_path / "doctor_kws.yaml"
        cfg_path.write_text(
            f"ui:\n  enabled: false\nwake:\n  sherpa_kws_model_dir: {json.dumps(str(empty_kws_dir))}\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        chk = _check_kws_and_voiceprint(cfg)
        assert chk["ok"] is True
        assert "kws_model=missing" in chk["detail"]


class TestKWSBPECompilerAndAutoDiscovery:
    def _make_bpe_kws_dir(self, model_dir: Path) -> Path:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "tokens.txt").write_text(
            "<blk> 0\n"
            "<sos/eos> 1\n"
            "<unk> 2\n"
            "▁HEY 10\n"
            "▁PER 11\n"
            "LA 12\n"
            "▁SLEEP 13\n"
            "▁STOP 14\n"
            "▁AB 15\n"
            "HI 16\n"
            "▁RU 17\n"
            "KO 18\n",
            encoding="utf-8",
        )
        (model_dir / "encoder-epoch-12.int8.onnx").write_bytes(b"enc")
        (model_dir / "decoder-epoch-12.int8.onnx").write_bytes(b"dec")
        (model_dir / "joiner-epoch-12.int8.onnx").write_bytes(b"joi")
        return model_dir

    def test_bpe_compiler_tokenizes_plain_phrases_and_resolves_detokenized_actions(self, tmp_path: Path):
        model_dir = self._make_bpe_kws_dir(tmp_path / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01")
        kw_path = tmp_path / "keywords.txt"
        kw_path.write_text(
            "# comment line\n"
            "Hey Perla | wake\n"
            "Perla sleep | sleep\n"
            "Stop Perla | stop\n"
            "Abhi ruko | stop\n"
            "Hey Perla :1.5 #0.25\n"
            "▁HEY ▁PER LA :2.0 @Custom_Wake\n",
            encoding="utf-8",
        )

        # Direct pure-Python greedy BPE tokenization check
        assert _tokenize_phrase_for_model("Hey Perla", model_dir) == ["▁HEY", "▁PER", "LA"]
        assert _tokenize_phrase_for_model("Abhi ruko", model_dir) == ["▁AB", "HI", "▁RU", "KO"]

        compiled_path = _compile_runtime_keywords_file(kw_path, model_dir=model_dir, cache_dir=tmp_path / "cache")
        lines = compiled_path.read_text(encoding="utf-8").splitlines()
        assert lines == [
            "▁HEY ▁PER LA @Hey_Perla",
            "▁PER LA ▁SLEEP @Perla_sleep",
            "▁STOP ▁PER LA @Stop_Perla",
            "▁AB HI ▁RU KO @Abhi_ruko",
            "▁HEY ▁PER LA :1.5 #0.25 @Hey_Perla",
            "▁HEY ▁PER LA :2.0 @Custom_Wake",
        ]

        # Test SherpaKWSDetector action resolution when spotter emits BPE tokens or @underscore labels
        queued = ["▁HEY ▁PER LA", "Perla_sleep", "▁AB HI ▁RU KO", "Hey_Perla"]

        class _Spotter:
            def __init__(self) -> None:
                self._ready = False

            def create_stream(self):
                return types.SimpleNamespace(accept_waveform=lambda sr, s: None)

            def is_ready(self, _s):
                self._ready = not self._ready
                return self._ready

            def decode_stream(self, _s):
                pass

            def get_result(self, _s):
                return queued.pop(0) if queued else ""

            def reset_stream(self, _s):
                pass

        captured: dict = {}

        def _factory(**kwargs):
            captured.update(kwargs)
            return _Spotter()

        det = SherpaKWSDetector(
            model_dir=model_dir,
            keywords_file=kw_path,
            cooldown_seconds=0.5,
            spotter_factory=_factory,
        )
        assert det.load() is True
        runtime_txt = Path(captured["keywords_file"]).read_text(encoding="utf-8")
        assert "▁HEY ▁PER LA @Hey_Perla" in runtime_txt
        assert "| wake" not in runtime_txt

        frame = np.zeros(1280, dtype=np.int16)
        r1 = det.process_frame(frame, now=1.0)
        assert r1.triggered is True and r1.action == "wake" and r1.keyword == "Hey Perla"

        r2 = det.process_frame(frame, now=2.0)
        assert r2.triggered is True and r2.action == "sleep" and r2.keyword == "Perla sleep"

        r3 = det.process_frame(frame, now=3.0)
        assert r3.triggered is True and r3.action == "stop" and r3.keyword == "Abhi ruko"

        r4 = det.process_frame(frame, now=4.0)
        assert r4.triggered is True and r4.action == "wake" and r4.keyword == "Hey Perla"

    def test_auto_discovery_across_kws_voiceprint_and_smart_turn(self, tmp_path: Path):
        # conftest.py isolates model_provisioner.DEFAULT_MODELS_DIR into tmp_path
        iso_models = model_provisioner.get_models_dir()
        assert iso_models != Path.home() / ".perla" / "models"

        # 1. Populate KWS, Voiceprint, and Smart Turn inside isolated ~/.perla/models/
        kws_dir = self._make_bpe_kws_dir(iso_models / NEURAL_MODELS["kws"].target_name)
        vp_file = iso_models / NEURAL_MODELS["voiceprint"].target_name
        vp_file.write_bytes(b"campp-onnx-model")
        st_file = iso_models / NEURAL_MODELS["smart_turn"].target_name
        st_file.write_bytes(b"smart-turn-onnx-model")

        # SherpaKWSDetector with model_dir=None auto-discovers kws_dir
        kws_seen: dict = {}

        def _kws_factory(**kwargs):
            kws_seen.update(kwargs)
            return types.SimpleNamespace(create_stream=lambda: object())

        det_kws = SherpaKWSDetector(
            model_dir=None,
            keywords_file=tmp_path / "kw.txt",
            spotter_factory=_kws_factory,
        )
        assert det_kws.load() is True
        assert det_kws.resolved_model_dir == kws_dir
        assert kws_seen["tokens"] == str(kws_dir / "tokens.txt")

        # OwnerVoiceprintVerifier with sherpa_model_path=None auto-discovers vp_file
        vp_seen: list[Path] = []
        vp = OwnerVoiceprintVerifier(
            voiceprint_path=tmp_path / "vp.npy",
            sherpa_model_path=None,
            extractor_factory=lambda p: (vp_seen.append(p) or object()),
        )
        assert vp.active_engine == "sherpa_campplus"
        assert vp_seen == [vp_file]

        # SmartTurnDetector with model_path=None auto-discovers st_file
        st_seen: list[Path] = []

        class _FakeSess:
            def get_inputs(self):
                return [types.SimpleNamespace(name="input_features", shape=[1, 80, 800])]

            def run(self, _out, _feed):
                return [np.array([[0.91]], dtype=np.float32)]

        det_st = SmartTurnDetector(
            enabled=True,
            model_path=None,
            session_factory=lambda p: (st_seen.append(p) or _FakeSess()),
        )
        assert det_st.onnx_ready is True
        assert st_seen == [st_file]
        assert "smart-turn-v3.2-cpu.onnx" in det_st.status_detail

        # Doctor checks reflect auto-discovered models & stay OK
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        kws_chk = _check_kws_and_voiceprint(cfg)
        assert kws_chk["ok"] is True
        assert NEURAL_MODELS["kws"].target_name in kws_chk["detail"]
        assert "cam++=ready" in kws_chk["detail"]

        st_chk = _check_smart_turn(cfg, tmp_path)
        assert st_chk["ok"] is True

    def test_streaming_wake_word_detector_auto_discovers_provisioned_kws_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        iso_models = model_provisioner.get_models_dir()
        kws_dir = self._make_bpe_kws_dir(iso_models / NEURAL_MODELS["kws"].target_name)

        captured: dict = {}
        fake_sherpa = types.ModuleType("sherpa_onnx")
        fake_sherpa.__spec__ = importlib.machinery.ModuleSpec("sherpa_onnx", loader=None)

        def _fake_spotter(**kwargs):
            captured.update(kwargs)
            return types.SimpleNamespace(create_stream=lambda: object())

        fake_sherpa.KeywordSpotter = _fake_spotter  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

        det = StreamingWakeWordDetector(
            kws_engine="auto",
            sherpa_model_dir=None,
            keywords_file=tmp_path / "keywords.txt",
        )
        assert det.load() is True
        assert det.is_ready is True
        assert det.active_engine == "sherpa"
        assert det.resolved_path == kws_dir
        assert captured["tokens"] == str(kws_dir / "tokens.txt")

        # Also verify base_dir/models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01 discovery
        empty_models = tmp_path / "empty_models"
        empty_models.mkdir()
        monkeypatch.setattr(model_provisioner, "DEFAULT_MODELS_DIR", empty_models)
        base_dir = tmp_path / "repo"
        repo_kws_dir = self._make_bpe_kws_dir(base_dir / "models" / NEURAL_MODELS["kws"].target_name)
        captured.clear()

        det_repo = StreamingWakeWordDetector(
            kws_engine="auto",
            sherpa_model_dir=None,
            base_dir=base_dir,
            keywords_file=tmp_path / "keywords_repo.txt",
        )
        assert det_repo.load() is True
        assert det_repo.active_engine == "sherpa"
        assert det_repo.resolved_path == repo_kws_dir
        assert captured["tokens"] == str(repo_kws_dir / "tokens.txt")

    def test_status_summary_and_dashboard_heartbeat_never_load_campplus_onnx(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        iso_models = model_provisioner.get_models_dir()
        iso_models.mkdir(parents=True, exist_ok=True)
        vp_file = iso_models / NEURAL_MODELS["voiceprint"].target_name
        vp_file.write_bytes(b"campp-onnx-model-bytes")

        extractor_calls: list[object] = []
        fake_sherpa = types.ModuleType("sherpa_onnx")
        fake_sherpa.__spec__ = importlib.machinery.ModuleSpec("sherpa_onnx", loader=None)

        def _boom_extractor(*args, **kwargs):
            extractor_calls.append((args, kwargs))
            raise AssertionError("SpeakerEmbeddingExtractor must NEVER be constructed during status/heartbeat")

        fake_sherpa.SpeakerEmbeddingExtractorConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_sherpa.SpeakerEmbeddingExtractor = _boom_extractor  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

        ensure_calls = {"n": 0}
        orig_ensure = OwnerVoiceprintVerifier._ensure_sherpa_extractor

        def _spy_ensure(self_vp):
            ensure_calls["n"] += 1
            return orig_ensure(self_vp)

        monkeypatch.setattr(OwnerVoiceprintVerifier, "_ensure_sherpa_extractor", _spy_ensure)

        vp_path = tmp_path / "voiceprint.npy"
        vp = OwnerVoiceprintVerifier(
            voiceprint_path=vp_path,
            enabled=True,
            sherpa_model_path=None,
            extractor_factory=lambda p: _boom_extractor(p),
        )
        summary = vp.status_summary()
        assert summary["enrolled"] is False
        assert summary["active"] is False
        assert summary["engine"] == "sherpa_campplus"
        assert ensure_calls["n"] == 0
        assert extractor_calls == []
        assert vp._sherpa_extractor is None

        # DashboardServer._build_heartbeat_payload() must also NEVER initialize ONNX
        cfg_path = tmp_path / "config_hb.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nwake:\n  voiceprint_enabled: true\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        paths = DashboardPaths(
            config_path=cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=tmp_path / "tasks_state.json",
            mcp_config_path=tmp_path / "mcp_servers.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=vp_path,
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
            models_dir=iso_models,
        )
        dash = DashboardServer(config_path=cfg_path, config=cfg, port=0, paths=paths)
        hb_unenrolled = dash._build_heartbeat_payload()
        assert hb_unenrolled["voiceprint_active"] is False
        assert ensure_calls["n"] == 0
        assert extractor_calls == []

        vec = np.ones(192, dtype=np.float32)
        np.save(vp_path, vec / np.linalg.norm(vec))
        hb_enrolled = dash._build_heartbeat_payload()
        assert hb_enrolled["voiceprint_active"] is True
        assert ensure_calls["n"] == 0
        assert extractor_calls == []


class TestDoctorCLIAndDashboardModelsAPI:
    def test_doctor_setup_models_cli_helper(self, tmp_path: Path):
        st_bytes = b"SMART_TURN_TEST_BYTES" * 10
        models_dir = tmp_path / "cli_models"
        with _LocalArtifactServer({"/smart_turn.onnx": st_bytes}) as srv:
            specs = _make_test_specs(srv.base_url, b"x", b"y", st_bytes)
            ok, msg = _setup_models_cli(
                ["smart-turn"],
                models_dir=models_dir,
                allow_http_localhost=True,
                specs=specs,
            )
            assert ok is True
            assert "installed" in msg.lower()
            assert (models_dir / "smart-turn-v3.2-cpu.onnx").read_bytes() == st_bytes

            # Unknown key returns ok=False cleanly
            ok_bad, msg_bad = _setup_models_cli(["bogus-model"], models_dir=models_dir, specs=specs)
            assert ok_bad is False
            assert "unknown model key" in msg_bad.lower()

    def _req(
        self,
        server: DashboardServer,
        method: str,
        path: str,
        *,
        body: dict | None = None,
        csrf: str | None = None,
    ) -> tuple[int, str]:
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
        headers: dict[str, str] = {}
        if csrf is not None:
            headers["X-Perla-CSRF"] = csrf
        raw_body = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=raw_body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        conn.close()
        return resp.status, raw

    def test_dashboard_models_endpoints_csrf_background_thread_and_xss_safe_html(self, tmp_path: Path):
        kws_bytes = _build_valid_kws_tar_bz2()
        vp_bytes = b"VP_DASH_BYTES" * 8
        st_bytes = b"ST_DASH_BYTES" * 8
        routes = {
            "/kws.tar.bz2": kws_bytes,
            "/vp.onnx": vp_bytes,
            "/smart_turn.onnx": st_bytes,
        }

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        models_dir = tmp_path / "dash_models"
        paths = DashboardPaths(
            config_path=cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=tmp_path / "tasks_state.json",
            mcp_config_path=tmp_path / "mcp_servers.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=tmp_path / "voiceprint.npy",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
            models_dir=models_dir,
        )

        entered = threading.Event()
        release = threading.Event()
        with _LocalArtifactServer(routes, gate=release, entered=entered) as srv:
            specs = _make_test_specs(srv.base_url, kws_bytes, vp_bytes, st_bytes)
            provision_fn = partial(provision_models, specs=specs, allow_http_localhost=True)
            server = DashboardServer(
                config_path=cfg_path,
                config=cfg,
                port=0,
                paths=paths,
                doctor_fn=lambda p, cs: {"ok": True, "checks": [], "latency": {}},
                provision_models_fn=provision_fn,
            )
            server.start(background=True)
            try:
                # 1. HTML includes XSS-safe Neural Voice Models card and stays 100% offline
                st_html, html_body = self._req(server, "GET", "/")
                assert st_html == 200
                assert "neural-models-card" in html_body
                assert "Neural Voice Models" in html_body
                assert "loadModels" in html_body
                assert "setupModels" in html_body
                assert "btn.dataset.key" in html_body
                assert "https://" not in html_body
                assert "http://" not in html_body

                # 2. Initial GET /api/models -> 0/3 installed, downloading=False
                st0, raw0 = self._req(server, "GET", "/api/models")
                assert st0 == 200
                d0 = json.loads(raw0)
                assert d0["downloading"] is False
                assert len(d0["models"]) == 3
                assert all(m["installed"] is False for m in d0["models"])
                assert get_models_status(models_dir)[0]["installed"] is False

                # 3. POST /api/models/setup without CSRF -> 403
                st_no_csrf, _ = self._req(server, "POST", "/api/models/setup", body={})
                assert st_no_csrf == 403

                # 4. POST /api/models/setup with unknown model -> 400
                st_bad, _ = self._req(
                    server,
                    "POST",
                    "/api/models/setup",
                    body={"models": ["bad_model"]},
                    csrf=server.csrf_token,
                )
                assert st_bad == 400

                # 5. Valid POST /api/models/setup -> 202 Accepted immediately (non-blocking!)
                st_go, raw_go = self._req(
                    server,
                    "POST",
                    "/api/models/setup",
                    body={"models": ["kws", "smart-turn"]},
                    csrf=server.csrf_token,
                )
                assert st_go == 202
                d_go = json.loads(raw_go)
                assert d_go["started"] is True
                assert d_go["downloading"] is True
                assert entered.wait(timeout=2.0)

                # Concurrent GET /api/overview stays unblocked while downloading
                st_ov, _ = self._req(server, "GET", "/api/overview")
                assert st_ov == 200

                # Concurrent second POST /api/models/setup while active -> strictly 409 Conflict
                st_dup, _ = self._req(
                    server,
                    "POST",
                    "/api/models/setup",
                    body={"models": ["voiceprint"]},
                    csrf=server.csrf_token,
                )
                assert st_dup == 409

                # Release server gate and wait for background download to complete
                release.set()
                deadline = time.monotonic() + 5.0
                final_data = {}
                while time.monotonic() < deadline:
                    _, raw_poll = self._req(server, "GET", "/api/models")
                    final_data = json.loads(raw_poll)
                    if not final_data.get("downloading"):
                        break
                    time.sleep(0.05)

                assert final_data.get("downloading") is False
                assert final_data.get("last_error") == ""
                by_key = {m["key"]: m["installed"] for m in final_data["models"]}
                assert by_key["kws"] is True
                assert by_key["smart_turn"] is True
                assert by_key["voiceprint"] is False
            finally:
                release.set()
                server.stop()
