"""Contract tests for GitHub Actions CI/CD workflows (.github/workflows/ci.yml & release.yml)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
CI_WORKFLOW = WORKFLOWS_DIR / "ci.yml"
RELEASE_WORKFLOW = WORKFLOWS_DIR / "release.yml"

_SECRET_PATTERNS = (
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"nvapi-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]"),
)


def _load_workflow(path: Path) -> tuple[str, dict[str, Any]]:
    assert path.is_file(), f"Missing workflow file: {path}"
    raw = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert isinstance(data, dict), f"Workflow did not parse as YAML mapping: {path}"
    return raw, data


def _get_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML (YAML 1.1) parses bare `on:` as boolean True
    triggers = workflow.get("on") if "on" in workflow else workflow.get(True)
    assert isinstance(triggers, dict), "Workflow triggers (`on:`) must be a mapping"
    return triggers


def _collect_step_runs(job: dict[str, Any]) -> str:
    return "\n".join(str(step.get("run", "")) for step in job.get("steps", []) if isinstance(step, dict))


class TestCIWorkflowContract:
    """Validates .github/workflows/ci.yml structure, matrix, permissions, and commands."""

    def test_ci_yaml_triggers_concurrency_and_permissions(self):
        _, wf = _load_workflow(CI_WORKFLOW)

        triggers = _get_triggers(wf)
        assert "push" not in triggers
        assert set(triggers.keys()) == {"pull_request", "workflow_dispatch"}
        pr_trigger = triggers["pull_request"]
        assert isinstance(pr_trigger, dict)
        assert pr_trigger.get("branches") == ["main"]
        assert pr_trigger.get("types") == ["closed"]

        concurrency = wf.get("concurrency")
        assert isinstance(concurrency, dict)
        assert concurrency.get("cancel-in-progress") is True
        assert "github.ref" in str(concurrency.get("group", ""))

        assert wf.get("permissions") == {"contents": "read"}

    def test_ci_every_job_guards_merged_pr_and_checks_out_merge_commit(self):
        _, wf = _load_workflow(CI_WORKFLOW)
        jobs = wf.get("jobs", {})
        assert set(jobs.keys()) >= {"lint-and-test", "swift-helpers", "build-package"}

        for job_name, job in jobs.items():
            job_if = str(job.get("if", ""))
            assert "github.event.pull_request.merged == true" in job_if, (
                f"Job {job_name!r} must guard execution on merged PRs"
            )
            assert "github.event_name == 'workflow_dispatch'" in job_if, (
                f"Job {job_name!r} must allow manual workflow_dispatch execution"
            )

            checkout_steps = [
                step
                for step in job.get("steps", [])
                if isinstance(step, dict) and str(step.get("uses", "")).startswith("actions/checkout@")
            ]
            assert len(checkout_steps) == 1, f"Job {job_name!r} must have an actions/checkout step"
            checkout_ref = str(checkout_steps[0].get("with", {}).get("ref", ""))
            assert "github.event.pull_request.merge_commit_sha" in checkout_ref, (
                f"Job {job_name!r} checkout must use merge_commit_sha for merged PRs"
            )
            assert "github.sha" in checkout_ref, (
                f"Job {job_name!r} checkout must fallback to github.sha for workflow_dispatch"
            )

    def test_ci_lint_and_test_matrix_and_commands(self):
        _, wf = _load_workflow(CI_WORKFLOW)
        jobs = wf.get("jobs", {})
        assert "lint-and-test" in jobs

        job = jobs["lint-and-test"]
        matrix = job.get("strategy", {}).get("matrix", {})
        assert set(matrix.get("os", [])) >= {"ubuntu-latest", "windows-latest", "macos-15"}
        assert "3.12" in [str(v) for v in matrix.get("python-version", [])]

        runs = _collect_step_runs(job)
        assert "libportaudio2" in runs and "ffmpeg" in runs
        assert "ruff check --ignore E501 perla tests" in runs
        assert 'pytest -q -m "not live"' in runs

    def test_ci_swift_helpers_and_package_build_jobs(self):
        _, wf = _load_workflow(CI_WORKFLOW)
        jobs = wf.get("jobs", {})

        assert "swift-helpers" in jobs
        swift_job = jobs["swift-helpers"]
        assert swift_job.get("runs-on") == "macos-15"
        swift_runs = _collect_step_runs(swift_job)
        assert "swiftc" in swift_runs
        assert "ui/PerlaHUD.swift" in swift_runs
        assert "ui/PerlaAEC.swift" in swift_runs
        assert "ui/PerlaMeetingAudio.swift" in swift_runs
        assert "ui/PerlaSTT.swift" in swift_runs
        assert "ui/PerlaAppleLLM.swift" in swift_runs
        assert "xcrun --show-sdk-version" in swift_runs

        assert "build-package" in jobs
        pkg_job = jobs["build-package"]
        assert pkg_job.get("runs-on") == "ubuntu-latest"
        pkg_runs = _collect_step_runs(pkg_job)
        assert "python -m build" in pkg_runs
        assert "twine check dist/*" in pkg_runs


class TestReleaseWorkflowContract:
    """Validates .github/workflows/release.yml triggers, least-privilege permissions, gate, and publish."""

    def test_release_triggers_permissions_gate_and_publish(self):
        _, wf = _load_workflow(RELEASE_WORKFLOW)

        triggers = _get_triggers(wf)
        assert "push" in triggers
        assert "v*" in triggers["push"].get("tags", [])
        assert "workflow_dispatch" in triggers

        # Top-level least privilege; write permission scoped only to release publish job
        assert wf.get("permissions") == {"contents": "read"}

        jobs = wf.get("jobs", {})
        assert "gate" in jobs and "release" in jobs

        gate_job = jobs["gate"]
        assert gate_job.get("runs-on") == "ubuntu-latest"
        assert "permissions" not in gate_job
        gate_runs = _collect_step_runs(gate_job)
        assert "ruff check --ignore E501 perla tests" in gate_runs
        assert 'pytest -q -m "not live"' in gate_runs

        rel_job = jobs["release"]
        needs = rel_job.get("needs")
        assert needs == "gate" or (isinstance(needs, list) and "gate" in needs)
        assert rel_job.get("permissions") == {"contents": "write"}

        rel_runs = _collect_step_runs(rel_job)
        assert "python -m build" in rel_runs
        assert "twine check dist/*" in rel_runs
        assert "SHA256SUMS.txt" in rel_runs

        gh_release_steps = [
            step
            for step in rel_job.get("steps", [])
            if isinstance(step, dict) and str(step.get("uses", "")).startswith("softprops/action-gh-release@")
        ]
        assert len(gh_release_steps) == 1
        assert gh_release_steps[0].get("with", {}).get("generate_release_notes") is True


class TestWorkflowSecurityAndDocs:
    """Ensures zero hardcoded secrets in workflows and README badges/CI docs stay intact."""

    def test_zero_hardcoded_secrets_in_workflows(self):
        for wf_path in sorted(WORKFLOWS_DIR.glob("*.y*ml")):
            raw = wf_path.read_text(encoding="utf-8")
            for pattern in _SECRET_PATTERNS:
                match = pattern.search(raw)
                assert match is None, f"Potential hardcoded secret in {wf_path.name}: {match.group(0)!r}"

    def test_readme_contains_ci_badge_and_cicd_section(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert "https://github.com/rewatiramanprasad/perla-live/actions/workflows/ci.yml/badge.svg" in readme
        assert "### CI/CD" in readme
        assert "merged PRs to `main`" in readme
        assert "git tag v1.0.0 && git push origin v1.0.0" in readme
