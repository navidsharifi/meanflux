"""Checks of the GitHub Actions workflows in `.github/workflows/`.

The workflows are configuration, so these tests pin the rules that a review
would otherwise have to catch: every action is pinned by commit hash, the
gate needs every job of CI, CI builds the site with the steps of the
deployment, and the site is uploaded and deployed in two jobs. The deploy of
pull request #52 failed because `deploy-pages` listed the artifacts of its
own job right after the upload and found none, and its re-run failed on two
artifacts of the same name. A figure that needs a package of the `dev` extra
once passed CI, which installed that extra, and would have failed in the
deployment, which does not (issue #94).
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"

CI = WORKFLOWS / "ci.yml"

DOCS = WORKFLOWS / "docs.yml"

UPLOAD = "actions/upload-pages-artifact"

DEPLOY = "actions/deploy-pages"


def load(path: Path) -> dict[str, Any]:
    """Return the parsed workflow at `path`."""
    workflow: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return workflow


def actions(job: dict[str, Any]) -> list[str]:
    """Return the actions that the steps of `job` use, without their version."""
    return [step["uses"].split("@")[0] for step in job["steps"] if "uses" in step]


def step_of(job: dict[str, Any], action: str) -> dict[str, Any]:
    """Return the one step of `job` that uses `action`."""
    steps: list[dict[str, Any]] = job["steps"]
    (step,) = (s for s in steps if s.get("uses", "").startswith(f"{action}@"))
    return step


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_every_action_is_pinned_by_commit_hash(path: Path) -> None:
    for name, job in load(path)["jobs"].items():
        for step in job.get("steps", []):
            uses = step.get("uses")
            if uses is not None and not uses.startswith("./"):
                assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", uses), (
                    f"{path.name}, job {name}: {uses} is not pinned by commit hash"
                )


def test_the_gate_of_ci_needs_every_other_job() -> None:
    jobs = load(CI)["jobs"]

    assert sorted(jobs["gate"]["needs"]) == sorted(set(jobs) - {"gate"})


def test_ci_builds_the_site_with_the_steps_of_the_deployment() -> None:
    workflow = load(CI)
    index = workflow["env"]["TORCH_INDEX_URL"]
    rehearsal = [
        {
            key: value.replace("${{ env.TORCH_INDEX_URL }}", index)
            if key == "run"
            else value
            for key, value in step.items()
        }
        for step in workflow["jobs"]["docs"]["steps"]
    ]

    # The deployment then names and uploads the artifact.
    build = load(DOCS)["jobs"]["build"]["steps"]
    assert rehearsal == build[:-2]
    assert build[-2]["id"] == "artifact"
    assert build[-1] == step_of(load(DOCS)["jobs"]["build"], UPLOAD)


def test_the_site_is_built_with_the_docs_extra_only() -> None:
    installs = [
        step["run"]
        for step in load(CI)["jobs"]["docs"]["steps"]
        if "pip install -e" in step.get("run", "")
    ]

    assert installs == ['python -m pip install -e ".[docs]"']


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_no_job_both_uploads_and_deploys_the_site(path: Path) -> None:
    for name, job in load(path)["jobs"].items():
        used = actions(job) if "steps" in job else []
        assert not (UPLOAD in used and DEPLOY in used), (
            f"{path.name}, job {name}: upload and deploy belong in two jobs"
        )


def test_the_site_is_deployed_by_a_job_that_needs_the_build() -> None:
    jobs = load(DOCS)["jobs"]

    assert UPLOAD in actions(jobs["build"])
    assert DEPLOY in actions(jobs["deploy"])
    assert jobs["deploy"]["needs"] == "build"
    # Both are skipped together while the repository is private.
    assert "private" in jobs["build"]["if"]
    assert "if" not in jobs["deploy"]


def test_the_artifact_is_named_after_the_attempt_that_built_it() -> None:
    jobs = load(DOCS)["jobs"]
    build, deploy = jobs["build"], jobs["deploy"]
    (naming,) = (step for step in build["steps"] if step.get("id") == "artifact")

    assert "GITHUB_RUN_ATTEMPT" in naming["run"]
    assert build["outputs"]["artifact"] == "${{ steps.artifact.outputs.name }}"
    assert step_of(build, UPLOAD)["with"]["name"] == (
        "${{ steps.artifact.outputs.name }}"
    )
    assert step_of(deploy, DEPLOY)["with"]["artifact_name"] == (
        "${{ needs.build.outputs.artifact }}"
    )


def test_only_the_deploy_job_can_write_to_pages() -> None:
    workflow = load(DOCS)

    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in workflow["jobs"]["build"]
    assert workflow["jobs"]["deploy"]["permissions"] == {
        "pages": "write",
        "id-token": "write",
    }
    # The deploy job checks nothing out, so it never sees the source.
    assert "actions/checkout" not in actions(workflow["jobs"]["deploy"])
