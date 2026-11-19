"""The publishing workflow: what may reach the live site.

GitHub starts the publishing workflow after every Checks run on a branch called main, a pull
request's from a fork's main included, so its gate, not its trigger, decides what is published.
These tests read the workflow files as text; GitHub checks their syntax.
"""

from __future__ import annotations

import re

from dgt_stats.paths import PROJECT_ROOT

WORKFLOWS = PROJECT_ROOT / ".github" / "workflows"
TIP_OF_MAIN = 'gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/main" --jq .object.sha'
GATE = (
    "(github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main') || "
    "(github.event_name == 'workflow_run' && "
    "github.event.workflow_run.conclusion == 'success' && "
    "github.event.workflow_run.event == 'push' && "
    "github.event.workflow_run.head_branch == 'main' && "
    "github.event.workflow_run.head_repository.full_name == github.repository && "
    "github.event.workflow_run.head_sha == github.sha)"
)


def _jobs(workflow: str) -> dict[str, str]:
    """Each job of a workflow, by name: the lines indented under it."""
    jobs = (WORKFLOWS / workflow).read_text("utf-8").split("\njobs:\n", 1)[1]
    return dict(re.findall(r"^  ([\w-]+):\n((?:(?: {4}.*)?\n)*)", jobs, flags=re.M))


# ----------------------------------------------------------------------------- publishing


def test_only_a_passed_checks_run_on_a_push_to_main_of_this_repository_publishes() -> None:
    gate = re.search(r"^    if: >-\n((?: {6}.*\n)+)", _jobs("pages.yml")["build"], flags=re.M)
    assert gate is not None
    assert " ".join(gate[1].split()) == GATE


def test_the_job_that_runs_the_repository_code_cannot_deploy() -> None:
    assert re.search(r"^permissions: \{\}$", (WORKFLOWS / "pages.yml").read_text("utf-8"), re.M)
    jobs = _jobs("pages.yml")
    assert set(jobs) == {"build", "deploy"}
    build, deploy = jobs["build"], jobs["deploy"]
    assert "pages:" not in build and "id-token:" not in build
    assert "persist-credentials: false" in build
    assert "pages: write" in deploy and "id-token: write" in deploy
    # The deploying job checks nothing out and runs none of the repository's code.
    assert "actions/checkout" not in deploy
    assert not re.search(r"\b(python|pip)\b", deploy)
    assert re.findall(r"uses: (\S+)", deploy) == [
        "actions/configure-pages@v6",
        "actions/deploy-pages@v5",
    ]


def test_only_the_tip_of_main_is_uploaded_and_deployed() -> None:
    jobs = _jobs("pages.yml")
    build, deploy = jobs["build"], jobs["deploy"]
    assert build.index(TIP_OF_MAIN) < build.index("uses: actions/upload-pages-artifact")
    assert "if: steps.tip.outputs.current == 'true'" in build
    assert "if: needs.build.outputs.current == 'true'" in deploy
    assert deploy.index(TIP_OF_MAIN) < deploy.index("uses: actions/deploy-pages")


def test_a_manual_run_needs_a_passed_checks_run_on_the_same_commit() -> None:
    build = _jobs("pages.yml")["build"]
    lookup = build.index("actions/workflows/ci.yml/runs?head_sha=$GITHUB_SHA&branch=main")
    assert "status=success" in build[lookup : build.index("\n", lookup)]
    assert lookup < build.index("uses: actions/checkout")
