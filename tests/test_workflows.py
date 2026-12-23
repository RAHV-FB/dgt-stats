"""The CI and publishing workflows: what may reach the live site, what CI may not skip, and which
files its site build needs.

GitHub starts the publishing workflow after every Checks run on a branch called main, a pull
request's from a fork's main included, so its gate, not its trigger, decides what is published.
These tests read the workflow files as text; GitHub checks their syntax.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

from dgt_stats.paths import PROJECT_ROOT

WORKFLOWS = PROJECT_ROOT / ".github" / "workflows"
SRC = PROJECT_ROOT / "src"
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


def _steps(job: str) -> dict[str, str]:
    """Each named step of a job, by name."""
    chunks = re.split(r"^(?=      - )", job, flags=re.M)
    return {match[1]: chunk for chunk in chunks if (match := re.match(r" {6}- name: (.+)", chunk))}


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
    # The deploy job fails rather than skips a step, because its environment records a deployment
    # of the commit whenever the job passes.
    assert "exit 1" in _steps(deploy)["Check the commit is still the tip of main"]
    assert not re.search(r"^ {6}(?:- | {2})if:", deploy, flags=re.M)


def test_a_manual_run_needs_a_passed_checks_run_on_the_same_commit() -> None:
    build = _jobs("pages.yml")["build"]
    lookup = build.index("actions/workflows/ci.yml/runs?head_sha=$GITHUB_SHA&branch=main")
    assert "status=success" in build[lookup : build.index("\n", lookup)]
    assert lookup < build.index("uses: actions/checkout")


# ----------------------------------------------------------------------------- checks


def test_ci_checks_the_raw_files_first_and_fails_a_test_that_skips() -> None:
    steps = _steps(_jobs("ci.yml")["checks"])
    names = list(steps)
    checksums = "Check the raw files against their checksums"
    assert names.index(checksums) < names.index("Restore the data layers")
    assert "run: pytest -m slow tests/test_paths.py" in steps[checksums]
    assert 'REQUIRE_DATA: "1"' in steps["Test"]
    assert (
        'REQUIRE_BROWSER: "1"'
        in _steps(_jobs("ci.yml")["browser"])["Test the built site in a browser"]
    )


def _module_file(parts: list[str]) -> Path | None:
    path = SRC.joinpath(*parts)
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _imported_modules(*scripts: Path) -> set[Path]:
    """The files of every dgt_stats module the scripts import, directly or through another."""
    found: set[Path] = set()
    pending = list(scripts)
    while pending:
        path = pending.pop()
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    package = path.relative_to(SRC).parent.parts
                    base = ".".join(
                        [*package[: len(package) - node.level + 1], *filter(None, [base])]
                    )
                names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            else:
                continue
            for name in names:
                parts = name.split(".")
                for end in range(1, len(parts) + 1):
                    module = _module_file(parts[:end]) if parts[0] == "dgt_stats" else None
                    if module is not None and module not in found:
                        found.add(module)
                        pending.append(module)
    return found


def test_the_data_layer_cache_is_keyed_on_everything_that_builds_the_layers() -> None:
    step = _steps(_jobs("ci.yml")["checks"])["Restore the data layers"]
    patterns = re.findall(r"'([^']+)'", step.split("hashFiles(", 1)[1])
    assert {"data/raw/manifest.csv", "requirements.lock"} <= set(patterns)
    keyed = {path for pattern in patterns for path in PROJECT_ROOT.glob(pattern)}
    scripts = [PROJECT_ROOT / "scripts" / "ingest.py", PROJECT_ROOT / "scripts" / "build_tables.py"]
    needed = {*scripts, *_imported_modules(*scripts)}
    assert needed <= keyed, sorted(str(path.relative_to(PROJECT_ROOT)) for path in needed - keyed)


# Builds the pages and the findings, as scripts/build_site.py does, in a folder of its own, and
# prints the files under data/ it opened. The hook comes before the first import of the package, so
# that a file read when a module loads counts too.
TRACE = """
import os
import sys
from pathlib import Path

opened = set()


def hook(event, args):
    if event == "open" and isinstance(args[0], (str, os.PathLike)):
        opened.add(os.path.abspath(args[0]))


sys.addaudithook(hook)

from dgt_stats import findings, paths, site

site.build(Path(sys.argv[1]))
findings.render()
data = os.path.join(paths.DATA_DIR, "")
print(*sorted(name.removeprefix(data) for name in opened if name.startswith(data)), sep="\\n")
"""
# The raw files the site build opens, as ci.yml and the documents name them.
SITE_RAW_FILES = {
    "raw/manifest.csv": "the manifest",
    "raw/dgt/microdata/diccionario.xlsx": "DGT's dictionary",
    "raw/ine/ine_poblacion_edad_simple_sexo.csv": "the INE population files",
    "raw/ine/ine_poblacion_provincias_edad_sexo.csv": "the INE population files",
    "raw/transportes/peaje_trafico_total.xls": "the toll-motorway series",
    "raw/cores/cores_consumos_pp.xlsx": "the date in the CORES workbook",
}


def test_the_site_build_opens_the_raw_files_it_is_said_to_and_no_data_layer(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", TRACE, str(tmp_path)],
        env=os.environ | {"PYTHONPATH": str(SRC)},
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == sorted(SITE_RAW_FILES)
    # The comment of the job that builds the site and the two documents give the same list.
    *names, last = dict.fromkeys(SITE_RAW_FILES.values())
    listed = f"({', '.join(names)} and {last})"
    said = {"ci.yml": re.sub(r"^ *#", "", _jobs("ci.yml")["browser"], flags=re.M)}
    for name in ("docs/methodology.md", "reports/README.md"):
        said[name] = (PROJECT_ROOT / name).read_text("utf-8")
    for name, words in said.items():
        assert listed in " ".join(words.split()), name


# ----------------------------------------------------------------------------- tests/conftest.py

SAMPLE = """
import pytest


@pytest.mark.skipif(True, reason="run the pipeline first")
def test_marked():
    pass


def test_called():
    pytest.skip("a layer is missing")


def test_runs():
    pass
"""


def _summary(directory: Path, **env: str) -> str:
    """The outcome line of a pytest run of ``directory``, without its timing."""
    environment = {key: value for key, value in os.environ.items() if key != "REQUIRE_DATA"}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--color=no",
            "-p",
            "no:cacheprovider",
            str(directory),
        ],
        cwd=directory,
        env=environment | env,
        capture_output=True,
        encoding="utf-8",
    )
    return re.sub(r" in [\d.]+s.*$", "", result.stdout.strip().splitlines()[-1])


def test_with_require_data_a_test_that_skips_for_want_of_data_fails(tmp_path: Path) -> None:
    conftest = (PROJECT_ROOT / "tests" / "conftest.py").read_text("utf-8")
    (tmp_path / "conftest.py").write_text(conftest, "utf-8")
    (tmp_path / "test_data.py").write_text(SAMPLE, "utf-8")
    browser = 'import pytest\n\npytest.importorskip("no_such_browser_library")\n'
    (tmp_path / "test_site_browser.py").write_text(browser, "utf-8")
    assert _summary(tmp_path) == "1 passed, 3 skipped"
    # The browser module still skips: REQUIRE_BROWSER governs it.
    assert _summary(tmp_path, REQUIRE_DATA="1") == "1 failed, 1 passed, 1 skipped, 1 error"
