"""CPU checks that the repository agrees with itself: the README, the docs, the patches and the scripts.

These tests need no GPU and no WM-VLM checkout, only the Python standard library and pytest.
"""
import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "docs" / "reproduce.md"]
PATH_RE = re.compile(r"`((?:scripts|predimagine|patches|docs|tests)/[A-Za-z0-9_./-]+)`")


def tracked_text_files():
    skip = {".venv", "work", ".git", "__pycache__", ".pytest_cache"}
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & skip) and p.suffix in {
                ".md", ".sh", ".py", ".patch", ".txt", ".cff", ".yml", ".yaml", ""}:
            yield p


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_paths_in_docs_exist(doc):
    missing = []
    for m in PATH_RE.finditer(doc.read_text(encoding="utf-8")):
        target = ROOT / m.group(1).rstrip("/")
        if not target.exists():
            missing.append(m.group(1))
    assert not missing, f"{doc.name} names paths that do not exist: {missing}"


def test_every_patch_is_described_in_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for patch in sorted((ROOT / "patches").glob("*.patch")):
        assert patch.stem in readme, f"{patch.name} is not in the README's patch table"


def test_every_patch_switch_is_documented():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    switches = set()
    for patch in (ROOT / "patches").glob("*.patch"):
        switches |= set(re.findall(r"\b(WMVLM_[A-Z0-9_]+|FIXED_FLOW)\b", patch.read_text(encoding="utf-8")))
    undocumented = sorted(s for s in switches if s not in readme)
    assert not undocumented, f"environment switches used by the patches but not in the README: {undocumented}"


@pytest.mark.parametrize("path", sorted((ROOT / "predimagine").rglob("*.py")), ids=lambda p: str(p.relative_to(ROOT)))
def test_python_modules_compile(path):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


@pytest.mark.parametrize("path", sorted((ROOT / "scripts").glob("*.sh")) + [ROOT / "setup.sh", ROOT / "env.sh"],
                         ids=lambda p: p.name)
def test_shell_scripts_parse(path):
    subprocess.run(["bash", "-n", str(path)], check=True)


def test_no_local_or_internal_paths():
    bad = re.compile(r"(?<![\w.])/(Users|home)/|/gs/bs/|yokota|tsubame|ezra|hinadori|tga-", re.I)
    hits = []
    for p in tracked_text_files():
        if p.name == "test_repo.py":
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if bad.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:120]}")
    assert not hits, "\n".join(hits)
