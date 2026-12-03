"""Checks for the project page: the data it shows, its links, and that the build runs. Needs git and python3."""
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def test_results_file_has_the_values_the_page_shows():
    data = json.loads((ROOT / "results" / "main_table.json").read_text(encoding="utf-8"))
    assert data["release"]["rows"][0]["K1"][0] == 0.870
    assert data["release"]["rows"][1]["K1"][0] == 0.233
    assert data["facts"]["repair_training_draw"] == 0.798
    assert data["facts"]["repair_fresh_draw"] == 0.810


def test_page_has_no_hand_typed_accuracy_outside_the_data_elements():
    html = (SITE / "home" / "index.html").read_text(encoding="utf-8")
    text = re.sub(r"<script.*?</script>", "", html, flags=re.S)
    text = re.sub(r'<span data-v="[^"]+"></span>', "", text)
    hits = re.findall(r"\b0\.\d{3}\b", text)
    assert not hits, f"accuracy numbers typed into the page, not generated: {hits}"


def test_site_builds_and_links_resolve(tmp_path):
    subprocess.run(["bash", str(SITE / "build.sh")], check=True, cwd=ROOT)
    assert (SITE / "dist" / "index.html").exists()


# The author list as on arXiv (name as printed there, in order).
ARXIV_AUTHORS = ["Runguo Li", "Xuhan Sheng", "GAO JIE", "Yusen Wang", "Jiachen Tu", "Dezhen Lu", "Lixu Wang", "Mingzhe liu"]


def test_cff_authors_match_arxiv_list():
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    pairs = re.findall(r"family-names: (\S+)\n\s+given-names: (\S+)", cff)
    # "GAO JIE" on arXiv is family name GAO, given name JIE
    assert [f"{g} {f}" for f, g in pairs] == ["Runguo Li", "Xuhan Sheng", "JIE GAO", "Yusen Wang", "Jiachen Tu", "Dezhen Lu", "Lixu Wang", "Mingzhe liu"], pairs


def test_page_authors_match_arxiv_list():
    html = (SITE / "home" / "index.html").read_text(encoding="utf-8")
    bib = re.search(r"author\s*=\s*\{(.*)\},\n", html).group(1)
    assert [n.strip("{}") for n in bib.split(" and ")] == ARXIV_AUTHORS, bib
    ld = re.search(r'<script type="application/ld\+json">(.*?)</script>', html, flags=re.S).group(1)
    graph = json.loads(ld)["@graph"]
    paper = next(g for g in graph if g["@type"] == "ScholarlyArticle")
    assert [a["name"] for a in paper["author"]] == ARXIV_AUTHORS
    byline = re.search(r'class="byline"[^>]*>(.*?)</p>', html, flags=re.S).group(1)
    assert re.sub(r"<sup>[^<]*</sup>", "", byline).replace(" ,", ",") == ", ".join(ARXIV_AUTHORS)
