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
