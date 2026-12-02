#!/usr/bin/env python3
"""Check the built site: every local href/src resolves inside dist/, no root-absolute links, every #anchor exists."""
import re
import sys
from pathlib import Path

dist = Path(sys.argv[1]).resolve()
bad = []
pages = list(dist.rglob("*.html"))
if not pages:
    sys.exit("no html in " + str(dist))
for html in pages:
    text = html.read_text(encoding="utf-8")
    ids = set(re.findall(r'\sid="([^"]+)"', text))
    for url in re.findall(r'\s(?:href|src)="([^"]+)"', text):
        if url.startswith(("http://", "https://", "mailto:", "data:")):
            continue
        if url.startswith("#"):
            if url[1:] and url[1:] not in ids:
                bad.append(f"{html.name}: missing anchor {url}")
            continue
        if url.startswith("/"):
            bad.append(f"{html.name}: root-absolute {url} breaks under the project base path")
            continue
        target = (html.parent / url.split("#")[0].split("?")[0]).resolve()
        if target.is_dir():
            target = target / "index.html"
        if not target.exists():
            bad.append(f"{html.name}: missing {url}")
if bad:
    print("\n".join(bad))
    sys.exit(1)
print(f"site ok: {dist}")
