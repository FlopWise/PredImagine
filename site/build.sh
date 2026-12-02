#!/usr/bin/env bash
# Generate the data, copy the page into dist/, check it. Output: site/dist/ (static, relative links only).
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/gen_data.py
rm -rf dist && mkdir dist
cp -R home/. dist/
find dist \( -name '*.md' -o -name '*.py' -o -name '.DS_Store' \) -delete
python3 scripts/check_site.py dist
