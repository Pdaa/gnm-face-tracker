#!/bin/bash
# Release a new version: bumps the version everywhere, adds a CHANGELOG entry,
# commits as "vX.Y.Z: notes" and pushes (GitHub Pages then serves it).
# The CHANGELOG links every version to its commit on GitHub.
#   tools/release.sh 1.2.3 "what changed"
set -euo pipefail
cd "$(dirname "$0")/.."
V="$1"; NOTES="$2"
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must look like 1.2.3"; exit 1; }
git log --format=%s | grep -q "^v$V:" && { echo "v$V already exists"; exit 1; }
sed -i -E "s/app\.js\?v=[0-9.]+/app.js?v=$V/" index.html
grep -q "const VERSION = '" app.js && sed -i -E "s/const VERSION = '[0-9.]+';/const VERSION = '$V';/" app.js
python3 - "$V" "$(date +%Y-%m-%d)" "$NOTES" <<'PY'
import json, sys
v, d, n = sys.argv[1:4]
json.dump({"version": v, "date": d, "notes": n}, open("version.json", "w"), indent=2)
PY
git add -A
git commit -qm "v$V: $NOTES"
tools/changelog.sh
git add CHANGELOG.md
git commit -q --amend --no-edit
git push -q origin HEAD
echo "released v$V ($(git rev-parse --short HEAD))"
