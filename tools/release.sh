#!/bin/bash
# Release a new version: bumps the version everywhere, adds a CHANGELOG entry,
# commits, tags vX.Y.Z and pushes (GitHub Pages then serves it).
#   tools/release.sh 1.2.3 "what changed"
set -euo pipefail
cd "$(dirname "$0")/.."
V="$1"; NOTES="$2"
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must look like 1.2.3"; exit 1; }
git rev-parse -q --verify "refs/tags/v$V" >/dev/null && { echo "v$V already exists"; exit 1; }
sed -i -E "s/app\.js\?v=[0-9.]+/app.js?v=$V/" index.html
grep -q "const VERSION = '" app.js && sed -i -E "s/const VERSION = '[0-9.]+';/const VERSION = '$V';/" app.js
DATE=$(date +%Y-%m-%d)
python3 - "$V" "$DATE" "$NOTES" <<'PY'
import json, sys
v, d, n = sys.argv[1:4]
json.dump({"version": v, "date": d, "notes": n}, open("version.json", "w"), indent=2)
try: old = open("CHANGELOG.md").read().split("\n", 2)[2]
except Exception: old = ""
open("CHANGELOG.md", "w").write(f"# Changelog\n\n## v{v} — {d}\n{n}\n\n" + old.lstrip("\n"))
PY
git add -A
git commit -qm "v$V: $NOTES"
git tag -a "v$V" -m "v$V: $NOTES"
git push -q origin HEAD --follow-tags
echo "released v$V"
