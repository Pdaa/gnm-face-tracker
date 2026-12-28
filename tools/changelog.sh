#!/bin/bash
# Rebuilds CHANGELOG.md from the "vX.Y.Z: notes" commits, with links to each commit.
cd "$(dirname "$0")/.."
REPO=$(git remote get-url origin | sed -E 's#.*github.com[/:]##; s#\.git$##')
python3 - "$REPO" <<'PY'
import subprocess, re, sys
repo = sys.argv[1]
log = subprocess.run(['git', 'log', '--format=%H|%ad|%s', '--date=short'], capture_output=True, text=True).stdout.splitlines()
out, seen = ['# Changelog', '', f'Every version links to its commit: the files exactly as they were, and what changed.', ''], set()
for line in log:
  h, date, subj = line.split('|', 2)
  m = re.match(r'(?:GNM [A-Za-z ]+ )?v(\d+\.\d+\.\d+):\s*(.*)', subj)
  if not m or m.group(1) in seen: continue
  seen.add(m.group(1))
  out += [f'## v{m.group(1)} — {date} · [{h[:7]}](https://github.com/{repo}/commit/{h})', m.group(2), '']
open('CHANGELOG.md', 'w').write('\n'.join(out))
PY
