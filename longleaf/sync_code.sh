#!/bin/bash
# Copy the committed code and job scripts to the cluster, with CODE_VERSION naming the commit they come from
# (every new result saves it). Refuses to run with uncommitted changes to tracked files, so CODE_VERSION is accurate.
# Only tracked files are copied: no data, features, results or untracked drafts.
# Usage, from a local clone:  bash longleaf/sync_code.sh user@host:/path/to/project
# (RSYNC_SSH="ssh -S socket" reuses an open login)
set -euo pipefail
DEST="${1:?usage: bash longleaf/sync_code.sh user@host:/path/to/project}"
cd "$(dirname "$0")/.."
git diff --quiet HEAD -- || { echo "uncommitted changes to tracked files: commit them first" >&2; exit 1; }
git rev-parse HEAD > CODE_VERSION
list=$(mktemp)
trap 'rm -f "$list"' EXIT
{ git ls-files pilot archive/paper-v1 common longleaf docs | grep -E '\.(py|md|sh|sbatch|txt)$' | grep -v '/results_'; echo CODE_VERSION; } > "$list"
rsync -a ${RSYNC_SSH:+-e "$RSYNC_SSH"} --files-from="$list" ./ "$DEST/"
echo "synced $(($(wc -l < "$list") - 1)) files at $(cat CODE_VERSION) ($(git rev-parse --abbrev-ref HEAD)) to $DEST"
