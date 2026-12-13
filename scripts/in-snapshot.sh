#!/usr/bin/env bash
# Run a command inside a temporary copy of the staged index or of one commit, so a git hook checks exactly
# what is being committed or pushed, whatever else is on disk (unstaged edits, untracked files).
# Usage: in-snapshot.sh index|<commit> <command...>   The command runs with the copy as its working directory.
set -euo pipefail
source=$1
shift
snapshot=$(mktemp -d "${TMPDIR:-/tmp}/neuralese-snapshot.XXXXXX")
trap 'rm -rf "$snapshot"' EXIT
if [ "$source" = index ]; then
    git checkout-index --all --prefix="$snapshot/"
else
    git archive --format=tar "$source" | tar -x -C "$snapshot"
fi
cd "$snapshot"
"$@"
