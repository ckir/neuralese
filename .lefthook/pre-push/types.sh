#!/usr/bin/env bash
# pre-push (lefthook.yml): type-check every commit being pushed, each in a temporary copy of that commit (scripts/in-snapshot.sh).
# git passes one "<local ref> <local sha> <remote ref> <remote sha>" line per pushed ref on stdin.
set -uo pipefail
repo=$(git rev-parse --show-toplevel)
status=0
seen=" "
while read -r local_ref local_sha _remote_ref _remote_sha; do
    if [[ $local_sha =~ ^0+$ ]]; then
        continue # deleting a remote ref pushes no code
    fi
    case "$seen" in *" $local_sha "*) continue ;; esac
    seen="$seen$local_sha "
    echo "ty check of $local_ref ($local_sha):"
    # shellcheck disable=SC2016 # expanded by the inner bash, inside the copy
    bash "$repo/scripts/in-snapshot.sh" "$local_sha" \
        bash -c 'ty check --python "$ENV_STUB" --extra-search-path "$SITE_PACKAGES"' || status=1
done
exit "$status"
