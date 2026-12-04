#!/usr/bin/env bash
# Usage: counter/save.sh "<commit message>" <command ...>
# Starts from the newest main, runs the command (which writes docs/data), commits and pushes.
# If another job saved in the meantime, it starts again from the newest main instead of merging files.
set -u
msg=$1; shift
git config user.name "causeway-count bot"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
for i in 1 2 3 4 5; do
  if git fetch -q origin main && git reset -q --hard origin/main; then
    "$@" || exit 1
    git add docs/data
    if git diff --cached --quiet; then echo "nothing new"; exit 0; fi
    git commit -q -m "$msg"
    git push -q origin HEAD:main && exit 0
  fi
  sleep $((i * 5))
done
echo "::error::could not save after 5 tries"
exit 1
