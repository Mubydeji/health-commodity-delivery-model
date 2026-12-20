#!/usr/bin/env bash
# Fails if any commit in the history names an AI tool as author, committer or co-author.
# Usage: scripts/check_authors.sh [git log range, default: all history]
set -euo pipefail
PATTERN='claude|anthropic'
RANGE=("${@:---all}")
bad=0

# 1. Author and committer names and emails.
while IFS='|' read -r sha an ae cn ce; do
  if printf '%s %s %s %s' "$an" "$ae" "$cn" "$ce" | grep -qiE "$PATTERN"; then
    echo "BAD identity in ${sha:0:7}: author=$an <$ae> committer=$cn <$ce>"
    bad=1
  fi
done < <(git log "${RANGE[@]}" --format='%H|%an|%ae|%cn|%ce')

# 2. Attribution lines in commit messages (trailers and generated-by lines).
while read -r sha; do
  if git log -1 --format=%B "$sha" | grep -iE '^(co-authored-by|claude-session|generated with|signed-off-by):?.*' | grep -qiE "$PATTERN"; then
    echo "BAD attribution line in ${sha:0:7}"
    bad=1
  fi
done < <(git log "${RANGE[@]}" --format='%H')

if [ "$bad" -ne 0 ]; then
  echo "FAIL: history names an AI tool as author or contributor."
  exit 1
fi
echo "OK: no AI tool named as author, committer or co-author."
