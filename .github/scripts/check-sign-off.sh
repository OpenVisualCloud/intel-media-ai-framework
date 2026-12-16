#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Fail when a commit in <base>..<head> lacks a Signed-off-by trailer naming its own author.
#
# The Developer Certificate of Origin (https://developercertificate.org/) is certified by whoever
# authored the change, so the trailer must carry the author's name and email exactly as the commit
# records them, which is the line `git commit -s` writes. Another person's sign-off does not count.
#
# A merge commit is skipped only when it authors nothing: `git show --remerge-diff` prints nothing for a
# merge whose tree is the one git produces unaided. A merge that resolved a conflict or slipped in a
# change of its own prints that content, and its author must sign it off like any other commit.
#
# Usage: check-sign-off.sh <base-commit> <head-commit>
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <base-commit> <head-commit>" >&2
  exit 2
fi

range="$1..$2"
commits=$(git rev-list --reverse "$range")
checked=0
unsigned=0

for commit in $commits; do
  short=$(git log -1 --format=%h "$commit")
  parents=$(git log -1 --format=%p "$commit")
  if [ "$(wc -w <<<"$parents")" -gt 1 ]; then
    # Captured on its own, never inside a test: a git that cannot answer (older than 2.36, or a missing
    # object) prints nothing, and an empty answer is what lets a merge through unsigned.
    if ! remerge=$(git show --remerge-diff --format= "$commit"); then
      echo "::error::could not compute the remerge diff of merge $short; refusing to skip it" >&2
      exit 2
    fi
    if [ -z "$remerge" ]; then
      echo "skipped  $short (a merge that adds nothing of its own)"
      continue
    fi
  fi
  checked=$((checked + 1))
  expected="Signed-off-by: $(git log -1 --format='%an <%ae>' "$commit")"
  if git log -1 --format=%B "$commit" | git interpret-trailers --parse | grep -Fxq -- "$expected"; then
    echo "signed   $short"
  else
    unsigned=$((unsigned + 1))
    echo "::error::commit $short has no trailer '$expected'"
  fi
done

if [ "$unsigned" -ne 0 ]; then
  echo "$unsigned of $checked commits in $range are not signed off by their author." >&2
  echo "Only a commit's author can sign it off. The author of the latest commit, merge or not, runs" >&2
  echo "'git commit --amend -s'. A merge further back is redone by its author with 'git merge --signoff'." >&2
  echo "When you authored every commit in the range and it holds no merge, 'git rebase --signoff $1'" >&2
  echo "adds your sign-off to each. Do not use it over merges: rebase drops merge commits, and with" >&2
  echo "them any change or conflict resolution a merge carries of its own." >&2
  exit 1
fi
echo "All $checked commits in $range are signed off by their author."
