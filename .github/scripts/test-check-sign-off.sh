#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Tests for check-sign-off.sh, run by `make check-sign-off` before the gate itself, so the gate tests itself.
#
# Each case builds a throwaway repository, runs the check over a range in it, and asserts the exit
# status. Needs only git (2.36 or later, for --remerge-diff); no network.
#
# Usage: test-check-sign-off.sh
set -euo pipefail

check="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/check-sign-off.sh"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
failures=0
cases=0

export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export GIT_AUTHOR_NAME="Ada Author" GIT_AUTHOR_EMAIL="ada@example.com"
export GIT_COMMITTER_NAME="Ada Author" GIT_COMMITTER_EMAIL="ada@example.com"

# A fresh repository holding one base commit; prints its directory.
new_repository() {
  local repository="$scratch/$1"
  git init --quiet --initial-branch=main "$repository"
  git -C "$repository" commit --quiet --allow-empty -m "base"
  git -C "$repository" tag base
  echo "$repository"
}

# expect <name> <expected status> <repository> <base> <head>
expect() {
  local name="$1" expected="$2" repository="$3" status=0 output
  cases=$((cases + 1))
  output=$(cd "$repository" && bash "$check" "$4" "$5" 2>&1) || status=$?
  if [ "$status" -eq "$expected" ]; then
    echo "ok       $name"
  else
    failures=$((failures + 1))
    echo "FAILED   $name: exit $status, expected $expected"
    printf '%s\n' "$output" | sed 's/^/         /'
  fi
}

repository=$(new_repository signed)
git -C "$repository" commit --quiet --allow-empty -s -m "signed by its author"
expect "a commit signed off by its author passes" 0 "$repository" base HEAD

repository=$(new_repository unsigned)
git -C "$repository" commit --quiet --allow-empty -m "no trailer"
expect "an unsigned commit fails" 1 "$repository" base HEAD

repository=$(new_repository other-author)
git -C "$repository" commit --quiet --allow-empty \
  -m "signed by somebody else" -m "Signed-off-by: Bob Other <bob@example.com>"
expect "another person's sign-off does not count" 1 "$repository" base HEAD

repository=$(new_repository wrong-email)
git -C "$repository" commit --quiet --allow-empty \
  -m "right name, wrong email" -m "Signed-off-by: Ada Author <ada@elsewhere.example>"
expect "a sign-off with a different email does not count" 1 "$repository" base HEAD

repository=$(new_repository later-unsigned)
git -C "$repository" commit --quiet --allow-empty -s -m "signed"
git -C "$repository" commit --quiet --allow-empty -m "unsigned"
expect "one unsigned commit among signed ones fails" 1 "$repository" base HEAD

# Two signed branches touching different files, joined by an unsigned merge that git made unaided.
merged_branches() {
  local repository
  repository=$(new_repository "$1")
  git -C "$repository" switch --quiet -c side
  echo side > "$repository/side.txt"
  git -C "$repository" add side.txt
  git -C "$repository" commit --quiet -s -m "side"
  git -C "$repository" switch --quiet main
  echo main > "$repository/main.txt"
  git -C "$repository" add main.txt
  git -C "$repository" commit --quiet -s -m "main"
  echo "$repository"
}

repository=$(merged_branches clean-merge)
git -C "$repository" merge --quiet --no-ff --no-edit side
expect "a clean, unsigned merge is skipped" 0 "$repository" base HEAD

# The same merge with a change of its own slipped in: it authors content, so its author must sign.
repository=$(merged_branches evil-merge)
git -C "$repository" merge --quiet --no-ff --no-commit side >/dev/null 2>&1
echo "not on either branch" > "$repository/evil.txt"
git -C "$repository" add evil.txt
git -C "$repository" commit --quiet --no-edit
expect "an unsigned merge that adds its own change fails" 1 "$repository" base HEAD
# Its remedy must name the sign-off flag: `git merge -s` is --strategy, and `-s ours` would discard work.
cases=$((cases + 1))
remedy=$(cd "$repository" && bash "$check" base HEAD 2>&1) || true
if grep -q -- "--signoff" <<<"$remedy" && ! grep -q -- "merge -s'" <<<"$remedy"; then
  echo "ok       the remedy for a merge names git merge --signoff, not -s"
else
  failures=$((failures + 1))
  echo "FAILED   the remedy for a merge names git merge --signoff, not -s"
fi

repository=$(merged_branches signed-evil-merge)
git -C "$repository" merge --quiet --no-ff --no-commit side >/dev/null 2>&1
echo "not on either branch" > "$repository/evil.txt"
git -C "$repository" add evil.txt
git -C "$repository" commit --quiet --no-edit -s
expect "a merge with its own change passes when its author signs it off" 0 "$repository" base HEAD

# Both branches change one line differently; the merge's resolution is content neither branch had.
repository=$(new_repository conflict-merge)
echo base > "$repository/shared.txt"
git -C "$repository" add shared.txt
git -C "$repository" commit --quiet -s -m "shared"
git -C "$repository" switch --quiet -c side
echo side > "$repository/shared.txt"
git -C "$repository" commit --quiet -s -am "side"
git -C "$repository" switch --quiet main
echo main > "$repository/shared.txt"
git -C "$repository" commit --quiet -s -am "main"
git -C "$repository" merge --quiet side >/dev/null 2>&1 || true
echo resolved > "$repository/shared.txt"
git -C "$repository" commit --quiet --no-edit -am "resolve"
expect "an unsigned merge that resolved a conflict fails" 1 "$repository" base HEAD

# A git that cannot answer the merge question (older than 2.36, or missing objects) must stop the
# check with status 2, not make the merge look as if it added nothing (which would be status 0).
shim="$scratch/failing-remerge-git"
mkdir -p "$shim"
real_git=$(command -v git)
cat > "$shim/git" <<SHIM
#!/bin/sh
for argument in "\$@"; do
  [ "\$argument" = --remerge-diff ] && { echo "fatal: unrecognized argument: --remerge-diff" >&2; exit 128; }
done
exec "$real_git" "\$@"
SHIM
chmod +x "$shim/git"
repository=$(merged_branches failing-git)
git -C "$repository" merge --quiet --no-ff --no-commit side >/dev/null 2>&1
echo "not on either branch" > "$repository/evil.txt"
git -C "$repository" add evil.txt
git -C "$repository" commit --quiet --no-edit
PATH="$shim:$PATH" expect "a git that cannot compute the remerge diff fails the check" 2 \
  "$repository" base HEAD

repository=$(new_repository empty-range)
expect "an empty range passes" 0 "$repository" HEAD HEAD

if [ "$failures" -ne 0 ]; then
  echo "$failures of $cases sign-off cases failed." >&2
  exit 1
fi
echo "All $cases sign-off cases passed."
