# Branching and releases

This document says which branch holds what, how releases are named and tagged, and what a commit must pass before
it is tagged.

> [!CAUTION]
> No production release has been made yet. The `26.12-prerelease` release (tag `v26.12`) is a pre-production release,
> for evaluation and testing only, and is not for production use. The `main` branch is under active development and
> is not production quality: use a tagged release, and treat anything else as a development snapshot.

## Branches

| Branch | What it holds | Rules |
| --- | --- | --- |
| `main` | The trunk. All development lands here, and the next release grows here. Active development, not production quality. | Changes only through a pull request. See [Protection of `main`](#protection-of-main). |
| `maint-YY.MM` | One release line, for example `maint-26.12`. It is cut from `main` when the line's first release is ready. Every tag of the line is made on it. | Fixes only, no new features. A fix is merged into `main` first, then cherry-picked (`git cherry-pick -x`) into the maintenance branch through a pull request. A fix that only applies to the old line goes straight to its maintenance branch. |
| `<type>/<short-description>` | One change for one pull request, for example `fix/no-trust-remote-code`. `<type>` is a [Conventional Commits](https://www.conventionalcommits.org/) type: `feat`, `fix`, `docs`, `test`, `ci`, `chore`, and so on. | Deleted after the pull request is merged. |
| `dependabot/...` | Dependabot's update pull requests ([`.github/dependabot.yml`](../.github/dependabot.yml)). | Reviewed and merged like any other pull request. |

Commits follow the rules in [Contributing](contributing.md): Conventional Commits messages and a DCO sign-off on
every commit.

### Protection of `main`

GitHub enforces these rules on `main`, for administrators too:

- Every change comes through a pull request, approved by at least one reviewer other than its author.
- A new push to a pull request dismisses earlier approvals, and the most recent push must be approved.
- Every review thread is resolved.
- Pull requests are merged by squash or rebase; there are no merge commits.
- The `CI` check ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) must pass, on a branch that is up to date
  with `main`.
- Force pushes and deleting the branch are blocked.

Each `maint-YY.MM` branch has the same rules, with the `CI` check up to date with that branch, except that review
threads need not be resolved and administrators may push to it directly, for example to fast-forward it to `main`.
Its tags and GitHub Releases are made on it, and the OpenSSF Scorecard Branch-Protection check scores it as it scores
`main`.

Release tags (`v*`) cannot be moved or deleted, except by an administrator.

## Versions and tags

The framework version is the year and month of its release line: `YY.MM`, for example `26.12` for December 2026. A
fix release on the same line adds a number: `YY.MM.N`. Each MCP server and plugin keeps its own package version in
its `pyproject.toml`. Those versions are separate from the framework version.

| Tag | Meaning |
| --- | --- |
| `vYY.MM` | The first release of the `YY.MM` line, for example `v26.12`. |
| `vYY.MM.N` | Fix release `N` of the `YY.MM` line, for example `v26.12.1`. |

The tag does not say whether a release is ready for production. Its name does: a pre-production release is called
`YY.MM-prerelease`, for example `26.12-prerelease`, in its release notes, its tag message and its GitHub Release. A
production release is called `YY.MM` (or `YY.MM.N`).

Rules for every tag:

- Make it on the line's `maint-YY.MM` branch.
- Make it annotated (`git tag -a`), with the release's name as the message, such as
  `Intel Media AI Framework 26.12-prerelease` or `Intel Media AI Framework 26.12.1`.
- Never move or delete a tag once it is pushed. A fix gets the next tag: `vYY.MM.N`.
- Publish a GitHub Release for it (see [Making a release](#making-a-release)). Mark a pre-production release with
  "Set as a pre-release" so GitHub labels it as not ready for production.

## Making a release

1. **Cut the branch.** For the first release of a new line, create `maint-YY.MM` from `main`. For a fix release,
   cherry-pick the fixes into the existing branch.
2. **Write the release notes.** Add the release's section at the top of [`RELEASE_NOTES.md`](../RELEASE_NOTES.md),
   in a pull request to `main`, then cherry-pick it into `maint-YY.MM`. A pre-production release's section starts with:
   "This pre-release is intended for evaluation and testing only, not for production use."
3. **Meet Intel's SDL requirements for the commit you will tag.** A pre-production release needs the pre-production
   requirements, and a production release needs the production ones. The tasks are closed in the SDL tool, and the
   static analysis and dependency scan evidence must be less than 90 days old. This repository produces the
   evidence with:

   ```bash
   ./check.sh --all          # every lint and security hook on every file: bandit, trivy, ruff, pylint, pyright, ...
   ./check.sh --coverity     # Coverity static analysis
   ./check.sh --test         # the test suites
   ./check.sh --fuzz 600     # a longer fuzzing session for every MCP server
   .github/scripts/scan-images.sh --bdba   # build and scan every container image (SDL441 evidence)
   ```

   The image scan is described in [Image vulnerability scans](contributing.md#image-vulnerability-scans). Also check
   that no Dependabot alert or trivy finding is open, other than the documented ones in
   [`.github/linters/.trivyignore`](../.github/linters/.trivyignore), and update the
   [software bill of materials](software-bill-of-materials.md).
4. **Tag and push it:**

   ```bash
   git tag -a vYY.MM -m "Intel Media AI Framework YY.MM-prerelease" origin/maint-YY.MM
   git push origin vYY.MM
   ```

5. **Publish the GitHub Release** for the tag, with its section of `RELEASE_NOTES.md` as the notes and no attached
   files. Mark a pre-production release as a pre-release.
