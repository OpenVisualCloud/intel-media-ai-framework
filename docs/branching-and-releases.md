# Branching and releases

This document says which branch holds what, how releases are named and tagged, and what a commit must pass before
it is tagged.

> [!CAUTION]
> No production release has been made yet. The `1.0` release candidates (`v1.0.0-rcN`) are pre-production releases,
> for evaluation and testing only, and are not for production use. The `main` branch is under active development and
> is not production quality: use a tagged release, and treat anything else as a development snapshot.

## Branches

| Branch | What it holds | Rules |
| --- | --- | --- |
| `main` | The trunk. All development lands here, and the next release grows here. Active development, not production quality. | Changes only through a pull request. See [Protection of `main`](#protection-of-main). |
| `maint-X.Y` | One release line, for example `maint-1.0`. It is cut from `main` when the line's first release candidate is ready. Every tag of the line is made on it. | Fixes only, no new features. A fix is merged into `main` first, then cherry-picked (`git cherry-pick -x`) into the maintenance branch through a pull request. A fix that only applies to the old line goes straight to its maintenance branch. |
| `<type>/<short-description>` | One change for one pull request, for example `fix/no-trust-remote-code`. `<type>` is a [Conventional Commits](https://www.conventionalcommits.org/) type: `feat`, `fix`, `docs`, `test`, `ci`, `chore`, and so on. | Deleted after the pull request is merged. |
| `dependabot/...` | Dependabot's update pull requests ([`.github/dependabot.yml`](../.github/dependabot.yml)). | Reviewed and merged like any other pull request. |

Commits follow the rules in [Contributing](contributing.md): Conventional Commits messages and a DCO sign-off on
every commit.

### Protection of `main`

GitHub enforces these rules on `main`, for administrators too:

- Every change comes through a pull request, approved by at least one reviewer other than its author.
- A new push to a pull request dismisses earlier approvals, and the most recent push must be approved.
- The `CI` check ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) must pass, on a branch that is up to date
  with `main`.
- Force pushes and deleting the branch are blocked.

## Versions and tags

The framework version follows [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`. Each MCP server and
plugin keeps its own package version in its `pyproject.toml`. Those versions are separate from the framework
version.

| Tag | Kind | Meaning |
| --- | --- | --- |
| `vX.Y.Z-rcN` | Pre-production | Release candidate `N` of `X.Y.Z`, for testing before the production release. |
| `vX.Y.Z` | Production | Ready for production use. |

Rules for every tag:

- Make it on the line's `maint-X.Y` branch.
- Make it annotated and signed (`git tag -s`), with a message such as `Intel Media AI Framework 1.0.0` or
  `Intel Media AI Framework 1.0, release candidate 2`.
- Never move or delete a tag once it is pushed. A fix gets the next tag: a new `-rcN`, or the next `PATCH`.
- Publish a GitHub Release for it, with a signed source archive (see [Making a release](#making-a-release)). Mark a
  release candidate with "Set as a pre-release" so GitHub labels it as not ready for production.

## Making a release

1. **Cut the branch.** For the first release candidate of a new `X.Y`, create `maint-X.Y` from `main`. For a later
   candidate or a patch release, cherry-pick the fixes into the existing branch.
2. **Meet Intel's SDL requirements for the commit you will tag.** A release candidate needs the pre-production
   requirements, and a production release needs the production ones. The tasks are closed in the SDL tool, and the
   static analysis and dependency scan evidence must be less than 90 days old. This repository produces the
   evidence with:

   ```bash
   ./check.sh --all          # every lint and security hook on every file: bandit, trivy, ruff, pylint, pyright, ...
   ./check.sh --coverity     # Coverity static analysis
   ./check.sh --test         # the test suites
   ./check.sh --fuzz 600     # a longer fuzzing session for every MCP server
   ```

   Also check that no Dependabot alert or trivy finding is open, other than the documented ones in
   [`.github/linters/.trivyignore`](../.github/linters/.trivyignore), and update the
   [software bill of materials](software-bill-of-materials.md).
3. **Tag and push it:**

   ```bash
   git tag -s vX.Y.Z-rcN -m "Intel Media AI Framework X.Y, release candidate N" origin/maint-X.Y
   git tag -v vX.Y.Z-rcN     # check the signature
   git push origin vX.Y.Z-rcN
   ```

4. **Sign the source archive** with [Sigstore Cosign](https://docs.sigstore.dev/quickstart/quickstart-cosign/):

   ```bash
   git archive --format=tar.gz --prefix=applications.media.ai.framework-X.Y.Z-rcN/ \
     -o applications.media.ai.framework-X.Y.Z-rcN.tar.gz vX.Y.Z-rcN
   cosign sign-blob --bundle applications.media.ai.framework-X.Y.Z-rcN.tar.gz.sigstore.json \
     applications.media.ai.framework-X.Y.Z-rcN.tar.gz
   ```

5. **Publish the GitHub Release** for the tag. Attach the archive and its `.sigstore.json` bundle, and mark it as a
   pre-release if it is a release candidate.

## Earlier tags

`v1.0.0-rc1` and `v1.0.0-rc2`, on `maint-1.0`, were made before this document. They are annotated but not signed,
and have no GitHub Release.
