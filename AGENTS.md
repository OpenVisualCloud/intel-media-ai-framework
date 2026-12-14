# AGENTS.md

Repository documentation lives in [`docs/`](docs/) and component `README.md` files — treat them as the single source
of truth instead of duplicating details here.

## Key documentation

- [docs/contributing.md](docs/contributing.md): lint/security checks (`./check.sh`), test suites (`./check.sh --test`),
  fuzzing, Coverity, dependency lockfiles, and commit/DCO sign-off rules.
- [docs/architecture.md](docs/architecture.md): system architecture, components, and data flows.
- [docs/installation.md](docs/installation.md): full single-host stack installation (`./installation.sh`), CPU
  placement, verification, and uninstall.
- [docs/test_plan.md](docs/test_plan.md): test strategy and per-suite commands.
- [docs/branching-and-releases.md](docs/branching-and-releases.md): branches, `main` protection, version tags, and the
  release and signing steps.
- [docs/security.md](docs/security.md) and [docs/threat_model.md](docs/threat_model.md): security model and hardening.

## Non-negotiable rules for agents

- **Verify before finishing:** run `./check.sh` (or `./check.sh --staged`) and `./check.sh --test` for code/config
  changes. Do not bypass pre-commit hooks with `--no-verify`.
- **Sign off every commit:** use `git commit -s` (DCO `Signed-off-by:` matching commit author) and Conventional Commits
  (`feat(scope): ...`, `fix(scope): ...`, `docs: ...`, etc.).
- **Never hand-edit generated dependency files:** regenerate `uv.lock`, `requirements*.txt`, and `package-lock.json`
  with the repository's pinned tools (see [docs/contributing.md](docs/contributing.md) and each file's header).
- **Never weaken security checks:** do not drop IPAS-required rules in `.github/linters/bandit.config`; document any
  accepted Trivy suppression in `.github/linters/.trivyignore` with rationale.
- **Never commit generated or local state:** keep `.tools/`, `.coverity/`, `.env`, `enterprise-agent-toolkit/`,
  `.wheels/`, `.models/`, `.venv/`, and `node_modules/` out of git.
