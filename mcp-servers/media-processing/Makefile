.PHONY: check-all check-sign-off prepare-python-wheels-container check-recipes probe-inference check-python-lock check-python-manifests check-python-dependencies export-python-manifests prepare-python-wheels package test-python-package test-python-image prepare-models verify-models describe-model image export-schemas lint-python test-one check-fast test-protocol test-integration test-fault test-fuzz serve-http serve-example-http export-frames release-kit

TEST ?=
TOOL ?=
IMAGE ?= media-processing-mcp-server:test
PYTHON ?= .venv/bin/python
UV ?= .venv/bin/uv
PYTHON_MANIFEST ?= $(CURDIR)/requirements-deploy.txt
PYTHON_BUILD_MANIFEST ?= $(CURDIR)/requirements-build.txt
WHEELHOUSE ?= $(CURDIR)/.wheels
# Where a download accumulates before it becomes the wheelhouse, and where the wheelhouse it replaces
# is held while that happens. Both targets below write staging and publish with $(publish_wheelhouse)
# only once pip has succeeded, because a wheelhouse is consumed as a finished thing: the image build
# installs from it with `--no-index`, and a launcher may prepare one only when it is absent or out of
# date.
# Downloading into it directly meant a failed download — an unreachable proxy is enough — left an empty
# directory that later runs took for prepared, and the build then failed at `pip install` with `No
# matching distribution found for annotated-types`, a message that names neither the wheelhouse nor the
# download that never finished.
#
# `abspath` is load-bearing, not decoration: it strips a trailing slash, which is how tab-completion
# spells an existing directory. `WHEELHOUSE=.wheels/` derived `.wheels/.staging` — a *child* of the
# wheelhouse — so the download landed inside what publishing then deleted, destroying both the old
# wheelhouse and the new download. Measured.
WHEELHOUSE_STAGING ?= $(abspath $(WHEELHOUSE)).staging
WHEELHOUSE_PREVIOUS ?= $(abspath $(WHEELHOUSE)).previous
# What the wheelhouse was downloaded from, so a consumer can tell a finished download from a current
# one. A launcher compares it against the manifests in the tree and prepares again when they have moved
# (nothing in this repository reads it yet). Without it, a
# wheelhouse from an older generation of `requirements-deploy.txt` satisfies every presence check and
# fails the image build with the same unhelpful `No matching distribution found`.
# Content only, never the paths, or the digest would move with a WHEELHOUSE override.
WHEELHOUSE_MANIFEST_DIGEST := .manifest-digest
# The wheelhouse resolution policy: Linux amd64 CPython 3.12 binary wheels only, no transitive
# resolution. Shared by both wheelhouse targets below so they cannot produce different bytes.
WHEEL_RESOLUTION := --no-deps --only-binary=:all: \
	--platform manylinux_2_34_x86_64 --platform manylinux2014_x86_64 \
	--python-version 3.12 --implementation cp \
	--abi cp312 --abi abi3 --abi none
# The same paths as seen from inside that container, where $(CURDIR) is mounted at /w. An override
# pointing outside $(CURDIR) stays absolute here, which is what the target's guard catches rather than
# deleting one directory and writing to another.
CONTAINER_WHEELHOUSE_STAGING = $(patsubst $(CURDIR)/%,%,$(abspath $(WHEELHOUSE_STAGING)))
CONTAINER_MANIFEST = $(patsubst $(CURDIR)/%,%,$(abspath $(PYTHON_MANIFEST)))
CONTAINER_BUILD_MANIFEST = $(patsubst $(CURDIR)/%,%,$(abspath $(PYTHON_BUILD_MANIFEST)))
PACKAGE_BUILD_VENV ?= $(CURDIR)/.package-build-venv
DIST ?= $(CURDIR)/dist
MODEL_CACHE ?= $(CURDIR)/.models
# Where model export scratch lands: pip caches, virtual environments and unadmitted candidate bytes.
# Ignored, and deliberately NOT under MODEL_CACHE — see the prepare-models comment.
BUILD_ROOT ?= $(CURDIR)/.model-build
MODELS ?=
# Bounds two layers in one container (integration then fault). A healthy run took about 200 s with the
# machine to itself and about 350 s limited to 16 CPUs (2026-10-27), so 180 s killed healthy runs and
# lost the last nodes' evidence; the 60 s thread dump, not this bound, is what catches a hung node.
INTEGRATION_TIMEOUT ?= 480
FAULT_TIMEOUT ?= 180
FAULTHANDLER_TIMEOUT ?= 60
# The containerised layers run under pytest-xdist like the host ones (see PYTEST_WORKERS), with `auto`
# counting the CPUs the container sees. Safe because every node owns its state: no module or session
# fixture, a `tmp_path` workspace per node, and a `mkdtemp` directory per staged source. Measured on
# 2026-11-17 with 16 workers on a 128-CPU host: `test-fault` 69 s -> 17 s, `test-integration` (both
# layers) 39 s; the timeouts above still bound a serial run on a smaller machine.
# `CONTAINER_PYTEST_WORKERS=0` runs a layer serially, which is the way to read one hang's thread dump
# without other workers' output mixed into it.
CONTAINER_PYTEST_WORKERS ?= $(PYTEST_WORKERS)
INTEGRATION_CONTAINER ?= media-mcp-integration
FAULT_CONTAINER ?= media-mcp-fault
HTTP_CONTAINER ?= media-mcp-http-$(HTTP_PORT)
HTTP_PORT ?= 8765
# A second HTTP root's container name and port. Deliberately not shared with the pair above: the two
# roots serve different tool sets, an operator can want both up at once, and the shared recipe's leading
# `docker rm --force` would otherwise tear the other one down with no message saying so. The rationale
# for *which* root sits here belongs beside its own target rather than in this block.
#
# **Each name carries its port, because the name is what the teardown keys on.** Overriding the port
# alone used to leave the name fixed, so a second server on a different port force-removed the first
# with no message — measured: a second server on port 8766 SIGKILLed a running 8765 server and `make`
# exited 137. Deriving the name from the port is what makes "an operator can want both up at once" true
# rather than merely intended.
EXAMPLE_HTTP_CONTAINER ?= media-mcp-example-$(EXAMPLE_HTTP_PORT)
EXAMPLE_HTTP_PORT ?= 8767
WORKSPACE ?=
# Unset by default, and **usually leave it unset**: `acquisition/identity.py` asks the daemon which mode
# it is in and derives the `--user` value from that, for `serve-http` and for the `prepare-models` export
# alike. This is an override for the environments detection cannot read — a remote daemon,
# Docker-in-Docker, a userns-remapped rootful daemon — and it wins over whatever was detected.
#
# The value it overrides inverts with the daemon's mode, which is the whole reason detection exists. What
# is always wanted is "write as the invoking host user":
#   * rootless — the user namespace maps that user to container 0, so `0:0` is what expresses it, and the
#     caller's own `$(id -u):$(id -g)` becomes an unrelated subuid. Measured: as the image's own uid 1000
#     the server cannot even create `/workspace/artifacts` in a directory the operator owns at 0755;
#   * rootful — the mapping is the identity, so `$(id -u):$(id -g)` is what expresses it and `0:0` would
#     leave root-owned files in the workspace.
# For `serve-http` this decides who owns the **published artifacts**, which is what lets the operator move
# and delete them afterwards. It does not decide who can *read* them: the artifact store publishes 0644
# files inside 0755 directories, so the host — and a consuming container at any uid — opens a published
# frame whatever this is set to.
RUN_AS ?=
# Unset by default, so the server answers only the two loopback names its own default covers. Set it to
# a comma-separated list of every `host:port` a client dials — a container service name, a LAN address —
# because the Host header is matched exactly and an undeclared name is answered 421.
ALLOWED_HOSTS ?=
SOURCE_STAGING_CONTAINER ?= /var/lib/media-mcp/source-staging
SOURCE_STAGING_SIZE ?= 2304m
# Every hosted-model setting a served root reads, forwarded to a container only where the invoking
# environment set it — see the serve_http_container comment for why by name and why never empty. Extend
# this list when the server learns a new MEDIA_MCP_INFERENCE_* setting, or that setting silently stops
# reaching every containerised root at once.
INFERENCE_SETTINGS := BASE_URL API_KEY VISION_MODEL TRANSCRIBE_MODEL TRANSCRIBE_PROFILE TIMEOUT_SECONDS
INFERENCE_ENV := $(foreach setting,$(INFERENCE_SETTINGS),\
	$(if $(MEDIA_MCP_INFERENCE_$(setting)),--env MEDIA_MCP_INFERENCE_$(setting),))
# The proxy an endpoint may only be reachable through, forwarded the same way and for a measured
# reason: on 2026-09-04 a served root answered `EXTERNAL_UNAVAILABLE` for every `transcribe_audio` call
# while the identical request from the host succeeded, because the container had no proxy and the
# gateway is not in `no_proxy`. A configured endpoint the container cannot dial is the hardest kind of
# absence to read — the tool is registered, the request is well formed, and the failure names the
# endpoint rather than the network. Both spellings travel, because a client library may read either,
# and `no_proxy` travels with them or an internal address starts going through the proxy too.
PROXY_SETTINGS := http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY
PROXY_ENV := $(foreach setting,$(PROXY_SETTINGS),$(if $($(setting)),--env $(setting),))

# One containerised pytest layer: $(1) node paths, $(2) container name, $(3) outer timeout seconds,
# $(4) extra `docker run` arguments, $(5) the `/tmp` tmpfs size, $(6) the thread-dump threshold.
#
# The hard outer timeout and the earlier faulthandler dump are both required, so a hang produces a
# thread dump instead of a silent kill. Removal by name is required too: `timeout` kills the
# `docker run` *client*, and the container it started keeps running, so `--rm` never fires on a
# timeout or a Ctrl-C. The trap removes the container on success, timeout, and interrupt alike, and
# the leading removal clears a container that a SIGKILLed run could still have left behind.
#
# `/tmp` is where pytest's `tmp_path` lands, so a layer whose fixture is larger than 256 MB has to say
# so in $(5) rather than discover the limit as a copy failure deep inside a test.
#
# The dump threshold has to sit above a node's *legal* runtime or it stops discriminating a hang from a
# slow host: pytest dumps and continues, so too low a value only prints a full thread trace into the
# output of a passing run. $(6) raises it for a layer whose healthy runtime is bounded well above 60 s.
define run_containerised_pytest
	@docker rm --force "$(2)" >/dev/null 2>&1 || true; \
	trap 'docker rm --force "$(2)" >/dev/null 2>&1 || true' EXIT INT TERM; \
	timeout --signal=TERM --kill-after=10s "$(3)" \
		docker run --rm --name "$(2)" --network none --read-only \
		--tmpfs /tmp:rw,size=$(if $(5),$(5),256m) \
		--tmpfs "$(SOURCE_STAGING_CONTAINER):rw,size=$(SOURCE_STAGING_SIZE),mode=0700,uid=1000,gid=1000" \
		--env MEDIA_MCP_SOURCE_STAGING_ROOT="$(SOURCE_STAGING_CONTAINER)" \
		--volume "$(MODEL_CACHE):/models:ro" \
		$(4) \
		$(IMAGE) python -X faulthandler -m pytest $(1) \
		--tb=short -n $(CONTAINER_PYTEST_WORKERS) \
		-p no:cacheprovider -o faulthandler_timeout=$(if $(6),$(6),$(FAULTHANDLER_TIMEOUT))
endef

check-python-lock:
	$(UV) lock --check

export-python-manifests: check-python-lock
	$(UV) export --quiet --locked --no-default-groups --group dev \
		--no-emit-project --no-header \
		--format requirements.txt --output-file "$(PYTHON_MANIFEST)"
	$(UV) export --quiet --locked --no-default-groups --only-group build \
		--no-emit-project --no-header \
		--format requirements.txt --output-file "$(PYTHON_BUILD_MANIFEST)"

# One shell line, so `set -e`: without it the line's status is the last command's, and a failed export
# or a drifted deploy manifest passed whenever the build manifest still matched. Both diffs still print
# before the target fails, so one run shows all the drift there is.
check-python-manifests: check-python-lock
	@set -e; \
	temporary_deploy_manifest=$$(mktemp); \
	temporary_build_manifest=$$(mktemp); \
	trap 'rm -f "$$temporary_deploy_manifest" "$$temporary_build_manifest"' EXIT; \
	$(UV) export --quiet --locked --no-default-groups --group dev \
		--no-emit-project --no-header \
		--format requirements.txt --output-file "$$temporary_deploy_manifest"; \
	$(UV) export --quiet --locked --no-default-groups --only-group build \
		--no-emit-project --no-header \
		--format requirements.txt --output-file "$$temporary_build_manifest"; \
	status=0; \
	diff -u "$(PYTHON_MANIFEST)" "$$temporary_deploy_manifest" || status=1; \
	diff -u "$(PYTHON_BUILD_MANIFEST)" "$$temporary_build_manifest" || status=1; \
	exit $$status

check-python-dependencies: check-python-lock check-python-manifests

# Publishing a staged download, shared by both preparation targets so neither can do it differently.
#
# **Never delete the live wheelhouse first.** `rm -rf` walks a tree and can stop half way — `.wheels` is
# a mount point, or holds a file this user cannot unlink — which would leave the wheelhouse emptied with
# the good download still in staging, and every later run would then throw that download away and fail
# the same way, with no route out. Renaming it aside instead fails before anything is lost, and the two
# renames are within one directory, so neither can half-succeed. `-T` because `mv a b` puts `a` *inside*
# `b` when `b` survived an earlier interruption, which would leave the stale wheels in place next to a
# nested copy of the new ones. The stamp is written last inside staging, so a wheelhouse carrying one is
# a download that reached this line.
define publish_wheelhouse
	cat "$(PYTHON_MANIFEST)" "$(PYTHON_BUILD_MANIFEST)" | sha256sum \
		> "$(WHEELHOUSE_STAGING)/$(WHEELHOUSE_MANIFEST_DIGEST)"
	rm -rf "$(WHEELHOUSE_PREVIOUS)"
	test ! -e "$(WHEELHOUSE)" || mv -T "$(WHEELHOUSE)" "$(WHEELHOUSE_PREVIOUS)"
	mv -T "$(WHEELHOUSE_STAGING)" "$(WHEELHOUSE)"
	rm -rf "$(WHEELHOUSE_PREVIOUS)"
endef

prepare-python-wheels: check-python-dependencies
	rm -rf "$(WHEELHOUSE_STAGING)"
	mkdir -p "$(WHEELHOUSE_STAGING)"
	$(PYTHON) -m pip download --require-hashes $(WHEEL_RESOLUTION) \
		--dest "$(WHEELHOUSE_STAGING)" \
		--requirement "$(PYTHON_MANIFEST)" \
		--requirement "$(PYTHON_BUILD_MANIFEST)"
	$(publish_wheelhouse)

# The same wheelhouse, downloaded by a throwaway container instead of a host virtual environment, so
# that deploying needs no Python 3.12, no venv, and no `uv` on the host at all. The bytes are
# identical: same committed manifests, same hashes, same resolution flags, and the image build that
# consumes them is unchanged: the same committed manifests admit the same wheels.
#
# What it skips is `check-python-dependencies`, which needs `uv` to prove the committed manifests
# still agree with `uv.lock`. That is a check for changing dependencies, not for installing them —
# the manifests are committed and every entry is hash-pinned — so `prepare-python-wheels` remains the
# target to use when you have touched the lock.
#
# `--user` comes from the same daemon query the other containerised targets use, and `id -u` is the
# wrong answer: under rootless Docker that uid maps to an unrelated subuid which cannot write the
# bind-mounted wheelhouse at all. `acquisition/identity.py` is standard-library only, so a system
# `python3` of any version runs it — which is the whole point of this target.
prepare-python-wheels-container:
	@for path in "$(abspath $(WHEELHOUSE))" "$(abspath $(WHEELHOUSE_STAGING))" \
			"$(abspath $(WHEELHOUSE_PREVIOUS))" \
			"$(abspath $(PYTHON_MANIFEST))" "$(abspath $(PYTHON_BUILD_MANIFEST))"; do \
		case "$$path/" in "$(CURDIR)/"*) ;; \
		*) echo "prepare-python-wheels-container mounts $(CURDIR) at /w, so $$path must be" >&2; \
		   echo "inside it. Use prepare-python-wheels for a path anywhere else." >&2; exit 2 ;; \
		esac; \
	done
	@case "$(abspath $(WHEELHOUSE_STAGING))/" in "$(abspath $(WHEELHOUSE))/"*) \
		echo "WHEELHOUSE_STAGING is inside WHEELHOUSE, so publishing would delete the download it" >&2; \
		echo "just made. Give WHEELHOUSE a path with no trailing slash." >&2; exit 2 ;; esac
	rm -rf "$(WHEELHOUSE_STAGING)"
	mkdir -p "$(WHEELHOUSE_STAGING)"
	user="$$(python3 -m acquisition.identity)" || exit $$?; \
	docker run --rm --volume "$(CURDIR):/w" --workdir /w --user "$$user" \
		$(PROXY_ENV) python:3.12-slim \
		python -m pip download --require-hashes $(WHEEL_RESOLUTION) \
		--dest "$(CONTAINER_WHEELHOUSE_STAGING)" \
		--requirement "$(CONTAINER_MANIFEST)" \
		--requirement "$(CONTAINER_BUILD_MANIFEST)"
	$(publish_wheelhouse)

package: check-python-dependencies
	rm -rf "$(PACKAGE_BUILD_VENV)" "$(DIST)"
	$(PYTHON) -m venv "$(PACKAGE_BUILD_VENV)"
	PIP_NO_INDEX=1 "$(PACKAGE_BUILD_VENV)/bin/python" -m pip install \
		--no-index --find-links="$(WHEELHOUSE)" --require-hashes --no-deps \
		--requirement "$(PYTHON_BUILD_MANIFEST)"
	PIP_NO_INDEX=1 "$(PACKAGE_BUILD_VENV)/bin/python" -m pip wheel \
		--no-index --find-links="$(WHEELHOUSE)" --no-deps --no-build-isolation \
		--wheel-dir "$(DIST)" .

# One shell line, so `set -e`, or a failed manifest install would pass whenever the later steps did.
test-python-package: package
	@set -e; \
	temporary_directory=$$(mktemp -d); \
	trap 'rm -rf "$$temporary_directory"' EXIT; \
	$(PYTHON) -m venv "$$temporary_directory/venv"; \
	PIP_NO_INDEX=1 "$$temporary_directory/venv/bin/python" -m pip install \
		--no-index --find-links="$(WHEELHOUSE)" --require-hashes --no-deps \
		--requirement "$(PYTHON_MANIFEST)"; \
	PIP_NO_INDEX=1 "$$temporary_directory/venv/bin/python" -m pip install \
		--no-index --no-deps "$(DIST)"/*.whl; \
	"$$temporary_directory/venv/bin/python" -c \
		'import media_mcp; print(media_mcp.__file__)'

# Acquire the default bundle, or `MODELS=<id|bundle>[,...]` to name profiles or bundles from
# `models/recipes/`. The only network-enabled step here. Export work happens in a container started by
# `acquisition/`, under BUILD_ROOT — deliberately outside MODEL_CACHE, which is mounted read-only into
# every containerised test run and carries a published-mode policy that a build tree would break.
# A profile with no committed document, or one whose export diverges, leaves a proposal under
# `$(BUILD_ROOT)/proposals/` and installs nothing; promoting it is a human's commit.
#
# It needs no RUN_AS: `acquisition/identity.py` asks the daemon which mode it is in and picks the
# `--user` value that makes the export write as you. See the RUN_AS comment above for why the two
# modes need opposite values, and set it only where detection cannot reach.
prepare-models:
	$(PYTHON) scripts/prepare_models.py --output-root "$(MODEL_CACHE)" \
		--build-root "$(BUILD_ROOT)" $(if $(MODELS),--models "$(MODELS)",)

# Offline, and there is no fallback: a missing approved file is an error rather than a download.
#
# MODELS is deliberately refused rather than forwarded or ignored. Verification is total by design —
# it is the last host step before the containerised suites, so a profile one of them requires has to
# fail here whether or not it was named — and a scoped request therefore cannot be answered. Ignoring
# it is what let an operator who named one profile be refused over a different one.
verify-models:
	@test -z "$(MODELS)" || { \
		echo "verify-models covers every committed profile and cannot be scoped;" >&2; \
		echo "MODELS= is honoured by prepare-models only" >&2; exit 2; }
	$(PYTHON) scripts/prepare_models.py --output-root "$(MODEL_CACHE)" --verify-only

# Write an operator profile document for a model the operator put in MODEL_CACHE themselves, so a
# deployment can swap a tool's model with no commit and no image rebuild. Offline: sizes and hashes are
# measured on the host and the network describes itself in the pinned image with `--network none`.
#   make describe-model MODEL_DIRECTORY=<cache-relative dir> MODEL_NAME=<name> MODEL_ROLE=<role> \
#        OPERATOR_PROFILE_ROOT=<dir> [DESCRIBE_OPTIONS="--threshold 0.4 --license Apache-2.0 ..."]
# OPERATOR_PROFILE_ROOT defaults to $MEDIA_MCP_OPERATOR_PROFILE_ROOT. `verify-models` never covers an
# operator profile: its check is the server's per-call size and hash.
describe-model:
	$(PYTHON) scripts/describe_model.py --cache-root "$(MODEL_CACHE)" \
		--directory "$(MODEL_DIRECTORY)" --name "$(MODEL_NAME)" --role "$(MODEL_ROLE)" \
		$(if $(OPERATOR_PROFILE_ROOT),--output-root "$(OPERATOR_PROFILE_ROOT)",) $(DESCRIBE_OPTIONS)

# The recipe lives in `deploy/` with the rest of the deployment, and the build context stays this
# directory — so `.dockerignore` stays at this context root, not beside the recipe, and it is what keeps
# the model cache out of the upload.
image: prepare-python-wheels
	docker build --network none --file deploy/Dockerfile --tag $(IMAGE) .

test-python-image: image
	docker run --rm --network none --read-only --tmpfs /tmp:rw,size=64m \
		$(IMAGE) python scripts/audit_python_environment.py \
		--requirements requirements-deploy.txt

# Everything another team needs beside the image: the run script, the advertised tool schemas read from
# a live server, the two reference documents with their outbound links flattened, the sealed contract
# schemas, and the licences. Pass IMAGE_REF as the reference a consumer
# pulls — pin it by digest — and SAVE_IMAGE=1 to add a gzipped `docker save` tarball for a consumer with
# no registry access. No `docs/` tree and no model bytes travel in it.
release-kit:
	@test -n "$(IMAGE_REF)" || { \
		echo "set IMAGE_REF=<registry>/<repository>@sha256:<digest> or :<tag>" >&2; exit 2; }
	$(PYTHON) scripts/build_release_kit.py --image "$(IMAGE_REF)" \
		$(if $(SAVE_IMAGE),--save-image,)

probe-inference:
	$(PYTHON) scripts/probe_inference_endpoint.py $(ARGS)

export-schemas:
	$(PYTHON) scripts/export_schemas.py

lint-python:
	$(PYTHON) -m ruff check src acquisition examples publication scripts tests

test-one:
	$(PYTHON) -m pytest $(TEST) --tb=short --maxfail=1

# The host-side layers run in parallel under pytest-xdist; `-n auto` alone would start one worker per
# core, and past ~16 the worker start-up costs more than it saves. `PYTEST_WORKERS=0` runs serially.
PYTEST_WORKERS ?= auto --maxprocesses=16

check-fast: check-python-dependencies
	$(PYTHON) -m pytest tests/unit tests/contract tests/protocol tests/fuzz --fuzz-seconds 0 --tb=short -m "not integration" -n $(PYTEST_WORKERS)

# The fuzz harnesses (tests/fuzz, ../fuzzing/README.md), each fuzzing for FUZZ_SECONDS; check-fast only replays
# their seeds. Reports go to ../../.tools/fuzz/media-processing/.
FUZZ_SECONDS ?= 60
test-fuzz:
	$(PYTHON) -m pytest tests/fuzz --fuzz-seconds $(FUZZ_SECONDS) -n $(PYTEST_WORKERS)

# Every commit after SIGN_OFF_BASE carries its author's Signed-off-by, and the gate passes its own tests.
SIGN_OFF_BASE ?= origin/main
check-sign-off:
	bash ../../.github/scripts/test-check-sign-off.sh
	bash ../../.github/scripts/check-sign-off.sh "$(SIGN_OFF_BASE)" HEAD

# What a pull request must pass before it is opened: GitHub-hosted runners cannot reach this
# repository (the organization's IP allow list), so these run on a contributor's machine. The
# integration and fault layers are separate (`make test-integration`, `make test-fault`).
check-all: lint-python check-fast test-python-package image check-sign-off

# The HTTP transport, in the pinned image. Run `make image` first; this target deliberately does not
# depend on it, because an operator restarts the server far more often than the image changes and
# `image` rebuilds the wheel cache from the network.
#
# Two differences from every other containerised target here: the network cannot be `none`, because
# the point is to accept HTTP, and the workspace is writable, because the artifact-producing tools
# publish into it. The port is published on loopback only. Binding `0.0.0.0` inside the container is
# what the published port requires, and the server's own allowed-host list is the DNS-rebinding
# defense — its default covers `127.0.0.1:$(HTTP_PORT)` and `localhost:$(HTTP_PORT)`, so a client that
# dials any other name must be declared with MEDIA_MCP_HTTP_ALLOWED_HOSTS or it is answered 421.
#
# The `--user` value comes from the same decision the model export uses, so an operator sets nothing:
# see the RUN_AS comment for why the two daemon modes need opposite values. The staging tmpfs takes its
# owner from that same value rather than from the image's uid, because it is mode 0700 and the process
# that stages a source into it is the one this flag names.
#
# One container shape, two composition roots: $(1) the module to run, $(2) the container name,
# $(3) the published port, $(4) extra `docker run` arguments. Defined once because the only difference
# that matters is which root — and therefore which tools are advertised — and two copies of twenty
# lines would bury it and then drift.
#
# INFERENCE_ENV carries the hosted-model configuration in, so `caption_image` and `transcribe_audio` are
# reachable over this transport at all: a container sees only what it is given, so exporting these in the
# invoking shell did nothing until they were named here. Each is forwarded **by name and never by value**,
# which is what keeps `MEDIA_MCP_INFERENCE_API_KEY` out of this command line, the process list, and
# `docker inspect`; `make` exports its own environment to the recipe's shell, so `docker` reads the value
# from there. A variable the operator did not set is not passed at all rather than passed empty, because
# the server pairs the base URL with the vision model and refuses to start on half of a pair — an empty
# string is that half, so forwarding one unconditionally would turn "I configured no endpoint" into a
# startup failure.
define serve_http_container
	@test -n "$(WORKSPACE)" || { \
		echo "set WORKSPACE=<directory containing inputs/>" >&2; exit 2; }
	@test -d "$(WORKSPACE)/inputs" || { \
		echo "$(WORKSPACE)/inputs must exist and hold the source videos" >&2; exit 2; }
	@docker rm --force "$(2)" >/dev/null 2>&1 || true; \
	trap 'docker rm --force "$(2)" >/dev/null 2>&1 || true' EXIT INT TERM; \
	user="$$($(PYTHON) -m acquisition.identity)" || exit $$?; \
	docker run --rm --name "$(2)" \
		--user "$$user" \
		--publish 127.0.0.1:$(3):$(3) \
		--read-only --tmpfs /tmp:rw,size=256m \
		--tmpfs "$(SOURCE_STAGING_CONTAINER):rw,size=$(SOURCE_STAGING_SIZE),mode=0700,uid=$${user%%:*},gid=$${user##*:}" \
		--env MEDIA_MCP_SOURCE_STAGING_ROOT="$(SOURCE_STAGING_CONTAINER)" \
		--env MEDIA_MCP_WORKSPACE_ROOT=/workspace \
		--volume "$(MODEL_CACHE):/models:ro" \
		--env MEDIA_MCP_MODEL_CACHE_ROOT=/models \
		--env MEDIA_MCP_TRANSPORT=http \
		--env MEDIA_MCP_HTTP_HOST=0.0.0.0 \
		--env MEDIA_MCP_HTTP_PORT=$(3) \
		$(if $(ALLOWED_HOSTS),--env MEDIA_MCP_HTTP_ALLOWED_HOSTS="$(ALLOWED_HOSTS)",) \
		$(INFERENCE_ENV) \
		$(PROXY_ENV) \
		--volume "$(WORKSPACE):/workspace:rw" \
		$(4) \
		$(IMAGE) python -m $(1)
endef

serve-http:
	$(call serve_http_container,media_mcp,$(HTTP_CONTAINER),$(HTTP_PORT))

# The example composition root, which is the way to reach `detect_video_events` from this repository:
# it installs `example-cooccurrence` over `coco-detection-v1`,
# the committed detection profile `prepare-models` already puts in the cache. No internally admitted asset
# is involved, so this target works from a fresh clone with nothing internal mounted.
#
# `examples/` is bind-mounted rather than copied: the image must not carry it, and a read-only `--volume` at `docker run` time is not the image. `MEDIA_MCP_EXAMPLE_LABELS` chooses the two
# COCO classes to look for and defaults to `person,bicycle`; a class the model never emits is refused at
# startup rather than reported as a video in which nothing happened.
#
# Its own container name and port, so both roots can be up at once.
serve-example-http:
	$(call serve_http_container,examples.cooccurrence,$(EXAMPLE_HTTP_CONTAINER),$(EXAMPLE_HTTP_PORT),--volume "$(CURDIR)/examples:/app/examples:ro" $(if $(LABELS),--env MEDIA_MCP_EXAMPLE_LABELS="$(LABELS)",))

# Gather the frames a run published into one flat directory.
#
# This is a convenience rather than the only way to see a frame: the store publishes 0644 files inside
# 0755 directories, so a published frame opens from the host even when a rootless container's subuid
# owns it. What the copy still buys is one directory holding a run's frames, without touching the
# published artifacts.
export-frames:
	@test -n "$(WORKSPACE)" || { \
		echo "set WORKSPACE=<the workspace a run used>" >&2; exit 2; }
	docker run --rm --network none \
		--volume "$(WORKSPACE):/workspace:rw" \
		--entrypoint sh $(IMAGE) -c 'set -e; \
			mkdir -p /workspace/exported; \
			cp /workspace/artifacts/frames/*.jpg /workspace/exported/; \
			chmod 0755 /workspace/exported; \
			chmod 0644 /workspace/exported/*.jpg; \
			ls -l /workspace/exported'

test-protocol:
	$(PYTHON) -m pytest tests/protocol --tb=short

# Start the pinned image and prove every committed recipe's argv resolves and its interpreter can import
# what it needs. Host-side and offline: it starts containers itself, so it cannot run inside the
# containerised suites, and `check-fast` deselects the integration marker. Wired as a prerequisite of
# `test-integration` rather than left optional, because a recipe whose argv was only ever *read* is how a
# default bundle shipped unrunnable once already.
check-recipes:
	$(PYTHON) -m pytest tests/unit/test_model_acquisition.py -m integration --tb=short

# `examples/` is bind-mounted for the one integration node that needs it: the example analysis profile
# is the only analysis profile a real-media test can install from committed profiles alone, and it
# is the only coverage of a profile whose network carries its own post-processing. The image must not
# carry the package — a read-only `--volume` at `docker run` time is not the image, which is the same
# distinction `serve-example-http` relies on.
test-integration: verify-models check-recipes image
	$(call run_containerised_pytest,tests/integration tests/fault,$(INTEGRATION_CONTAINER),$(INTEGRATION_TIMEOUT),--volume "$(CURDIR)/examples:/app/examples:ro")

test-fault: verify-models image
	$(call run_containerised_pytest,tests/fault,$(FAULT_CONTAINER),$(FAULT_TIMEOUT))
