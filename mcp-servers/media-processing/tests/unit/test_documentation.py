# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Checks on the documentation this server ships: the README, `docs/using/`, and the READMEs of the
chart and the test media.

Links and anchors resolve, a link label never carries another document's title, every guide is
reachable from the README and opens with valid frontmatter that says when to read it, every documented
`make` target and test node exists, the failure-code registry agrees with the codes `src/` constructs,
no document has trailing whitespace, and the third-party notices name no host path. Whether the
generated tool reference in `docs/using/tool-api.md` matches the server is checked by
`tests/contract/test_generated_tool_reference.py`.
"""

import ast
import re
import subprocess
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlparse

import yaml
from markdown_it import MarkdownIt

ROOT = Path(__file__).parents[2]
MARKDOWN = MarkdownIt("commonmark")
REQUIRED_DOCUMENTS = (
    ROOT / "README.md",
    ROOT / "docs" / "using" / "setup.md",
    ROOT / "docs" / "using" / "first-tool-call.md",
    ROOT / "docs" / "using" / "glossary.md",
    ROOT / "docs" / "using" / "error-codes.md",
    ROOT / "docs" / "using" / "tool-api.md",
    ROOT / "docs" / "using" / "contract-semantics.md",
    ROOT / "docs" / "using" / "transport.md",
    ROOT / "docs" / "using" / "model-profiles.md",
)

ERROR_CODES = ROOT / "docs" / "using" / "error-codes.md"
SRC = ROOT / "src"
README = ROOT / "README.md"
TEST_NODE = re.compile(r"(tests/[A-Za-z0-9_/]+\.py)::([A-Za-z0-9_]+)")
CODE_SPAN = re.compile(r"`([^`\n]+)`")
FENCED_BLOCK = re.compile(r"```[a-z]*\n(.*?)```", re.DOTALL)
MAKE_INVOCATION = re.compile(r"\bmake\s+([a-z][a-z0-9-]*)")
#: A path-shaped token in plain text, read one word at a time.
CITED_TOKEN = re.compile(r"[A-Za-z0-9_./-]+")
#: A `name: value` field of a document's leading `---` block. The name may not contain a colon, so a
#: value that does — `owns: the rules every tool call obeys: sources and artifacts` — parses as one
#: field rather than two.
HEADER_FIELD = re.compile(r"^([a-z][a-z0-9 -]*):\s*(.*)$")
#: The field that says when to open a document, as opposed to what it contains.
READ_TRIGGER = "read this when"
CODE_SHAPED = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
REGISTRY_HEADING = "## Registry"
# Code-shaped string literals in `src/` that are not failure codes, each with the reason it is not
# one. The exemptions are enumerated rather than pattern-matched: a looser rule here would let an
# invented code through under cover of a false positive, which is the one failure this check
# exists to catch. `MODEL_POLICY_DENIED` deliberately has no entry — it arrives on the wire *and*
# is a registered code of this server, so it passes by being registered.
NON_FAILURE_CODE_LITERALS: dict[str, str] = {
    "NULL": "GStreamer state a pipeline must reach, and the `pipeline_final_state` literal",
    "PLAYING": "GStreamer state reported to a lifecycle observer",
    "S16LE": "raw audio sample format in the `extract_audio` contract",
    "WEBVTT": "the header line every WebVTT subtitle document starts with",
    "O_NOFOLLOW": "`os.open` flag used while admitting an asset",
    "GET": "the HTTP method the `/health` route accepts, passed to the SDK's route decorator",
    "CPU": "the inference device a profile pins, set as a `gvadetect` property",
    "MEDIA_MCP_SOURCE_STAGING_ROOT": "environment variable naming the source-staging root",
    # The server's configuration boundary names its own environment variables; none is a failure
    # code, and the shared `MEDIA_MCP_` prefix is what makes them look like one.
    "MEDIA_MCP_WORKSPACE_ROOT": "environment variable naming the served workspace root",
    "MEDIA_MCP_PRINCIPAL_ID": "environment variable naming the configured principal",
    "MEDIA_MCP_TENANT_ID": "environment variable naming the configured tenant",
    "MEDIA_MCP_MAX_SOURCE_BYTES": "environment variable overriding the source ceiling",
    "MEDIA_MCP_MEDIA_CAPACITY": "environment variable sizing the shared media capacity gate",
    "MEDIA_MCP_CAPTION_CONCURRENCY": "environment variable bounding caption_image calls in flight per batch",
    "MEDIA_MCP_INFERENCE_THREADS": "environment variable naming per-role inference thread counts",
    "MEDIA_MCP_TRACKING_FEATURE_INTERVAL": (
        "environment variable setting how often track_objects measures colour and re-detects corners"
    ),
    "MEDIA_MCP_IDEMPOTENCY_RETENTION_SECONDS": "environment variable bounding idempotency replay time",
    "MEDIA_MCP_IDEMPOTENCY_MAX_RECORDS": "environment variable bounding retained idempotency records",
    "MEDIA_MCP_MODEL_CACHE_ROOT": "environment variable naming the verified model cache",
    "MEDIA_MCP_OPERATOR_PROFILE_ROOT": "environment variable naming the operator profile root",
    "YOLO": "the `model_info/model_type` value an Ultralytics network declares, which needs a sidecar",
    "MEDIA_MCP_INFERENCE_BASE_URL": "environment variable naming the inference gateway root",
    "MEDIA_MCP_INFERENCE_API_KEY": "environment variable naming the inference credential",
    "MEDIA_MCP_INFERENCE_VISION_MODEL": "environment variable naming the vision model",
    "MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL": "environment variable naming the speech model",
    "MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILE": (
        "environment variable naming the speech capability alias a transcript's lineage reports"
    ),
    "MEDIA_MCP_INFERENCE_VISION_PROFILES": "environment variable listing the vision models a caller may choose",
    "MEDIA_MCP_INFERENCE_WARMUP": "environment variable switching on the hosted models' startup measurement",
    "MEDIA_MCP_DEADLINE_FACTOR": "environment variable setting how many times the predicted time a deadline allows",
    "MEDIA_MCP_DEADLINE_SLACK_SECONDS": "environment variable setting the seconds a deadline adds",
    "MEDIA_MCP_DEADLINE_FLOOR_SECONDS": "environment variable setting the shortest computed deadline",
    "MEDIA_MCP_DEADLINE_CEILING_SECONDS": "environment variable setting the longest computed deadline",
    "MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES": "environment variable listing the speech models a caller may choose",
    "MEDIA_MCP_INFERENCE_TIMEOUT_SECONDS": "environment variable bounding one inference request",
    "MEDIA_MCP_TRANSPORT": "environment variable selecting the transport to serve",
    "MEDIA_MCP_HTTP_HOST": "environment variable naming the HTTP bind address",
    "MEDIA_MCP_HTTP_PORT": "environment variable naming the HTTP port",
    "MEDIA_MCP_HTTP_ALLOWED_HOSTS": "environment variable listing the Host names answered",
    "MEDIA_MCP_HTTP_ALLOWED_ORIGINS": "environment variable listing the browser origins answered",
    "POST": "the HTTP method the transport inspects, in the guard's own scope check",
}


@cache
def shared_root() -> Path:
    """The root of the repository, which is what "inside the repository" means for a path.

    This server is one subtree of a monorepo, and `contracts/media-mcp/` — the schema documents
    `publication/registry.py` writes — sits beside it at that root rather than inside it, because a
    published contract is read by components that never import the server generating it. So a link that
    leaves this directory can still be a link into the repository, and resolving against this server's
    own root would call the one place our published interface lives an escape.
    """
    completed = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=ROOT,
        capture_output=True,
        check=True,
        text=True,
    )
    root = Path(completed.stdout.strip())
    assert ROOT.is_relative_to(root), f"{ROOT} is not inside the repository at {root}"
    return root


def markdown_files() -> list[Path]:
    """Every Markdown document this server ships: its README, the guides, and the two READMEs that
    describe the chart and the test media."""
    files = [ROOT / "README.md", ROOT / "chart" / "README.md", ROOT / "tests" / "media" / "README.md"]
    files.extend((ROOT / "docs").rglob("*.md"))
    return sorted(path for path in files if path.is_file())


def local_links(path: Path) -> list[str]:
    links: list[str] = []
    for token in MARKDOWN.parse(path.read_text(encoding="utf-8")):
        if token.type != "inline" or token.children is None:
            continue
        for child in token.children:
            if child.type == "link_open":
                links.append(str(child.attrGet("href") or ""))
    return links


def document_links(path: Path) -> list[tuple[str, str]]:
    """Every link in `path` as `(label, target)`, with the label's own formatting dropped.

    `local_links` reads only the target, which is all the resolution checks need. A label is a
    claim of its own, and reading one means walking the tokens between a link's open and close.
    """
    links: list[tuple[str, str]] = []
    for token in MARKDOWN.parse(path.read_text(encoding="utf-8")):
        if token.type != "inline" or token.children is None:
            continue
        target: str | None = None
        label: list[str] = []
        for child in token.children:
            if child.type == "link_open":
                target = str(child.attrGet("href") or "")
                label = []
            elif target is None:
                continue
            elif child.type == "link_close":
                links.append(("".join(label), target))
                target = None
            else:
                label.append(child.content)
    return links


def document_titles() -> dict[str, set[Path]]:
    """Each `# ` title under `docs/`, mapped to the documents carrying it."""
    titles: dict[str, set[Path]] = {}
    for path in sorted((ROOT / "docs").rglob("*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                titles.setdefault(line[2:].strip(), set()).add(path.resolve())
                break
    return titles


def test_required_documents_exist() -> None:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED_DOCUMENTS if not path.is_file()]
    assert not missing, "Missing required documentation: " + ", ".join(missing)


def test_local_markdown_links_resolve() -> None:
    errors: list[str] = []
    for path in markdown_files():
        for target in local_links(path):
            parsed = urlparse(target)
            if parsed.scheme or target.startswith("#"):
                continue
            relative = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not relative:
                continue
            resolved = (path.parent / relative).resolve()
            try:
                resolved.relative_to(shared_root())
            except ValueError:
                errors.append(f"{path.relative_to(ROOT)} links outside the repository: {target}")
                continue
            if not resolved.exists():
                errors.append(f"{path.relative_to(ROOT)} links to missing {target}")

    assert not errors, "\n" + "\n".join(errors)


def heading_slugs(path: Path) -> set[str]:
    """Approximate GitHub's anchor slugs: drop formatting and punctuation, hyphenate spaces."""
    slugs: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            continue
        # GitHub strips formatting and punctuation but keeps word characters and hyphens,
        # so `tool_call` in a heading anchors as tool_call, not toolcall.
        text = re.sub(r"[`*]", "", line.lstrip("#").strip())
        slugs.add(re.sub(r"[^a-z0-9\s_-]", "", text.lower()).strip().replace(" ", "-"))
    return slugs


def test_markdown_anchors_resolve() -> None:
    """A ranked index is only useful if its links land; same-file anchors break silently."""
    errors: list[str] = []
    for path in markdown_files():
        for target in local_links(path):
            parsed = urlparse(target)
            if parsed.scheme or "#" not in target:
                continue
            relative, anchor = target.split("#", 1)
            if not anchor:
                continue
            resolved = path if not relative else (path.parent / unquote(relative)).resolve()
            if not resolved.is_file() or resolved.suffix != ".md":
                continue
            if anchor not in heading_slugs(resolved):
                errors.append(f"{path.relative_to(ROOT)} links to missing anchor {target}")

    assert not errors, "\n" + "\n".join(errors)


def test_no_link_label_names_a_different_document() -> None:
    """A label that is another document's exact title sends a reader where the link did not promise.

    The audience split repointed every link *target* and no link *label*, which is how a label
    reading `Finite-Video PoC and Basketball Demo Profile` came to point at the caller contract.
    This catches that class and no other: the label is some document's exact `# ` title and the
    target is a different document, so a reader has no way to notice the substitution. It needs no
    allowlist, and it cannot fire on a label that names a section or paraphrases a title.

    **Two classes are deliberately uncovered, and the sweep that fixed them was manual.** A label
    that paraphrases a title — `[PoC profile]` for `Tool Contract Semantics` — and a label naming a
    document that no longer exists at all — `[MCP Protocol Model]`, after `transport.md` replaced it
    — are both invisible here. Catching either means guessing which words in a label are meant as a
    title, and a gate that fires on correct prose is worse than no gate.
    """
    titles = document_titles()
    assert titles, "no document titles were parsed; every document lost its `# ` heading"

    errors: list[str] = []
    for path in markdown_files():
        for label, target in document_links(path):
            parsed = urlparse(target)
            if parsed.scheme or target.startswith("#"):
                continue
            relative = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not relative:
                continue
            named = titles.get(label.strip())
            if named and (path.parent / relative).resolve() not in named:
                titled = ", ".join(sorted(str(one.relative_to(ROOT)) for one in named))
                errors.append(
                    f"{path.relative_to(ROOT)} labels a link [{label}], which is the title of"
                    f" {titled}, but points at {target} — label it for what the target is"
                )

    assert not errors, "\n" + "\n".join(errors)


def test_docs_are_reachable_from_the_readme() -> None:
    """`README.md` is the front door and the only map, so every guide must be reachable from it.

    A document no chain of links from the README reaches is a document nobody arrives at.
    """
    docs_root = ROOT / "docs"
    pending = [README]
    reachable: set[Path] = set()

    while pending:
        path = pending.pop()
        if path in reachable:
            continue
        reachable.add(path)
        for target in local_links(path):
            parsed = urlparse(target)
            if parsed.scheme or target.startswith("#"):
                continue
            relative = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not relative:
                continue
            resolved = (path.parent / relative).resolve()
            if resolved.is_file() and resolved.suffix == ".md":
                try:
                    resolved.relative_to(docs_root)
                except ValueError:
                    continue
                pending.append(resolved)

    unreachable = sorted(
        str(path.relative_to(ROOT)) for path in docs_root.rglob("*.md") if path.is_file() and path not in reachable
    )
    assert not unreachable, "Documentation not reachable from README.md: " + (", ".join(unreachable))


def header_fields(path: Path) -> list[tuple[str, str]]:
    """The `name: value` fields of a document's leading `---` block, in the order they appear.

    Empty for a file with no leading block. A line inside the block that is not a field — a wrapped
    continuation of the one above it — is skipped rather than counted, so wrapping a long value
    cannot change which field the block declares first.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return []
    fields: list[tuple[str, str]] = []
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if match := HEADER_FIELD.match(line):
            fields.append((match.group(1), match.group(2).strip()))
    return fields


def test_every_document_header_block_is_valid_yaml() -> None:
    """A leading `---` block is YAML frontmatter to every renderer, whatever we mean it to be.

    VS Code and GitHub both parse it and render it as metadata instead of body text, so a block that
    is not valid YAML is shown as broken prose at the very top of the page a reader just opened. The
    failure mode is quiet on our side and loud on theirs: `owns: vocabulary: what a term means` reads
    fine in an editor and is a nested-mapping error to a parser, and three documents shipped that way
    because everything here read these blocks with a regex that cannot tell the difference.

    A value needing a colon is legal — quote it — which is exactly what a regex could not express and
    a parser can.
    """
    errors: list[str] = []
    for path in sorted((ROOT / "docs").rglob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        location = path.relative_to(ROOT)
        if not lines or lines[0].strip() != "---":
            errors.append(f"{location} has no frontmatter block")
            continue
        if "---" not in [line.strip() for line in lines[1:]]:
            errors.append(f"{location} has an unclosed frontmatter block")
            continue
        end = [line.strip() for line in lines[1:]].index("---") + 1
        try:
            parsed = yaml.safe_load("\n".join(lines[1:end]))
        except yaml.YAMLError as error:
            reason = str(error).splitlines()[0]
            errors.append(
                f"{location} frontmatter is not valid YAML ({reason}) — a bare `: ` inside a value"
                " opens a nested mapping, so reword it or quote the whole value"
            )
            continue
        if not isinstance(parsed, dict):
            errors.append(f"{location} frontmatter parses to {type(parsed).__name__}, not a mapping")
            continue
        for field, value in parsed.items():
            if not isinstance(value, str):
                errors.append(
                    f"{location} field `{field}` parses as {type(value).__name__} ({value!r}) rather"
                    " than text — quote it, so a renderer shows what you wrote"
                )

    assert not errors, "\n" + "\n".join(errors)


def test_every_document_says_when_to_read_it() -> None:
    """A header block says what a document *contains*; only this field says when to open it.

    `owns:` and `defers to:` are the one-fact-one-home boundary. Neither answers the question a reader
    arriving at a document directly, or grepping into it, actually has. `read this when:` is that
    answer at the point of arrival, and it comes **first** so the block orients before it states
    ownership.

    Presence, non-emptiness, and position are the whole mechanical claim. Whether a trigger is a
    *good* one — a task, symptom, or decision rather than a restatement of `owns:` — is a review
    question, and a check that tried to judge prose would fire on correct lines.
    """
    documents = sorted((ROOT / "docs").rglob("*.md"))
    assert documents, "no documents under docs/ were found; this check has stopped meaning anything"

    errors: list[str] = []
    for path in documents:
        fields = header_fields(path)
        declared = [name for name, _ in fields]
        location = path.relative_to(ROOT)
        if READ_TRIGGER not in declared:
            errors.append(
                f"{location} has no `{READ_TRIGGER}:` line in its leading `---` block — add one as"
                " the first field, naming the task, symptom, or decision that brings a reader here"
            )
            continue
        if declared[0] != READ_TRIGGER:
            errors.append(
                f"{location} declares `{declared[0]}:` before `{READ_TRIGGER}:` — move the"
                f" `{READ_TRIGGER}:` line to the top of the block, so it orients a reader before it"
                " states ownership"
            )
        if not next(value for name, value in fields if name == READ_TRIGGER):
            errors.append(
                f"{location} has an empty `{READ_TRIGGER}:` line — state the trigger for opening it,"
                " which is not the same as a summary of what it holds"
            )

    assert not errors, "\n" + "\n".join(errors)


def makefile_targets() -> set[str]:
    return {
        line.split(":", 1)[0]
        for line in (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
        if re.match(r"^[a-zA-Z0-9_-]+:", line)
    }


def code_fragments(text: str) -> list[str]:
    """Only commands written as code count; prose such as "make the call" does not."""
    return FENCED_BLOCK.findall(text) + CODE_SPAN.findall(text)


def test_documented_make_targets_exist() -> None:
    """A documented command that the Makefile does not define sends a reader to a dead end."""
    targets = makefile_targets()
    errors: list[str] = []
    for path in markdown_files():
        for fragment in code_fragments(path.read_text(encoding="utf-8")):
            for target in MAKE_INVOCATION.findall(fragment):
                if target not in targets:
                    errors.append(f"{path.relative_to(ROOT)} cites missing `make {target}`")

    assert not errors, "\n" + "\n".join(sorted(set(errors)))


def node_resolves(module: str, function: str) -> bool:
    path = ROOT / module
    if not path.is_file():
        return False
    return re.search(rf"def {re.escape(function)}\b", path.read_text(encoding="utf-8")) is not None


def test_documented_test_nodes_match_their_status() -> None:
    """Documentation may specify a test that does not exist yet, but must say so.

    A line carrying `planned` beside a node asserts the node is absent; any other line citing a
    node asserts it is present. Both directions matter: the first catches a stale `planned` row
    left behind after the test landed, the second catches a rename or an overclaim.
    """
    errors: list[str] = []
    for path in markdown_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            matches = TEST_NODE.findall(line)
            if not matches:
                continue
            planned = "`planned`" in line
            for module, function in matches:
                resolved = node_resolves(module, function)
                location = f"{path.relative_to(ROOT)}:{number}"
                if planned and resolved:
                    errors.append(f"{location} marks {module}::{function} planned, but it exists")
                elif not planned and not resolved:
                    errors.append(
                        f"{location} cites {module}::{function}, which does not exist"
                        " — mark the row `planned` or fix the reference"
                    )

    assert not errors, "\n" + "\n".join(errors)


def registered_failure_codes() -> set[str]:
    """Only a row of the registry table registers a code; prose that mentions one does not.

    The document names unregistered codes on purpose — the inbound wire vocabulary this server translates
    — so scanning the whole file would register exactly the codes it says are not ours.
    """
    codes: set[str] = set()
    in_registry = False
    for line in ERROR_CODES.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            in_registry = line.strip() == REGISTRY_HEADING
            continue
        if not in_registry or not line.startswith("|"):
            continue
        cells = line.strip().strip("|").split("|")
        codes.update(span for span in CODE_SPAN.findall(cells[-1]) if CODE_SHAPED.match(span))
    return codes


def string_literals(roots: Iterable[Path]) -> dict[str, list[str]]:
    """Every string literal under `roots`, mapped to where it is written.

    Parsed with `ast` rather than by regex so a name mentioned in a comment or a docstring cannot
    pass for a constructed value, while one spelled inside a `Literal[...]` still counts.
    """
    found: dict[str, list[str]] = {}
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            location = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    found.setdefault(node.value, []).append(f"{location}:{node.lineno}")
    return found


def code_shaped_literals(roots: Iterable[Path]) -> dict[str, list[str]]:
    """The code-shaped subset of `string_literals`, mapped to where each is written."""
    return {literal: locations for literal, locations in string_literals(roots).items() if CODE_SHAPED.match(literal)}


def unregistered_code_literals(literals: dict[str, list[str]], registered: set[str]) -> dict[str, list[str]]:
    """The decision itself, kept pure so it can be exercised on a synthetic set of literals."""
    return {
        code: locations
        for code, locations in sorted(literals.items())
        if code not in registered and code not in NON_FAILURE_CODE_LITERALS
    }


def test_every_failure_code_constructed_in_src_is_registered() -> None:
    """Codes are plain strings at the construct site, so the registry table is the only thing
    standing between the repository and an invented failure vocabulary. Nothing in the runtime
    constrains them, which is what makes this check the table's enforcement.
    """
    registered = registered_failure_codes()
    assert registered, "no registry rows were parsed; the table format changed"

    unregistered = unregistered_code_literals(code_shaped_literals([SRC]), registered)
    assert not unregistered, (
        "code-shaped literals in src/ that no registry row admits — add the row in the same"
        " change, or name the literal in NON_FAILURE_CODE_LITERALS with the reason it is not a"
        " failure code: " + "; ".join(f"{code} ({', '.join(locations)})" for code, locations in unregistered.items())
    )


def test_every_registered_code_is_constructed_in_src() -> None:
    """The registry's own rule is to add the row in the same change as the code that raises it,
    so a row with no construct site is a stale row or a rename that left the table behind.
    """
    literals = code_shaped_literals([SRC])
    assert literals, "no string literals were parsed; the source tree moved"

    unraised = sorted(registered_failure_codes() - set(literals))
    assert not unraised, "registered in error-codes.md but constructed nowhere in src/: " + ", ".join(unraised)


def test_the_non_failure_code_allowlist_stays_honest() -> None:
    """An allowlist rots in two ways, and each would silently disable the check above.

    An entry that shadows a registered code exempts a real code from the registry; an entry whose
    literal no longer exists exempts whatever future code reuses that spelling.
    """
    registered = registered_failure_codes()
    shadowed = sorted(set(NON_FAILURE_CODE_LITERALS) & registered)
    assert not shadowed, "allowlisted as not-a-failure-code while registered as one: " + ", ".join(shadowed)

    stale = sorted(set(NON_FAILURE_CODE_LITERALS) - set(code_shaped_literals([SRC])))
    assert not stale, "allowlist entries whose literal is gone from src/ — delete the entry: " + ", ".join(stale)


def test_markdown_has_no_trailing_whitespace() -> None:
    errors: list[str] = []
    for path in markdown_files():
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.endswith((" ", "\t")):
                errors.append(f"{path.relative_to(ROOT)}:{line_number}")

    assert not errors, "Trailing whitespace: " + ", ".join(errors)


def test_the_notices_name_no_absolute_host_path() -> None:
    """`THIRD-PARTY-PROGRAMS` travels verbatim in the image, the wheel and the release kit.

    An absolute path from a developer's own machine is never right in a file handed to another team,
    and the Markdown checks above cannot see one, because they read only Markdown. Every token is read
    rather than only those in code spans, because plain text has none.
    """
    text = (ROOT / "THIRD-PARTY-PROGRAMS").read_text(encoding="utf-8")
    errors = [
        f"names the absolute host path {token} — record the origin without the path"
        for token in CITED_TOKEN.findall(text)
        if token.startswith(("/home/", "/Users/", "/root/"))
    ]

    assert not errors, "THIRD-PARTY-PROGRAMS " + "\nTHIRD-PARTY-PROGRAMS ".join(sorted(set(errors)))
