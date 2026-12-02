"""Every place that states a deployment default agrees: bge-large at 1024, and public plus internal
as the classifications a caller sees when it names none.

The model and its width are stated three times - config.py's built-in defaults, the baked-in
config.yaml and the Compose environment template - and a deployment reads whichever one its path
supplies, so a single stale copy deploys a server whose vectors do not fit its schema.
"""

import ast
import importlib
from pathlib import Path

import pytest
import yaml

from search import config

_PROJECT = Path(__file__).parents[2]
_MODEL = "BAAI/bge-large-en-v1.5"
_DIM = "1024"


def _builtin_defaults() -> dict[str, str]:
    """The defaults config.py passes to _get, read from its source rather than from the module,
    whose values config.yaml and the environment have already overridden."""
    tree = ast.parse((_PROJECT / "src" / "search" / "config.py").read_text())
    return {
        key.value: default.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_get" and len(node.args) == 2
        for key, default in [node.args]
        if isinstance(key, ast.Constant)
        and isinstance(key.value, str)
        and isinstance(default, ast.Constant)
        and isinstance(default.value, str)
    }


def _env_example() -> dict[str, str]:
    lines = (_PROJECT.parent / ".env.example").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.lstrip().startswith("#"))


_SOURCES = {
    "config.py": _builtin_defaults,
    "config.yaml": lambda: yaml.safe_load((_PROJECT / "src" / "search" / "config.yaml").read_text()),
    ".env.example": _env_example,
}


@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_each_source_names_bge_large_at_1024(source):
    values = _SOURCES[source]()

    assert (values["EMBEDDING_MODEL"], str(values["EMBEDDING_DIM"])) == (_MODEL, _DIM)


def test_the_bge_query_prefix_applies_to_bge_large(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_MODEL", _MODEL)

    assert config.embedding_query_prefix() == ("Represent this sentence for searching relevant passages: ")


@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_each_source_admits_public_and_internal_by_default(source):
    values = _SOURCES[source]()

    assert values["DEFAULT_ALLOWED_CLASSIFICATIONS"] == "public,internal"


def test_the_loaded_default_is_public_and_internal():
    assert config.DEFAULT_ALLOWED_CLASSIFICATIONS == ("public", "internal")


@pytest.mark.parametrize(
    ("raw", "parsed"),
    [
        ("public,internal", ("public", "internal")),
        (" restricted , public ", ("restricted", "public")),
        ("public,public", ("public",)),
    ],
)
def test_the_default_parses_into_vocabulary_labels(raw, parsed):
    assert config.parse_classifications(raw, "DEFAULT_ALLOWED_CLASSIFICATIONS") == parsed


@pytest.mark.parametrize("raw", ["", " , ", "public,secret", "Public"])
def test_an_empty_or_unknown_default_is_refused(raw):
    with pytest.raises(ValueError, match="DEFAULT_ALLOWED_CLASSIFICATIONS"):
        config.parse_classifications(raw, "DEFAULT_ALLOWED_CLASSIFICATIONS")


def test_an_invalid_default_stops_the_server_from_loading(monkeypatch):
    monkeypatch.setenv("DEFAULT_ALLOWED_CLASSIFICATIONS", "public,secret")
    try:
        with pytest.raises(ValueError, match="secret"):
            importlib.reload(config)
    finally:
        monkeypatch.delenv("DEFAULT_ALLOWED_CLASSIFICATIONS")
        importlib.reload(config)


@pytest.mark.parametrize(
    ("setting", "raw"),
    [
        ("ACCEPTED_TOOL_CONTRACTS", ""),
        ("ACCEPTED_TOOL_CONTRACTS", "sample_frames"),
        ("ACCEPTED_TOOL_CONTRACTS", "sample_frames@0.2"),
        ("ACCEPTED_LANGUAGES", ""),
        ("ACCEPTED_LANGUAGES", "en-US"),
        ("ACCEPTED_LANGUAGES", "english!"),
    ],
)
def test_an_invalid_allow_list_stops_the_server_from_loading(monkeypatch, setting, raw):
    monkeypatch.setenv(setting, raw)
    try:
        with pytest.raises(ValueError, match=setting):
            importlib.reload(config)
    finally:
        monkeypatch.delenv(setting)
        importlib.reload(config)


def test_the_accepted_languages_are_primary_subtags_matched_without_case(monkeypatch):
    monkeypatch.setenv("ACCEPTED_LANGUAGES", "EN, fr")
    try:
        importlib.reload(config)
        assert config.ACCEPTED_LANGUAGES == {"en", "fr"}
    finally:
        monkeypatch.delenv("ACCEPTED_LANGUAGES")
        importlib.reload(config)


def test_the_default_language_is_english_only():
    assert config.ACCEPTED_LANGUAGES == {"en"}


def test_the_reranker_revision_is_unpinned_unless_the_deployment_states_one(monkeypatch):
    assert _builtin_defaults()["RERANK_MODEL_REVISION"] == ""

    monkeypatch.setenv("RERANK_MODEL_REVISION", "rev-r1")
    try:
        importlib.reload(config)
        assert config.RERANK_MODEL_REVISION == "rev-r1"
    finally:
        monkeypatch.delenv("RERANK_MODEL_REVISION")
        importlib.reload(config)


def test_the_duration_tolerance_defaults_to_one_second():
    assert config.DURATION_TOLERANCE_NS == 1_000_000_000


@pytest.mark.parametrize("raw, parsed", [("0", 0), ("0.5", 500_000_000), ("2", 2_000_000_000)])
def test_the_duration_tolerance_is_seconds_parsed_to_nanoseconds(raw, parsed):
    assert config._parse_tolerance_ns(raw, "DURATION_TOLERANCE_S") == parsed


@pytest.mark.parametrize("raw", ["", "-1", "1s", "nan", "inf"])
def test_an_invalid_duration_tolerance_stops_the_server_from_loading(monkeypatch, raw):
    monkeypatch.setenv("DURATION_TOLERANCE_S", raw)
    try:
        with pytest.raises(ValueError, match="DURATION_TOLERANCE_S"):
            importlib.reload(config)
    finally:
        monkeypatch.delenv("DURATION_TOLERANCE_S")
        importlib.reload(config)


@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_no_source_sets_a_trace_retention_period(source):
    assert _SOURCES[source]().get("SEARCH_TRACE_RETENTION_DAYS") in (None, "")


def test_an_unset_trace_retention_period_is_none():
    assert config.SEARCH_TRACE_RETENTION_DAYS is None


@pytest.mark.parametrize("raw, parsed", [("", None), ("  ", None), ("1", 1), ("365", 365)])
def test_the_trace_retention_period_is_whole_days(raw, parsed):
    assert config._parse_retention_days(raw, "SEARCH_TRACE_RETENTION_DAYS") == parsed


@pytest.mark.parametrize("raw", ["0", "-7", "30d", "1.5"])
def test_an_invalid_trace_retention_period_stops_the_server_from_loading(monkeypatch, raw):
    monkeypatch.setenv("SEARCH_TRACE_RETENTION_DAYS", raw)
    try:
        with pytest.raises(ValueError, match="SEARCH_TRACE_RETENTION_DAYS"):
            importlib.reload(config)
    finally:
        monkeypatch.delenv("SEARCH_TRACE_RETENTION_DAYS")
        importlib.reload(config)
