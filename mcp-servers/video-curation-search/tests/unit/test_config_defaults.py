# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every place that states a deployment default agrees: bge-m3 at 1024, and public plus internal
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
_MODEL = "BAAI/bge-m3"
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
def test_each_source_names_bge_m3_at_1024(source):
    values = _SOURCES[source]()

    assert (values["EMBEDDING_MODEL"], str(values["EMBEDDING_DIM"])) == (_MODEL, _DIM)


@pytest.mark.parametrize("source", ["config.py", "config.yaml"])
def test_each_source_offers_the_same_models(source):
    values = _SOURCES[source]()

    assert values["EMBEDDING_MODELS"] == "BAAI/bge-m3@@1024"
    assert values["RERANK_MODELS"] == "BAAI/bge-reranker-base,BAAI/bge-reranker-v2-m3"


def test_the_bge_query_prefix_applies_to_bge_large(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")

    assert config.embedding_query_prefix() == ("Represent this sentence for searching relevant passages: ")


@pytest.mark.security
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


@pytest.mark.security
@pytest.mark.parametrize("raw", ["", " , ", "public,secret", "Public"])
def test_an_empty_or_unknown_default_is_refused(raw):
    with pytest.raises(ValueError, match="DEFAULT_ALLOWED_CLASSIFICATIONS"):
        config.parse_classifications(raw, "DEFAULT_ALLOWED_CLASSIFICATIONS")


@pytest.mark.security
def test_an_invalid_default_stops_the_server_from_loading(monkeypatch):
    monkeypatch.setenv("DEFAULT_ALLOWED_CLASSIFICATIONS", "public,secret")
    try:
        with pytest.raises(ValueError, match="secret"):
            importlib.reload(config)
    finally:
        monkeypatch.delenv("DEFAULT_ALLOWED_CLASSIFICATIONS")
        importlib.reload(config)


@pytest.mark.security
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


@pytest.mark.security
@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_no_source_sets_a_trace_retention_period(source):
    assert _SOURCES[source]().get("SEARCH_TRACE_RETENTION_DAYS") in (None, "")


def test_an_unset_trace_retention_period_is_none():
    assert config.SEARCH_TRACE_RETENTION_DAYS is None


@pytest.mark.parametrize("raw, parsed", [("", None), ("  ", None), ("1", 1), ("365", 365)])
def test_the_trace_retention_period_is_whole_days(raw, parsed):
    assert config._parse_retention_days(raw, "SEARCH_TRACE_RETENTION_DAYS") == parsed


@pytest.mark.security
@pytest.mark.parametrize("raw", ["0", "-7", "30d", "1.5"])
def test_an_invalid_trace_retention_period_stops_the_server_from_loading(monkeypatch, raw):
    monkeypatch.setenv("SEARCH_TRACE_RETENTION_DAYS", raw)
    try:
        with pytest.raises(ValueError, match="SEARCH_TRACE_RETENTION_DAYS"):
            importlib.reload(config)
    finally:
        monkeypatch.delenv("SEARCH_TRACE_RETENTION_DAYS")
        importlib.reload(config)


def test_the_offered_models_default_to_bge_m3_and_the_two_rerankers():
    assert config.EMBEDDING_MODELS == {"BAAI/bge-m3": ("", 1024)}
    assert config.RERANK_MODELS == {"BAAI/bge-reranker-base": "", "BAAI/bge-reranker-v2-m3": ""}


def test_bge_m3_takes_queries_without_an_instruction():
    assert config.embedding_query_prefix("BAAI/bge-m3") == ""
    assert config.embedding_query_prefix("BAAI/bge-large-en-v1.5").startswith("Represent this")


def _reload_with(monkeypatch, **settings):
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    try:
        importlib.reload(config)
        return config.EMBEDDING_MODELS, config.RERANK_MODELS
    finally:
        for name in settings:
            monkeypatch.delenv(name)
        importlib.reload(config)


def test_the_default_models_are_offered_even_when_the_lists_leave_them_out(monkeypatch):
    embedding, rerank = _reload_with(
        monkeypatch,
        EMBEDDING_MODELS="BAAI/bge-large-en-v1.5@@1024",
        RERANK_MODELS="BAAI/bge-reranker-v2-m3",
    )

    assert set(embedding) == {"BAAI/bge-m3", "BAAI/bge-large-en-v1.5"}
    assert set(rerank) == {"BAAI/bge-reranker-v2-m3", "BAAI/bge-reranker-base"}


def test_a_revision_pinned_for_a_default_applies_to_its_unpinned_list_entry(monkeypatch):
    embedding, rerank = _reload_with(
        monkeypatch,
        EMBEDDING_MODEL_REVISION="rev-e",
        RERANK_MODEL_REVISION="rev-r",
    )

    assert embedding["BAAI/bge-m3"] == ("rev-e", 1024)
    assert rerank["BAAI/bge-reranker-base"] == "rev-r"


def test_revisions_and_dimensions_are_parsed_per_entry():
    assert config.parse_embedding_models("a/b@r1@1024,c/d@@1024") == {
        "a/b": ("r1", 1024),
        "c/d": ("", 1024),
    }
    assert config.parse_rerank_models("a/b@r1, c/d") == {"a/b": "r1", "c/d": ""}


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"EMBEDDING_MODELS": "BAAI/bge-m3@@2048"}, "dimension 2048"),
        ({"EMBEDDING_MODELS": "BAAI/bge-m3"}, "model@revision@dim"),
        ({"EMBEDDING_MODELS": "BAAI/bge-m3@@1024,BAAI/bge-m3@@1024"}, "more than once"),
        ({"EMBEDDING_MODELS": ""}, "at least one model"),
        ({"EMBEDDING_MODELS": "bad model@@1024"}, "malformed"),
        ({"EMBEDDING_MODELS": "BAAI/bge-m3@rev-x@1024"}, "make them agree"),
        ({"RERANK_MODELS": "BAAI/bge-reranker-base@rev-x"}, "make them agree"),
        ({"RERANK_MODELS": "a/b@r@extra"}, "malformed"),
    ],
)
def test_an_invalid_model_list_stops_the_server_from_loading(monkeypatch, settings, message):
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    try:
        with pytest.raises(ValueError, match=message):
            importlib.reload(config)
    finally:
        for name in settings:
            monkeypatch.delenv(name)
        importlib.reload(config)
