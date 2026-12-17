# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# MAIF Model Selector: sits between a stock MCP Tools node (Tool Mode) and the Agent.
# Each dropdown pre-fills one model argument on the tools that take it (from model_list.yaml) and hides
# that argument from the LLM. "Agent decides" leaves the tool untouched, so the prompt can still choose.
# pyright: reportCallIssue=false
# (lfx input classes take pydantic keyword arguments pyright cannot see; they work at runtime.)
from __future__ import annotations

import os
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin

import yaml
from lfx.custom.custom_component.component import Component
from lfx.io import DropdownInput, HandleInput, Output
from lfx.schema.dotdict import dotdict
from pydantic import BaseModel, create_model

MODEL_LIST = Path(os.environ.get("MAIF_MODEL_LIST", "/app/imf/model_list.yaml"))
AGENT_DECIDES = "Agent decides"


def load_roles(path: Path = MODEL_LIST) -> dict[str, dict]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError:
        return {}
    roles = data.get("roles") if isinstance(data, dict) else None
    return roles if isinstance(roles, dict) else {}


def role_inputs(roles: dict[str, dict]) -> list[DropdownInput]:
    return [
        DropdownInput(
            name=f"{role}_model",
            display_name=role.upper() if len(role) <= 3 else role.capitalize(),
            info=f"Fills {', '.join(spec.get('tools') or [])}. '{AGENT_DECIDES}' lets the agent choose.",
            options=[AGENT_DECIDES, *(spec.get("models") or [])],
            value=AGENT_DECIDES,
            refresh_button=True,
        )
        for role, spec in roles.items()
    ]


def _nested_model(annotation: Any) -> type[BaseModel] | None:
    """The pydantic model inside ``Model`` or ``Model | None``."""
    if get_origin(annotation) in (Union, UnionType):
        return next((a for a in get_args(annotation) if isinstance(a, type) and issubclass(a, BaseModel)), None)
    return annotation if isinstance(annotation, type) and issubclass(annotation, BaseModel) else None


def without(schema: type[BaseModel], path: list[str]) -> type[BaseModel]:
    """``schema`` with the field at ``path`` removed; an object left empty is removed too."""
    head, rest = path[0], path[1:]
    fields = {}
    for name, field in schema.model_fields.items():
        if name != head:
            fields[name] = (field.annotation, field)
            continue
        inner = _nested_model(field.annotation)
        if not rest or inner is None:
            continue
        reduced = without(inner, rest)
        if reduced.model_fields:
            annotation = reduced | None if inner is not field.annotation else reduced
            fields[name] = (annotation, field.default if not field.is_required() else ...)
    return create_model(schema.__name__, __doc__=schema.__doc__, **fields)


def with_value(kwargs: dict, path: list[str], value: str) -> dict:
    """``kwargs`` with ``value`` set at ``path``, turning a nested pydantic object into a dict first."""
    head, rest = path[0], path[1:]
    if not rest:
        return {**kwargs, head: value}
    inner = kwargs.get(head)
    if isinstance(inner, BaseModel):
        inner = inner.model_dump(exclude_none=True)
    return {**kwargs, head: with_value(dict(inner or {}), rest, value)}


def bind(tools: list, roles: dict[str, dict], choices: dict[str, str]) -> list:
    """Pre-set the chosen models on the tools that take them; every other tool passes through unchanged."""
    by_tool: dict[str, list[tuple[list[str], str]]] = {}
    for role, spec in roles.items():
        model = choices.get(role)
        if not model or model == AGENT_DECIDES:
            continue
        for target in spec.get("tools") or []:
            tool, *path = target.split(".")
            by_tool.setdefault(tool, []).append((path, model))

    bound = []
    for tool in tools:
        # LiteLLM-proxied servers name tools "<server>-<tool>"; MCP tool names themselves use no "-".
        bindings = by_tool.get(tool.name.rsplit("-", 1)[-1])
        schema = getattr(tool, "args_schema", None)
        if not bindings or not isinstance(schema, type) or not issubclass(schema, BaseModel):
            bound.append(tool)
            continue
        for path, _ in bindings:
            schema = without(schema, path)

        def fill(kwargs: dict, _bindings=bindings) -> dict:
            for path, model in _bindings:
                kwargs = with_value(kwargs, path, model)
            return kwargs

        # Langflow 1.14+ PolicyCheckedTool: an auth check, then it runs (and shows the schema of) _original.
        inner = getattr(tool, "_original", tool)

        async def _coroutine(*args, _orig=inner.coroutine, _fill=fill, **kwargs):
            return await _orig(*args, **_fill(kwargs))

        def _func(*args, _orig=inner.func, _fill=fill, **kwargs):
            return _orig(*args, **_fill(kwargs))

        copy = inner.model_copy(
            update={
                "args_schema": schema,
                "coroutine": _coroutine if inner.coroutine else None,
                "func": _func if inner.func else None,
            }
        )
        if inner is not tool:
            copy, copy._original = tool.model_copy(update={"args_schema": schema}), copy  # keep the auth check
        bound.append(copy)
    return bound


class MAIFModelSelectorComponent(Component):
    display_name = "MAIF Model Selector"
    description = "Pick the models an MCP server's tools use. Connect MCP Tools (Tool Mode) in, Agent out."
    icon = "list-checks"
    name = "MAIFModelSelector"

    # pyright cannot see lfx input constructor parameters, which breaks list inference here.
    inputs = [  # pyright: ignore[reportAssignmentType]
        HandleInput(name="tools", display_name="Tools", input_types=["Tool"], is_list=True, required=True),
        *role_inputs(load_roles()),
    ]
    outputs = [Output(display_name="Tools", name="bound_tools", method="build_tools", types=["Tool"])]

    def update_build_config(self, build_config: dotdict, field_value: Any, field_name: str | None = None) -> dotdict:
        # Refresh re-reads the YAML so model list edits show without re-adding the node.
        for dropdown in role_inputs(load_roles()):
            field = build_config.get(dropdown.name)
            if field is None:
                continue
            field["options"] = dropdown.options
            if field.get("value") not in dropdown.options:
                field["value"] = AGENT_DECIDES
        return build_config

    def build_tools(self) -> list:
        roles = load_roles()
        if not roles:
            msg = f"No roles in {MODEL_LIST}; mount model_list.yaml there or set MAIF_MODEL_LIST."
            raise ValueError(msg)
        choices = {role: getattr(self, f"{role}_model", AGENT_DECIDES) for role in roles}
        for role, model in choices.items():
            if model != AGENT_DECIDES and model not in (roles[role].get("models") or []):
                msg = f"{role} model {model!r} is not in {MODEL_LIST}; refresh the dropdown."
                raise ValueError(msg)
        tools = bind(list(self.tools or []), roles, choices)
        self.status = [f"{t.name}: {', '.join(sorted(t.args_schema.model_fields))}" for t in tools]
        return tools
