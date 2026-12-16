# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Embedding vectors for tests, sized from config.EMBEDDING_DIM so no test carries a literal width.

Imported as a plain module (pytest puts this directory on sys.path, since it has no __init__.py).
"""

import random

from search import config


def constant(value: float = 0.1, dim: int | None = None) -> list[float]:
    return [value] * (config.EMBEDDING_DIM if dim is None else dim)


def literal(value: float = 0.1) -> str:
    """The text form of constant(), for a `%s::vector` parameter."""
    return str(constant(value))


def unit(rng: random.Random) -> list[float]:
    values = [rng.gauss(0, 1) for _ in range(config.EMBEDDING_DIM)]
    norm = sum(v * v for v in values) ** 0.5
    return [v / norm for v in values]


def near(base: list[float], rng: random.Random, noise: float) -> list[float]:
    perturbed = [v + rng.gauss(0, noise) for v in base]
    norm = sum(v * v for v in perturbed) ** 0.5
    return [v / norm for v in perturbed]


def namespace() -> str:
    return config.vector_namespace()


# The embedding configuration a stored vector must carry, for tests that insert rows directly.
CONFIGURATION_COLUMNS = "embed_dim, embed_query_prefix, embed_document_prefix, embed_max_input_words"
CONFIGURATION_VALUES = f"{config.EMBEDDING_DIM}, '', '', 350"
