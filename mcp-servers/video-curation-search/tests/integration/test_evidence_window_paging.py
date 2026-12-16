# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Window mode's paging has to hold against real Postgres, because the property it depends on is a
property of the database's sort, not of the Python around it.

A fake connection can only confirm which parameters were sent. It cannot confirm that the SQL is
valid, nor the thing that actually matters: that paging a window returns every moment exactly once.
Ordering by start time alone is a partial order whenever two moments begin at the same instant, and
LIMIT/OFFSET over a partial order is free to place such a row on two pages or on neither, since each
page is sorted independently. The chunk key joins the sort to make it total, and only a real sort over
real ties can show that it worked.
"""

from search import retrieve

_TENANT = "default"

# Nine moments over one window, three of them starting at the same instant. The tie is the whole
# point: it is what a start-time-only sort is free to order differently on each page.
_SPANS = [
    (0, 1_000_000_000),
    (1_000_000_000, 2_000_000_000),
    (2_000_000_000, 3_000_000_000),
    (2_000_000_000, 3_000_000_000),
    (2_000_000_000, 3_000_000_000),
    (3_000_000_000, 4_000_000_000),
    (4_000_000_000, 5_000_000_000),
    (5_000_000_000, 6_000_000_000),
    (6_000_000_000, 7_000_000_000),
]


async def _seed(conn, source_id):
    await conn.execute(
        "INSERT INTO source_asset (source_id, tenant, classification) VALUES (%s, %s, 'public')", (source_id, _TENANT)
    )
    for index, (start_ns, end_ns) in enumerate(_SPANS):
        await conn.execute(
            """
            INSERT INTO fusion_chunk (source_id, chunk_key, tenant, time_span, fused_text, source_type, classification)
            VALUES (%s, %s, %s, int8range(%s, %s), %s, 'video_frame', 'public')
            """,
            (source_id, f"pts_{index:02d}", _TENANT, start_ns, end_ns, f"moment {index}"),
        )
    await conn.commit()


async def _page(conn, source_id, *, limit, offset):
    rows = await retrieve.resolve_range(
        conn,
        source_id,
        0,
        10_000_000_000,
        _TENANT,
        limit=limit,
        offset=offset,
        allowed_classifications=["public"],
    )
    return [row["chunk_id"] for row in rows]


async def test_paging_a_window_returns_every_moment_exactly_once(conn):
    source_id = "a1" + "p" * 62
    await _seed(conn, source_id)

    paged, offset = [], 0
    while True:
        page = await _page(conn, source_id, limit=2, offset=offset)
        if not page:
            break
        paged += page
        offset += 2

    assert len(paged) == len(set(paged)), f"a moment was returned on two pages: {paged}"
    assert set(paged) == {f"pts_{index:02d}" for index in range(len(_SPANS))}
    assert paged == sorted(paged), "pages did not come back in the window's own order"


async def test_a_page_boundary_falling_inside_a_group_of_tied_moments_loses_nothing(conn):
    """The three moments sharing a start time span pages 2 and 3 at this limit, which is exactly where
    an unstable sort drops or repeats one."""
    source_id = "a2" + "p" * 62
    await _seed(conn, source_id)

    first, second, third = [await _page(conn, source_id, limit=2, offset=n) for n in (0, 2, 4)]

    assert first + second + third == ["pts_00", "pts_01", "pts_02", "pts_03", "pts_04", "pts_05"]


async def test_a_window_wider_than_its_page_returns_the_start_of_the_window(conn):
    """The cap is what bounds the response, so a caller asking for everything gets a page, in order,
    rather than the whole timeline."""
    source_id = "a3" + "p" * 62
    await _seed(conn, source_id)

    capped = await _page(conn, source_id, limit=3, offset=0)

    assert capped == ["pts_00", "pts_01", "pts_02"]


async def test_the_default_page_size_applies_when_a_caller_names_none(conn):
    source_id = "a4" + "p" * 62
    await _seed(conn, source_id)

    rows = await retrieve.resolve_range(conn, source_id, 0, 10_000_000_000, _TENANT, allowed_classifications=["public"])

    assert len(rows) == len(_SPANS) <= retrieve.DEFAULT_WINDOW_LIMIT
