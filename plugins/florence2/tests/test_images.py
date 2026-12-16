# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The image a request may carry: data: URLs only, size-capped before decoding.

Standard library only (the server's own dependencies are not needed):
python3 -m unittest discover -s plugins/florence2/tests -t plugins/florence2
"""

from __future__ import annotations

import base64
import unittest

from images import ImageRejected, check_pixels, decode_data_url

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def data_url(raw: bytes, media_type: str = "image/png") -> str:
    return f"data:{media_type};base64,{base64.b64encode(raw).decode()}"


class DecodeDataUrlTest(unittest.TestCase):
    def test_returns_the_bytes_of_a_base64_image_url(self) -> None:
        self.assertEqual(decode_data_url(data_url(PNG)), PNG)
        self.assertEqual(decode_data_url(data_url(PNG, "image/jpeg").replace("data:", "DATA:", 1)), PNG)

    def test_refuses_remote_and_other_urls_without_fetching_them(self) -> None:
        for url in (
            "http://169.254.169.254/latest/meta-data/",
            "https://example.com/cat.png",
            "file:///etc/passwd",
            "//agentic-redis:6379/",
            "",
            None,
            42,
        ):
            with self.subTest(url=url), self.assertRaisesRegex(ImageRejected, "does not fetch remote URLs"):
                decode_data_url(url)

    def test_refuses_data_urls_that_are_not_base64_images(self) -> None:
        for url in (
            "data:image/png,rawbytes",
            "data:text/plain;base64," + base64.b64encode(b"hello").decode(),
            "data:;base64," + base64.b64encode(PNG).decode(),
            "data:image/png;base64",
        ):
            with self.subTest(url=url), self.assertRaisesRegex(ImageRejected, "data:image/<type>;base64"):
                decode_data_url(url)

    def test_refuses_invalid_or_empty_base64(self) -> None:
        with self.assertRaisesRegex(ImageRejected, "not valid base64"):
            decode_data_url("data:image/png;base64,not*base64")
        with self.assertRaisesRegex(ImageRejected, "empty"):
            decode_data_url("data:image/png;base64,")

    def test_caps_the_size_before_and_after_decoding(self) -> None:
        self.assertEqual(decode_data_url(data_url(b"x" * 300), max_bytes=300), b"x" * 300)
        with self.assertRaisesRegex(ImageRejected, "larger than 299 bytes"):
            decode_data_url(data_url(b"x" * 300), max_bytes=299)
        # Far over the cap: refused from the payload's length alone.
        with self.assertRaisesRegex(ImageRejected, "larger than 10 bytes"):
            decode_data_url("data:image/png;base64," + "A" * 10_000, max_bytes=10)


class CheckPixelsTest(unittest.TestCase):
    def test_accepts_up_to_the_cap_and_refuses_beyond_it(self) -> None:
        check_pixels((100, 100), max_pixels=10_000)
        with self.assertRaisesRegex(ImageRejected, "100x101"):
            check_pixels((100, 101), max_pixels=10_000)


if __name__ == "__main__":
    unittest.main()
