"""Offline regression tests for compressed browser downloads."""
from __future__ import annotations

import gzip
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import httpx
import pytest

from athenaeum_mcp import http_client

_PAYLOAD = b"synthetic compressed download contents"
# Keep the compressed fixture literal: running tests must not require Brotli.
_BROTLI_PAYLOAD = bytes.fromhex(
    "1b2500f8c56d6c5df717c14635f294863852508aa1cb3c7f3fb15204b7f71072"
)


async def _check_download(tmp_path: Path, browser: bool) -> str:
    sent_encodings = []

    async def respond(request: httpx.Request) -> httpx.Response:
        accepted = request.headers["Accept-Encoding"]
        sent_encodings.append(accepted)
        if "br" in {value.strip() for value in accepted.split(",")}:
            encoding, compressed = "br", _BROTLI_PAYLOAD
        else:
            encoding, compressed = "gzip", gzip.compress(_PAYLOAD)
        return httpx.Response(
            200,
            headers={"Content-Encoding": encoding, "Content-Type": "application/pdf"},
            # A stream exercises HTTPX decoding instead of pre-reading content.
            stream=httpx.ByteStream(compressed),
        )

    original_client = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            http_client,
            "get_settings",
            lambda: SimpleNamespace(
                timeout=30, user_agent="athenaeum-test", cache_dir=tmp_path, cache_ttl=0
            ),
        )
        patch.setattr(
            httpx, "AsyncClient", lambda **kwargs: original_client(transport=transport, **kwargs)
        )
        client = http_client.HttpClient()
        try:
            supported = client._client.headers["Accept-Encoding"]
            content, content_type = await client.download_bytes(
                "https://example.test/download", browser=browser
            )
            assert sent_encodings == [supported]
            assert content == _PAYLOAD
            assert content_type == "application/pdf"
            return supported
        finally:
            await client.aclose()


@pytest.mark.parametrize("browser", [True, False])
async def test_download_uses_client_encodings(tmp_path, browser):
    await _check_download(tmp_path, browser)


def test_browser_download_without_optional_brotli(tmp_path):
    # A fresh interpreter lets HTTPX detect decoder availability at import time.
    script = textwrap.dedent("""\
        import asyncio
        import importlib.abc
        from pathlib import Path
        import runpy
        import sys

        class NoBrotli(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"brotli", "brotlicffi"}:
                    raise ModuleNotFoundError(fullname)

        sys.meta_path.insert(0, NoBrotli())
        tests = runpy.run_path(sys.argv[1])
        accepted = asyncio.run(tests["_check_download"](Path(sys.argv[2]), True))
        assert "br" not in {value.strip() for value in accepted.split(",")}
        """)
    completed = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve()), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
