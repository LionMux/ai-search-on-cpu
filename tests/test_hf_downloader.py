"""Tests for HuggingFaceModelDownloader: URL parsing, split-GGUF, Range resume, SHA-256, disk."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from aisearch.adapters.models import config, hf_downloader
from aisearch.domain import models


def test_parse_hf_url_supports_repo_ids_and_full_urls() -> None:
    dl = hf_downloader.HuggingFaceModelDownloader()

    assert dl.parse_hf_url("unsloth/gemma-4-E4B-it-GGUF") == ("unsloth/gemma-4-E4B-it-GGUF", None)
    assert dl.parse_hf_url("unsloth/gemma-4-E4B-it-GGUF/model-Q4_K_M.gguf") == (
        "unsloth/gemma-4-E4B-it-GGUF",
        "model-Q4_K_M.gguf",
    )
    assert dl.parse_hf_url(
        "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-Q4_K_M.gguf"
    ) == ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf")
    assert dl.parse_hf_url(
        "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/sub/file.gguf"
    ) == ("unsloth/gemma-4-E4B-it-GGUF", "sub/file.gguf")

    with pytest.raises(ValueError):
        dl.parse_hf_url("")
    with pytest.raises(ValueError):
        dl.parse_hf_url("https://example.com/owner/repo")


def test_list_gguf_files_groups_split_shards_and_detects_missing_shard() -> None:
    tree_payload = [
        {
            "type": "file",
            "path": "model-Q4_K_M.gguf",
            "lfs": {"size": 1000, "oid": "a" * 64},
        },
        {
            "type": "file",
            "path": "big-Q4_K_M-00001-of-00002.gguf",
            "lfs": {"size": 600, "oid": "b" * 64},
        },
        {
            "type": "file",
            "path": "big-Q4_K_M-00002-of-00002.gguf",
            "lfs": {"size": 400, "oid": "c" * 64},
        },
        {"type": "file", "path": "README.md", "size": 120},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer hf_secret123"
        return httpx.Response(200, json=tree_payload)

    dl = hf_downloader.HuggingFaceModelDownloader(http_transport=httpx.MockTransport(handler))
    files = dl.list_gguf_files("owner/repo", hf_token="hf_secret123")

    assert len(files) == 2
    split_item = next(f for f in files if f.is_split)
    assert split_item.filename == "big-Q4_K_M-00001-of-00002.gguf"
    assert split_item.quantization == "Q4_K_M"
    assert split_item.size_bytes == 1000
    assert split_item.shard_filenames == (
        "big-Q4_K_M-00001-of-00002.gguf",
        "big-Q4_K_M-00002-of-00002.gguf",
    )

    # Incomplete split-GGUF should raise ValueError
    broken_payload = [tree_payload[1]]
    dl_broken = hf_downloader.HuggingFaceModelDownloader(
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=broken_payload))
    )
    with pytest.raises(ValueError, match="split-GGUF"):
        dl_broken.list_gguf_files("owner/repo")


def test_download_model_supports_split_shards_range_resume_and_sha256(tmp_path: Path) -> None:
    shard1_data = b"SHARD1_PREFIX_AND_REST"
    shard2_data = b"SHARD2_FULL_CONTENT"
    sha1 = hashlib.sha256(shard1_data).hexdigest()
    sha2 = hashlib.sha256(shard2_data).hexdigest()

    # Pre-seed partial .part file for shard 1 to exercise HTTP Range resume
    partial_prefix = b"SHARD1_PREFIX_"
    (tmp_path / "m-Q4_K_M-00001-of-00002.gguf.part").write_bytes(partial_prefix)

    seen_ranges: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/models/" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "type": "file",
                        "path": "m-Q4_K_M-00001-of-00002.gguf",
                        "lfs": {"size": len(shard1_data), "oid": sha1},
                    },
                    {
                        "type": "file",
                        "path": "m-Q4_K_M-00002-of-00002.gguf",
                        "lfs": {"size": len(shard2_data), "oid": sha2},
                    },
                ],
            )
        range_hdr = request.headers.get("Range")
        seen_ranges.append(range_hdr)
        if url.endswith("m-Q4_K_M-00001-of-00002.gguf"):
            assert range_hdr == f"bytes={len(partial_prefix)}-"
            return httpx.Response(206, content=shard1_data[len(partial_prefix) :])
        if url.endswith("m-Q4_K_M-00002-of-00002.gguf"):
            assert range_hdr is None
            return httpx.Response(200, content=shard2_data)
        return httpx.Response(404)

    dl = hf_downloader.HuggingFaceModelDownloader(
        dl_cfg=config.HFDownloaderConfig(chunk_size_bytes=4),
        http_transport=httpx.MockTransport(handler),
    )
    repo_file = models.HFRepoFile(
        filename="m-Q4_K_M-00001-of-00002.gguf",
        quantization="Q4_K_M",
        size_bytes=len(shard1_data) + len(shard2_data),
        sha256=sha1,
        shard_filenames=(
            "m-Q4_K_M-00001-of-00002.gguf",
            "m-Q4_K_M-00002-of-00002.gguf",
        ),
        is_split=True,
    )
    progress_events: list[models.DownloadProgress] = []
    entry_path = dl.download_model(
        "owner/repo",
        repo_file,
        tmp_path,
        on_progress=progress_events.append,
        cancel=models.CancelToken(),
    )

    assert entry_path == tmp_path / "m-Q4_K_M-00001-of-00002.gguf"
    assert entry_path.read_bytes() == shard1_data
    assert (tmp_path / "m-Q4_K_M-00002-of-00002.gguf").read_bytes() == shard2_data
    assert not (tmp_path / "m-Q4_K_M-00001-of-00002.gguf.part").exists()
    assert progress_events[-1].percent == 100.0
    assert progress_events[-1].current_shard == 2
    assert progress_events[-1].total_shards == 2
    assert seen_ranges[0] == f"bytes={len(partial_prefix)}-"


def test_download_model_rejects_bad_sha256_and_insufficient_disk_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"corrupted-model-bytes"
    wrong_sha = "0" * 64
    dl = hf_downloader.HuggingFaceModelDownloader(
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=payload))
    )
    repo_file = models.HFRepoFile(
        filename="bad-Q4_K_M.gguf",
        quantization="Q4_K_M",
        size_bytes=len(payload),
        sha256=wrong_sha,
        shard_filenames=("bad-Q4_K_M.gguf",),
    )

    with pytest.raises(ValueError, match="SHA-256"):
        dl.download_model("owner/repo", repo_file, tmp_path, None, models.CancelToken())
    assert not (tmp_path / "bad-Q4_K_M.gguf").exists()
    assert not (tmp_path / "bad-Q4_K_M.gguf.part").exists()

    # Disk space check (< 1.2x)
    monkeypatch.setattr(
        hf_downloader.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=10_000, used=9_500, free=500),
    )
    big_file = models.HFRepoFile(
        filename="big-Q4_K_M.gguf",
        quantization="Q4_K_M",
        size_bytes=1000,
        sha256="1" * 64,
        shard_filenames=("big-Q4_K_M.gguf",),
    )
    with pytest.raises(hf_downloader.InsufficientDiskSpaceError):
        dl.download_model("owner/repo", big_file, tmp_path, None, models.CancelToken())

    # Cooperative cancel mid-stream
    monkeypatch.undo()
    cancel = models.CancelToken()
    chunks = [b"chunk1", b"chunk2", b"chunk3"]

    class _Stream(httpx.SyncByteStream):
        def __iter__(self):
            for idx, part in enumerate(chunks):
                if idx == 1:
                    cancel.cancel()
                yield part

    dl_cancel = hf_downloader.HuggingFaceModelDownloader(
        dl_cfg=config.HFDownloaderConfig(chunk_size_bytes=6),
        http_transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=_Stream())),
    )
    cancel_file = models.HFRepoFile(
        filename="cancel-Q4_K_M.gguf",
        quantization="Q4_K_M",
        size_bytes=18,
        sha256="2" * 64,
        shard_filenames=("cancel-Q4_K_M.gguf",),
    )
    with pytest.raises(models.OperationCancelledError):
        dl_cancel.download_model("owner/repo", cancel_file, tmp_path, None, cancel)
