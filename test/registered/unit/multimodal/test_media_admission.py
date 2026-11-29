"""Request admission and process inheritance using ordinary, locally owned media."""

import base64
import io
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from sglang.srt.multimodal import media_io
from sglang.srt.multimodal.media_budget import (
    MediaBudgetExceeded,
    MediaThreadPool,
    media_budget,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _png():
    image = io.BytesIO()
    Image.new("RGB", (8, 8), "navy").save(image, format="PNG")
    return image.getvalue()


def _worker_policy(root, allow_local):
    root = Path(root)
    local_file = (root / "allowed" / "fixture.png").as_uri()
    allowed_inline = media_io.get_image_bytes(
        "data:image/png;base64," + base64.b64encode(_png()).decode()
    )
    if allow_local:
        assert media_io.get_image_bytes(local_file) == _png()
        with pytest.raises(ValueError, match="not within allowed paths"):
            media_io.get_image_bytes((root / "other.png").as_uri())
    else:
        with pytest.raises(ValueError, match="not allowed"):
            media_io.get_image_bytes(local_file)
    return media_io.media_url_security_config(), allowed_inline


def _encoder_boot_policy(config, root):
    from sglang.srt.disaggregation.encoder import server

    # Stop immediately after the real encoder policy setup, before model/device initialization.
    with (
        patch.object(server, "assert_published"),
        patch.object(server, "get_parallel", return_value=SimpleNamespace(tp_size=1)),
        patch.object(server, "get_mm", return_value=config),
        patch.object(server, "get_disagg", side_effect=StopIteration),
        pytest.raises(StopIteration),
    ):
        server.MMEncoder(SimpleNamespace())
    return _worker_policy(root, config.allow_local_media_files)


@pytest.mark.parametrize("allow_local", [False, True])
def test_encoder_and_spawned_cpu_worker_inherit_monolithic_policy(
    tmp_path, allow_local
):
    from sglang.srt.multimodal.processors.base_processor import _init_cpu_worker

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    (allowed_dir / "fixture.png").write_bytes(_png())
    (tmp_path / "other.png").write_bytes(_png())
    previous = media_io.media_url_security_config()
    config = SimpleNamespace(
        allowed_media_domains=["Media.TEST"],
        media_url_max_file_size_mb=7,
        media_url_timeout=2.5,
        allow_local_media_files=allow_local,
        allow_private_media_hosts=not allow_local,
        allowed_local_media_paths=[str(allowed_dir)] if allow_local else None,
    )
    try:
        media_io.configure_worker_media_policy(config)
        reference = _worker_policy(tmp_path, allow_local)
        assert reference[0][4] is config.allow_private_media_hosts
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(1, mp_context=ctx) as pool:
            assert (
                pool.submit(_encoder_boot_policy, config, tmp_path).result(90)
                == reference
            )
        with ProcessPoolExecutor(
            1, mp_context=ctx, initializer=_init_cpu_worker, initargs=(reference[0],)
        ) as pool:
            assert (
                pool.submit(_worker_policy, tmp_path, allow_local).result(90)
                == reference
            )
    finally:
        media_io.configure_media_url_security(*previous)


def test_request_budget_spans_threads_and_source_forms(tmp_path):
    data = _png()
    path = tmp_path / "image with spaces.png"
    path.write_bytes(data)
    inline = "data:image/png;base64," + base64.b64encode(data).decode()
    with MediaThreadPool(2) as pool:
        with media_budget(2 * len(data)):
            futures = [
                pool.submit(media_io.get_image_bytes, src)
                for src in (inline, path.as_uri(), data)
            ]
            successes = [f.result() for f in futures if f.exception() is None]
            assert successes == [data, data]
            assert (
                sum(isinstance(f.exception(), MediaBudgetExceeded) for f in futures)
                == 1
            )
        with media_budget(len(data)):
            assert pool.submit(media_io.get_image_bytes, data).result() == data


@pytest.mark.parametrize("restrict_directories", [False, True])
def test_local_video_is_charged_once_by_each_loader(
    tmp_path, monkeypatch, restrict_directories
):
    allowed = (str(tmp_path),) if restrict_directories else None
    monkeypatch.setattr(media_io, "_allowed_local_media_paths", allowed)
    path = tmp_path / "fixture.mp4"
    content = b"fixture media"
    path.write_bytes(content)
    with media_budget(len(content)) as budget:
        assert media_io.get_video_bytes(path.as_uri()) == content
        assert budget.remaining == 0
    with media_budget(len(content)) as budget:
        expected = content if restrict_directories else str(path)
        assert media_io._normalize_video_input(path.as_uri()) == expected
        assert budget.remaining == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
