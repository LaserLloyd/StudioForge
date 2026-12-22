"""What the second review of 2026-12-23 found, one test each (D99, D101, D104)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from studioforge.authkeys import mask_tokens
from studioforge.config import Config, apply_overrides
from studioforge.core import gpu as gpu_module
from studioforge.core.gpu import NvmlGpuProbe
from studioforge.core.notices import NoticeService
from studioforge.core.support_bundle import redact_text
from studioforge.credential_guard import CredentialGuard
from studioforge.errors import ConfigError
from studioforge.types import GB, GpuInfo


class SlowNvml:
    """An NVML whose device count call hangs until it is let go."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def nvmlSystemGetDriverVersion(self) -> str:  # noqa: N802 - NVML's name
        self.entered.set()
        self.release.wait(20)
        return "1.0"


def test_a_hung_driver_call_does_not_hold_up_the_other_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu_module, "NVML_WAIT_S", 0.2)
    nvml = SlowNvml()
    probe = NvmlGpuProbe()
    probe._nvml, probe._initialized, probe._handles = nvml, True, [object()]
    probe._most_seen = 1
    last = GpuInfo(index=0, name="card", total_bytes=24 * GB, free_bytes=20 * GB)
    dead = GpuInfo(index=1, name="dead", total_bytes=24 * GB, free_bytes=20 * GB)
    probe._last_good, probe._lost = {0: last, 1: dead}, {1: "GPU is lost"}
    probe._retry_at = float("inf")  # a lost card would otherwise have NVML reopened first
    stuck = threading.Thread(target=probe.driver_version, daemon=True)
    stuck.start()
    assert nvml.entered.wait(5)
    started = time.monotonic()
    for _ in range(5):
        rows = probe.list_gpus()
        assert rows[0] == last
        assert rows[1].free_bytes == 0, "a dead card was offered as free"
    assert probe.get_gpu(0) == last and probe.available()
    lost = probe.get_gpu(1)
    assert lost is not None and lost.free_bytes == 0
    probe.shutdown()  # "Look again" in the panel: gives up instead of waiting
    assert probe._last_good, "nothing may be cleared under the stuck call"
    assert time.monotonic() - started < 2.0, "every query waited in full"
    assert "has not answered" in " ".join(probe.problems)
    nvml.release.set()
    stuck.join(5)
    assert probe.driver_version() == "1.0"
    assert "has not answered" not in " ".join(probe.problems)


def test_the_webhook_ignores_a_system_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    service = NoticeService.__new__(NoticeService)
    service.transport = None
    client = service._client()
    assert client.trust_env is False and not client._mounts


def test_a_webhook_address_is_checked_when_it_is_saved_and_then_kept_secret(
    tmp_path: Path,
) -> None:
    config = Config(data_dir=tmp_path)
    for bad in ("not a url", "http://evil.example/x"):
        with pytest.raises(ConfigError, match="nothing was saved"):
            apply_overrides(config, {"notices.webhook_url": bad})
    url = "http://127.0.0.1:9999/hook/very-private-part"
    updated = apply_overrides(config, {"notices.webhook_url": url})
    assert "very-private-part" not in redact_text(f"could not post to {url}", updated)
    # One that is there already does not stop another setting from being saved.
    updated.notices.webhook_url = "http://evil.example/x"
    updated.save()
    assert apply_overrides(updated, {"models.default_ctx": 4096}).models.default_ctx == 4096


@pytest.mark.parametrize("before", ["%22", "X_", "id=", "/", ""])
def test_a_key_is_masked_whatever_stands_before_it(before: str) -> None:
    key = "sf-i-" + "aB3" * 14
    assert mask_tokens(f"{before}{key} end") == f"{before}sf-i-*** end"
    assert (
        mask_tokens("sf-reviewer-a sf-r-2026-instruct-q4") == "sf-reviewer-a sf-r-2026-instruct-q4"
    )


def test_one_stale_credential_is_one_event_not_one_a_request() -> None:
    guard = CredentialGuard()
    assert not guard.guessed_before("10.0.0.9", "old")
    guard.record_guess("10.0.0.9", "old")
    assert guard.guessed_before("10.0.0.9", "old")
    assert not guard.guessed_before("10.0.0.9", "other")
    assert not guard.guessed_before("10.0.0.8", "old")
    assert not guard.guessed_before(None, "old")


def test_every_secret_of_the_configuration_is_masked_in_the_panel() -> None:
    from studioforge.config import SECRET_CONFIG_PATHS
    from studioforge.gui.state import SECRET_KEYS

    assert {f"{section}.{key}" for section, key in SECRET_CONFIG_PATHS} == SECRET_KEYS
    assert "notices.webhook_url" in SECRET_KEYS
