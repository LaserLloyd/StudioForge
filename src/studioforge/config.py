"""Configuration: a single config.yaml plus a few SF_-prefixed env variables.

Layering (lowest priority first): field defaults -> ``SF_*`` environment ->
config.yaml. The file wins over the environment for every key it names because
``save()`` writes every key: an env override that outranked the file would be
silently undone by the first Setup-tab edit and reappear on the next restart,
which is worse than either order alone. The environment therefore only decides
things the file does not carry -- ``SF_DATA_DIR`` (D25) and ``SF_CONFIG`` --
plus a first-run default for anything not yet written.

The resolved config is written back on ``save()`` so the GUI/MCP ``set_config``
surfaces and hand edits round-trip through the same file. The file lives
*outside* the release directories so self-update never clobbers it, and
``data_dir`` itself is never written into it (see :meth:`Config.to_yaml_dict`).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from studioforge.authkeys import is_loopback_host
from studioforge.errors import AuthError, ConfigError
from studioforge.secret_store import SecretStore
from studioforge.secure_files import write_private

#: Name under which ``hf.token`` is kept in the secret store.
HF_TOKEN_SECRET = "hf.token"

#: "auto" is resolved by the planner per model: it takes the best-quality KV
#: cache that still reaches the chosen context on the hardware available.
KvCacheType = Literal["auto", "f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0"]
#: ``auto`` is StudioForge's own sentinel, resolved at launch by the supervisor:
#: ``tensor`` when every gate passes (engine offers it, >= 2 devices, dense
#: non-hybrid model, flash attention on, unquantized KV) and ``layer`` with a
#: logged reason otherwise. ``layer`` remains the default because tensor mode is
#: EXPERIMENTAL upstream and measured *slower* than layer on this PCIe rig
#: (DECISIONS.md D38). ``row`` is accepted by the flag parser but the CUDA
#: backend rejects it at load time ("device CUDAn does not support split
#: buffers") -- see docs/LIMITATIONS.md.
SplitMode = Literal["none", "layer", "row", "tensor", "auto"]
FlashAttn = Literal["on", "off", "auto"]
#: The descriptive lease ``kind`` (D53): what a client should do about a lease.
LeaseKind = Literal["benchmark", "render", "agent", "other"]
EngineUpdateChannel = Literal["stable", "latest"]

#: Which llama.cpp backend to favour when a box offers more than one (a Strix
#: Halo has both HIP and Vulkan, an NVIDIA box with the Vulkan runtime has
#: both CUDA and Vulkan). ``balanced`` weighs prompt processing and generation
#: equally; the other two follow the measured pp512 / tg128 winner. See
#: ``core/backend_select.py``.
EnginePreference = Literal["balanced", "fastest_replies", "fastest_long_prompts"]

#: ``gpu.backend``: how the GPU probe is chosen. ``auto`` tries NVML, then
#: ROCm, then Vulkan, then Metal and uses the first that lists a device.
GpuBackendChoice = Literal["auto", "nvml", "cuda", "rocm", "vulkan", "metal", "null", "fake"]

#: Ceiling for the automatic host-RAM prompt cache, in MiB. 32 GiB on a 128 GiB
#: box: big enough to hold many agent prefixes, small enough that the cache can
#: never be the reason the machine starts swapping. Since D50 this is the size
#: of a pool the resident children SHARE, not a per-child allowance: the old
#: reading handed the same 32 GiB to every child, so four residents promised
#: 128 GiB of a 128 GiB box and the sentence above stopped being true.
CACHE_RAM_AUTO_MAX_MIB = 32768
#: Fraction of system RAM the automatic setting will claim.
CACHE_RAM_AUTO_FRACTION = 0.25
#: What ``cache_ram_mb: "auto"`` falls back to when system RAM cannot be read.
CACHE_RAM_AUTO_FALLBACK_MIB = 8192
#: Floor under one child's share of the automatic pool, in MiB. A grant of 0 is
#: not "a small cache", it is ``--cache-ram 0``, which turns the host prompt
#: cache OFF -- and a starved cache still recovers some evicted prefixes, while
#: no cache recovers none. So the Nth resident onto a full pool gets this rather
#: than nothing, and the spawn logs a warning with the numbers, because past
#: that point the pool is an intention rather than a bound.
CACHE_RAM_MIN_GRANT_MIB = 4096

APP_NAME = "studioforge"


def explain_validation_error(exc: BaseException, lines: Mapping[str, int] | None = None) -> str:
    """One ``key: reason [got X; allowed: Y; line N]`` per problem, no pydantic boilerplate.

    ``str(ValidationError)`` carries the offending input dict (secrets included)
    and a docs URL; a person fixing ``config.yaml`` by hand (or reading a panel
    toast) needs the key, what was found, what is allowed and where. ``lines``
    (:func:`studioforge.config_explain.map_file`) supplies the line numbers. A
    model-level validator reports the section it guards (``server``) and names
    the exact key in its own message.
    """
    try:
        from studioforge.config_explain import problems

        found = problems(exc, lines)
    except Exception:  # noqa: BLE001 - never let the explanation hide the error
        return str(exc)
    return "; ".join(f"{key}: {reason}" for key, reason in found) or str(exc)


def _checkout_data_dir() -> Path | None:
    """``<repo>/data`` when this package is running from a source checkout.

    A checkout is recognised by a ``pyproject.toml`` two levels above this
    module (``<repo>/src/studioforge/config.py``). An installed wheel lives in
    site-packages, where that file does not exist, so a packaged install still
    gets the platform directory D7 describes -- and an editable checkout keeps
    its data next to itself, where ``.gitignore`` covers it and where the
    launchers, the justfile and the docs all agree it is.
    """
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file() and (root / "src" / APP_NAME).is_dir():
        return root / "data"
    return None


def default_data_dir() -> Path:
    """Where the data directory lives, in one sentence.

    ``SF_DATA_DIR`` if it is set; else ``<repo>/data`` when running from a
    source checkout; else the platform data directory
    (``%LOCALAPPDATA%\\studioforge`` / ``~/.local/share/studioforge``).

    Holds engines/, logs/, registry.sqlite3 and config.yaml -- everything that
    must survive an app self-update, which is why it is never *inside* a
    release directory (DECISIONS.md D7).
    """
    env = os.environ.get("SF_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    checkout = _checkout_data_dir()
    if checkout is not None:
        return checkout
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    base_path = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base_path / APP_NAME


def lmstudio_model_dir_candidates() -> list[Path]:
    """Probe order for an existing LM Studio model library.

    LM Studio records a relocated library in ``settings.json``
    (``downloadsFolder``), which is checked first -- users with models on a
    second drive are the common case, and the default path is then empty.
    """
    candidates: list[Path] = []
    home = Path.home()
    settings = home / ".lmstudio" / "settings.json"
    if settings.is_file():
        try:
            data = json.loads(settings.read_text(encoding="utf-8"))
            folder = data.get("downloadsFolder")
            if isinstance(folder, str) and folder.strip():
                candidates.append(Path(folder))
        except Exception:
            pass
    candidates.append(home / ".lmstudio" / "models")
    candidates.append(home / ".cache" / "lm-studio" / "models")
    if os.name == "nt":
        profile = os.environ.get("USERPROFILE")
        if profile:
            candidates.append(Path(profile) / ".lmstudio" / "models")
    seen: set[Path] = set()
    unique: list[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.expanduser()
        except Exception:
            continue
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def detect_model_dir() -> Path | None:
    """First candidate directory that exists and contains at least one GGUF."""
    for candidate in lmstudio_model_dir_candidates():
        if not candidate.is_dir():
            continue
        try:
            next(candidate.rglob("*.gguf"))
        except StopIteration:
            continue
        except OSError:
            continue
        return candidate
    # Fall back to an existing-but-empty LM Studio dir so new downloads land
    # where LM Studio will also see them.
    for candidate in lmstudio_model_dir_candidates():
        if candidate.is_dir():
            return candidate
    return None


#: A TCP port. ``0`` is excluded on purpose: "pick any free port" is meaningless
#: for a server whose clients are configured with the number.
Port = Annotated[int, Field(ge=1, le=65535)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]


TlsMode = Literal["off", "self_signed", "cert"]


class TlsConfig(BaseModel):
    """HTTPS for the gateway, the control panel and the watchdog (one setting for all three)."""

    #: ``off`` serves plain HTTP (fine on loopback). ``self_signed`` generates a
    #: certificate into the data directory on first use and shows its SHA-256
    #: fingerprint in the panel and `/api/status`. ``cert`` serves the PEM files
    #: named by ``cert_file`` and ``key_file``.
    mode: TlsMode = "off"
    #: PEM certificate (chain) for ``mode: cert``.
    cert_file: Path | None = None
    #: PEM private key for ``mode: cert``.
    key_file: Path | None = None

    @model_validator(mode="after")
    def _cert_needs_files(self) -> TlsConfig:
        if self.mode == "cert" and (self.cert_file is None or self.key_file is None):
            raise ValueError(
                "server.tls.mode=cert needs both server.tls.cert_file and server.tls.key_file"
            )
        return self


#: ``server.min_password_length``: the default (the floor every release before
#: this setting enforced) and the range a configured value must stay in.
MIN_PASSWORD_LENGTH_DEFAULT = 10
MIN_PASSWORD_LENGTH_FLOOR = 4
MIN_PASSWORD_LENGTH_CEILING = 128


class ServerConfig(BaseModel):
    #: Address the OpenAI-compatible gateway (/v1, /api, /mcp) binds to. The
    #: default is loopback: nothing is reachable from the network until you
    #: choose to expose it (`studioforge setup`, or set this to 0.0.0.0), and a
    #: non-loopback bind refuses to start without an owner account or admin key.
    host: str = "127.0.0.1"
    port: Port = 1234  # LM Studio's default port: OpenClaw only changes the host
    #: DEPRECATED (2.0): the single shared key. It keeps working and is mirrored
    #: into the key table as an admin key named "legacy"; create named, scoped,
    #: revocable keys with `studioforge keys create` instead.
    #:
    #: A NEW key must be at least :data:`MIN_API_KEY_LENGTH` (16) characters
    #: (enforced when it is set through ``apply_overrides``, i.e. PATCH
    #: /api/config, MCP/GUI/CLI config edits). An older config.yaml holding a
    #: shorter key (6+, the old floor) still loads: refusing it at start-up
    #: would take the server down for a key that already works. The floor of 6
    #: stays everywhere because the log-redaction processor ignores shorter
    #: values and an unredactable key can surface inside a logged command line.
    api_key: str | None = Field(default=None, min_length=6)
    #: Origins allowed to call the API from a browser. Empty (the default) allows
    #: none: non-browser clients are unaffected. Also the Origin allowlist for the
    #: MCP endpoints, together with loopback pages.
    cors_origins: list[str] = Field(default_factory=list)
    cors_allow_credentials: bool = False
    #: Set when a reverse proxy or ``tailscale serve`` forwards to this server.
    #: Every proxied client then arrives from a loopback peer, so the "caller on
    #: this machine is a local admin" shortcut would admit all of them. With
    #: this on, the shortcut is off: every box-changing request needs a real
    #: credential (an owner session or an admin key).
    behind_proxy: bool = False
    #: Extra ``Host`` header values (host, host:port, or a URL; without a port
    #: an entry matches any port) accepted as "this
    #: server" for the same-machine admin shortcut, beyond the loopback
    #: literals and the hosts of ``cors_origins``. A request whose ``Host`` is
    #: none of those is not local, whatever its peer address says: that is the
    #: DNS-rebinding shape (a page on ``evil.test`` resolving to 127.0.0.1).
    allowed_hosts: list[str] = Field(default_factory=list)
    #: HTTPS settings shared by the gateway, the panel and the watchdog.
    tls: TlsConfig = Field(default_factory=TlsConfig)
    drain_timeout_s: NonNegativeFloat = 30.0
    request_timeout_s: PositiveFloat = 900.0
    #: Answer every response with ``Server: StudioForge/<version>`` and
    #: ``X-Request-Id``, and every response a model produced with ``X-SF-Model``
    #: and ``X-SF-Engine``. On by default (D90): it is how a client, a log and a
    #: bug report say which server, model and build answered. Off removes all four.
    identity_headers: bool = True
    #: Serve ``GET /api/capabilities?brief=true`` (product, version, feature
    #: names, decision numbers) without a key. The full report stays ``read``
    #: scope. Off makes the brief form need a key like the rest.
    public_capabilities_brief: bool = True
    #: Shortest password a NEW owner/admin account password may have: account
    #: creation and password changes (API, CLI, panel, setup wizard, the
    #: ``RESET_LOGIN`` file). Existing passwords are never re-checked, and API
    #: keys keep their own 16-character minimum. Below the default of 10 is a
    #: deliberate weakening for a server nobody outside a trusted network can
    #: reach: ``studioforge doctor`` warns about it, and the running server
    #: accepts a change only from this machine with an admin credential
    #: (:data:`LOCAL_ONLY_CONFIG_PATHS`), so set it in ``config.yaml``.
    min_password_length: int = Field(
        default=MIN_PASSWORD_LENGTH_DEFAULT,
        ge=MIN_PASSWORD_LENGTH_FLOOR,
        le=MIN_PASSWORD_LENGTH_CEILING,
    )

    @model_validator(mode="after")
    def _no_credentialed_wildcard_cors(self) -> ServerConfig:
        """``["*"]`` + ``allow_credentials`` is the one CORS pair browsers treat
        as "any website may make credentialed requests here". The shipped default
        (empty allowlist, credentials off) is safe; flipping credentials on with
        a wildcard would silently open the API to every page the operator
        visits. Refuse the pair at load time (WP17 review, open item 1).
        """
        if self.cors_allow_credentials and any(o.strip() == "*" for o in self.cors_origins):
            raise ValueError(
                "server.cors_allow_credentials=true requires explicit server.cors_origins "
                "(no '*'): a credentialed wildcard lets any website call this API as you"
            )
        return self


class GuiConfig(BaseModel):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: Port = 8080
    refresh_interval_s: PositiveFloat = 2.0


class WatchdogConfig(BaseModel):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: Port = 1235
    poll_interval_s: PositiveFloat = 10.0
    health_timeout_s: PositiveFloat = 5.0
    wedged_after_failures: PositiveInt = 3


#: config.yaml is rewritten while the watchdog may have it open for reading.
_SAVE_RETRIES = 6
_SAVE_RETRY_DELAY_S = 0.05


class ModelsConfig(BaseModel):
    dir: Path | None = None
    extra_dirs: list[Path] = Field(default_factory=list)
    default_ctx: PositiveInt = 8192
    #: Idle countdown for a load that names no tier and has no per-tier entry:
    #: 10 minutes since the last request against it. A load with no priority
    #: is a background load (D46), and a background model nobody has asked
    #: for in ten minutes is VRAM somebody else could use. 0 = never unload.
    default_ttl_s: NonNegativeInt = 600
    #: Idle TTL per load tier (1 chat / 2 agent / 3 background), consulted
    #: between a model's own ``settings.ttl_s`` and ``default_ttl_s``. 0 means
    #: never unload, as everywhere else.
    #:
    #: Shipped policy (2026-09-09): the chat model and an agent's model idle
    #: out after 15 minutes without a request; background work -- and every
    #: load that gave no priority at all -- after 10. "Idle" is measured from
    #: the last inference request against the instance, never from the load.
    #: Before this the map shipped empty and every tier fell through to a
    #: 30-minute default, which on a four-card box kept yesterday's 27B warm
    #: while today's render was refused for VRAM. Set a tier to 0 to pin a
    #: whole tier; set ``settings.ttl_s`` on one model to price it alone.
    ttl_by_priority: dict[int, int] = Field(default_factory=lambda: {1: 900, 2: 900, 3: 600})
    #: One idle timer for every model whose duration nobody stated (D75). Off
    #: (``None``) by default, which keeps the ladder above exactly as it was.
    #: Set, it replaces BOTH ``ttl_by_priority`` and ``default_ttl_s`` for any
    #: model with no ``settings.ttl_s`` and no pin -- whatever tier it loaded
    #: at -- and a request's own ``ttl`` is honoured as stated, past the tier
    #: ceiling D61 put on it: a duration somebody specified always wins over
    #: this default, and only an unspecified one falls back to it. Seconds of
    #: idle time since the last request, as for every other timer; 0 is not
    #: accepted (it would mean "never", the opposite of the setting's point --
    #: leave it unset, or pin the model).
    auto_unload_idle_s: PositiveInt | None = None
    # "auto": the planner picks per model rather than forcing one type on the
    # whole library. At long context the KV cache dwarfs the weights, so the
    # right trade differs per model -- a 27B reaches native 262144 on f16 and
    # needs no quantization at all, while a 31B dense only reaches 65536 even
    # at q8_0. Auto keeps full-quality KV wherever it is affordable.
    default_kv_cache_type: KvCacheType = "auto"
    # "auto": the planner sizes the slot count per model and per placement (see
    # DECISIONS.md D17) instead of forcing every load to one conversation. An
    # explicit integer -- here, per model, or per request -- is still honoured
    # verbatim (the D14 "explicit value is honoured" invariant), and 1 keeps the
    # old behaviour exactly.
    default_parallel: int | Literal["auto"] = "auto"
    #: Per-slot context the parallel estimator assumes when nothing else says.
    #: Only used to *size* the slot count and to build the catalog's
    #: loading-options table; it never overrides a planned or explicit ctx_size.
    ctx_per_slot_default: PositiveInt = 32768
    # "on" rather than "auto": flash attention is a large KV-bandwidth and
    # memory win and is supported on every GPU from Ampere (sm_80) up, which
    # is all of this rig. "auto" defers the same decision to the engine and
    # has been observed to decline it. tune_for_hardware drops this back to
    # "auto" if a pre-Ampere card is ever detected.
    default_flash_attn: FlashAttn = "on"
    default_cache_reuse: NonNegativeInt = 256  # prompt-cache reuse: the OpenClaw latency win
    #: ``--ctx-checkpoints`` for a model whose cache cannot be rolled back -- a
    #: sliding-window ("iswa") or hybrid (recurrent) model -- when its own
    #: settings name none (D72). Such a model can only resume a changed
    #: prompt from a checkpoint, and each one copies the slot's sliding-window
    #: cells into HOST RAM: about 800 MiB at f16 for a Gemma-4-shaped 31B, so
    #: the engine's 32 can hold ~25 GiB per slot. The engine already makes one
    #: at every user-message start it needs, so 8 keeps the recent history
    #: covered at a quarter of that. ``None`` passes nothing (the engine's 32);
    #: full-attention models never make checkpoints and get no flag either way.
    auto_ctx_checkpoints: NonNegativeInt | None = 8
    #: ``--checkpoint-min-step`` for the same models (D72). ``None`` -- the
    #: shipped value -- passes nothing and keeps the engine's 8192: the last
    #: user message and the end of every prompt are checkpointed whatever the
    #: spacing, which is where a chat's next turn diverges, so a denser spacing
    #: buys little and costs host RAM per checkpoint.
    auto_checkpoint_min_step: NonNegativeInt | None = None
    # "none" keeps a reasoning model's thoughts inline in message.content.
    # llama.cpp's default ("auto") splits them into reasoning_content and leaves
    # content empty, which reads as an empty reply to every OpenAI client.
    default_reasoning_format: Literal["none", "deepseek", "deepseek-legacy"] = "none"
    # Reasoning models spend their budget thinking before answering, so the
    # ordinary default truncates the chain of thought AND the visible answer.
    # Applied only when a thinking model has no explicit ctx_size, clamped to
    # the model's trained window and to what actually fits.
    thinking_default_ctx: PositiveInt = 32768
    # What every model AIMS for when nobody asks for a specific size. The
    # planner walks down from here -- halving -- to the largest window that
    # actually fits in VRAM, never below ``default_ctx``. Agent workloads
    # (OpenClaw) carry long tool transcripts and run out of room at 8k, so the
    # aim is high and the step-down is what keeps big models loadable.
    target_ctx: PositiveInt = 1048576
    # Pinned models are loaded at startup AND kept resident: the reconciler
    # reloads one that goes down -- crash past max_restarts, a failure, a pin
    # set while unloaded -- unless a caller explicitly unloaded it (D41).
    # Turning this off reduces a pin to "no idle TTL, never evicted".
    auto_load_pinned: bool = True
    # Served when a request omits "model", or names one of DEFAULT_MODEL_ALIASES
    # ("local-model", "default", "auto"). LM Studio clients send "local-model"
    # as a fallback, so 404-ing it breaks them for no good reason.
    default_model: str | None = None
    # Load the default model at startup so the first request is not also the
    # first (slow) load.
    preload_default_model: bool = False
    #: GiB a download must leave free on the models volume once everything
    #: queued has landed; a download that would cut below it is refused
    #: (insufficient_disk). Never lower than 10 GiB whatever this says (D93).
    download_min_free_gb: NonNegativeInt = 10

    # NOTE: ``max_loaded`` was removed. It was declared here and never read by
    # anything, so it read as a working cap while VRAM was the only real limit
    # -- a config key that silently does nothing is worse than no key at all.
    # An existing config.yaml carrying it still loads: pydantic ignores unknown
    # keys on this model, so no migration is needed.

    @field_validator("default_parallel")
    @classmethod
    def _sane_parallel(cls, v: int | str) -> int | str:
        if isinstance(v, str):
            if v != "auto":
                raise ValueError("models.default_parallel must be a positive int or 'auto'")
            return v
        if v < 1:
            raise ValueError("models.default_parallel must be >= 1")
        return v

    @field_validator("ttl_by_priority")
    @classmethod
    def _check_ttl_by_priority(cls, v: dict[int, int]) -> dict[int, int]:
        # The tier set is hardcoded rather than imported from
        # core/priority.py: config sits below core in the dependency direction
        # (docs/DEVELOPMENT.md) and must not import from it, so the two are
        # kept in step by hand.
        for tier, ttl in v.items():
            if tier not in (1, 2, 3):
                raise ValueError(
                    f"models.ttl_by_priority keys must be a tier -- 1 (chat), "
                    f"2 (agent) or 3 (background); got {tier}"
                )
            if ttl < 0:
                raise ValueError(
                    f"models.ttl_by_priority[{tier}] must be >= 0 seconds "
                    f"(0 means never unload); got {ttl}"
                )
        return v

    @field_validator("dir")
    @classmethod
    def _dir_is_not_a_file(cls, v: Path | None) -> Path | None:
        # A missing directory is fine (it may be created, or be on a drive not
        # mounted yet); a path that exists and is a *file* can never be a
        # library, and scanning it silently found nothing.
        if v is not None and Path(v).is_file():
            raise ValueError(f"models.dir points at a file, not a directory: {v}")
        return v


class GpuConfig(BaseModel):
    """Hardware detection (``core/gpu.py``)."""

    #: ``auto`` (default) = NVML -> ROCm -> Vulkan -> Metal, first one that
    #: lists a GPU wins; an NVIDIA box with a working driver always gets NVML.
    #: Force one backend to skip the others (``SF_GPU_PROBE`` is the env
    #: equivalent and applies only while this stays ``auto``). Restart required.
    backend: GpuBackendChoice = "auto"

    #: Seconds a ROCm / Vulkan / Metal probe result is reused before the vendor
    #: tool (``amd-smi``, ``vulkaninfo``, ``system_profiler``) runs again. The
    #: status page, ``/metrics`` and the planner all ask about once a second, so
    #: without this each of those polls would spawn a subprocess. NVML is a
    #: library call and is not cached. ``0`` re-queries on every call. Restart
    #: required.
    probe_cache_s: NonNegativeFloat = 2.0
    #: Most seconds one call waits for a vendor tool. Past it the call returns
    #: the last good answer (or "no GPUs" if there is none) and the tool keeps
    #: running in the background, so a hung tool cannot stall a request. Restart
    #: required.
    probe_timeout_s: PositiveFloat = 15.0


class EngineConfig(BaseModel):
    pinned_tag: str = "b10425"
    cuda_variant: str = "auto"  # e.g. "12.4" / "13.3" / "auto"
    keep_versions: PositiveInt = 3
    allow_source_build: bool = True
    repo: str = "ggml-org/llama.cpp"
    #: Let a model whose architecture the default engine certainly does not
    #: include use another installed build that does (D98). A model that loads on
    #: the default engine is never moved. Off: such a model is refused, with the
    #: build to pin named in the error.
    auto_select: bool = True
    #: Who may add an engine that is not an official release (a fork, a URL, a
    #: build on this machine): ``local`` -- an admin on this machine, the default;
    #: ``admin`` -- any admin key, also over the network; ``off`` -- nobody. An
    #: engine is a program this server runs, so ``admin`` makes every admin key
    #: able to run code here.
    custom_engines: Literal["local", "admin", "off"] = "local"
    #: Which upstream release the update check recommends (D62). Upstream
    #: publishes two kinds of release: a ``bNNNN`` build for nearly every merge
    #: (every one flagged prerelease, D49-1) and, every few weeks, a ``vX.Y.Z``
    #: version release whose only asset is ``nightly-tag.txt`` -- a one-line
    #: pointer to the build it blesses (``v0.4.0`` -> ``b10809``, ``v0.3.0`` ->
    #: ``b10621``, read 2026-09-09). ``stable`` recommends that build; ``latest``
    #: recommends the newest build with an asset this box can install, which
    #: is what the check always did before. Both are always reported; the
    #: channel only decides which one the Install button and ``engine --update``
    #: act on. Stable by default because a build upstream blessed is the one an
    #: unattended box should move to on its own.
    update_channel: EngineUpdateChannel = "stable"
    smoke_test_timeout_s: PositiveFloat = 180.0

    #: ``--cache-ram``: host-RAM prompt cache, in MiB. Costs no VRAM (measured:
    #: identical VRAM at 8192 and 32768) and is quality-neutral -- it only lets
    #: the engine keep evicted prompt prefixes in system memory instead of
    #: recomputing them, which is exactly the OpenClaw pattern of re-sending a
    #: long, near-identical agent prompt. ``0`` disables it; ``-1`` is the
    #: engine's "no limit".
    #:
    #: The two settings have deliberately different scopes (D50). ``"auto"`` is
    #: a **machine-wide pool** -- 25% of system RAM capped at 32 GiB, divided
    #: among the live children, each spawn granted what the others are not
    #: holding (floored at :data:`CACHE_RAM_MIN_GRANT_MIB`). An explicit integer
    #: is **per child, verbatim**: the operator named a number, so every child
    #: gets that number and the total is theirs to reason about -- D14's "an
    #: explicit value is honoured" outranks our arithmetic. Only the automatic
    #: setting ever claimed the box could not swap because of it, so only the
    #: automatic setting has to make that true.
    cache_ram_mb: int | Literal["auto"] = "auto"
    #: ``-ub/--ubatch-size`` default for every model that does not set its own.
    #: ``None`` leaves the engine's 512. Raising it buys prompt-processing
    #: speed for compute-buffer VRAM -- measured on a 1.5B on one RTX 3090 with
    #: a 5166-token prompt: 512 -> 15232 tok/s at 1492 MiB, 1024 -> 17307 tok/s
    #: at 1562 MiB, 2048 -> 18061 tok/s at 1702 MiB. The planner charges that
    #: growth per device (``planner.ubatch_scratch_bytes``, D40), so raising it
    #: costs context rather than risking an OOM; it stays unset because it is a
    #: VRAM-for-prefill trade the operator should make knowingly, not a default.
    #:
    ubatch_size: PositiveInt | None = None
    #: The ``-ub`` a *many-slot* launch gets when nothing above is set. D38 §5
    #: measured a bigger micro-batch as pure prefill speed (1024 was +13.6%),
    #: and left it off only until the planner could charge its compute buffer;
    #: D40 made the estimate ubatch-aware, so the automatic raise is now safe --
    #: the error direction is a refused context, never an OOM. Applied above
    #: four slots (the "many slots" line the batch size already uses), where a
    #: large combined prefill is exactly what a bigger micro-batch helps; a
    #: single-stream load stays byte-identical at the engine default. ``None``
    #: turns the automatic raise off entirely.
    ubatch_many_slots: PositiveInt | None = 1024
    #: ``-bs/--backend-sampling``: run sampling on the GPU. Faster, but marked
    #: EXPERIMENTAL by b10425 and silently downgraded to CPU sampling under
    #: ``--split-mode tensor``. Off by default under the quality-first rule --
    #: only features that are lossless *and* not experimental ship enabled.
    backend_sampling: bool = False

    #: STRICT_GPU (default on). With it on, every load is fully resident on the
    #: GPU: ``--n-gpu-layers 999 --fit off`` are always passed and the
    #: CPU-offload flags (``--cpu-moe``, ``--n-cpu-moe``, ``--no-kv-offload``,
    #: ``--override-tensor`` ...) are refused. Turning it off does NOT change
    #: any model by itself: it only makes the per-model, off-by-default
    #: ``allow_partial_cpu_offload`` preset flag effective, and even then only
    #: ``--n-cpu-moe`` and ``--no-kv-offload`` become legal. ``-ngl 999`` and
    #: ``--fit off`` are passed either way. See ``docs/ENGINES.md``.
    strict_gpu: bool = True
    #: Which backend to prefer when more than one is installed and benchmarked
    #: for a GPU (see :data:`EnginePreference`). Only consulted by
    #: ``core.backend_select.select_backend``; nothing benchmarks on its own.
    preference: EnginePreference = "balanced"
    #: Refuse to install an engine archive that has no published SHA-256. Off
    #: by default: llama.cpp does not publish a checksum for every release, and
    #: the unverified install is recorded (``verified: false``) and warned
    #: about rather than silent. Turn on for a hardened box.
    require_verified: bool = False
    #: No-GPU staging mode (D85). ``true`` launches a stub ``llama-server``
    #: (``studioforge.testing.stub_llama_server``) for every load instead of a
    #: real engine, with no download and no engine install, so a staging
    #: instance can exercise every API and MCP flow without touching a GPU.
    #: Refused at start-up unless the GPU probe is the fake one
    #: (``gpu.backend: fake``, or ``SF_GPU_PROBE=fake`` while that is ``auto``):
    #: it can never run against real cards. Off by default and not for
    #: production; see ``docs/DEVELOPMENT.md``.
    stub: bool = False

    @field_validator("cache_ram_mb")
    @classmethod
    def _sane_cache_ram(cls, v: int | str) -> int | str:
        if isinstance(v, str):
            if v != "auto":
                raise ValueError("engine.cache_ram_mb must be an int (MiB), -1, 0, or 'auto'")
            return v
        if v < -1:
            raise ValueError("engine.cache_ram_mb must be >= -1 (-1 = no limit, 0 = disabled)")
        return v


def resolve_cache_ram_mb(value: int | str) -> int | None:
    """Turn ``engine.cache_ram_mb`` into a MiB budget.

    An integer is the operator's own per-child number and comes back verbatim.
    ``"auto"`` resolves to the **whole pool** the live children share (D50), not
    to one child's grant -- :func:`grant_cache_ram_mib` divides it. Splitting the
    two keeps the "how big is the budget" question (needs psutil, answers the
    same every time) apart from the "whose turn is it" question (needs the live
    instance table, answers differently on every spawn), so only the second one
    needs a supervisor to test.

    ``None`` means "pass nothing" -- reserved for a value we cannot resolve, so
    the engine keeps its own default rather than being handed a guess.
    """
    if isinstance(value, int):
        return value
    try:
        import psutil

        total_mib = int(psutil.virtual_memory().total // (1024 * 1024))
    except Exception:  # pragma: no cover - psutil is a hard dep, but never fail here
        return CACHE_RAM_AUTO_FALLBACK_MIB
    if total_mib <= 0:  # pragma: no cover - defensive
        return CACHE_RAM_AUTO_FALLBACK_MIB
    return max(1024, min(CACHE_RAM_AUTO_MAX_MIB, int(total_mib * CACHE_RAM_AUTO_FRACTION)))


def grant_cache_ram_mib(pool_mib: int, held_mib: int) -> int:
    """One child's share of the automatic ``--cache-ram`` pool, in MiB (D50).

    ``held_mib`` is what the OTHER live children were already granted, so the
    arriving child gets what is left. Two things make that not quite a plain
    subtraction:

    * The result is floored at :data:`CACHE_RAM_MIN_GRANT_MIB`, because the
      alternative at the bottom of the pool is ``--cache-ram 0``, which does not
      mean "a tiny cache" -- it switches the host prompt cache off. A starved
      cache recovers some evicted prefixes; no cache recovers none. The floor is
      therefore a deliberate, bounded over-commit, and the caller warns when it
      bites, rather than an accounting error.
    * Negative ``held_mib`` (an unlimited ``-1`` grant that leaked into the sum,
      say) is clamped to zero: nobody may hand out MORE than the pool by holding
      a negative share.

    Pure arithmetic on purpose -- no config, no instance table -- so the sharing
    rule can be tested without standing up a supervisor.
    """
    return max(CACHE_RAM_MIN_GRANT_MIB, pool_mib - max(0, held_mib))


class QuantAffinity(BaseModel):
    """Hardware affinity for a quantization family.

    ``mode="prefer"`` steers placement toward capable GPUs but still allows the
    others; ``mode="require"`` refuses to place the model anywhere else.
    """

    min_compute_capability: str = "0.0"
    mode: Literal["prefer", "require"] = "prefer"

    @property
    def min_cc_tuple(self) -> tuple[int, int]:
        try:
            major, _, minor = self.min_compute_capability.partition(".")
            return (int(major), int(minor or 0))
        except ValueError:
            return (0, 0)


def default_quant_affinity() -> dict[str, QuantAffinity]:
    """Measured defaults for FP4 quant families.

    Benchmarked on the reference rig (RTX 5090 sm_120 vs RTX 3090 sm_86,
    gemma-4-31B, llama.cpp b10425), prompt processing at 512 tokens::

        NVFP4 : 5992 tok/s on sm_120  vs   987 tok/s on sm_86   (6.1x)
        Q4_0  : 4109 tok/s on sm_120  vs  1367 tok/s on sm_86   (3.0x)

    NVFP4 gets roughly double the relative Blackwell speedup, i.e. real native
    FP4 tensor-core acceleration. Crucially it still *runs* on Ampere -- so this
    is a preference, not a hardware requirement. It is worth steering, though:
    on Ampere the NVFP4 build is ~28% SLOWER at prompt processing than a plain
    Q4_0 of the same model, so an FP4 file placed on a 3090 is a bad trade
    unless nothing else is free.
    """
    return {
        "NVFP4": QuantAffinity(min_compute_capability="12.0", mode="prefer"),
        "MXFP4": QuantAffinity(min_compute_capability="12.0", mode="prefer"),
    }


class MonitorConfig(BaseModel):
    """The live run monitor (D95). Off for every load that does not ask for it."""

    #: Master switch. Off, no load is monitored whatever it asks for and the
    #: monitor routes say so; on (the default), a load is monitored only when it
    #: passes ``monitor`` or someone enables it on the loaded model.
    enabled: bool = True
    #: Seconds between two checks of one monitored model. Each check samples the
    #: child's ``/slots`` and VRAM; a fix (if enabled) reloads the model.
    interval_s: int = Field(default=300, ge=30, le=86400)
    #: Per-stream generation below this many tok/s is ``slow_generation``.
    min_gen_tps: NonNegativeFloat = 5.0
    #: Per-stream generation under this fraction of the run's own healthy
    #: baseline (its first measured checks) is ``slow_generation`` too.
    slow_fraction: float = Field(default=0.4, gt=0.0, lt=1.0)
    #: Per-stream generation under this fraction of the speed the run had
    #: *before* the monitor attached (llama.cpp's lifetime counters), while no
    #: more streams are busy than it averaged then, is ``slow_generation`` too
    #: (D97): fewer streams never make each one slower, so this catches a run
    #: that degraded before or as the monitor started watching it.
    history_slow_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    #: A card of the placement with less free memory than this is ``card_full``.
    min_free_mb: NonNegativeInt = 768
    #: Checks in a row with slow generation before a fix is applied. Memory
    #: pressure (``card_full``/``vram_overrun``) acts on the first check.
    strikes_to_fix: int = Field(default=2, ge=1, le=20)
    #: Seconds after a fix before another one may run on the same model.
    fix_cooldown_s: NonNegativeInt = 600
    #: Fixes one monitored load may apply in total before it only reports.
    max_fixes: int = Field(default=3, ge=0, le=50)
    #: The fewest slots ``drop_slots`` may leave (a load may raise it).
    min_slots: int = Field(default=1, ge=1)
    #: The least context per slot ``drop_context`` may leave (a load may raise it).
    min_ctx_per_slot: int = Field(default=8192, ge=512)
    #: Reports kept in memory per model for ``GET /api/models/{id}/monitor``.
    history: int = Field(default=48, ge=1, le=10000)
    #: Append every check to ``<data_dir>/logs/monitor.jsonl``, so planned vs
    #: actual and the throughput of each run survive the process for tuning.
    report_file: bool = True


class PlannerConfig(BaseModel):
    headroom_fraction: float = Field(default=0.10, ge=0.0, lt=0.9)
    #: System memory (commit charge) that a model load must leave free, in GiB (D111). On Windows
    #: what a model takes on the cards also counts against the commit limit, and when that is
    #: reached the next small allocation of ANY process fails: this server died of one twice.
    #: ``0`` never refuses a load for it. A system without a commit limit is not affected.
    min_commit_free_gb: NonNegativeFloat = 4.0
    on_insufficient: Literal["evict", "reject"] = "evict"
    # Compute/graph buffers scale with batch and model width; calibrated against
    # observed loads and refined by predicted-vs-actual logging. See DECISIONS.md.
    compute_overhead_fraction: NonNegativeFloat = 0.06
    compute_overhead_floor_mb: NonNegativeInt = 400
    cuda_context_mb: NonNegativeInt = 300  # per-GPU CUDA context + cuBLAS workspace
    image_tokens_default: PositiveInt = 1024
    mmproj_compute_mb: NonNegativeInt = 512
    prefer_single_gpu: bool = True
    #: Put the whole loop of a looped stack (inkling2_loop) on the last card (D95).
    #: Faster when it fits (+69% single-stream on the 3090 pair), but the last
    #: card's compute buffer at long context is not yet estimated well, so it is
    #: off by default and looped models get the weights+cache balanced split.
    loop_contained_split: bool = False
    #: Whether a layer split may mix GPU generations (Blackwell with Ampere).
    #:
    #: A layer split pipelines the model across its cards, so every token pays
    #: the slowest card's latency and the sync hop between generations; this
    #: rig measured a mixed 5090+3090 split at roughly half the speed of a
    #: same-generation pair (D51's note, D38). ``"fallback"`` (the default)
    #: tries every same-generation placement -- the 5090 pair, then the 3090
    #: pair -- before any mixed one, and a mixed placement carries a note
    #: saying so; ``"never"`` refuses a mixed placement outright, which on a
    #: 2x32 GB + 2x24 GB box means a 123B model that needs all four cards is
    #: refused with the reason named; ``"any"`` is the pre-2026-09-09 order
    #: (compute capability, then free VRAM, mixed pairs before the slower
    #: pair). A per-model ``device_override`` names its cards and is never
    #: second-guessed by this setting.
    mixed_generation_split: Literal["fallback", "never", "any"] = "fallback"
    #: Trust what a configuration MEASURED last time over what the formula
    #: computes for it (D51).
    #:
    #: The planner has recorded predicted-vs-actual VRAM per load since D18 and
    #: nothing read it back at plan time: the only feedback loop was one global
    #: ``compute_overhead_fraction`` calibrated once at startup. A single
    #: scalar cannot fix two signs at once, and the live rig had both open on
    #: 2026-08-30 -- Dark-Scarlett-27B measured 4% ABOVE its estimate while
    #: Gemma-4-E4B measured 8202 MB against a predicted 13377 (ratio 0.613),
    #: and the planner predicted 13377 again twelve seconds after that
    #: observation landed. E4B-style architectures (per-layer embeddings, KV
    #: sharing) are simply not what the generic formula describes, and a 5 GB
    #: phantom on a 24 GB card refuses a co-residency that fits or forces a
    #: mixed-generation split measured here at half speed.
    #:
    #: With this on, a plan whose model, context, slots, KV cache types and
    #: device COUNT all match a clean successful observation takes that
    #: measurement plus 10% instead, clamped to 0.60-1.30 of the formula's own
    #: answer so a fluke or a contaminated row can move the estimate but never
    #: replace it. Only per-device per-pid rows are eligible; the pre-D40
    #: history in the same table is unreadable and stays unread. Off makes the
    #: whole feature inert -- no lookup, no note, formula only.
    observed_correction: bool = True
    #: Refuse, after the fact, a load that measured over its plan and left a
    #: card inside ``headroom_fraction`` (D92). On Windows an over-full card does
    #: not fail: WDDM pages the child's memory and the model serves at a small
    #: fraction of its speed with no error (2026-11-25: 5 tok/s instead of ~120
    #: for ten hours). With this on, such a load is unloaded at once and the
    #: caller gets a 507 naming the card; the measurement is kept, so the next
    #: plan of that configuration is corrected from it (D51). Off restores the
    #: old warn-and-serve behaviour.
    post_load_headroom_check: bool = True
    #: Whether the sweep may relocate an idle resident whose placement went
    #: stale (D42) -- e.g. still sharing a card with another model long after
    #: the layout that forced it is gone. ``"auto"`` reloads it onto the
    #: strictly better placement when the whole box is quiet; ``"suggest"``
    #: only logs the opportunity; ``"off"`` never looks. A relocation drops
    #: that model's prompt cache, which is why it waits for real idleness.
    rebalance: Literal["auto", "suggest", "off"] = "auto"
    #: What the catalog optimises for when it names one load per model (D36).
    #:
    #: ``"quality"`` (the default): the best KV cache quality that reaches the
    #: context floor, then the largest context at that quality, then whatever
    #: slots still fit. ``"throughput"`` is D20's original rule -- the largest
    #: context at or above the floor, preferring one that also sustains two
    #: slots. The two disagree exactly where the user cares: on this rig the
    #: quality rule takes 131072 tokens with an f16 cache over 262144 with a
    #: quantized one, and a Gemma-4 measures a KL divergence of 0.108 between
    #: those two caches (see core/kv_sensitivity.py).
    preference: Literal["quality", "throughput"] = "quality"
    # Quant family -> hardware affinity. Keys are matched case-insensitively
    # against the model's quant label. See default_quant_affinity().
    quant_affinity: dict[str, QuantAffinity] = Field(default_factory=default_quant_affinity)

    # --- multi-tenant GPU sharing --------------------------------------
    #: CUDA indices the planner may never place a model on, for a box that also
    #: runs something else on the GPU (ComfyUI, a training job). ``headroom_fraction``
    #: cannot express this: it is a percentage of every card, so reserving one
    #: whole card for a neighbour meant starving all of them. Empty by default --
    #: this is a policy decision, and the shipped default must not make one.
    #: A per-model ``device_override`` still wins (explicit beats policy), with a
    #: warning, because the user naming a device is the user deciding.
    excluded_devices: list[int] = Field(default_factory=list)
    #: CUDA index -> MiB held back on that card, subtracted inside
    #: :meth:`Planner.usable_bytes` alongside the headroom. The softer half of
    #: the same knob: "leave ComfyUI 8 GB on CUDA3" rather than "never touch
    #: CUDA3". Unlike exclusion this applies to forced placements too -- a
    #: reservation is about the *neighbour's* memory, not about our policy.
    reserved_mb: dict[int, int] = Field(default_factory=dict)

    @field_validator("headroom_fraction")
    @classmethod
    def _check_headroom(cls, v: float) -> float:
        if not 0.0 <= v < 0.9:
            raise ValueError("headroom_fraction must be in [0.0, 0.9)")
        return v

    @field_validator("excluded_devices")
    @classmethod
    def _check_excluded(cls, v: list[int]) -> list[int]:
        for index in v:
            if index < 0:
                raise ValueError("planner.excluded_devices entries must be >= 0")
        # Deduplicated and ordered so the value is stable through a save/load
        # round-trip and so a doubled entry cannot read as "extra excluded".
        return sorted(set(v))

    @field_validator("reserved_mb")
    @classmethod
    def _check_reserved(cls, v: dict[int, int]) -> dict[int, int]:
        for index, amount in v.items():
            if index < 0:
                raise ValueError("planner.reserved_mb keys must be CUDA indices >= 0")
            if amount < 0:
                raise ValueError(f"planner.reserved_mb[{index}] must be >= 0 MiB (got {amount})")
        return v


class McpConfig(BaseModel):
    """Model Context Protocol surface.

    The PIN is a **pairing code for the MCP endpoint only**, deliberately
    separate from ``server.api_key``: it is short enough to read off a startup
    banner and type into a client, it is printed in the log on purpose, and it
    grants access to the management tools rather than to inference. The API key
    remains the stronger credential and still works everywhere.
    """

    enabled: bool = True
    path: str = "/mcp"
    #: DEPRECATED (2.0): the eight-digit pairing code. Still accepted on the MCP
    #: endpoints (as an admin credential, with a logged warning) so existing
    #: clients keep working; use a scoped API key instead
    #: (`studioforge keys create --scope admin`). Auto-generated on first run
    #: when empty.
    pin: str | None = None
    pin_required: bool = True
    #: Print the reachable MCP URLs (and the PIN) in the startup banner.
    advertise: bool = True

    @field_validator("path")
    @classmethod
    def _rooted_path(cls, v: str) -> str:
        # Starlette asserts a route path starts with "/"; a bare "mcp" made
        # the mount fail, which the app swallowed as "management MCP not
        # mounted" -- so MCP was silently absent, the PIN was never enforced,
        # and the banner advertised a URL that 404s. Normalise instead.
        cleaned = (v or "").strip()
        if not cleaned or cleaned == "/":
            raise ValueError("mcp.path must be a non-root path such as '/mcp'")
        if not cleaned.startswith("/"):
            cleaned = "/" + cleaned
        return cleaned.rstrip("/") or "/mcp"

    @field_validator("pin")
    @classmethod
    def _sane_pin(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        if len(cleaned) < 6:
            raise ValueError("mcp.pin must be at least 6 characters")
        return cleaned


# ---------------------------------------------------------------------------
# Credential redaction (a leaf: the watchdog may import this module, never api.*)
# ---------------------------------------------------------------------------


#: Minimum length of a ``server.api_key`` set from now on (see ``ServerConfig``).
MIN_API_KEY_LENGTH = 16
REDACTED_PREFIX = "redacted:"


def redact(value: str | None) -> str | None:
    """Constant-shape placeholder for a secret, for logs and config dumps.

    ``redacted:`` plus a fixed eight-character fingerprint (a SHA-256 prefix),
    so two dumps can be compared without disclosing any plaintext character.
    A secret under 16 characters (the eight-digit MCP PIN) gets eight ``*``
    instead: a hash prefix of a short, low-entropy value could be brute-forced
    offline.
    """
    if not value:
        return None
    if len(value) < MIN_API_KEY_LENGTH:
        return REDACTED_PREFIX + "*" * 8
    return REDACTED_PREFIX + hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:8]


#: Every dotted config path whose value is a credential, and must therefore
#: never leave the process in full through a config-dumping surface.
#:
#: ``mcp.pin`` belongs here and was missing from all four dump sites (the
#: ``/api/config`` route, the management-MCP ``get_config`` tool, the watchdog's
#: ``get_config`` tool and ``studioforge config``). Each had grown its own copy
#: of the same two-key redaction, so a third secret had to be remembered four
#: times and was remembered zero. On the shipped default -- ``server.api_key``
#: unset, so the whole API is open -- that turned ``GET /api/config`` into a
#: free read of the PIN that is the ONLY credential on the MCP control plane.
SECRET_CONFIG_PATHS: tuple[tuple[str, str], ...] = (
    ("server", "api_key"),
    ("mcp", "pin"),
    ("hf", "token"),
    ("notices", "webhook_url"),
)


def redact_config_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Replace every credential in a ``Config.to_yaml_dict()`` with a fingerprint.

    Mutates and returns ``data``. Driven by :data:`SECRET_CONFIG_PATHS` so a new
    secret is declared once rather than in every surface that dumps config.
    """
    for section_name, key in SECRET_CONFIG_PATHS:
        section = data.get(section_name)
        if isinstance(section, dict) and section.get(key):
            section[key] = redact(str(section[key]))
    return data


def generate_pin(length: int = 8) -> str:
    """A readable pairing PIN.

    Digits only, and generated with ``secrets`` rather than ``random``: it is a
    credential, even if a short-lived, LAN-scoped one. Eight digits is 10^8 --
    weak against an unthrottled remote attacker, which is exactly why it guards
    only the MCP path and why the API key remains available for stronger auth.
    """
    import secrets

    return "".join(secrets.choice("0123456789") for _ in range(length))


class GatewayConfig(BaseModel):
    child_port_start: Port = 18100
    child_port_end: Port = 18200
    load_timeout_s: PositiveFloat = 600.0
    health_poll_interval_s: PositiveFloat = 0.5
    max_restarts: NonNegativeInt = 3
    restart_backoff_s: NonNegativeFloat = 2.0
    max_images_per_request: NonNegativeInt = 8
    max_image_bytes: PositiveInt = 20 * 1024 * 1024
    # Vision image_url fetches are the one outbound request a CALLER chooses,
    # so by default the server refuses loopback/private/link-local targets: on
    # an open install that made it an unauthenticated probe for anything else
    # on the LAN or tailnet. Turn on only if you genuinely serve images from
    # another box on your own network.
    allow_private_image_hosts: bool = False
    image_fetch_timeout_s: PositiveFloat = 20.0
    max_image_dim: PositiveInt = 2048
    ttl_sweep_interval_s: PositiveFloat = 15.0
    # While a streaming request waits on a JIT load, emit an SSE comment this
    # often so the client's read timeout cannot fire on a load that is
    # progressing. Large models take minutes to page in from disk.
    stream_keepalive_interval_s: PositiveFloat = 5.0
    # Merge a reasoning-only reply into `content` rather than returning "".
    merge_reasoning_into_content: bool = True
    # Deep health probe: a real streamed completion per loaded model. Small and
    # bounded, because a check that can hang is worse than no check.
    deep_probe_timeout_s: PositiveFloat = 20.0
    deep_probe_max_tokens: PositiveInt = 8


class LeasesConfig(BaseModel):
    """GPU-lease vacating (D56): a better class may ASK a tenant to leave."""

    #: How long a holder has, after the vacate request, to release its lease
    #: before the asker's answer degrades from ``409 lease_vacating`` back to
    #: today's plain ``409 lease_conflict``. Long enough for a render to
    #: finish and a ComfyUI ``/free`` to land; short enough that a dead holder
    #: costs a benchmark three minutes, not an afternoon.
    vacate_timeout_s: PositiveFloat = 180.0
    #: The re-ask interval handed to a requester (``retry_after_s`` and the
    #: ``Retry-After`` header) while the holder is vacating.
    vacate_retry_after_s: PositiveFloat = 15.0
    #: Per-request HTTP timeout for the one vacate POST to the holder -- the
    #: ACK budget, not the release window (that is ``vacate_timeout_s``). 30 s,
    #: not 10: a holder that frees VRAM synchronously inside its handler (a
    #: render finishing, a ComfyUI ``/free``) answered late, and a late answer
    #: collapsed the whole window to "undeliverable" for 180 s while the holder
    #: was in fact complying (audit 2026-09-09, F4).
    vacate_callback_timeout_s: PositiveFloat = 30.0
    #: Extra ``holder_family -> kind`` entries for the descriptive lease
    #: ``kind`` every lease view and ``gpu_leased`` refusal carries (D84),
    #: merged over the built-in table (``core/leases.py`` ``LEASE_KINDS``).
    #: For your own programs that lease under names this server does not know,
    #: e.g. ``{"myrenderer": "render"}``: a client reads ``render``/``agent`` as
    #: "wait and re-ask", ``benchmark`` as "stand down". Read at start.
    holder_kinds: dict[str, LeaseKind] = Field(default_factory=dict)
    #: Plan with bookings (D116). An automatic placement then takes a card that nobody has booked
    #: for the time it is wanted before one that somebody has, and a holder that is asked to leave
    #: is told which free cards fit it (``move_to``). Nothing is refused because of it.
    plan_ahead: bool = False

    @field_validator("holder_kinds")
    @classmethod
    def _holder_kind_families(cls, value: dict[str, LeaseKind]) -> dict[str, LeaseKind]:
        """Families are matched lower-case, and a family never holds ``-``/``:``."""
        out: dict[str, LeaseKind] = {}
        for family, kind in value.items():
            key = str(family).strip().lower()
            if not re.fullmatch(r"[a-z0-9][a-z0-9._]{0,63}", key):
                raise ValueError(
                    f"holder_kinds key {family!r} is not a holder family: lower-case letters, "
                    "digits, '.' and '_' only (a holder's family is the part before its first "
                    "'-' or ':')"
                )
            out[key] = kind
        return out


class BrokerConfig(BaseModel):
    """The GPU broker (docs/BROKER.md): priorities, a queue and polite preemption."""

    #: ``off``: it does not exist. ``observe``: it runs beside today's lease logic, decides
    #: nothing, shows what it sees under ``/api/broker/v1`` and logs what it would do. ``enforce``:
    #: it decides: a queue, and lower priorities give way to higher ones. ``observe`` and
    #: ``enforce`` can be changed into each other while the server runs; ``off`` needs a restart.
    #: After a crash an enforcing broker starts by observing, until it is switched on again.
    mode: Literal["off", "observe", "enforce"] = "off"
    #: A policy document (docs/contracts/broker/schemas/policy.schema.json) to import when the
    #: broker has none stored yet: tenants, their labels, classes and ceilings. Once stored it is
    #: changed through ``PUT /api/broker/v1/policy``. Empty: every tenant is unknown. Read at start.
    policy_file: Path | None = None


#: The two shapes a tenant takes in the registry (D77). A ``module`` is an
#: optional add-on this server shows in its GUI and may ASK to warm; a
#: ``tenant`` is any other program that leases cards here. Neither is ever
#: started or stopped by StudioForge (D79).
TenantKind = Literal["module", "tenant"]
#: Lower-case, starts with a letter or digit, dots/dashes/underscores inside.
#: The same alphabet a lease ``holder`` uses, so a tenant's ``family`` and the
#: ``holder_family`` of its leases are spelled the same way.
TENANT_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"


class TenantEntry(BaseModel):
    """One program the operator declares in ``tenants.registry`` (D77).

    Declaring a tenant here puts it on the Tenants card with live health before
    it has registered itself; a runtime ``POST /api/tenants/register`` under the
    same ``name`` then adds its version, capabilities and vacate endpoint on
    top. Every URL is validated against :mod:`studioforge.netguard` at load:
    loopback, the tailnet range, or a host in ``tenants.allowed_hosts`` -- a
    config file may not turn this server into a fetcher of arbitrary URLs any
    more than a remote caller may.
    """

    name: str = Field(pattern=TENANT_NAME_PATTERN)
    #: The ``holder_family`` this tenant's leases carry. Defaults to the name.
    family: str | None = None
    kind: TenantKind = "tenant"
    #: GET every ``tenants.health_interval_s``; any 2xx is healthy.
    health_url: str | None = None
    #: A richer status document, shown as a link; never fetched by this server.
    status_url: str | None = None
    #: ``module`` only: ``POST /api/tenants/<name>/warm`` relays one POST here.
    warm_url: str | None = None
    #: The D46 class this tenant's leases are expected to carry.
    default_priority: int = 3
    notes: str = ""

    @field_validator("default_priority")
    @classmethod
    def _check_priority(cls, v: int) -> int:
        if isinstance(v, bool) or v not in (1, 2, 3):
            raise ValueError("default_priority must be 1, 2 or 3 (the D46 tiers)")
        return v

    @field_validator("family")
    @classmethod
    def _check_family(cls, v: str | None) -> str | None:
        if v is None:
            return None
        text = v.strip().lower()
        if not re.fullmatch(TENANT_NAME_PATTERN, text):
            raise ValueError("family must be lower-case: letters, digits, '.', '-' or '_'")
        return text

    @property
    def effective_family(self) -> str:
        return self.family or self.name


class TenantsConfig(BaseModel):
    """The tenant registry's static half and its health poller (D77)."""

    #: Tenants the operator declares. ``POST /api/tenants/register`` adds to
    #: this at runtime; the two are merged by ``name``.
    registry: list[TenantEntry] = Field(default_factory=list)
    #: How often every registered ``health_url`` is polled.
    health_interval_s: PositiveFloat = 30.0
    #: Per-poll HTTP timeout. Two seconds: a health route that takes longer is
    #: unhealthy for this purpose, and the poller must never pile up.
    health_timeout_s: PositiveFloat = 2.0
    #: Hosts, beyond loopback and the tailnet range, a tenant URL may name --
    #: as IP literals or as names compared verbatim (never resolved).
    allowed_hosts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_urls(self) -> TenantsConfig:
        from studioforge.netguard import TenantUrlError, validate_tenant_url

        seen: set[str] = set()
        for entry in self.registry:
            if entry.name in seen:
                raise ValueError(f"tenants.registry names {entry.name!r} twice")
            seen.add(entry.name)
            for field in ("health_url", "status_url", "warm_url"):
                value = getattr(entry, field)
                if value is None:
                    continue
                try:
                    setattr(
                        entry,
                        field,
                        validate_tenant_url(
                            value,
                            field=f"tenants.registry[{entry.name}].{field}",
                            allowed_hosts=self.allowed_hosts,
                        ),
                    )
                except TenantUrlError as exc:
                    raise ValueError(str(exc)) from exc
            if entry.warm_url and entry.kind != "module":
                raise ValueError(
                    f"tenants.registry[{entry.name}].warm_url is set but kind is "
                    f"{entry.kind!r}; only a module may be asked to warm"
                )
        return self


class BenchmarkConfig(BaseModel):
    #: The D46 class this server's OWN benchmark leases carry (D56). 2 = a
    #: dispatched agent's work: a benchmark may ask a background (class 3)
    #: render tenant that registered a vacate endpoint to leave its cards,
    #: never the chat model's claim (class 1) and never another benchmark's
    #: (equal class is a plain conflict). 3 makes benchmarks the polite tenant
    #: they were before D56 -- they ask nobody.
    lease_priority: int = Field(default=2, ge=1, le=3)

    @field_validator("lease_priority")
    @classmethod
    def _check_lease_priority(cls, v: int) -> int:
        if isinstance(v, bool) or v not in (1, 2, 3):
            raise ValueError("benchmark.lease_priority must be 1, 2 or 3 (the D46 tiers)")
        return v


class UsageConfig(BaseModel):
    """Per-key usage metering (``core/usage.py``, D102). Counts only, never text."""

    #: Count requests and tokens per API key, model and UTC day. Off records
    #: nothing new; what is already stored stays readable.
    enabled: bool = True
    #: Days of daily totals kept, today included; older rows are deleted.
    retention_days: int = Field(default=400, ge=1, le=3650)


class NoticesConfig(BaseModel):
    """Notices about things a person would want to hear of (``core/notices.py``, D104)."""

    #: Keep the inbox and check for new conditions. Off stops both.
    enabled: bool = True
    #: One URL every notice is POSTed to, as JSON. Unset sends nothing. Loopback, a
    #: tailnet address or a host listed in ``tenants.allowed_hosts``. Redirects are
    #: not followed. Treated as a secret: its path may carry the receiver's own.
    webhook_url: str | None = None
    #: Seconds between checks of the conditions.
    check_interval_s: float = Field(default=60.0, ge=10.0, le=3600.0)
    #: A library or data drive with less free space than this raises a notice; 0 = never.
    low_disk_gb: float = Field(default=20.0, ge=0.0)


class VerifyConfig(BaseModel):
    """Re-hashing models on a schedule. NOT ACTIVE YET: the keys are read and kept, and
    nothing acts on them in this version (D104)."""

    #: Not active yet. Check a few models each night, while the server is idle.
    nightly: bool = False
    #: Local hour the window opens (0-23).
    window_start_hour: int = Field(default=2, ge=0, le=23)
    #: Local hour it closes. Equal to the start means the whole day.
    window_end_hour: int = Field(default=6, ge=0, le=23)
    #: Most models checked in one window.
    models_per_night: int = Field(default=3, ge=1, le=100)
    #: A model checked this recently is left alone.
    recheck_days: int = Field(default=7, ge=1, le=365)


class HfConfig(BaseModel):
    token: str | None = None
    #: Where parsed remote GGUF headers are cached between runs. Unset = the
    #: data directory's ``cache/hf_meta``.
    cache_dir: Path | None = None
    max_concurrent_downloads: PositiveInt = 2
    chunk_bytes: PositiveInt = 8 * 1024 * 1024


LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class LoggingConfig(BaseModel):
    # Aliased so config.yaml keeps the natural key `json` while the attribute
    # name avoids shadowing BaseModel.json.
    model_config = ConfigDict(populate_by_name=True)

    level: LogLevel = "INFO"
    json_logs: bool = Field(default=False, alias="json")
    #: Size in MiB at which a log file is rotated (D69 §15). The server rotates
    #: ``studioforge.log``, the watchdog ``watchdog.log``, and the tray rotates
    #: ``tray-server.log`` when it starts a server. 20 MiB is weeks of
    #: ``studioforge.log`` on a busy rig; 0 never rotates (the old behaviour).
    file_max_mb: int = Field(default=20, ge=0)
    #: Rotated copies kept per log file, newest first; the oldest is deleted
    #: when a new one is made. At least 1.
    file_backups: int = Field(default=5, ge=1, le=100)
    #: Size in MiB at which the audit log (logs/audit.jsonl, every admin mutation
    #: and every mutating MCP call) is rotated. 0 never rotates.
    audit_file_max_mb: int = Field(default=10, ge=0)
    #: Rotated audit logs kept, newest first.
    audit_file_backups: int = Field(default=10, ge=1, le=1000)

    @field_validator("level", mode="before")
    @classmethod
    def _upper_level(cls, v: Any) -> Any:
        # "info" and "warn" are what people type; a typo used to be accepted
        # and silently downgraded to INFO by the logging setup.
        if isinstance(v, str):
            upper = v.strip().upper()
            return "WARNING" if upper == "WARN" else upper
        return v


#: The placeholder the app shipped with before it had a public home. A config
#: that still carries it (every ``config.yaml`` written by 0.1.0/0.2.0 does) is
#: treated exactly like ``repo: null``: not configured, no network call.
UPDATE_REPO_PLACEHOLDER = "studioforge/studioforge"


class UpdateConfig(BaseModel):
    #: ``owner/name`` of the GitHub repository that publishes StudioForge
    #: releases, or null when there is none yet. Unset means the self-update
    #: check reports "not configured" instead of asking GitHub for a repo that
    #: does not exist (a 404 every 24 h against the anonymous rate limit).
    repo: str | None = None
    channel: Literal["stable", "prerelease"] = "stable"
    health_check_timeout_s: PositiveFloat = 60.0

    @property
    def configured_repo(self) -> str | None:
        """The repo to ask for releases, or ``None`` when self-update is off."""
        value = (self.repo or "").strip()
        if not value or value == UPDATE_REPO_PLACEHOLDER or "/" not in value:
            return None
        return value


#: Version of the config.yaml layout; the ``schema:`` key and the settings
#: registry (``studioforge.settings_schema``). Bump it when a key is renamed,
#: removed or changes meaning, together with a migration for old files.
CONFIG_SCHEMA_VERSION = 1


class Config(BaseSettings):
    """Root configuration object."""

    model_config = SettingsConfigDict(
        env_prefix="SF_",
        env_nested_delimiter="__",
        extra="ignore",
        validate_assignment=True,
    )

    #: Layout version of config.yaml (the settings registry's ``schema: N``,
    #: ``studioforge.settings_schema``). Written to the file as ``schema`` -- the
    #: attribute is ``schema_version`` because ``BaseModel.schema`` is taken, and
    #: a validation alias of ``schema`` would make pydantic-settings read a bare
    #: ``SCHEMA`` environment variable. A file without the key loads as version 1,
    #: so every config.yaml written before this field existed loads unchanged.
    schema_version: int = Field(default=CONFIG_SCHEMA_VERSION, ge=1, serialization_alias="schema")
    data_dir: Path = Field(default_factory=default_data_dir)
    server: ServerConfig = Field(default_factory=ServerConfig)
    gui: GuiConfig = Field(default_factory=GuiConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    gpu: GpuConfig = Field(default_factory=GpuConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    leases: LeasesConfig = Field(default_factory=LeasesConfig)
    tenants: TenantsConfig = Field(default_factory=TenantsConfig)
    broker: BrokerConfig = Field(default_factory=BrokerConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    hf: HfConfig = Field(default_factory=HfConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    update: UpdateConfig = Field(default_factory=UpdateConfig)
    usage: UsageConfig = Field(default_factory=UsageConfig)
    notices: NoticesConfig = Field(default_factory=NoticesConfig)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)

    # Set when loaded from disk so save() knows where to write back.
    source_path: Path | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _schema_key(cls, data: Any) -> Any:
        """Accept the file's ``schema`` key for the ``schema_version`` attribute."""
        if isinstance(data, dict) and "schema" in data:
            data = dict(data)
            data.setdefault("schema_version", data.pop("schema"))
        return data

    @model_validator(mode="after")
    def _validate_ports(self) -> Config:
        ports = {
            "server.port": self.server.port,
            "gui.port": self.gui.port,
            "watchdog.port": self.watchdog.port,
        }
        seen: dict[int, str] = {}
        for name, port in ports.items():
            if port in seen:
                raise ValueError(f"{name} ({port}) collides with {seen[port]}")
            seen[port] = name
        if self.gateway.child_port_start >= self.gateway.child_port_end:
            raise ValueError("gateway.child_port_start must be < gateway.child_port_end")
        for name, port in ports.items():
            if self.gateway.child_port_start <= port <= self.gateway.child_port_end:
                raise ValueError(
                    f"{name} ({port}) falls inside the llama-server child port range "
                    f"{self.gateway.child_port_start}-{self.gateway.child_port_end}"
                )
        return self

    # --- derived paths -------------------------------------------------

    @property
    def engines_dir(self) -> Path:
        return self.data_dir / "engines"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def model_logs_dir(self) -> Path:
        return self.logs_dir / "models"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "registry.sqlite3"

    @property
    def downloads_dir(self) -> Path:
        return self.data_dir / "downloads"

    @property
    def releases_dir(self) -> Path:
        return self.data_dir / "releases"

    @property
    def config_path(self) -> Path:
        return self.source_path or (self.data_dir / "config.yaml")

    def model_dirs(self) -> list[Path]:
        """All directories to scan for models, primary first."""
        dirs: list[Path] = []
        if self.models.dir is not None:
            dirs.append(Path(self.models.dir))
        dirs.extend(Path(d) for d in self.models.extra_dirs)
        return dirs

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.engines_dir,
            self.logs_dir,
            self.model_logs_dir,
            self.downloads_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    # --- persistence ---------------------------------------------------

    #: Keys that never go into config.yaml. ``data_dir`` is *derived* --
    #: ``SF_DATA_DIR``, else ``<repo>/data``, else the platform dir (D25) --
    #: and a value written into the file outranked all three on the next load:
    #: copying an old install's ``config.yaml`` into a fresh checkout silently
    #: pointed the whole install back at the old data directory, and
    #: ``local-env.bat`` stopped working the moment Setup saved anything.
    UNPERSISTED_KEYS: ClassVar[frozenset[str]] = frozenset({"source_path", "data_dir"})

    def to_yaml_dict(self) -> dict[str, Any]:
        # by_alias so LoggingConfig.json_logs round-trips as the `json` key.
        return self.model_dump(mode="json", exclude=set(self.UNPERSISTED_KEYS), by_alias=True)

    def _park_hf_token(self, data: dict[str, Any]) -> None:
        """Keep ``hf.token`` out of config.yaml when the OS keyring can hold it.

        With a keyring the token is stored there and the YAML carries ``null``;
        ``load_config`` reads it back. Without one the token stays in the (now
        0600) file, which is the documented fallback. Clearing the token clears
        both places. Best effort: a secret store that fails must not stop a save.
        """
        hf = data.get("hf")
        if not isinstance(hf, dict):
            return
        try:
            store = SecretStore(self.data_dir)
            token = hf.get("token")
            if not token:
                store.delete(HF_TOKEN_SECRET)
            elif store.backend == "keyring" and store.set(HF_TOKEN_SECRET, str(token)) == "keyring":
                hf["token"] = None
            else:
                store.delete(HF_TOKEN_SECRET)
        except Exception:  # noqa: BLE001 - never let secret storage break a settings save
            return

    def save(self, path: Path | None = None) -> Path:
        """Write the config atomically, tolerating a concurrent reader.

        The rename is atomic on POSIX, but on Windows ``os.replace`` fails with
        ``PermissionError`` (WinError 5/32) while ANOTHER process has the
        target open -- and the watchdog re-reads ``config.yaml`` on every
        request it authenticates, so that window is hit in normal operation.
        Observed live: a settings change 500ed and left a stale ``.tmp``
        alongside a half-applied in-memory config. Retry briefly, then fail
        loudly rather than silently leaving the file unwritten.
        """
        target = path or self.config_path
        data = self.to_yaml_dict()
        # Validate the WHOLE config as it will be read back, before a byte is
        # written. Pydantic does not re-validate on attribute assignment, so a
        # config mutated in place (or assembled from two earlier saves) can hold a
        # combination the model refuses to load: the panel once saved
        # ``cors_allow_credentials: true`` next to ``cors_origins: ['*']`` and
        # ``serve`` then refused to start at the next boot. A file that cannot be
        # loaded is never written (D81).
        try:
            Config(data_dir=self.data_dir, **data)
        except Exception as exc:  # noqa: BLE001 - pydantic ValidationError and friends
            raise ConfigError(
                f"refusing to save an invalid configuration (nothing was written to "
                f"{target}): {explain_validation_error(exc)}",
                code="invalid_config",
            ) from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        self._park_hf_token(data)
        payload = yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
        tmp = target.with_suffix(target.suffix + ".tmp")
        # fsync before the rename: without it a power loss in the rename window
        # can leave a zero-length config.yaml, which loads as "{}" and silently
        # reverts every setting to its default (WP17 R5). The previous file is
        # kept as .bak so a truncated one is recoverable by hand.
        #
        # config.yaml and its .bak hold server.api_key, mcp.pin and (without a
        # keyring) hf.token, so both are written owner-only: 0600 on POSIX, an
        # owner-only ACL on Windows. The temp file is created that way before
        # the secrets go in, and the rename carries the permissions along.
        write_private(tmp, payload)
        _keep_previous(target)
        last: OSError | None = None
        for attempt in range(_SAVE_RETRIES):
            try:
                tmp.replace(target)
                return target
            except PermissionError as exc:  # Windows: reader holds the target
                last = exc
                time.sleep(_SAVE_RETRY_DELAY_S * (attempt + 1))
        # Do not leave a stale .tmp behind to confuse the next writer.
        with contextlib.suppress(OSError):  # pragma: no cover - best effort
            tmp.unlink(missing_ok=True)
        raise ConfigError(
            f"could not write {target}: {last}. Another process (usually the "
            "watchdog) holds it open; retry in a moment."
        ) from last


def _keep_previous(target: Path) -> None:
    """Copy the file about to be replaced aside, without losing a better copy.

    A file that loads goes to ``.bak``. One that does not (a half-finished hand
    edit, a truncation after a power cut) goes to ``.broken``, so ``.bak`` still
    holds the last good save; an empty file is not worth keeping. It used to
    overwrite ``.bak`` unconditionally, which destroyed the good copy exactly
    when the first-run path rewrote an emptied ``config.yaml``.
    """
    if not target.is_file():
        return
    with contextlib.suppress(OSError):
        previous = target.read_bytes()
        if not previous.strip():
            return
        try:
            usable = isinstance(yaml.safe_load(previous), dict)
        except (yaml.YAMLError, UnicodeDecodeError, ValueError, RecursionError):
            usable = False
        suffix = ".bak" if usable else ".broken"
        write_private(target.with_suffix(target.suffix + suffix), previous)


def tune_for_hardware(config: Config, gpus: Sequence[Any]) -> list[str]:
    """Adjust first-run defaults to the detected GPUs. Returns what changed.

    Deliberately conservative: only settings where the hardware genuinely
    determines a better default are touched, and each one is justified. Guessing
    at batch sizes or thread counts would look like tuning while actually just
    adding variance -- llama.cpp's own defaults are well chosen there, and the
    planner does not model batch size precisely enough to spend VRAM on it.

    Mutates ``config`` in place; the caller persists it.
    """
    changes: list[str] = []
    if not gpus:
        return changes

    caps = [g.compute_capability for g in gpus if getattr(g, "compute_capability", None)]
    totals = [int(getattr(g, "total_bytes", 0) or 0) for g in gpus]
    smallest_gib = (min(totals) / (1024**3)) if totals else 0.0

    # Context: the KV cache is what a bigger default actually costs, and it
    # scales with the model, so key off the SMALLEST card -- that is the one a
    # single-GPU placement has to fit inside.
    if smallest_gib >= 24:
        target_ctx = 16384
    elif smallest_gib >= 12:
        target_ctx = 8192
    elif smallest_gib > 0:
        target_ctx = 4096
    else:
        target_ctx = config.models.default_ctx
    if target_ctx != config.models.default_ctx:
        config.models.default_ctx = target_ctx
        changes.append(
            f"models.default_ctx={target_ctx} (floor; smallest GPU {smallest_gib:.0f} GiB)"
        )

    # Flash attention is a clear win and fully supported from Ampere (sm_80)
    # onward; leaving it on "auto" just defers the same decision to the engine.
    if caps and all(cap >= (8, 0) for cap in caps) and config.models.default_flash_attn != "on":
        config.models.default_flash_attn = "on"
        changes.append("models.default_flash_attn=on (all GPUs are sm_80 or newer)")

    # FP4 affinity is only meaningful when there is Blackwell hardware to prefer.
    has_blackwell = any(cap >= (12, 0) for cap in caps)
    if not has_blackwell and config.planner.quant_affinity:
        config.planner.quant_affinity = {}
        changes.append("planner.quant_affinity cleared (no Blackwell GPU detected)")

    return changes


def find_config_path(explicit: Path | str | None = None) -> Path:
    """Always a full path: it is handed to other processes and compared with theirs,
    and ``data\\config.yaml`` names another install's file from another folder."""
    if explicit is not None:
        return Path(explicit).expanduser().absolute()
    env = os.environ.get("SF_CONFIG")
    if env:
        return Path(env).expanduser().absolute()
    return default_data_dir() / "config.yaml"


def resolve_data_dir(config_path: Path, *, explicit: bool) -> Path:
    """The data directory for a load of ``config_path`` (D25, in one place).

    ``SF_DATA_DIR`` wins. Otherwise a config file that was *named* -- by
    ``--config`` or ``SF_CONFIG`` -- lives in its data directory (the file is
    always ``<data_dir>/config.yaml``, that is how every process that spawns
    another passes the location: the tray, the watchdog, autostart), so its
    parent is the data dir. Only an unnamed load falls through to the checkout
    / platform default. What is never consulted is a ``data_dir`` key inside
    the file (see :meth:`Config.to_yaml_dict`).
    """
    env = os.environ.get("SF_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if explicit:
        return config_path.expanduser().resolve().parent
    return default_data_dir()


def load_config(path: Path | str | None = None, *, create: bool = False) -> Config:
    """Load config.yaml, applying env overrides on top.

    With ``create=True`` a missing file is written with detected defaults
    (first-run bootstrap), including the auto-detected LM Studio model dir.
    """
    config_path = find_config_path(path)
    explicit = path is not None or bool(os.environ.get("SF_CONFIG"))
    data_dir = resolve_data_dir(config_path, explicit=explicit)
    raw: dict[str, Any] = {}
    text = ""
    file_present = config_path.is_file()
    if file_present:
        try:
            text = config_path.read_text(encoding="utf-8-sig")
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            from studioforge.config_explain import yaml_problem

            raise ConfigError(
                f"config file {config_path} is not valid YAML: {yaml_problem(exc)}"
                + _backup_hint(config_path),
                code="invalid_config",
            ) from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(
                f"config file {config_path} could not be read: {_read_problem(exc)}"
                + _backup_hint(config_path),
                code="invalid_config",
            ) from exc
        if loaded is None:
            # An empty (0-byte or comment-only) file. This is what a crash in
            # the old non-fsync save window left behind, and it used to load
            # as "{}" -- every setting silently back at its default, forever,
            # while the file's presence stopped first-run bootstrap from ever
            # rewriting it. Treat it as missing: say so, and let ``create``
            # regenerate it (a .bak from the last good save sits beside it).
            _log().warning(
                "config.yaml is empty; treating it as missing and using defaults",
                path=str(config_path),
                hint="a config.yaml.bak from the last successful save may be next to it",
            )
            loaded = {}
            file_present = False
        if not isinstance(loaded, dict):
            raise ConfigError(f"config file {config_path} must contain a YAML mapping")
        raw = loaded

    # ``data_dir`` in the file is ignored (D25: SF_DATA_DIR, else the directory
    # the named config file lives in, else <repo>/data / the platform dir). It
    # got there from an older build's save(); a value that differs from the
    # resolved one is worth one line, not a silent relocation of the install.
    stray = raw.pop("data_dir", None)
    if stray is not None:
        with contextlib.suppress(Exception):
            if Path(str(stray)).expanduser().resolve() != data_dir:
                _log().warning(
                    "config.yaml names a data_dir; ignored -- the data directory is set by "
                    "SF_DATA_DIR or by where config.yaml lives, never by a key inside it",
                    in_file=str(stray),
                    using=str(data_dir),
                )

    from studioforge.config_explain import drop_empty_entries, map_file

    file_map = map_file(text)
    _warn_unknown_keys(raw, config_path, file_map.lines)
    if file_map.duplicates:
        _log().warning(
            "config.yaml names a key twice; only the last one counts",
            path=str(config_path),
            keys=[f"{key} (line {line})" for key, line in file_map.duplicates],
        )
    raw = drop_empty_entries(raw)

    try:
        config = Config(data_dir=data_dir, **raw)
    except Exception as exc:
        raise ConfigError(
            f"invalid configuration in {config_path}: "
            f"{explain_validation_error(exc, file_map.lines)}. "
            "Run `studioforge config check` for the details" + _backup_hint(config_path),
            code="invalid_config",
        ) from exc

    config.source_path = config_path if file_present else None

    if config.hf.token is None:
        # A keyring-held token (see Config._park_hf_token) is not in the file.
        try:
            stored = SecretStore(data_dir).get(HF_TOKEN_SECRET)
        except Exception:  # noqa: BLE001 - an unreadable keyring is "no token", not a crash
            stored = None
        if stored:
            config.hf.token = stored

    if config.models.dir is None:
        detected = detect_model_dir()
        if detected is not None:
            config.models.dir = detected

    minted_pin = False
    if config.mcp.pin_required and not config.mcp.pin:
        config.mcp.pin = generate_pin()
        minted_pin = True

    if create and not file_present:
        config.source_path = config_path
        config.ensure_dirs()
        # First run: adapt to the detected hardware so the box works well without
        # the user tuning anything. Import lazily -- config must stay importable
        # on a machine with no NVML at all.
        try:
            from studioforge.core.gpu import probe_for_config

            applied = tune_for_hardware(config, probe_for_config(config).list_gpus())
            if applied:
                from studioforge.logging import get_logger

                get_logger(__name__).info("tuned defaults for detected hardware", changes=applied)
        except Exception:
            pass
        config.save(config_path)
        minted_pin = False  # already written as part of the new file

    if minted_pin and config_path.is_file():
        # Persist a freshly minted PIN, or it would be regenerated on every
        # start -- and a pairing code that changes each restart silently breaks
        # every client that already paired with it.
        try:
            config.source_path = config_path
            config.save(config_path)
        except OSError as exc:
            from studioforge.logging import get_logger

            get_logger(__name__).warning(
                "could not persist the generated MCP pin; it will change on restart",
                error=str(exc),
            )

    _register_secrets(config)
    return config


def _log() -> Any:
    from studioforge.logging import get_logger

    return get_logger(__name__)


def _backup_hint(config_path: Path) -> str:
    backup = config_path.with_name(config_path.name + ".bak")
    return f"; the last good save may be {backup}" if backup.is_file() else ""


def _read_problem(exc: BaseException) -> str:
    if isinstance(exc, UnicodeDecodeError):
        return "it is not UTF-8 text; save it again with UTF-8 encoding"
    return str(exc)


def _warn_unknown_keys(
    raw: dict[str, Any], config_path: Path, lines: Mapping[str, int] | None = None
) -> None:
    """One WARNING naming every key in the file that no config model declares.

    Unknown keys are ignored rather than fatal -- a file from a newer build, or
    a removed key like ``models.max_loaded``, must not stop the server -- but
    silently ignoring them is how a typo (``server.api_kye``) becomes "the key
    does not work and nothing says why". So each one says what was probably
    meant.
    """
    from studioforge.config_explain import suggest_key, unknown_keys

    unknown = unknown_keys(raw)
    if not unknown:
        return
    hints = {}
    for key in unknown:
        meant = suggest_key(key)
        line = (lines or {}).get(key)
        where = f" (line {line})" if line else ""
        if meant:
            hints[f"{key}{where}"] = f"did you mean {meant}?"
    _log().warning(
        "config.yaml has keys this build does not know; they are ignored",
        path=str(config_path),
        keys=unknown,
        **({"hints": hints} if hints else {}),
    )


def _register_secrets(config: Config) -> None:
    from studioforge.logging import register_secret

    register_secret(config.server.api_key)
    register_secret(config.hf.token)
    # The MCP pairing PIN is a credential too: it grants the management tools.
    # It is deliberately printed in the startup banner, but a PIN embedded in
    # a longer logged string (a ?pin= URL, an error message) must still scrub.
    register_secret(config.mcp.pin)
    # Its path is usually what authorises the sender.
    register_secret(config.notices.webhook_url)


def remote_services(config: Config) -> list[tuple[str, str]]:
    """``(service, host)`` for every enabled listener that is not loopback-only."""
    found: list[tuple[str, str]] = []
    if not is_loopback_host(config.server.host):
        found.append(("the gateway", config.server.host))
    if config.gui.enabled and not is_loopback_host(config.gui.host):
        found.append(("the control panel", config.gui.host))
    if config.watchdog.enabled and not is_loopback_host(config.watchdog.host):
        found.append(("the watchdog", config.watchdog.host))
    return found


def refuse_secret_writes(before: dict[str, Any], after: dict[str, Any]) -> None:
    """The checks a credential in a config edit must pass, on the MERGED tree.

    Run after the update is merged, so the dotted form (``"server.api_key": ...``)
    and the section form (``"server": {...}``) are held to the same rules -- the
    section form used to skip them. Only a value that actually changes is
    checked: a config already holding an old short key keeps saving.

    * A redaction placeholder (``redacted:...``, what every config dump shows in
      place of a secret) is refused: written back it would *become* the secret.
    * A new ``server.api_key`` must be at least :data:`MIN_API_KEY_LENGTH` long.
    """
    for section, key in SECRET_CONFIG_PATHS:
        old_section = before.get(section)
        new_section = after.get(section)
        old = old_section.get(key) if isinstance(old_section, dict) else None
        new = new_section.get(key) if isinstance(new_section, dict) else None
        if not isinstance(new, str) or new == old:
            continue
        dotted = f"{section}.{key}"
        if new.strip().startswith(REDACTED_PREFIX):
            raise ConfigError(
                f"{dotted} was given its redacted placeholder ('{REDACTED_PREFIX}...') from a "
                "config dump, not a secret; nothing was saved. Send the real value to change it, "
                f"null to clear it, or leave {dotted} out of the update to keep the current one "
                "(dotted keys for the other settings leave it alone; sending the whole "
                f"'{section}' section back does not).",
                param=dotted,
            )
        if dotted == "server.api_key" and new and len(new.strip()) < MIN_API_KEY_LENGTH:
            raise ConfigError(
                f"server.api_key must be at least {MIN_API_KEY_LENGTH} characters "
                "(nothing was saved). Prefer a scoped key: `studioforge keys create`.",
                param=dotted,
            )


#: Keys that weaken a security floor. A running server accepts a change to one
#: only from a caller on this machine holding an admin credential (an owner
#: session or an admin-scope key): ``PATCH /api/config`` checks the caller, the
#: panel checks its viewer, and every other write surface (the MCP ``set_config``
#: tools, the watchdog's on-disk editor) refuses it outright. ``config.yaml`` is
#: the way in for everything else -- whoever can edit that file owns the box.
LOCAL_ONLY_CONFIG_PATHS: tuple[tuple[str, str], ...] = (
    ("server", "min_password_length"),
    # D98: these two decide whose programs this server downloads and runs.
    ("engine", "repo"),
    ("engine", "custom_engines"),
)

LOCAL_ONLY_NOTE = (
    "it lowers or raises a security floor, so a running server accepts it only from this "
    "machine with an admin credential (an owner sign-in or an admin-scope key), never "
    "from the network, the MCP PIN or the watchdog. Edit config.yaml on the box "
    "(`studioforge config` prints its path) and restart, or send the change from this "
    "machine with an admin key."
)


def changed_local_only_keys(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Dotted :data:`LOCAL_ONLY_CONFIG_PATHS` whose value differs between two config trees."""
    changed: list[str] = []
    for section, key in LOCAL_ONLY_CONFIG_PATHS:
        old_section = before.get(section)
        new_section = after.get(section)
        old = old_section.get(key) if isinstance(old_section, dict) else None
        new = new_section.get(key) if isinstance(new_section, dict) else None
        if new != old:
            changed.append(f"{section}.{key}")
    return changed


def local_only_keys_in(updates: dict[str, Any], config: Config) -> list[str]:
    """The local-only keys an update would change, for a caller deciding before it applies."""
    before = config.to_yaml_dict()
    return changed_local_only_keys(before, _merge_dotted(before, updates))


def refuse_local_only_writes(
    before: dict[str, Any], after: dict[str, Any], *, local_admin: bool
) -> None:
    """Refuse a change to a :data:`LOCAL_ONLY_CONFIG_PATHS` key unless ``local_admin``.

    Run on the MERGED tree like :func:`refuse_secret_writes`, so the dotted and
    the section form are held to the same rule. Only a value that changes
    counts: sending a whole section back unchanged still saves.
    """
    if local_admin:
        return
    changed = changed_local_only_keys(before, after)
    if not changed:
        return
    keys = ", ".join(changed)
    raise AuthError(
        f"Refusing this change (nothing was saved): {keys} cannot be changed this way; "
        + LOCAL_ONLY_NOTE,
        code="local_only_setting",
        status_code=403,
        details={"keys": changed},
    )


def refuse_new_exposure(before: Config, after: Config, accounts: Any = None) -> None:
    """The start-time bind rule, applied to a config edit before it is saved.

    ``studioforge serve`` refuses to start (exit 4) when a listener is reachable
    from the network and no owner account or admin key exists. An edit that
    puts a service on the network in that state is refused now, rather than
    saved into a config that takes the server down at its next restart.

    Only a service that was loopback-only (or disabled) and is now exposed
    counts, so moving an already-exposed listener, or fixing an unrelated key on
    an exposed install, is not blocked. ``accounts`` is anything with
    ``has_admin_credential()`` (the account store, or the watchdog's view of the
    key snapshot); without one only ``server.api_key`` counts.
    """
    was = {service for service, _host in remote_services(before)}
    newly = [(service, host) for service, host in remote_services(after) if service not in was]
    if not newly or after.server.api_key:
        return
    probe = getattr(accounts, "has_admin_credential", None)
    if callable(probe) and probe():
        return
    services = ", ".join(name for name, _host in newly)
    hosts = ", ".join(host for _name, host in newly)
    raise AuthError(
        f"Refusing this change (nothing was saved): {services} would listen on a non-loopback "
        f"address ({hosts}) but no owner account or admin API key exists, so the server would "
        "refuse to start with it. Create the owner account first (`studioforge setup`, or the "
        "Users & Keys page) or an admin key (`studioforge keys create --name admin --scope "
        "admin`), then make this change again.",
        code="auth_required_for_remote_bind",
        status_code=503,
        details={"exposed": [{"service": n, "host": h} for n, h in newly]},
    )


#: Sections a running server reads from the shared Config on every use, so
#: swapping them in place takes effect without a restart. ``mcp`` is here because
#: ``check_request`` reads pin/pin_required live (it was once missing, and a PATCH
#: reported "no restart needed" while the old PIN kept being enforced);
#: ``mcp.path``/``mcp.enabled`` are restart-required -- they decide where the app mounts.
LIVE_SECTIONS: tuple[str, ...] = (
    "models",
    "planner",
    "gateway",
    "hf",
    "logging",
    "update",
    "engine",
    "mcp",
    "usage",
    # Both read the shared config on every pass (D104).
    "notices",
    "verify",
    # Read from the shared config on every monitor pass (core/monitor_runner.py).
    "monitor",
)

#: ``server.*`` keys read per request. ``behind_proxy`` and ``allowed_hosts``
#: decide the same-machine admin shortcut on every request; they were saved but
#: not applied, while the reply said no restart was needed.
LIVE_SERVER_FIELDS: tuple[str, ...] = (
    "api_key",
    "cors_origins",
    "drain_timeout_s",
    "request_timeout_s",
    "behind_proxy",
    "allowed_hosts",
    "identity_headers",
    "public_capabilities_brief",
    # The account store reads it on every password check (``api/app.py``).
    "min_password_length",
)


#: Held from reading the running config to applying the new one. An edit is a whole file
#: built from what was read, so two at once (a route on the event loop, a panel action or a
#: restore in a worker thread) would each write back the other's old values (D101).
CONFIG_EDIT_LOCK = threading.RLock()


def apply_live(config: Config, updated: Config) -> None:
    """Copy what can take effect in place from ``updated`` into the running ``config``.

    Every component holds the same Config by reference, which is what makes a
    change live. One helper for ``PATCH /api/config`` (and the panel, which
    calls it) and the management MCP ``set_config``, so the two cannot drift.
    """
    for section in LIVE_SECTIONS:
        setattr(config, section, getattr(updated, section))
    for field in LIVE_SERVER_FIELDS:
        setattr(config.server, field, getattr(updated.server, field))


def saved_dump(config: Config) -> dict[str, Any]:
    """The running config, with what is saved but not yet applied taken from the file.

    :func:`apply_live` leaves restart-only values (ports, hosts, TLS, the gui,
    watchdog, lease and tenant sections) as they were in memory, so the running
    object is stale for exactly the keys a user has changed and not restarted
    for. An update layered on it alone wrote the old values back: change the
    panel port, then change anything else, and the port change was gone.
    """
    from studioforge.config_explain import drop_empty_entries  # it imports this module

    data = config.to_yaml_dict()
    try:
        on_disk = yaml.safe_load(config.config_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, yaml.YAMLError, RecursionError):
        return data
    if not isinstance(on_disk, dict):
        return data
    # An emptied nested section (``server:`` with a bare ``tls:``) loads as "the
    # defaults"; layered raw it made every later settings change fail.
    for section, saved in drop_empty_entries(on_disk).items():
        current = data.get(section)
        if section in LIVE_SECTIONS or not isinstance(saved, dict):
            continue
        if not isinstance(current, dict):
            continue
        for key, value in saved.items():
            if key in current and not (section == "server" and key in LIVE_SERVER_FIELDS):
                current[key] = value
    return data


def apply_overrides(
    config: Config, updates: dict[str, Any], *, accounts: Any = None, local_admin: bool = False
) -> Config:
    """Apply dotted-path updates (``"models.default_ctx": 4096``) and validate.

    Returns a NEW validated Config; the caller decides whether to persist. Used
    by both the GUI/MCP ``set_config`` and the watchdog's on-disk editor, so
    validation lives in exactly one place -- including the credential rules
    (:func:`refuse_secret_writes`), the bind rule (:func:`refuse_new_exposure`,
    which consults ``accounts`` for an owner account or admin key) and the
    local-only keys (:func:`refuse_local_only_writes`): ``local_admin`` is the
    caller's statement that it verified a caller on this machine with an admin
    credential; it defaults to False, so a surface that does not check refuses.
    """
    before = saved_dump(config)
    data = _merge_dotted(before, updates)
    refuse_secret_writes(before, data)
    refuse_local_only_writes(before, data, local_admin=local_admin)
    try:
        # data_dir is not in the dump (never persisted); carry it over or the
        # new object -- and its save() -- lands in the default data directory.
        updated = Config(data_dir=config.data_dir, **data)
    except Exception as exc:
        raise ConfigError(
            f"invalid config update (nothing was saved): {explain_validation_error(exc)}"
        ) from exc
    refuse_new_exposure(config, updated, accounts)
    _refuse_bad_webhook(before, updated)
    updated.source_path = config.source_path
    _register_secrets(updated)
    return updated


def _refuse_bad_webhook(before: dict[str, Any], updated: Config) -> None:
    """Say at saving that an address will not be sent to, not in the log each round.

    Only a changed one is checked, and never at start-up: a server must not stay down
    over where it sends notices.
    """
    from studioforge.netguard import TenantUrlError, validate_tenant_url

    url = updated.notices.webhook_url
    old = before.get("notices")
    if not url or (isinstance(old, dict) and old.get("webhook_url") == url):
        return
    try:
        validate_tenant_url(
            url,
            field="notices.webhook_url",
            allowed_hosts=list(updated.tenants.allowed_hosts),
        )
    except TenantUrlError as exc:
        raise ConfigError(f"{exc} (nothing was saved)", param="notices.webhook_url") from exc


def _merge_dotted(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """A deep copy of ``base`` with dotted-path ``updates`` applied; unknown keys raise.

    A *section* given as a mapping (``{"server": {"port": 9000}}``) changes the
    keys it names and keeps the rest, exactly like the dotted form. It used to
    replace the whole section, silently putting every unnamed key -- the API key
    among them -- back to its default. Maps that are values themselves
    (``models.ttl_by_priority``, ``planner.reserved_mb``) are still replaced.
    """
    from studioforge.config_explain import section_paths

    sections = section_paths()
    data = copy.deepcopy(base)

    def unknown(dotted: str) -> ConfigError:
        from studioforge.config_explain import suggest_key

        meant = suggest_key(dotted)
        hint = f" (did you mean {meant}?)" if meant else ""
        return ConfigError(f"unknown config key: {dotted}{hint}", param=dotted)

    def assign(cursor: dict[str, Any], leaf: str, value: Any, dotted: str) -> None:
        if dotted in sections and isinstance(value, dict):
            for name, item in value.items():
                if name not in cursor[leaf]:
                    raise unknown(f"{dotted}.{name}")
                assign(cursor[leaf], name, item, f"{dotted}.{name}")
        else:
            cursor[leaf] = value

    for dotted, value in updates.items():
        if dotted.split(".")[0] in Config.UNPERSISTED_KEYS:
            raise ConfigError(
                f"{dotted} is not stored in config.yaml: the data directory is set by "
                "SF_DATA_DIR (local-env.bat in the repo root, or the shell/systemd "
                "environment), see README 'Data directory'",
                param=dotted,
            )
        parts = dotted.split(".")
        cursor: Any = data
        for part in parts[:-1]:
            if not isinstance(cursor, dict) or part not in cursor:
                raise unknown(dotted)
            cursor = cursor[part]
        leaf = parts[-1]
        if not isinstance(cursor, dict) or leaf not in cursor:
            raise unknown(dotted)
        assign(cursor, leaf, value, dotted)
    return data


def restart_required_for(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """The keys that differ between two dumps and only take effect after a restart.

    :data:`RESTART_REQUIRED_KEYS`, plus every key :func:`apply_live` does not
    copy into the running config -- so a saved change is never reported as
    applied when nothing applied it, however it was spelled in the request.
    """
    changed: list[str] = []

    def walk(old: Any, new: Any, prefix: str) -> None:
        for key, value in new.items():
            dotted = f"{prefix}{key}"
            previous = old.get(key) if isinstance(old, dict) else None
            if value == previous:
                continue
            if isinstance(value, dict) and dotted in sections:
                walk(previous, value, f"{dotted}.")
                continue
            section, _, rest = dotted.partition(".")
            if section == "server":
                live = rest.split(".")[0] in LIVE_SERVER_FIELDS
            else:
                live = section in LIVE_SECTIONS
            if not live or dotted in RESTART_REQUIRED_KEYS:
                changed.append(dotted)

    from studioforge.config_explain import section_paths

    sections = section_paths()
    walk(before, after, "")
    return sorted(changed)


@dataclass
class ConfigCheck:
    """What ``studioforge config check`` found in one ``config.yaml``."""

    path: Path
    #: The file exists. A missing file is fine (the defaults apply), not a problem.
    exists: bool
    #: ``(key, reason)`` per problem, in the validator's own words. Empty = loads.
    problems: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    #: ``(key, reason)`` for things that load but are probably not what was
    #: meant: a key nothing reads, a key written twice.
    warnings: list[tuple[str, str]] = dataclasses.field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def backup(self) -> Path | None:
        bak = self.path.with_name(self.path.name + ".bak")
        return bak if bak.is_file() else None


def check_config_file(path: Path | str | None = None) -> ConfigCheck:
    """Validate a ``config.yaml`` exactly as ``serve`` will load it, writing nothing.

    Same steps as :func:`load_config` (YAML, mapping, ``data_dir`` ignored, the whole
    :class:`Config` model) but it reports EVERY problem instead of raising on the
    first, and it never creates the file, probes hardware or touches the secret store.
    """
    config_path = find_config_path(path)
    explicit = path is not None or bool(os.environ.get("SF_CONFIG"))
    result = ConfigCheck(path=config_path, exists=config_path.is_file())
    if not result.exists:
        return result
    from studioforge.config_explain import (
        drop_empty_entries,
        map_file,
        unknown_key_text,
        unknown_keys,
        yaml_problem,
    )
    from studioforge.config_explain import problems as explain_problems

    try:
        text = config_path.read_text(encoding="utf-8-sig")
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        result.problems.append(("(file)", f"not valid YAML: {yaml_problem(exc)}"))
        return result
    except (OSError, UnicodeDecodeError) as exc:
        result.problems.append(("(file)", f"could not be read: {_read_problem(exc)}"))
        return result
    if loaded is None:
        return result  # empty: treated as missing, defaults apply (D31)
    if not isinstance(loaded, dict):
        result.problems.append(("(file)", "must contain a YAML mapping of settings"))
        return result
    file_map = map_file(text)
    for key in unknown_keys(loaded):
        line = file_map.lines.get(key)
        where = f" [line {line}]" if line else ""
        result.warnings.append((key, unknown_key_text(key) + where))
    for key, line in file_map.duplicates:
        result.warnings.append((key, f"written twice; the one on line {line} replaces the first"))
    raw = drop_empty_entries({k: v for k, v in loaded.items() if k != "data_dir"})
    try:
        Config(data_dir=resolve_data_dir(config_path, explicit=explicit), **raw)
    except Exception as exc:  # noqa: BLE001 - pydantic ValidationError and friends
        result.problems.extend(explain_problems(exc, file_map.lines))
        if not result.problems:
            result.problems.append(("(file)", str(exc)))
    return result


# Keys that only take effect after a restart; the GUI shows an indicator.
RESTART_REQUIRED_KEYS = frozenset(
    {
        "server.host",
        "server.port",
        "gui.enabled",
        "gui.host",
        "gui.port",
        "watchdog.enabled",
        "watchdog.host",
        "watchdog.port",
        "data_dir",
        "gpu.backend",
        # Staging stub engine (D85): chosen once, when the engine manager and
        # the supervisor are composed.
        "engine.stub",
        "gpu.probe_cache_s",
        "gpu.probe_timeout_s",
        "gateway.child_port_start",
        "gateway.child_port_end",
        # CORS origins are captured when the middleware is constructed, and the
        # MCP path decides where the app mounts -- neither can change in place.
        "server.cors_origins",
        "server.cors_allow_credentials",
        # Certificates are loaded when the listeners are created.
        "server.tls.mode",
        "server.tls.cert_file",
        "server.tls.key_file",
        "mcp.path",
        "mcp.enabled",
        # Logging is configured once, at start: level, format, the log file
        # handlers (D69 §15) and the audit log.
        "logging.level",
        "logging.json",
        "logging.file_max_mb",
        "logging.file_backups",
        "logging.audit_file_max_mb",
        "logging.audit_file_backups",
        # Sizes the download semaphore when the downloader is built.
        "hf.max_concurrent_downloads",
        # Installed into the lease module when the app is built (D84).
        "leases.holder_kinds",
        # The broker is composed with the app, or not at all (D110).
        "broker.mode",
        "broker.policy_file",
    }
)
