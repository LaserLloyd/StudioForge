"""Engine manager: versioned ``llama-server`` artifacts under ``engines/<tag>/``.

The engine is *never* "whatever ``llama-server`` is on PATH". Every build is a
pinned, downloaded, smoke-tested artifact in its own directory, because
llama.cpp releases rename flags and occasionally break older GGUFs (see
DECISIONS.md D2/D3 -- ``b10425`` removed the entire ``--draft*`` surface). A
versioned directory plus a per-model engine pin means one bad release can be
rolled back by editing one config key instead of reinstalling anything.

Responsibilities:

* discovery -- list upstream releases and their assets (GitHub API);
* selection -- pick the right prebuilt archive for this box's detected GPU
  backend (CUDA, ROCm/HIP, Vulkan or Metal) and driver/arch;
* install -- download, verify (archive integrity AND a published SHA-256 when
  one exists; an install without one is recorded ``verified: false`` and
  warned about, never silent), extract (flattening nested archives), fetch
  the matching CUDA runtime bundle, smoke test;
* activation -- which installed build new loads use. Separate from install
  since D49-4: unpacking a binary and deciding to run it are different
  decisions, and conflating them meant a build that failed its smoke test was
  already the active engine by the time anyone could say so;
* inventory -- what is installed, which tag is active, pruning old versions;
* verification -- ``--version`` / ``--list-devices`` / a real micro-load;
* flag surface -- the ``--help`` flag set used to validate the expert-tier
  "extra flags" box at save time rather than at load time.

This module deliberately does not touch the SQLite registry: the active tag is
persisted as ``engines/active.json`` so the engine layer stays usable during
first-run bootstrap, before any database exists.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import hashlib
import json
import os
import platform
import posixpath
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import httpx
import psutil

from studioforge.config import Config
from studioforge.errors import ConfigError, StudioForgeError
from studioforge.logging import get_logger
from studioforge.types import EngineInfo, GpuInfo

if TYPE_CHECKING:  # pragma: no cover - import cycle / concurrently authored module
    from studioforge.core.gpu import GpuProbe

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BIN_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"

#: The one engine tag the no-GPU staging mode (``engine.stub``, D85) serves. Not
#: a directory on disk: the "binary" is the Python interpreter and every launch
#: goes through :meth:`EngineManager.launch_prefix`.
STUB_TAG = "stub"
GITHUB_API = "https://api.github.com"
ACTIVE_FILE = "active.json"
META_FILE = "engine.json"
FLAGS_FILE = "flags.txt"
HELP_FILE = "help.txt"
#: ``smoke_result`` of an engine whose binary runs (``--version``, ``--list-devices``) but
#: that was never micro-loaded because the library had no GGUF to load. Not a full
#: pass (``smoke_tested`` stays false, so the next boot or ``engine --smoke-test`` repeats
#: the real micro-load once a model exists) but not a failure either: a fresh install has
#: no models yet, and an engine install must not exit 1 over that.
SMOKE_BINARY_ONLY = "binary-only (no model available)"

ProgressFn = Callable[[str, float], None]

#: One class of flag an operator may never set, in two families.
#:
#: ``managed``: StudioForge assigns these itself, per launch. A user value here
#: does not merely change a default, it breaks the system: ``--port``/``--host``
#: would make the gateway proxy to nothing, ``--model``/``--alias`` would desync
#: the registry, ``--device none`` would put the whole model on the CPU with
#: every one of our own flags still in place.
#:
#: ``offload``: these move weights, the KV cache or compute off the GPU. None
#: has a legitimate value on a GPU-only server (CONTRIBUTING.md "GPU-only"): a
#: model that does not fit is rejected with the arithmetic, never made twenty
#: times slower.
#:
#: Thread-affinity flags (``-t/--threads``, ``--cpu-mask``, ``--cpu-range``,
#: ``--cpu-strict``, ``--numa``) are NOT offload -- they place the host threads
#: llama-server always has -- and stay allowed.
FlagKind = Literal["managed", "offload"]


@dataclass(frozen=True)
class FlagFamily:
    """One llama-server option, every spelling b10689 or b10809 accepts for it."""

    canonical: str
    spellings: tuple[str, ...]
    kind: FlagKind
    #: A clause completing "``<canonical>`` ...": what the flag would do here.
    why: str
    #: Whether the option consumes the next argv token (``--n-cpu-ffn 48``)
    #: or is a bare switch (``--cpu-moe``). Only used to name the value in a
    #: violation report; both kinds are refused the same way.
    takes_value: bool = True


def _managed(canonical: str, *aliases: str, why: str, takes_value: bool = True) -> FlagFamily:
    return FlagFamily(canonical, (canonical, *aliases), "managed", why, takes_value)


def _offload(canonical: str, *aliases: str, why: str, takes_value: bool = True) -> FlagFamily:
    return FlagFamily(canonical, (canonical, *aliases), "offload", why, takes_value)


#: THE GPU-only policy table (2026-09-09 review). Every spelling is from the
#: b10689 ``--help``, plus the one rename b10809 -- the stable channel's build
#: on 2026-09-10 (D62) -- made to it: ``--tensor-read-lazy`` became
#: ``-lzm, --lazy-mode`` and the old spelling is gone from its help. Both
#: builds' spellings are here so the refusal never depends on which engine is
#: active; short aliases matter because ``extra_flags`` is typed by hand and
#: ``-ncffn`` is as legal as ``--n-cpu-ffn``.
#:
#: Enforced twice, from this one table: at save time by
#: :meth:`EngineManager.validate_extra_flags` (a form error), and at launch by
#: :meth:`studioforge.core.supervisor.Supervisor.build_command` over the final
#: argv (a refused load) -- so a row written under an older engine, straight
#: into SQLite, or while ``help.txt`` was stale cannot launch either. The
#: launched values are reported per instance by
#: :func:`studioforge.core.supervisor.effective_launch`.
POLICY_FAMILIES: tuple[FlagFamily, ...] = (
    # --- managed: the manager assigns these per launch -------------------
    _managed("--model", "-m", why="is the registry's model file for this instance"),
    _managed("--model-url", "-mu", why="would download around the registry"),
    _managed("--port", why="is the loopback port the manager allocated and the gateway proxies to"),
    _managed("--host", why="is always loopback; the gateway is the sole public surface"),
    _managed("--alias", "-a", why="is the registry id the gateway routes by"),
    _managed(
        "--n-gpu-layers",
        "-ngl",
        "--gpu-layers",
        why="is always 999; any other value spills layers to the CPU",
    ),
    _managed(
        "--fit",
        "-fit",
        why="is always off; engine-side auto-fit is a silent partial-offload path (D11)",
    ),
    _managed("--fit-target", "-fitt", why="tunes --fit, which is always off (D11)"),
    _managed("--fit-ctx", "-fitc", why="tunes --fit, which is always off (D11)"),
    _managed(
        "--device",
        "-dev",
        why="is the planner's placement; 'none' would put the whole model on the CPU",
    ),
    _managed("--split-mode", "-sm", why="is resolved per launch (settings.split_mode, D38)"),
    _managed("--tensor-split", "-ts", why="is the planner's per-card share of the weights"),
    _managed("--main-gpu", "-mg", why="is the planner's, indexed into its own --device list"),
    _managed("--ctx-size", "-c", why="is planned against free VRAM as ctx_size x parallel (D4)"),
    _managed("--parallel", "-np", why="is the planned slot count (D17)"),
    _managed("--load-mode", "-lm", why="is set from settings.mlock / settings.no_mmap"),
    _managed("--mlock", why="is settings.mlock", takes_value=False),
    _managed("--mmap", "--no-mmap", why="is settings.no_mmap", takes_value=False),
    _managed(
        "--direct-io",
        "-dio",
        "--no-direct-io",
        "-ndio",
        why="is a --load-mode alias, and the load mode is managed",
        takes_value=False,
    ),
    _managed(
        "--kv-offload",
        "-kvo",
        "--no-kv-offload",
        "-nkvo",
        why="is always on; --no-kv-offload would put the KV cache in host RAM",
        takes_value=False,
    ),
    _managed(
        "--spec-draft-model",
        "-md",
        "--model-draft",
        why="is the registry's draft link (settings.draft_model_id)",
    ),
    _managed(
        "--spec-draft-ngl",
        "-ngld",
        "--gpu-layers-draft",
        "--n-gpu-layers-draft",
        why="is always 999; a CPU-resident draft is slower than not drafting",
    ),
    _managed(
        "--spec-draft-device",
        "-devd",
        "--device-draft",
        why="follows the placement (settings.draft_device_override); 'none' is a CPU draft",
    ),
    _managed(
        "--mmproj-device",
        "-mmdev",
        why="follows the model's cards; 'none' would run vision encoding on the CPU",
    ),
    _managed(
        "--mmproj-offload",
        "--no-mmproj-offload",
        why="is always on; the projector is never left on the CPU",
        takes_value=False,
    ),
    _managed("--spec-type", why="is settings.spec_type, resolved against the engine's list (D38)"),
    _managed("--cache-type-k", "-ctk", why="is planned against free VRAM (settings.kv_cache_type)"),
    _managed(
        "--cache-type-v", "-ctv", why="is planned against free VRAM (settings.kv_cache_type_v)"
    ),
    _managed("--flash-attn", "-fa", why="is planned per model (settings.flash_attn)"),
    # --- offload: would move weights, KV or compute off the GPU ------------
    _offload("--override-tensor", "-ot", why="would map tensors onto a CPU buffer"),
    _offload(
        "--override-tensor-draft",
        "-otd",
        "--spec-draft-override-tensor",
        why="would map the draft model's tensors onto a CPU buffer",
    ),
    _offload("--cpu-moe", "-cmoe", why="would keep every MoE expert on the CPU", takes_value=False),
    _offload("--n-cpu-moe", "-ncmoe", why="would keep the first N layers' experts on the CPU"),
    _offload("--n-cpu-ffn", "-ncffn", why="would keep dense FFN weights on the CPU"),
    _offload(
        "--spec-draft-cpu-moe",
        "-cmoed",
        "--cpu-moe-draft",
        why="would keep the draft model's experts on the CPU",
        takes_value=False,
    ),
    _offload(
        "--spec-draft-n-cpu-moe",
        "-ncmoed",
        "--n-cpu-moe-draft",
        "--spec-draft-ncmoe",
        why="would keep the draft model's first N layers' experts on the CPU",
    ),
    _offload(
        "--op-offload",
        "--no-op-offload",
        why="decides whether host tensor operations run on the device; here they always do",
        takes_value=False,
    ),
    _offload(
        "--no-host",
        why="changes where weights that stay on the host live; here none do",
        takes_value=False,
    ),
    _offload(
        # b10689 spells it --tensor-read-lazy; b10809 renamed it -lzm/--lazy-mode
        # (LLAMA_ARG_LAZY_MODE) and no longer lists the old name.
        "--tensor-read-lazy",
        "--lazy-mode",
        "-lzm",
        why="would serve tensor rows from disk on demand instead of from VRAM",
    ),
    _offload("--rpc", why="would ship work to a remote backend"),
)

#: Every spelling -> its family. The lookup the two enforcement points use.
POLICY_FLAGS: dict[str, FlagFamily] = {
    spelling: family for family in POLICY_FAMILIES for spelling in family.spellings
}


#: Dash look-alikes (hyphen, non-breaking hyphen, figure/en/em dash, horizontal
#: bar, minus sign, small hyphen-minus, fullwidth hyphen-minus) read as ``-``.
_DASH_LOOKALIKES = {
    ord(c): "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d"
}


def normalize_flag_token(token: str) -> str:
    """The token as the policy must read it: unquoted, with look-alike dashes mapped to ``-``.

    ``shlex.split(..., posix=False)`` (the Windows spelling) keeps the quotes,
    so ``"--cpu-moe"`` would otherwise classify as a value; and a U+2010 or
    U+2014 dash would not match any family. Whatever the engine would do with
    such a token, a refusal must not depend on the spelling.
    """
    text = token.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text.translate(_DASH_LOOKALIKES)


def unquote_token(token: str) -> str:
    """``token`` without the one pair of quotes the Windows split leaves on it.

    The program would get them as part of the value: a file name with a space in it,
    or JSON in single quotes, could not be given to an engine on Windows at all.
    """
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        return token[1:-1]
    return token


def policy_family(token: str) -> FlagFamily | None:
    """The policy family an argv token belongs to, or ``None``.

    ``--flag=value`` spellings are recognised too: llama.cpp does not accept
    them, but a refusal must not depend on the parser the attacker expects.
    """
    return POLICY_FLAGS.get(normalize_flag_token(token).split("=", 1)[0])


#: Every spelling that ``engine.strict_gpu: false`` plus a model's
#: ``allow_partial_cpu_offload`` can legalise -- exactly two families,
#: ``--n-cpu-moe`` (keep the first N layers' experts on the CPU) and
#: ``--no-kv-offload`` (KV cache in host RAM). Everything else in
#: :data:`POLICY_FAMILIES` stays refused whatever the switches say, and
#: ``-ngl 999 --fit off`` are always passed (see ``Supervisor.build_command``).
PARTIAL_OFFLOAD_SPELLINGS: frozenset[str] = frozenset(
    {"--n-cpu-moe", "-ncmoe", "--no-kv-offload", "-nkvo"}
)


def partial_offload_allowance(
    *, strict_gpu: bool, allow_partial_cpu_offload: bool
) -> frozenset[str]:
    """The refused spellings that are legal for one model right now.

    Empty (nothing is legalised) unless STRICT_GPU is off AND the model opted
    in; both are off-by-default, so a shipped config can never return a
    non-empty set.
    """
    if strict_gpu or not allow_partial_cpu_offload:
        return frozenset()
    return PARTIAL_OFFLOAD_SPELLINGS


def policy_refusal(token: str, allow: frozenset[str] = frozenset()) -> str | None:
    """Why an operator may not set ``token``, or ``None`` when they may.

    One sentence per token, naming the family and the reason, so a form error
    and a refused load read the same way: the operator learns what the flag
    would have done here, not only that it is banned. ``allow`` is the set from
    :func:`partial_offload_allowance`.
    """
    family = policy_family(token)
    if family is None:
        return None
    base = normalize_flag_token(token).split("=", 1)[0]
    if base in allow:
        return None
    alias = "" if base == family.canonical else f" ({family.canonical})"
    if family.kind == "offload":
        return (
            f"'{base}'{alias} is refused: StudioForge is GPU-only; {family.canonical} {family.why}"
        )
    return (
        f"'{base}'{alias} is managed by StudioForge and cannot be set in extra flags: "
        f"{family.canonical} {family.why}"
    )


def refuse_policy_flags(tokens: Iterable[str], allow: frozenset[str] = frozenset()) -> list[str]:
    """Every refusal for a token list, one message each; ``[]`` means clean.

    Values are skipped by shape (``-1`` is a number, ``-ot`` is a flag), the
    same rule :meth:`EngineManager.validate_extra_flags` applies.
    """
    refused: list[str] = []
    for raw in tokens:
        base = normalize_flag_token(raw).split("=", 1)[0]
        if not _FLAG_START_RE.match(base) or not re.match(r"^-{1,2}[A-Za-z]", base):
            continue
        reason = policy_refusal(base, allow)
        if reason is not None:
            refused.append(reason)
    return refused


#: Environment a llama-server child must never inherit. b10689 reads an
#: ``LLAMA_ARG_*`` variable for nearly every flag -- ``LLAMA_ARG_N_CPU_MOE``,
#: ``LLAMA_ARG_DEVICE``, ``LLAMA_ARG_KV_OFFLOAD`` -- and for a flag StudioForge
#: never emits the variable is wholly unopposed by the argv. ``LLAMA_API_KEY``
#: would put a credential in front of a child only the gateway talks to, and
#: ``LLAMA_LOG_*`` would redirect the output the supervisor pumps into the
#: per-model log. ``MTMD_BACKEND_DEVICE`` is ``--mmproj-device``'s variable
#: (not under the ``LLAMA_ARG_`` prefix); ``none`` there runs vision on the CPU.
#:
#: The two CUDA variables are a different hazard (D62). They are not offload
#: flags: they re-number the cards a process sees. The planner addresses
#: cards as ``--device CUDAn`` ordinals of the FULL enumeration
#: (``core/gpu.py``, nvidia-smi order), so a child that inherited
#: ``CUDA_VISIBLE_DEVICES=2,3`` would put its ``CUDA0`` on the third physical
#: card while the plan, the VRAM accounting and every log line said the first
#: -- and ``launch_policy_violations`` would have nothing to report, because
#: the argv was exactly what StudioForge composed. ``CUDA_DEVICE_ORDER`` moves
#: the same ordinals the other way. Neither can mean anything correct here;
#: ``planner.excluded_devices`` is the supported way to keep a card off the
#: planner. :func:`warn_remapping_environment` says so once at start-up.
_CHILD_ENV_PREFIXES: tuple[str, ...] = ("LLAMA_ARG_", "LLAMA_LOG_")
#: The ROCm and Vulkan device filters renumber cards the same way (and a child
#: that inherited one would run on a card the plan never accounted for).
_CHILD_ENV_REMAP_NAMES: frozenset[str] = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES",
    }
)
_CHILD_ENV_NAMES: frozenset[str] = (
    frozenset({"LLAMA_API_KEY", "MTMD_BACKEND_DEVICE"}) | _CHILD_ENV_REMAP_NAMES
)


#: A credential in our own environment (``GITHUB_TOKEN``, ``HF_TOKEN``, a cloud
#: key) is no business of an engine: it reads local files only, and since D98 it
#: may be a build from somebody else's fork.
_SECRET_ENV_RE = re.compile(r"(?:TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|PRIVATE_KEY)S?$")


def child_environment(
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """``(environment for a llama-server child, names that were stripped)``.

    Stripped: the ``LLAMA_ARG_*`` / ``LLAMA_LOG_*`` surface, ``LLAMA_API_KEY``,
    ``MTMD_BACKEND_DEVICE``, and the two card-renumbering variables
    ``CUDA_VISIBLE_DEVICES`` / ``CUDA_DEVICE_ORDER`` (D62). Everything else --
    ``PATH``, every other ``CUDA_*``, ``GGML_*``, ``SF_*`` -- passes through
    untouched: the child needs its DLL search path and its CUDA settings, and
    none of those can move a layer off the GPU or a layer onto a different
    card. Names are matched case-insensitively because Windows environment
    names are. Credentials are withheld as well (D98), without being listed.
    """
    source = os.environ if environ is None else environ
    env: dict[str, str] = {}
    stripped: list[str] = []
    for key, value in source.items():
        upper = key.upper()
        if upper.startswith(_CHILD_ENV_PREFIXES) or upper in _CHILD_ENV_NAMES:
            stripped.append(key)
            continue
        if _SECRET_ENV_RE.search(upper):
            # Not in ``stripped``: that list is logged so an operator learns why a
            # setting did nothing, and withholding a credential is not that.
            continue
        env[key] = value
    return env, sorted(stripped)


#: The card-renumbering names this process has already warned about. The
#: warning is a boot-time fact about OUR environment, not a per-launch one, so
#: it is said once per process however many managers or launches follow.
_REMAP_WARNED: set[str] = set()


def warn_remapping_environment(environ: Mapping[str, str] | None = None) -> list[str]:
    """Warn, once per process, that a card-renumbering variable will not reach a child.

    ``CUDA_VISIBLE_DEVICES`` and ``CUDA_DEVICE_ORDER`` in StudioForge's own
    environment are stripped by :func:`child_environment` (D62), so a child
    cannot be silently renumbered against the planner's ``--device CUDAn``
    ordinals -- but an operator who set one expected it to do something, and
    the place to say what it did instead is the first thing the engine manager
    does, not the fortieth launch. Logged at WARNING with the name and the
    value, the same way a launch reports ``child_env_stripped``.

    Returns the names found (upper-cased, sorted), warned about or not, so a
    caller can test the decision without reading the log.
    """
    source = os.environ if environ is None else environ
    found: list[str] = []
    for key, value in source.items():
        upper = key.upper()
        if upper not in _CHILD_ENV_REMAP_NAMES:
            continue
        found.append(upper)
        if upper in _REMAP_WARNED:
            continue
        _REMAP_WARNED.add(upper)
        log.warning(
            "child_env_remap_ignored",
            name=key,
            value=value,
            detail=(
                f"{key}={value!r} is set in StudioForge's own environment and a llama-server "
                "child will NOT inherit it: the planner addresses cards as --device CUDAn "
                "ordinals of the full enumeration (nvidia-smi order), and a child that saw "
                "this variable would put CUDA0 on a different physical card than the one "
                "planned. To keep a card away from the planner, set planner.excluded_devices"
            ),
        )
    return sorted(found)


#: Removed-flag hints used as a *fallback* when the engine's own ``--help``
#: output does not identify the flag as removed. ``b10425`` renamed the whole
#: speculative-decoding surface; the old spellings are either gone or accepted
#: and ignored, which looks exactly like speculative decoding doing nothing.
#: ``--n-gpu-layers-draft`` is deliberately NOT here: it is a live alias of
#: ``--spec-draft-ngl`` on b10425 and b10689 alike (and managed, above), and
#: listing it as retired taught this file that a spelling the engine honours
#: was dead.
REMOVED_FLAG_HINTS: dict[str, str] = {
    "--draft": "--spec-draft-n-max",
    "--draft-n": "--spec-draft-n-max",
    "--draft-max": "--spec-draft-n-max",
    "--draft-min": "--spec-draft-n-min",
    "--draft-n-min": "--spec-draft-n-min",
    "--cache-type-k-draft": "--spec-draft-type-k",
    "--cache-type-v-draft": "--spec-draft-type-v",
}

_REMOVED_PHRASE = "the argument has been removed"

#: Rejected anywhere in an extra-flags token: these only mean something to a
#: shell, and their presence signals either a copy-pasted shell snippet or an
#: injection attempt. We exec the argv directly, so they can never expand --
#: rejecting them early turns a silently-wrong flag value into a save-time error.
_SHELL_METACHARS = frozenset("|&;<>$`\n\r()")

#: Flags whose *values* legitimately contain ``;``, ``|``, ``(`` and ``)``:
#: sampler chains, grammars and templates. Only the truly shell-only
#: characters stay banned for these. The tensor-override family used to be
#: here too -- a carve-out that made the one flag family the GPU-only policy
#: forbids *easier* to get through; it is refused outright now (POLICY_FAMILIES).
_RELAXED_VALUE_FLAGS = frozenset(
    {
        "--samplers",
        "--sampling-seq",
        "--dry-sequence-breaker",
        "--override-kv",
        "--grammar",
        "--chat-template",
        "--logit-bias",
        "-l",
    }
)
_RELAXED_METACHARS = frozenset("$`\n\r&<>")

_FLAG_START_RE = re.compile(r"^-{1,2}[A-Za-z0-9]")
_FLAG_TOKEN_RE = re.compile(r"^-{1,2}[A-Za-z0-9][A-Za-z0-9_.-]*$")
_LONG_FLAG_RE = re.compile(r"--[A-Za-z0-9][A-Za-z0-9_-]*")
_REPLACEMENT_RE = re.compile(r"use (?:the respective )?(--[A-Za-z0-9*][A-Za-z0-9*_-]*)")
_PERCENT_RE = re.compile(r"\[\s*(\d{1,3})%\]")
_BUILD_RE = re.compile(r"build\s+(\d+)")
_DEVICE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*\d*)\s*:\s*(.+)$")
_CUDA_VER_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)")

#: ``llama-<tag>-bin-<os>[-<backend>[-<ver>]]-<arch>.zip`` (Windows) or
#: ``.tar.gz`` (every ubuntu/macos archive upstream publishes is a tarball;
#: with ``.zip`` alone no Linux asset ever parsed and the prebuilt path was
#: dead there). Note upstream ships **no** Linux CUDA archive at all: the
#: ubuntu set is cpu/vulkan/rocm/sycl/openvino, so Linux+NVIDIA is always
#: the source build (D2, amended) and the tarball path serves AMD/ROCm.
_ASSET_RE = re.compile(
    r"^llama-(?P<tag>[A-Za-z0-9._]+)-bin-(?P<os>win|ubuntu|linux|macos)-(?P<rest>.+)"
    r"\.(?:zip|tar\.gz)$"
)
_CUDART_RE = re.compile(
    r"^cudart-llama-bin-(?P<os>win|ubuntu|linux)-cuda-(?P<ver>[0-9.]+)-(?P<arch>x64|arm64)\.zip$"
)

#: The only tag scheme this manager can act on. llama.cpp's ordinary build
#: releases are ``bNNNN`` and *everything downstream assumes it*:
#: ``engine.pinned_tag``, the ``llama-bNNNN-bin-...`` asset-name parser,
#: ``engines/<tag>/``, ``active.json`` and the ``git clone --branch <tag>``
#: source-build path. A tag outside the scheme is not an engine we can install.
ENGINE_TAG_RE = re.compile(r"^b\d+$")
#: What may name an engine directory at all: one path component, no
#: separators, no drive letters. Looser than ENGINE_TAG_RE on purpose (a local
#: source build may carry a descriptive tag); strict about escaping engines/.
_SAFE_TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

#: Same scheme, plus the ``-local`` suffix :meth:`build_from_source` appends, so
#: a source-built active tag still compares numerically against upstream.
_BUILD_NUMBER_RE = re.compile(r"^b(\d+)(?:-local)?$")

#: GitHub's maximum page size, and how many pages :meth:`list_releases` will
#: walk before it gives up (D49-2). Three is a budget, not a guess: 300 entries
#: is roughly a fortnight of llama.cpp builds, so a caller asking for 20 tags
#: gets them even through a run of ineligible releases, while a repository whose
#: entire front page is uninstallable cannot turn one "check for updates" click
#: into an unbounded crawl of the API's rate limit.
RELEASE_PAGE_SIZE = 100
RELEASE_MAX_PAGES = 3

#: The reasons :func:`_release_skip_reason` returns, as constants so the
#: per-reason counts in :meth:`EngineManager.check_update` group on a stable
#: string rather than on prose a later edit could split in two.
SKIP_DRAFT = "draft release (unpublished; its assets 404)"
SKIP_PRERELEASE = "prerelease that is not a bNNNN build release"
SKIP_TAG_SCHEME = "tag is not a bNNNN llama.cpp build release"

#: Upstream's second kind of release (D62): a ``vX.Y.Z`` *version* release,
#: published every few weeks, not flagged prerelease, whose only asset is a
#: one-line ``nightly-tag.txt`` naming the ``bNNNN`` build it blesses (read
#: 2026-09-09: ``v0.4.0`` -> ``b10809``, ``v0.3.0`` -> ``b10621``). That pointer
#: is the stable channel. GitHub's ``releases/latest`` is defined as the newest
#: non-prerelease, non-draft release, which -- because every build release
#: carries the prerelease flag (D49-1) -- is that version release, in one
#: request and without paging through a fortnight of builds to find it.
VERSION_TAG_RE = re.compile(r"^v\d+\.\d+\.\d+$")
STABLE_POINTER_ASSET = "nightly-tag.txt"
#: How long one answer stands on the manager. Version releases are weeks
#: apart, so a quarter of an hour costs nothing in freshness and keeps a
#: Dashboard timer polling ``GET /api/engine`` off GitHub's rate limit; a
#: failure is retried sooner so a transient hiccup does not blank the channel
#: for the whole TTL.
STABLE_RELEASE_TTL_S = 15 * 60.0
STABLE_RELEASE_RETRY_S = 60.0
#: A status route reads the channel through the cache; a cold read must not
#: sit on the client's 300 s read timeout for a one-line file.
STABLE_LOOKUP_TIMEOUT_S = 15.0

_ARCH_ALIASES = {
    "amd64": "x64",
    "x86_64": "x64",
    "x64": "x64",
    "aarch64": "arm64",
    "arm64": "arm64",
}

#: Preferred tiny model for the micro-load half of the smoke test, expressed
#: RELATIVE to each configured model directory (LM Studio's ``publisher/repo/``
#: layout). An absolute path here would only ever be correct on one machine.
_PREFERRED_TINY_MODELS = (
    Path("lmstudio-community") / "Qwen2.5-0.5B-Instruct-GGUF" / "Qwen2.5-0.5B-Instruct-Q8_0.gguf",
)
_TINY_MODEL_MAX_BYTES = 2 * 1024 * 1024 * 1024


class EngineError(StudioForgeError):
    """An engine could not be resolved, installed, or verified.

    Subclasses :class:`StudioForgeError` (itself an ``Exception``) so a failure
    surfaced through the HTTP API still renders as the OpenAI error envelope.
    """

    status_code = 500
    error_type = "server_error"
    code = "engine_error"


class EngineChecksumError(EngineError):
    """A downloaded engine archive does not match its published SHA-256."""

    status_code = 502
    code = "engine_checksum_mismatch"


class EngineUnverifiedError(EngineError):
    """``engine.require_verified`` is on and the archive has no published checksum."""

    status_code = 422
    code = "engine_unverified_refused"


# ---------------------------------------------------------------------------
# Asset model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineAsset:
    """One downloadable release archive."""

    tag: str
    name: str
    url: str
    size_bytes: int
    variant: str  # "cuda-13.3", "cuda-12.4", "cpu", "vulkan", "rocm-7.14", ...
    needs_cudart: bool
    cudart_url: str | None
    os_token: str = "win"
    arch: str = "x64"
    #: Expected SHA-256 of the archive, when the release API published one
    #: (GitHub's per-asset ``digest``). ``None`` = look for a sidecar/sums file.
    sha256: str | None = None
    #: A ``<archive>.sha256``-style sidecar asset for this archive, if any.
    checksum_url: str | None = None
    #: A release-wide ``SHA256SUMS``-style asset, if any.
    sums_url: str | None = None
    cudart_sha256: str | None = None

    @property
    def backend(self) -> str:
        """``cuda`` / ``rocm`` / ``vulkan`` / ``metal``, or ``""`` (cpu, unknown)."""
        return variant_backend(self.variant)

    @property
    def is_cuda(self) -> bool:
        return self.variant == "cuda" or self.variant.startswith("cuda-")

    @property
    def cuda_version(self) -> tuple[int, int] | None:
        """Parsed CUDA toolkit version, or ``None`` for unversioned/non-CUDA."""
        if not self.variant.startswith("cuda-"):
            return None
        return _parse_version(self.variant[len("cuda-") :])


#: The GPU APIs a llama.cpp build can target, in the order a box that somehow
#: offers several is resolved (the probe normally yields exactly one).
BACKENDS: tuple[str, ...] = ("cuda", "rocm", "metal", "vulkan")


def variant_backend(variant: str) -> str:
    """The backend an asset/engine ``variant`` string targets, or ``""``.

    ``cuda-13.3`` -> cuda, ``rocm-7.14`` / ``hip-radeon`` -> rocm, ``vulkan``
    -> vulkan, ``metal`` -> metal. ``cpu``, ``source-local`` and unknown give
    ``""`` (the caller must know the backend from elsewhere).
    """
    value = (variant or "").strip().lower()
    if value == "cuda" or value.startswith("cuda-"):
        return "cuda"
    if value.startswith(("rocm", "hip")):
        return "rocm"
    if value.startswith("vulkan"):
        return "vulkan"
    if value.startswith("metal"):
        return "metal"
    return ""


def gpu_backend(gpu: GpuInfo) -> str:
    """The backend a detected GPU is driven through.

    The probe's own answer wins (``GpuInfo.backend``). A record without one --
    a fake probe, an old caller -- is inferred from the vendor, then from the
    product name; an unrecognised non-NVIDIA name keeps the historical
    "must be AMD" reading (``rocm``) so such callers behave as before.
    """
    if gpu.backend in BACKENDS:
        return gpu.backend
    vendor = {"nvidia": "cuda", "amd": "rocm", "apple": "metal", "intel": "vulkan"}.get(
        gpu.vendor or ""
    )
    if vendor:
        return vendor
    lowered = gpu.name.lower()
    if _looks_nvidia(gpu.name):
        return "cuda"
    if lowered.startswith("apple") or "metal" in lowered:
        return "metal"
    if "intel" in lowered:
        return "vulkan"
    return "rocm"


def detected_backend(gpus: Sequence[GpuInfo]) -> str:
    """One backend for a GPU list (``cuda`` when there is none, as before)."""
    if not gpus:
        return "cuda"
    seen = [gpu_backend(g) for g in gpus]
    for preferred in BACKENDS:
        if preferred in seen:
            return preferred
    return seen[0]  # pragma: no cover - gpu_backend always returns a BACKENDS member


#: What a source build needs installed, per backend, for the "building is off"
#: refusal. Always names ``cmake`` (the message is part of the install contract).
_TOOLCHAIN_HINT: dict[str, str] = {
    "cuda": "git, cmake and a CUDA toolkit (nvcc) matching the driver",
    "rocm": "git, cmake and the ROCm / HIP SDK (hipcc) for the detected gfx target",
    "vulkan": "git, cmake and the Vulkan SDK (glslc)",
    "metal": "git, cmake and the Xcode command line tools",
}


def cmake_backend_flags(backend: str, arches: Sequence[str]) -> list[str]:
    """The CMake options that select ``backend`` for a source build.

    * ``cuda``: ``-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<sm list>``
    * ``rocm``: ``-DGGML_HIP=ON -DAMDGPU_TARGETS=<gfx list>``
    * ``vulkan``: ``-DGGML_VULKAN=ON``
    * ``metal``: ``-DGGML_METAL=ON``

    ``arches`` come from the probe (:meth:`EngineManager.target_arches`), never
    from a table here: an empty CUDA/ROCm list is an error, not a default.
    CUDA arches sort numerically (``86;120``), gfx targets lexically.
    """
    unique = {a for a in arches if a}
    if backend == "cuda":
        if not unique:
            raise EngineError(
                "cannot build llama.cpp from source: no CUDA compute capability was "
                "detected, so CMAKE_CUDA_ARCHITECTURES would be empty"
            )
        ordered = sorted(unique, key=lambda a: int(a) if a.isdigit() else 0)
        return ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(ordered)}"]
    if backend == "rocm":
        if not unique:
            raise EngineError(
                "cannot build llama.cpp from source: no AMD gfx target was reported by "
                "amd-smi / rocm-smi / rocminfo, so AMDGPU_TARGETS would be empty"
            )
        return ["-DGGML_HIP=ON", f"-DAMDGPU_TARGETS={';'.join(sorted(unique))}"]
    if backend == "vulkan":
        return ["-DGGML_VULKAN=ON"]
    if backend == "metal":
        return ["-DGGML_METAL=ON"]
    raise EngineError(f"cannot build llama.cpp from source for unknown backend {backend!r}")


def _hip_build_env() -> dict[str, str] | None:
    """Environment for a Linux HIP build (``HIPCXX`` / ``HIP_PATH`` from ``hipconfig``).

    ``None`` when not applicable (Windows, or no ``hipconfig`` on PATH): cmake
    then runs with the inherited environment and finds the toolchain itself or
    fails with its own message in the build log.
    """
    if os.name == "nt" or shutil.which("hipconfig") is None:
        return None

    def ask(flag: str) -> str:
        try:
            done = subprocess.run(  # noqa: S603 - fixed argv, no shell
                ["hipconfig", flag], capture_output=True, text=True, timeout=30, check=False
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return done.stdout.strip() if done.returncode == 0 else ""

    clang_dir, root = ask("-l"), ask("-R")
    if not clang_dir or not root:
        return None
    return {**os.environ, "HIPCXX": f"{clang_dir}/clang", "HIP_PATH": root}


def engine_record(info: Any) -> dict[str, Any]:
    """The JSON-able row ``engine list`` shows for one installed engine.

    Reads attributes with defaults so a light-weight stand-in (a test double, an
    object from before these fields existed) renders as "unknown" instead of
    raising.
    """
    variant = str(getattr(info, "variant", "") or "")
    smoke_tested = bool(getattr(info, "smoke_tested", False))
    return {
        "tag": info.tag,
        "active": bool(getattr(info, "active", False)),
        "backend": getattr(info, "backend", "") or variant_backend(variant) or "unknown",
        "variant": variant,
        "verified": getattr(info, "verified", None),
        "verified_by": getattr(info, "verified_by", "") or "",
        "smoke_result": getattr(info, "smoke_result", None)
        or ("passed" if smoke_tested else "not_run"),
        "smoke_tested_at": getattr(info, "smoke_tested_at", None),
        "installed_at": float(getattr(info, "installed_at", None) or time.time()),
        "version_string": getattr(info, "version_string", None),
        "warnings": list(getattr(info, "warnings", None) or []),
    }


def _parse_version(text: str) -> tuple[int, int] | None:
    parts = text.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None
    return major, minor


def _norm_arch(token: str) -> str:
    return _ARCH_ALIASES.get(token.lower(), token.lower())


def build_number(tag: str | None) -> int | None:
    """The integer behind a ``bNNNN`` (or ``bNNNN-local``) tag, else ``None``.

    Update checks must compare builds *numerically*. ``latest != current`` --
    which is what every call site used to do -- calls a downgrade an update:
    ``b10441`` is installed on this box while ``b10425`` is active, so a rollback
    would have been advertised as something to install. It also mis-orders
    lexically once the build number gains a digit (``"b9999" > "b10000"``).
    """
    if not tag:
        return None
    match = _BUILD_NUMBER_RE.match(tag)
    return int(match.group(1)) if match else None


def tag_key(tag: str | None) -> str:
    """A tag as the file system compares it: without regard to case on Windows."""
    return (tag or "").casefold() if os.name == "nt" else (tag or "")


def same_tag(one: str | None, other: str | None) -> bool:
    return bool(one) and tag_key(one) == tag_key(other)


def parse_asset_name(name: str) -> tuple[str, str, str, str] | None:
    """Split a release asset filename into ``(tag, os, variant, arch)``.

    Asset naming drifts between platforms and eras (Windows carries an explicit
    ``cuda-13.3``, Linux of this era is just ``ubuntu-cuda``), so selection is
    driven by pattern-matching the *actual* asset list rather than by
    constructing filenames and hoping they exist.
    """
    match = _ASSET_RE.match(name)
    if match is None:
        return None
    rest = match.group("rest")
    parts = rest.split("-")
    if parts and _norm_arch(parts[-1]) in {"x64", "arm64"}:
        arch = _norm_arch(parts[-1])
        backend = parts[:-1]
    else:
        arch = "x64"
        backend = parts
    variant = "-".join(backend) if backend else "cpu"
    return match.group("tag"), match.group("os"), variant, arch


# ---------------------------------------------------------------------------
# --help parsing
# ---------------------------------------------------------------------------


def _split_help_entry(line: str) -> tuple[list[str], str]:
    """Split one ``--help`` entry header into its flag aliases + description.

    llama.cpp lays entries out as ``-x, --long, --alias VALUE  description``,
    where the flag list can overflow the description column. Consuming leading
    comma/space separated *flag-shaped* tokens and treating the first
    non-flag-shaped token as the start of the description handles both that
    overflow and value placeholders like ``{none,layer,row}``.
    """
    flags: list[str] = []
    pos = 0
    length = len(line)
    while pos < length:
        while pos < length and line[pos] in " \t,":
            pos += 1
        start = pos
        while pos < length and not line[pos].isspace() and line[pos] != ",":
            pos += 1
        token = line[start:pos]
        if not token:
            break
        if _FLAG_TOKEN_RE.match(token):
            flags.append(token)
        else:
            return flags, line[start:].strip()
    return flags, ""


def parse_help_entries(help_text: str) -> list[tuple[list[str], str]]:
    """Parse ``llama-server --help`` into ``(flag aliases, description)`` pairs."""
    entries: list[tuple[list[str], str]] = []
    flags: list[str] | None = None
    desc: list[str] = []

    def flush() -> None:
        nonlocal flags, desc
        if flags:
            entries.append((flags, " ".join(desc).strip()))
        flags = None
        desc = []

    for raw in help_text.splitlines():
        if _FLAG_START_RE.match(raw):
            flush()
            flags, first = _split_help_entry(raw)
            desc = [first] if first else []
        elif not raw.strip():
            continue
        elif flags is not None and raw.startswith("  "):
            desc.append(raw.strip())
        else:
            flush()
    flush()
    return entries


def removed_flags_from_help(help_text: str) -> dict[str, str | None]:
    """Flags the engine itself reports as removed, mapped to its suggestion.

    Detected from the help text (``"the argument has been removed"``) rather
    than from a hardcoded table, so a future release that retires another flag
    is caught without a code change.
    """
    removed: dict[str, str | None] = {}
    for flags, desc in parse_help_entries(help_text):
        if _REMOVED_PHRASE not in desc.lower():
            continue
        match = _REPLACEMENT_RE.search(desc)
        replacement = match.group(1) if match else None
        for flag in flags:
            removed[flag] = replacement
    return removed


def flags_from_help(help_text: str) -> set[str]:
    """Every flag spelling the engine declares, long and short."""
    found: set[str] = set()
    for flags, _desc in parse_help_entries(help_text):
        found.update(flags)
    # Safety net: long flags only mentioned inside a description (e.g. the
    # replacement named by a removed flag) are still real flags.
    for token in _LONG_FLAG_RE.findall(help_text):
        found.add(token.rstrip("-"))
    found.discard("--")
    return found


# ---------------------------------------------------------------------------
# Engine feature detection (which of the newer knobs this build actually has)
# ---------------------------------------------------------------------------

#: Where :func:`parse_engine_features` gets cached, next to the binary.
FEATURES_FILE = "features.json"

_BRACED_RE = re.compile(r"\{([^}]+)\}")
_BRACKETED_RE = re.compile(r"\[([^\]]+)\]")
_DEFAULT_RE = re.compile(r"\(default:\s*([^,)]+)")
_ENUM_TOKEN_RE = re.compile(r"^[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*$")


@dataclass(frozen=True)
class EngineFeatures:
    """What one engine build advertises, read from its own ``--help``.

    **Why this exists at all.** D2 recorded the incident this guards against:
    ``b10425`` renamed the whole speculative-decoding surface and *accepted the
    old spellings while ignoring them*. A flag that is silently ignored looks
    exactly like the feature not helping, which is the most expensive kind of
    wrong. So StudioForge never passes a flag on faith: every optional flag in
    :mod:`studioforge.core.supervisor` is gated on the active engine declaring
    it, and the *values* of the enum flags (``--split-mode``,
    ``--spec-type``, ``--flash-attn``) are read from the same output rather
    than hardcoded -- upstream adds speculative types faster than this file
    could track them.

    :attr:`known` is False for the "we could not read the help" case. That is
    deliberately not the same as "the engine has nothing": an unknown engine
    keeps the pre-WP20 launch surface (no new flags) instead of guessing.
    """

    tag: str = ""
    known: bool = False
    flags: frozenset[str] = frozenset()
    #: Values ``-sm/--split-mode`` accepts, e.g. ``("none", "layer", "row", "tensor")``.
    split_modes: tuple[str, ...] = ()
    #: Values ``--spec-type`` accepts, e.g. ``("none", "draft-simple", "draft-mtp", ...)``.
    spec_types: tuple[str, ...] = ()
    #: Values ``-fa/--flash-attn`` accepts, e.g. ``("on", "off", "auto")``.
    flash_attn_values: tuple[str, ...] = ()
    backend_sampling: bool = False
    kv_unified: bool = False
    #: The engine's own words for when unified KV is on, e.g. "enabled if
    #: number of slots is auto". Recorded verbatim because the semantics moved
    #: between releases and D38 pins them to a measurement, not to a memory.
    kv_unified_default: str = ""
    cache_ram: bool = False
    cache_ram_default_mib: int | None = None
    ctx_checkpoints: bool = False
    ctx_checkpoints_default: int | None = None
    fit: bool = False
    reasoning_budget: bool = False
    spec_draft_n_max_default: int | None = None
    #: The defaults behind the prompt-cache and batching switches StudioForge
    #: does NOT always pass (D54). They exist so ``effective_launch`` can say
    #: what a child is really running with when the argv is silent, instead
    #: of a client reading a ``null`` setting as "off" -- which is exactly how
    #: SPEC A1 came to claim prefix caching was disabled on a launch that
    #: carried ``--cache-reuse 256``. ``None`` means the help did not say.
    cont_batching_default: bool = True
    cache_prompt_default: bool = True
    cache_idle_slots: bool = False
    checkpoint_min_step_default: int | None = None
    slot_prompt_similarity_default: float | None = None

    @classmethod
    def unknown(cls, tag: str = "") -> EngineFeatures:
        """The "could not read this engine's help" value. Advertises nothing."""
        return cls(tag=tag, known=False)

    def has(self, flag: str) -> bool:
        return self.known and flag in self.flags

    def supports_spec(self, spec_type: str) -> bool:
        """Whether every comma-separated member of ``spec_type`` is offered."""
        if not self.known or "--spec-type" not in self.flags:
            return False
        wanted = [part.strip() for part in spec_type.split(",") if part.strip()]
        return bool(wanted) and all(part in self.spec_types for part in wanted)

    def supports_split(self, mode: str) -> bool:
        return self.known and mode in self.split_modes

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "known": self.known,
            "split_modes": list(self.split_modes),
            "spec_types": list(self.spec_types),
            "flash_attn_values": list(self.flash_attn_values),
            "backend_sampling": self.backend_sampling,
            "kv_unified": self.kv_unified,
            "kv_unified_default": self.kv_unified_default,
            "cache_ram": self.cache_ram,
            "cache_ram_default_mib": self.cache_ram_default_mib,
            "ctx_checkpoints": self.ctx_checkpoints,
            "ctx_checkpoints_default": self.ctx_checkpoints_default,
            "fit": self.fit,
            "reasoning_budget": self.reasoning_budget,
            "spec_draft_n_max_default": self.spec_draft_n_max_default,
            "cont_batching_default": self.cont_batching_default,
            "cache_prompt_default": self.cache_prompt_default,
            "cache_idle_slots": self.cache_idle_slots,
            "checkpoint_min_step_default": self.checkpoint_min_step_default,
            "slot_prompt_similarity_default": self.slot_prompt_similarity_default,
            "flags": sorted(self.flags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineFeatures:
        def _tuple(key: str) -> tuple[str, ...]:
            value = data.get(key)
            return tuple(str(v) for v in value) if isinstance(value, list) else ()

        def _int(key: str) -> int | None:
            value = data.get(key)
            return int(value) if isinstance(value, int) else None

        def _float(key: str) -> float | None:
            value = data.get(key)
            return float(value) if isinstance(value, int | float) else None

        def _bool_default(key: str, fallback: bool) -> bool:
            # A features.json written before D54 has no such key; the engine
            # default it would have recorded is the common.h one, so the
            # fallback is that constant rather than False.
            value = data.get(key)
            return bool(value) if isinstance(value, bool) else fallback

        flags = data.get("flags")
        flag_set = frozenset(str(f) for f in flags) if isinstance(flags, list) else frozenset()
        # Pre-D54 files never wrote this key, but they DID write the flag
        # list, and the flag list is where the fact lives: an engine that
        # advertises --cache-idle-slots has idle-slot snapshots on by
        # default. Reading the missing key as False would make `effective`
        # report the cache half-off on every cached engine until the help is
        # re-parsed -- the exact "unknown rendered as off" this field ends.
        cache_idle_slots = data.get("cache_idle_slots")
        if not isinstance(cache_idle_slots, bool):
            cache_idle_slots = "--cache-idle-slots" in flag_set
        return cls(
            tag=str(data.get("tag") or ""),
            known=bool(data.get("known")),
            flags=flag_set,
            split_modes=_tuple("split_modes"),
            spec_types=_tuple("spec_types"),
            flash_attn_values=_tuple("flash_attn_values"),
            backend_sampling=bool(data.get("backend_sampling")),
            kv_unified=bool(data.get("kv_unified")),
            kv_unified_default=str(data.get("kv_unified_default") or ""),
            cache_ram=bool(data.get("cache_ram")),
            cache_ram_default_mib=_int("cache_ram_default_mib"),
            ctx_checkpoints=bool(data.get("ctx_checkpoints")),
            ctx_checkpoints_default=_int("ctx_checkpoints_default"),
            fit=bool(data.get("fit")),
            reasoning_budget=bool(data.get("reasoning_budget")),
            spec_draft_n_max_default=_int("spec_draft_n_max_default"),
            cont_batching_default=_bool_default("cont_batching_default", True),
            cache_prompt_default=_bool_default("cache_prompt_default", True),
            cache_idle_slots=cache_idle_slots,
            checkpoint_min_step_default=_int("checkpoint_min_step_default"),
            slot_prompt_similarity_default=_float("slot_prompt_similarity_default"),
        )


def _entry_descriptions(help_text: str) -> dict[str, str]:
    """``{flag spelling: description}`` for every entry, aliases included."""
    table: dict[str, str] = {}
    for flags, desc in parse_help_entries(help_text):
        for flag in flags:
            table[flag] = desc
    return table


def _enum_values(desc: str, pattern: re.Pattern[str], separator: str) -> tuple[str, ...]:
    """Values from a ``{a,b,c}`` / ``[a|b|c]`` placeholder in a description."""
    match = pattern.search(desc)
    if match is None:
        return ()
    return tuple(
        token
        for token in (part.strip() for part in match.group(1).split(separator))
        if _ENUM_TOKEN_RE.match(token)
    )


def _default_int(desc: str) -> int | None:
    match = _DEFAULT_RE.search(desc)
    if match is None:
        return None
    try:
        return int(match.group(1).strip())
    except ValueError:
        return None


def _default_text(desc: str) -> str:
    match = _DEFAULT_RE.search(desc)
    return match.group(1).strip() if match else ""


def _default_float(desc: str) -> float | None:
    match = _DEFAULT_RE.search(desc)
    if match is None:
        return None
    try:
        return float(match.group(1).strip())
    except ValueError:
        return None


def _default_enabled(desc: str, fallback: bool) -> bool:
    """``(default: enabled)`` / ``(default: disabled)`` on a boolean pair.

    ``fallback`` is the common.h constant, used when the help says nothing:
    a switch whose default cannot be read is still a switch with a default,
    and "unknown" must not be rendered as "off".
    """
    text = _default_text(desc).lower()
    if text.startswith(("enabled", "true", "on")):
        return True
    if text.startswith(("disabled", "false", "off")):
        return False
    return fallback


def parse_engine_features(help_text: str, tag: str = "") -> EngineFeatures:
    """Read one engine's optional-feature surface out of its ``--help``.

    Pure and total: anything it cannot find is simply absent, because the
    consumer's rule is "never pass a flag the engine did not advertise" and a
    missing entry must therefore mean "do not pass it", never "assume yes".
    """
    entries = _entry_descriptions(help_text)
    flags = flags_from_help(help_text) - set(removed_flags_from_help(help_text))

    split_desc = entries.get("--split-mode", "")
    split_modes = _enum_values(split_desc, _BRACED_RE, ",")

    # ``--spec-type`` lists its values bare (no braces), so the enumeration is
    # the first whitespace-delimited token of the description.
    spec_desc = entries.get("--spec-type", "")
    first = spec_desc.split(" ", 1)[0] if spec_desc else ""
    spec_types = tuple(
        token
        for token in (part.strip() for part in first.split(","))
        if _ENUM_TOKEN_RE.match(token)
    )

    kv_desc = entries.get("--kv-unified", "")
    return EngineFeatures(
        tag=tag,
        known=bool(flags),
        flags=frozenset(flags),
        split_modes=split_modes,
        spec_types=spec_types,
        flash_attn_values=_enum_values(entries.get("--flash-attn", ""), _BRACKETED_RE, "|"),
        backend_sampling="--backend-sampling" in flags,
        kv_unified="--kv-unified" in flags and "--no-kv-unified" in flags,
        kv_unified_default=_default_text(kv_desc),
        cache_ram="--cache-ram" in flags,
        cache_ram_default_mib=_default_int(entries.get("--cache-ram", "")),
        ctx_checkpoints="--ctx-checkpoints" in flags,
        ctx_checkpoints_default=_default_int(entries.get("--ctx-checkpoints", "")),
        fit="--fit" in flags,
        reasoning_budget="--reasoning-budget" in flags,
        spec_draft_n_max_default=_default_int(entries.get("--spec-draft-n-max", "")),
        cont_batching_default=_default_enabled(entries.get("--cont-batching", ""), True),
        cache_prompt_default=_default_enabled(entries.get("--cache-prompt", ""), True),
        cache_idle_slots="--cache-idle-slots" in flags,
        checkpoint_min_step_default=_default_int(entries.get("--checkpoint-min-step", "")),
        slot_prompt_similarity_default=_default_float(entries.get("--slot-prompt-similarity", "")),
    )


def read_features_file(directory: Path, tag: str = "") -> EngineFeatures | None:
    """The cached ``features.json`` for an engine directory, if it is readable."""
    path = directory / FEATURES_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("known"):
        return None
    features = EngineFeatures.from_dict(data)
    return features if not tag or features.tag == tag else None


def write_features_file(directory: Path, features: EngineFeatures) -> None:
    """Cache ``features`` next to the binary. Best effort; never raises."""
    with contextlib.suppress(OSError):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / FEATURES_FILE).write_text(
            json.dumps(features.to_dict(), indent=2), encoding="utf-8"
        )


def cached_engine_features(directory: Path, tag: str = "") -> EngineFeatures:
    """Features from the files already on disk. Never spawns a process.

    ``features.json`` -> ``help.txt`` -> "unknown". For every caller that must
    not block: a report route, a GUI panel, anything on an event loop.
    """
    cached = read_features_file(directory, tag)
    if cached is not None:
        return cached
    help_path = directory / HELP_FILE
    if help_path.is_file():
        with contextlib.suppress(OSError):
            text = help_path.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                features = parse_engine_features(text, tag)
                if features.known:
                    write_features_file(directory, features)
                return features
    return EngineFeatures.unknown(tag)


def probe_engine_features(binary: Path, tag: str = "") -> EngineFeatures:
    """Features for the build at ``binary``, reading (or filling) the caches.

    Synchronous on purpose: the supervisor calls it through
    ``asyncio.to_thread`` on the load path, where an ``await`` into the engine
    manager would be a new dependency between two modules that deliberately
    know nothing about each other. Falls back through ``features.json`` ->
    ``help.txt`` -> actually running ``--help``, and returns
    :meth:`EngineFeatures.unknown` rather than raising if all three fail: a
    model must still load on a box where the help cannot be read.

    **The subprocess only ever runs a file actually named like the engine
    binary.** Anything else that a ``resolve_binary`` hook returns -- a test
    stub, a wrapper script -- is read from disk or reported unknown, never
    executed. Executing whatever was handed to us as a side effect of *building
    a command line* is a side effect nobody asked for: it cost two flaky test
    failures here, where launching the fake ``fake_llama_server.py`` with
    ``--help`` started a real HTTP server on the port the next test wanted.
    """
    directory = binary.parent
    from_disk = cached_engine_features(directory, tag)
    if from_disk.known:
        return from_disk

    if not binary.is_file() or binary.name.lower() != BIN_NAME.lower():
        return EngineFeatures.unknown(tag)
    try:
        completed = subprocess.run(  # noqa: S603 - our own pinned engine binary
            [str(binary), "--help"],
            capture_output=True,
            cwd=str(directory),
            env=child_environment()[0],
            timeout=120,
            check=False,
            **_spawn_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return EngineFeatures.unknown(tag)
    text = completed.stdout.decode("utf-8", "replace") + completed.stderr.decode("utf-8", "replace")
    if not text.strip():
        return EngineFeatures.unknown(tag)
    with contextlib.suppress(OSError):
        # newline="\n": the engine already emits \r\n on Windows, and text-mode
        # translation would write \r\r\n -- a double-spaced help.txt (D38).
        (directory / HELP_FILE).write_text(text, encoding="utf-8", newline="\n")

    features = parse_engine_features(text, tag)
    if features.known:
        write_features_file(directory, features)
    return features


# ---------------------------------------------------------------------------
# Architecture table (D66)
# ---------------------------------------------------------------------------

#: The shared library that holds llama.cpp's architecture table
#: (``LLM_ARCH_NAMES``), one NUL-terminated ASCII literal per architecture.
#: ``llama-server.exe`` is a 9 KB stub on Windows, and neither
#: ``llama-server-impl.dll`` nor ``llama-common.dll`` carries the table;
#: ``llama.dll`` does. Linux builds ship ``libllama.so`` (sometimes versioned),
#: macOS ``libllama.dylib``. Never the server binary itself: a file that merely
#: mentions a few model families is not the table, and reading it as one would
#: refuse models the build loads perfectly well.
LLAMA_LIBRARY_NAMES: tuple[str, ...] = ("llama.dll", "libllama.so", "libllama.dylib")
_LLAMA_LIBRARY_VERSIONED = "libllama.so.*"

#: Architecture names every llama.cpp build StudioForge can install knows. A
#: library missing any of them is not a table this reader understands -- a
#: renamed file, a static build's leftovers, a future layout -- and is answered
#: "cannot tell" rather than "unsupported": the one thing this probe must never
#: do is refuse a model the engine can load.
ARCH_TABLE_CANARIES: tuple[str, ...] = ("llama", "gemma", "qwen2")

#: What an architecture name looks like (``k2-horizon``, ``qwen35moe``,
#: ``hy_v3``). Anything else is answered "cannot tell".
_ARCH_NAME_MAX = 64
_ARCH_NAME_RE = re.compile(r"[a-z0-9._-]{1,64}")
#: A maximal run of identifier characters -- letters of either case, digits,
#: ``_``, ``-`` and ``.``. The runs that end at a NUL are the candidates.
_IDENT_RUN_RE = re.compile(rb"[A-Za-z0-9._-]+")
#: ``llama.dll`` is ~3 MB; the cap only keeps a pathological file out of memory.
_ARCH_LIBRARY_MAX_BYTES = 512 * 1024 * 1024
#: Tables kept per process: one per (library, mtime, size), so a reinstalled
#: build is re-read and a handful of installed builds never evict each other.
_ARCH_TABLE_CACHE_MAX = 64
_ARCH_TABLE_CACHE: dict[tuple[str, int, int], ArchitectureTable | None] = {}
_ARCH_TABLE_LOCK = threading.Lock()

#: How a name was found: ``exact`` -- ``name + NUL`` with no identifier
#: character before it (a literal of its own); ``suffix`` -- only as the tail of
#: a longer literal, which is what a tail-merging linker makes of it.
ArchEvidence = Literal["exact", "suffix"]


@dataclass(frozen=True)
class ArchitectureTable:
    """The architecture names one build's ``llama`` library can load (D66).

    Derived from the bytes once and kept instead of them: every maximal run of
    identifier characters that ends at a NUL -- ~3,600 runs, under 0.5 MiB and
    ~0.1 s to build for the 3 MB b11037 ``llama.dll`` -- as a sorted list of
    reversed tails (for the suffix search) and a set of the runs themselves
    (for the exact one).

    **The verdict is one-sided on purpose.** *Absent* -- ``name + NUL`` nowhere
    in the library -- is certain: llama.cpp resolves ``general.architecture``
    by comparing it against exactly these literals, and a name that is not
    among them is ``unknown model architecture`` at startup. *Present* only
    means "assume supported", and it counts a name found **only as the tail of
    a longer literal** too (``evidence == "suffix"``): linkers tail-merge
    string literals. The live, MSVC-built b11037 ``llama.dll`` holds ``qwen2``
    only as the end of ``rwkv6qwen2`` -- ``\\0qwen2\\0`` occurs nowhere -- and
    GNU ld or lld may do the same to ``gemma`` (``recurrentgemma``) or ``bert``
    (``nomic-bert``); requiring a clean preceding byte would refuse models the
    build loads.
    A present name may also be a pre-tokenizer or some other string that happens
    to share it; a false *yes* costs the spawn it would have cost anyway (and
    the runtime memo remembers it), a false *no* would refuse a working model --
    which is why every uncertainty answers ``None``.
    """

    library: str
    #: ``(st_mtime_ns, st_size)`` of the file the table was read from.
    signature: tuple[int, int]
    reversed_names: tuple[bytes, ...]
    exact_names: frozenset[bytes] = frozenset()

    @classmethod
    def from_bytes(
        cls, blob: bytes, *, library: str = "", signature: tuple[int, int] = (0, 0)
    ) -> ArchitectureTable:
        tails: set[bytes] = set()
        exact: set[bytes] = set()
        size = len(blob)
        for match in _IDENT_RUN_RE.finditer(blob):
            end = match.end()
            if end >= size or blob[end] != 0:
                continue
            run = match.group(0)
            tails.add(run[-_ARCH_NAME_MAX:][::-1])
            if len(run) <= _ARCH_NAME_MAX:
                exact.add(run)
        return cls(
            library=library,
            signature=signature,
            reversed_names=tuple(sorted(tails)),
            exact_names=frozenset(exact),
        )

    def knows(self, name: str | None) -> bool | None:
        """``True``/``False`` for an architecture-shaped name, else ``None``."""
        if not name or name == "unknown" or not _ARCH_NAME_RE.fullmatch(name):
            return None
        key = name.encode("ascii")[::-1]
        index = bisect.bisect_left(self.reversed_names, key)
        return index < len(self.reversed_names) and self.reversed_names[index].startswith(key)

    def evidence(self, name: str | None) -> ArchEvidence | None:
        """How a known name was found; ``None`` when it is not (or cannot be) known."""
        if not self.knows(name):
            return None
        assert name is not None  # knows() answered, so it is a real name
        return "exact" if name.encode("ascii") in self.exact_names else "suffix"

    @property
    def recognised(self) -> bool:
        """Whether this reads like llama.cpp's table at all: every canary present."""
        return all(self.knows(name) for name in ARCH_TABLE_CANARIES)


def find_llama_library(location: Path) -> Path | None:
    """The ``llama`` library of the build at ``location`` (its binary or its directory).

    Next to the binary first -- every prebuilt archive and every source build
    lays them out side by side -- then a ``lib/`` beside or above it for a
    CMake-install layout.
    """
    base = location if location.is_dir() else location.parent
    for directory in (base, base / "lib", base.parent / "lib"):
        for name in LLAMA_LIBRARY_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        with contextlib.suppress(OSError):
            for candidate in sorted(directory.glob(_LLAMA_LIBRARY_VERSIONED)):
                if candidate.is_file():
                    return candidate
    return None


def _read_architecture_table(library: Path) -> tuple[ArchitectureTable | None, bool]:
    """``(table or None, cacheable)``. An I/O error is not cached: it may pass."""
    try:
        info = library.stat()
        if info.st_size <= 0 or info.st_size > _ARCH_LIBRARY_MAX_BYTES:
            return None, True
        blob = library.read_bytes()
    except OSError as exc:
        log.warning("engine.arch_table.unreadable", library=library.name, error=str(exc))
        return None, False
    started = time.perf_counter()
    table = ArchitectureTable.from_bytes(
        blob, library=library.name, signature=(info.st_mtime_ns, info.st_size)
    )
    if not table.recognised:
        log.warning(
            "engine.arch_table.unrecognised",
            library=library.name,
            engine=library.parent.name,
            detail=(
                "the library does not name the architectures every llama.cpp build "
                f"has ({', '.join(ARCH_TABLE_CANARIES)}); architecture support is "
                "treated as unknown for this build, so nothing is refused on its word"
            ),
        )
        return None, True
    log.info(
        "engine.arch_table.read",
        library=library.name,
        engine=library.parent.name,
        names=len(table.reversed_names),
        ms=round((time.perf_counter() - started) * 1000),
    )
    return table, True


def architecture_table(location: Path) -> ArchitectureTable | None:
    """The cached architecture table of the build at ``location``, or ``None``.

    ``None`` means "cannot tell" -- no library, an unreadable one, one that is
    not llama.cpp's table -- and every caller treats it as *allow*. Keyed by the
    resolved library path plus its mtime and size, so an engine installed before
    D66 is read on first use and a reinstall over the same tag is read again.
    Never raises.
    """
    try:
        library = find_llama_library(location)
        if library is None:
            return None
        resolved = library.resolve()
        info = resolved.stat()
    except OSError:
        return None
    key = (str(resolved), info.st_mtime_ns, info.st_size)
    with _ARCH_TABLE_LOCK:
        if key in _ARCH_TABLE_CACHE:
            return _ARCH_TABLE_CACHE[key]
    table, cacheable = _read_architecture_table(resolved)
    if cacheable:
        with _ARCH_TABLE_LOCK:
            _ARCH_TABLE_CACHE[key] = table
            while len(_ARCH_TABLE_CACHE) > _ARCH_TABLE_CACHE_MAX:
                _ARCH_TABLE_CACHE.pop(next(iter(_ARCH_TABLE_CACHE)))
    return table


def knows_architecture(location: Path, arch: str | None) -> bool | None:
    """Does the build at ``location`` include ``arch``? ``None`` = cannot tell (D66)."""
    table = architecture_table(location)
    return None if table is None else table.knows(arch)


# ---------------------------------------------------------------------------
# Archive extraction
# ---------------------------------------------------------------------------


def _common_prefix(names: Sequence[str]) -> str:
    """Longest directory prefix shared by every archive member.

    Windows assets are flat; Linux assets nest ``<name>/build/bin/``. Stripping
    the whole shared prefix (not just one level) lands the binary directly in
    ``engines/<tag>/`` either way, which is what every other code path assumes.
    """
    files = [n.replace("\\", "/") for n in names if not n.endswith("/")]
    if len(files) < 2:
        return ""
    split = [f.split("/")[:-1] for f in files]
    prefix = split[0]
    for parts in split[1:]:
        keep = 0
        for a, b in zip(prefix, parts, strict=False):
            if a != b:
                break
            keep += 1
        prefix = prefix[:keep]
        if not prefix:
            return ""
    return "/".join(prefix) + "/" if prefix else ""


#: ``(path parts inside the extraction root, link target text, archive name)``.
_PendingLink = tuple[list[str], str, str]


def _member_parts(name: str) -> list[str] | None:
    """An archive member's path components, or ``None`` when it is unsafe.

    Unsafe: empty, absolute, a ``..`` component, or any component with a colon.
    The colon matters on Windows, where ``Path(name).is_absolute()`` is False
    for a drive-RELATIVE name: ``dest.joinpath("C:x", "evil.dll")`` is
    ``C:x/evil.dll`` (the current directory of drive C:, outside ``dest``), and
    ``llama-server.exe:stream`` is an NTFS alternate data stream. No release
    archive has a colon in a member name.
    """
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or Path(name).is_absolute() or name.startswith("/"):
        return None
    if any(p == ".." or ":" in p for p in parts):
        return None
    return parts


def _link_target(parts: list[str], linkname: str) -> str | None:
    """Where a link at ``parts`` points, as a path relative to the extraction root.

    ``None`` when the target is absolute, empty or climbs out of the root. The
    check is lexical (the link's own directory plus ``linkname``, normalised);
    :func:`_finish_links` repeats it against the real filesystem afterwards,
    because a chain of links can make a lexically safe path leave the root.
    """
    text = linkname.replace("\\", "/")
    if not text or text.startswith("/") or ":" in text:
        return None
    joined = posixpath.normpath(posixpath.join(*parts[:-1], text))
    if joined in ("", ".") or joined == ".." or joined.startswith("../"):
        return None
    return joined


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
    except (ValueError, OSError, RuntimeError):
        return False
    return True


def _finish_links(
    dest: Path,
    links: list[_PendingLink],
    binary: Path | None,
    *,
    kind: str,
    copy_names: frozenset[tuple[str, ...]] = frozenset(),
) -> Path | None:
    """Recreate an archive's symlinks once every regular file is on disk.

    Upstream's Linux llama.cpp tarballs ship ``libllama.so -> libllama.so.0``
    style links; dropping them leaves a binary whose dynamic loader cannot
    find its libraries, so the engine fails its own smoke test. Links are made
    *after* all files so no later member's write can follow one; only relative
    targets that stay inside ``dest`` are honoured (absolute or ``..``-escaping
    ones are skipped with a warning), and each created link is re-checked with
    ``resolve()`` against ``dest``. Where a real symlink cannot be made
    (Windows, a filesystem that refuses) the target file is copied instead.
    Members named in ``copy_names`` (tar hard links) are always copied: a hard
    link is a second name for the same data, not a pointer that can dangle.
    """
    root = dest.resolve()
    pending: list[tuple[Path, Path, str]] = []
    for parts, linkname, archive_name in links:
        rel = _link_target(parts, linkname)
        if rel is None:
            log.warning(f"engine.{kind}.skip_unsafe_link", member=archive_name, link=linkname)
            continue
        pending.append((dest.joinpath(*parts), dest.joinpath(*rel.split("/")), archive_name))

    copy_paths = {dest.joinpath(*names) for names in copy_names}

    def _make(link: Path, target: Path) -> bool:
        if os.name != "nt" and link not in copy_paths:
            try:
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(os.path.relpath(target, link.parent))
            except OSError:
                pass
            else:
                if _within(link, root):
                    return True
                link.unlink()
                log.warning(f"engine.{kind}.skip_unsafe_link", link=str(link))
                return True  # handled: refused, not retried
        if target.is_file():  # Windows, or a filesystem without symlinks
            shutil.copyfile(target, link)
            shutil.copymode(target, link)
            return True
        return False

    # A copy-fallback link whose target is itself a link made later needs
    # another pass; stop when a pass makes no progress.
    remaining = pending
    while remaining:
        left: list[tuple[Path, Path, str]] = []
        for link, target, archive_name in remaining:
            link.parent.mkdir(parents=True, exist_ok=True)
            if not _make(link, target):
                left.append((link, target, archive_name))
        if len(left) == len(remaining):
            for _link, _target, archive_name in left:
                log.warning(f"engine.{kind}.skip_unresolved_link", member=archive_name)
            break
        remaining = left
    if binary is None:
        for link, _target, _name in pending:
            if link.name == BIN_NAME and link.is_file():
                return link
    return binary


def extract_engine_zip(zip_path: Path, dest: Path) -> Path | None:
    """Extract ``zip_path`` into ``dest``, flattening a shared top-level dir.

    Returns the extracted server binary, if the archive contained one. Members
    with absolute paths or ``..`` components are skipped: a release archive
    should never contain them, and honouring one would write outside ``dest``.
    """
    dest.mkdir(parents=True, exist_ok=True)
    binary: Path | None = None
    links: list[_PendingLink] = []
    with zipfile.ZipFile(zip_path) as archive:
        prefix = _common_prefix(archive.namelist())
        for member in archive.infolist():
            name = member.filename.replace("\\", "/")
            if prefix and name.startswith(prefix):
                name = name[len(prefix) :]
            if not name or name.endswith("/"):
                continue
            safe = _member_parts(name)
            if safe is None:
                log.warning("engine.zip.skip_unsafe_member", member=member.filename)
                continue
            parts = safe
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if stat.S_ISLNK(member.external_attr >> 16):
                # A unix zip stores a symlink as a file whose content is the
                # link target. Writing that text out as a file leaves a
                # ``libllama.so`` that is a 14-byte string, not a library.
                text = archive.read(member).decode("utf-8", "replace")
                links.append((parts, text, member.filename))
                continue
            with archive.open(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            if target.name == BIN_NAME:
                binary = target
    return _finish_links(dest, links, binary, kind="zip")


#: How long a rename waits for a virus scanner to let go of freshly written files.
RENAME_TRIES = 10
RENAME_WAIT_S = 0.3


def _rename_dir(source: Path, target: Path) -> None:
    """Rename a folder, patiently: Windows refuses while anything in it is open, and a
    scanner opens every library the moment it has been extracted."""
    for attempt in range(RENAME_TRIES):
        try:
            source.rename(target)
            return
        except PermissionError:
            if os.name != "nt" or attempt + 1 == RENAME_TRIES:
                raise
            time.sleep(RENAME_WAIT_S)


def _swap_engine_dir(staged: Path, dest: Path) -> None:
    """Put a freshly extracted engine at ``dest``, moving any old one aside.

    Two renames within one directory rather than an extraction over a live
    tree (D49-7). A rename is refused *before* anything is destroyed when the
    directory is busy -- on Windows an open ``llama-server.exe`` makes the move
    fail as a whole -- whereas an in-place extract discovers the same lock
    halfway through, having already replaced some of the DLLs a running child
    depends on. On failure the previous directory is put back and the error
    says which engine is still in place.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if dest.exists():
        backup = dest.parent / f"_{dest.name}.old-{int(time.time())}"
        shutil.rmtree(backup, ignore_errors=True)
        try:
            _rename_dir(dest, backup)
        except OSError as exc:
            raise EngineError(
                f"could not replace the existing engine at {dest}: {exc}. Something is "
                "holding a file in that directory open -- unload every model using this "
                "build (Models tab, or POST /api/models/unload-all) and try again; the "
                "engine that was there is untouched"
            ) from exc
    try:
        _rename_dir(staged, dest)
    except OSError as exc:
        if backup is not None:
            with contextlib.suppress(OSError):
                _rename_dir(backup, dest)
        raise EngineError(f"could not move the new engine into {dest}: {exc}") from exc
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)


def _fmt_bytes(value: int) -> str:
    return f"{value / 1024**3:.1f} GiB"


def _is_tarball(path: Path) -> bool:
    return path.name.lower().endswith((".tar.gz", ".tgz"))


def extract_engine_archive(archive: Path, dest: Path) -> Path | None:
    """Extract a release archive: ``.zip`` (Windows) or ``.tar.gz`` (Linux, macOS)."""
    if _is_tarball(archive):
        return _extract_engine_tar(archive, dest)
    return extract_engine_zip(archive, dest)


def _extract_engine_tar(tar_path: Path, dest: Path) -> Path | None:
    """The tarball twin of :func:`extract_engine_zip`: same flattening, same guards.

    Upstream's ubuntu/macos archives nest everything under ``llama-bNNNN/``
    (or ``build/bin/``); the shared prefix is stripped so ``engines/<tag>/``
    holds the binary and its .so files directly, as the zip path does. Link
    members are skipped along with unsafe paths: a symlink pointing outside
    ``dest`` would be followed by a later member's write. The execute bit is
    carried over, because a tarball is the one archive kind that has it and
    ``llama-server`` is useless without it.
    """
    dest.mkdir(parents=True, exist_ok=True)
    binary: Path | None = None
    links: list[_PendingLink] = []
    hard_links: set[tuple[str, ...]] = set()
    with tarfile.open(tar_path, "r:*") as archive:
        members = archive.getmembers()
        prefix = _common_prefix([m.name for m in members if m.isfile()])
        for member in members:
            name = member.name.replace("\\", "/")
            if prefix and name.startswith(prefix):
                name = name[len(prefix) :]
            safe = _member_parts(name)
            parts = safe or []
            if member.issym() or member.islnk():
                if safe is None:
                    log.warning("engine.tar.skip_unsafe_member", member=member.name)
                    continue
                linkname = member.linkname.replace("\\", "/")
                if member.islnk():
                    # A hard link names another archive member by its full
                    # archive path; re-express it relative to the link's own
                    # directory so both kinds share one containment check.
                    other = linkname
                    if prefix and other.startswith(prefix):
                        other = other[len(prefix) :]
                    other_parts = [p for p in other.split("/") if p not in ("", ".")]
                    if linkname.startswith("/") or not other_parts:
                        log.warning(
                            "engine.tar.skip_unsafe_link", member=member.name, link=member.linkname
                        )
                        continue
                    linkname = "/".join([".."] * (len(parts) - 1) + other_parts)
                    hard_links.add(tuple(parts))
                links.append((parts, linkname, member.name))
                continue
            if not member.isfile():
                continue
            if safe is None:
                log.warning("engine.tar.skip_unsafe_member", member=member.name)
                continue
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            src = archive.extractfile(member)
            if src is None:  # pragma: no cover - isfile() members always extract
                continue
            with src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            if member.mode & stat.S_IXUSR:
                with contextlib.suppress(OSError):
                    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            if target.name == BIN_NAME:
                binary = target
    return _finish_links(dest, links, binary, kind="tar", copy_names=frozenset(hard_links))


def _make_executable(directory: Path) -> None:
    if os.name == "nt":
        return
    for path in directory.rglob("*"):
        if path.is_file() and (path.suffix in ("", ".sh") or path.name.startswith("llama")):
            with contextlib.suppress(OSError):
                path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


# ---------------------------------------------------------------------------
# Process helpers
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn_kwargs() -> dict[str, Any]:
    """Detach the child into its own group so we can kill the whole tree.

    Without a window: under a server that has no console each one would open its own.
    """
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


#: For the short read-only tools (``nvidia-smi``, ``git describe``): no console flashes up.
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_helper_job: Any = None
_helper_job_lock = threading.Lock()


def end_with_this_process(pid: int) -> None:
    """Have Windows end ``pid`` when this process ends, however it ends.

    What the supervisor does for a model, for a smoke test's ``llama-server``, a
    benchmark or a compiler: killed in the middle of one, StudioForge used to leave
    a program behind that held a graphics card. Best effort, and nothing on POSIX.
    """
    global _helper_job
    if os.name != "nt":
        return
    from studioforge.core.supervisor import create_child_job  # it imports this module

    with _helper_job_lock:
        if _helper_job is None:
            _helper_job = create_child_job()
        if _helper_job is not None:
            _helper_job.assign(pid)


def no_error_dialogs() -> None:
    """Have Windows report a missing DLL as an exit code instead of a message box.

    The box is modal and the program waits for somebody to click it: a build without its
    CUDA or C++ runtime made ``--version`` take two minutes and a load ten, on a machine
    with nobody in front of it. Children inherit the setting. Only this box: crash
    reports and dumps go on being written.
    """
    if sys.platform == "win32":
        import ctypes

        sem_failcriticalerrors = 0x0001
        kernel32 = ctypes.windll.kernel32
        kernel32.SetErrorMode(kernel32.GetErrorMode() | sem_failcriticalerrors)


async def _in_thread[T](func: Callable[..., T], *args: Any) -> T:
    """Run blocking file work beside the event loop, which streams every answer.

    A cancelled caller waits for the thread: what it cleans up next must not still be
    written to.
    """
    work = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await asyncio.wait([work])
        raise


def kill_process_tree(pid: int, *, timeout: float = 5.0) -> None:
    """Terminate ``pid`` and every descendant.

    A bare ``terminate()`` on ``llama-server`` can leave helper children alive
    still holding VRAM, which then makes the next load fail its VRAM check for
    no visible reason. Always kill the tree.
    """
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    try:
        victims = parent.children(recursive=True)
    except psutil.Error:
        victims = []
    victims.append(parent)
    for proc in victims:
        with contextlib.suppress(psutil.Error):
            proc.terminate()
    _gone, alive = psutil.wait_procs(victims, timeout=timeout)
    for proc in alive:
        with contextlib.suppress(psutil.Error):
            proc.kill()
    with contextlib.suppress(psutil.Error):
        psutil.wait_procs(alive, timeout=timeout)


#: ``--help`` is about 100 KB. A program that never stops printing is not an engine.
CAPTURE_MAX_BYTES = 8 * 1024 * 1024


async def _read_some(stream: asyncio.StreamReader | None) -> bytes:
    """Everything ``stream`` says, keeping the first :data:`CAPTURE_MAX_BYTES`.

    The rest is read and dropped: kept, two minutes of it filled the memory.
    """
    kept = bytearray()
    while stream is not None:
        chunk = await stream.read(65536)
        if not chunk:
            break
        kept += chunk[: max(0, CAPTURE_MAX_BYTES - len(kept))]
    return bytes(kept)


async def _drain(stream: asyncio.StreamReader | None, sink: deque[str]) -> None:
    if stream is None:
        return
    while True:
        try:
            line = await stream.readline()
        except ValueError:
            # Over 64 KiB without a line end. Reading on matters: a child whose pipe
            # nobody empties stops at its next write.
            continue
        except OSError:  # pragma: no cover - closed pipe
            return
        if not line:
            return
        sink.append(line.decode("utf-8", "replace").rstrip())


@dataclass
class _SmokeResult:
    ok: bool
    detail: str
    version_ok: bool = False
    version_string: str | None = None
    model_used: Path | None = None
    no_model: bool = False

    @property
    def passed(self) -> bool:
        """Acceptable for an install: a full pass, or a binary-only check with no model to load."""
        return self.ok or self.no_model

    @property
    def label(self) -> str:
        """The ``smoke_result`` string recorded in ``engine.json``."""
        if self.ok:
            return "passed"
        return SMOKE_BINARY_ONLY if self.no_model else "failed"


class _ProbeLike(Protocol):  # pragma: no cover - structural typing only
    def gpus(self) -> Sequence[GpuInfo]: ...


def _emit(progress: ProgressFn | None, phase: str, fraction: float) -> None:
    if progress is None:
        return
    with contextlib.suppress(Exception):  # a broken GUI callback must not fail an install
        progress(phase, max(0.0, min(1.0, fraction)))


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class EngineManager:
    """Owns ``<data_dir>/engines/``: discovery, install, verification, pruning."""

    def __init__(
        self,
        config: Config,
        *,
        probe: GpuProbe | None = None,
        client: httpx.AsyncClient | None = None,
        tag_in_use: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.config = config
        self._probe: Any = probe
        self._client = client
        self._owns_client = client is None
        #: No-GPU staging (D85): serve the stub engine instead of a real one.
        #: ``is True`` rather than truthiness so a loosely typed test config can
        #: never switch it on by accident.
        self._stub: bool = getattr(getattr(config, "engine", None), "stub", False) is True
        if self._stub:
            self._require_fake_probe(config, probe)
            from studioforge.build import mark_stub_engine

            mark_stub_engine()
        #: "Which loaded models are running engine ``<tag>``?", or ``None`` when
        #: nobody has said (the CLI, a test, first-run bootstrap). Set by
        #: ``api.app.build_state`` to a supervisor-backed check; consulted only
        #: before a reinstall re-extracts over a live directory (D49-7), so an
        #: unwired manager behaves exactly as it did before -- it just cannot
        #: name the children it would have broken.
        self.tag_in_use: Callable[[str], list[str]] | None = tag_in_use
        #: Told ``(tag, what)`` -- ``what`` is ``"install"`` or ``"activate"`` --
        #: after a build is installed or made active (D66). ``api.app.build_state``
        #: points it at the model manager, which forgets the launches it
        #: remembered as rejected: a different build may well load them. Late
        #: bound for the same reason as :attr:`tag_in_use`; an unwired manager
        #: (the CLI, a test) simply tells nobody.
        self.on_engine_change: Callable[[str, str], object] | None = None
        #: Tags something depends on, for :meth:`prune` (D98). Late-bound by
        #: ``api.app.build_state``; unwired, only the default is protected.
        self.protected: Callable[[], Iterable[str]] | None = None
        #: The latest install phase, for ``GET /api/engine`` to poll (D49-10):
        #: ``{tag, phase, fraction, done, error, updated_at}``. ``None`` until an
        #: install runs in this process. Process-local by design -- it describes
        #: an in-flight transfer, not durable state.
        self.install_progress: dict[str, Any] | None = None
        self._stub_version: str | None = None
        self._stub_started: float = time.time()
        #: What the last :meth:`list_releases` call saw and threw away (D49-3):
        #: ``{examined, kept, skipped, pages, reasons: {reason: count}}``. Kept
        #: on the manager rather than returned so the signature stays a plain
        #: list of tags for its half-dozen callers; :meth:`check_update` folds it
        #: into its payload and :func:`describe_release_filter` renders it.
        self.last_release_scan: dict[str, Any] | None = None
        #: The stable channel's last answer (D62): ``(expires_at, release)`` from
        #: :meth:`stable_release`, process-local like every other cache here;
        #: :attr:`last_stable_error` is why the answer is ``None`` when it is.
        self._stable_cache: tuple[float, dict[str, Any] | None] | None = None
        self.last_stable_error: str | None = None
        self._flag_cache: dict[str, set[str]] = {}
        self._removed_cache: dict[str, dict[str, str | None]] = {}
        self._help_cache: dict[str, str] = {}
        #: The last ``active.json`` that could be read (:meth:`_active_record`).
        self._active_seen: dict[str, Any] = {}
        no_error_dialogs()
        self._features_cache: dict[str, EngineFeatures] = {}
        #: One lock per tag around install/build. Two installs of one tag at
        #: once -- the Setup tab's Install button clicked while boot is already
        #: installing, or clicked twice -- would both stream into the same
        #: ``downloads/<asset>.zip.part`` and both extract into the same
        #: directory; the second finishes with a corrupt archive or a
        #: half-overwritten engine. Serialised, the second caller finds the
        #: engine present and passes through ``already_present``.
        self._install_locks: dict[str, asyncio.Lock] = {}
        self.os_token = self._detect_os_token()
        self.arch_token = _norm_arch(platform.machine() or "x86_64")
        # Once per process (D62): a CUDA_VISIBLE_DEVICES / CUDA_DEVICE_ORDER in
        # our own environment is stripped from every child, and this is the
        # first thing that runs on every path that can spawn one -- the server's
        # build_state and the engine CLI alike.
        warn_remapping_environment()
        # The auto-selecting probe must know the active engine's backend, so a
        # failing NVML next to a CUDA build is reported rather than papered over
        # with a Vulkan device list the build cannot use.
        bind = getattr(probe, "bind_engine_backend", None)
        if callable(bind):
            bind(self.active_backend)

    def active_backend(self) -> str | None:
        """The active engine's backend (``cuda``, ``rocm``, ``vulkan``, ``metal``), or ``None``."""
        info = self.active()
        return (info.backend or variant_backend(info.variant) or None) if info is not None else None

    def _install_lock(self, tag: str) -> asyncio.Lock:
        lock = self._install_locks.get(tag)
        if lock is None:
            lock = asyncio.Lock()
            self._install_locks[tag] = lock
        return lock

    # -- lifecycle ------------------------------------------------------

    @staticmethod
    def _detect_os_token() -> str:
        if os.name == "nt":
            return "win"
        if platform.system() == "Darwin":
            return "macos"
        return "ubuntu"

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(30.0, read=300.0),
                headers=self._api_headers(),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def _api_headers() -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "studioforge",
        }
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    # -- stub engine (no-GPU staging, D85) --------------------------------

    @staticmethod
    def _require_fake_probe(config: Config, probe: Any) -> None:
        """Refuse ``engine.stub`` unless the GPU probe is the fake one.

        The stub holds no VRAM and the planner would believe real cards were
        free; the only safe pairing is synthetic cards. A probe object is
        trusted over the config (it is what the planner reads); with no probe
        the config has to name ``gpu.backend: fake``.
        """
        if probe is not None:
            backend = str(getattr(probe, "backend", "") or "")
        else:
            backend = str(getattr(getattr(config, "gpu", None), "backend", "auto") or "auto")
        if backend != "fake":
            raise ConfigError(
                "engine.stub is on but the GPU probe is "
                f"'{backend}', not 'fake'. The stub engine is for no-GPU staging only and is "
                "refused on real hardware: set gpu.backend to 'fake' (with SF_FAKE_GPUS "
                "describing the synthetic cards), or turn engine.stub off."
            )

    @property
    def stub_mode(self) -> bool:
        """Whether this manager serves the stub engine (``engine.stub``)."""
        return self._stub

    def launch_prefix(self) -> list[str]:
        """The argv placed before the engine binary for every launch.

        ``[]`` for a real engine. For the stub, the interpreter running the
        stub module by path (stdlib only, so the child needs no import path).
        """
        if not self._stub:
            return []
        from studioforge.testing import stub_llama_server

        return [sys.executable, "-u", str(Path(stub_llama_server.__file__).resolve())]

    def _is_stub_binary(self, binary: Path) -> bool:
        return self._stub and Path(binary) == Path(sys.executable)

    def stub_info(self) -> EngineInfo:
        """The synthetic :class:`EngineInfo` for the stub engine (no files involved)."""
        return EngineInfo(
            tag=STUB_TAG,
            path=self.engines_dir / STUB_TAG,
            server_binary=Path(sys.executable),
            variant="stub",
            version_string=self._stub_version,
            smoke_tested=True,
            smoke_tested_at=self._stub_started,
            active=True,
            installed_at=self._stub_started,
            backend="",
            verified=None,
            verified_by="",
            smoke_result="passed",
            warnings=["stub engine: a test double, not llama.cpp; no GPU is used"],
        )

    def stub_features(self, tag: str | None = None) -> EngineFeatures:
        """Features of the stub's own ``--help`` (sync; for the supervisor)."""
        if not self._stub or tag not in (None, "", STUB_TAG):
            return EngineFeatures.unknown(tag or "")
        cached = self._features_cache.get(STUB_TAG)
        if cached is None:
            from studioforge.testing import stub_llama_server

            cached = parse_engine_features(stub_llama_server.help_text(), STUB_TAG)
            self._features_cache[STUB_TAG] = cached
        return cached

    async def _ensure_stub_engine(self) -> EngineInfo:
        """:meth:`ensure_engine` for the stub: the boot check, no download, no install."""
        info = self.stub_info()
        smoke = await self._boot_check(STUB_TAG, info)
        if not smoke.version_ok:
            raise EngineError(f"the stub engine does not run: {smoke.detail}")
        info.version_string = smoke.version_string or info.version_string
        self._stub_version = info.version_string
        log.warning(
            "engine_stub_mode",
            detail=(
                "engine.stub is on: every load starts a stub llama-server and no GPU is "
                "touched. This instance is for staging only; the build reads +stub."
            ),
            version=info.version_string,
        )
        return info

    # -- paths ----------------------------------------------------------

    @property
    def engines_dir(self) -> Path:
        return self.config.engines_dir

    def engine_dir(self, tag: str) -> Path:
        # A tag arrives from config, a per-model setting or the install route's
        # body and becomes a directory name under engines/. Anything that is
        # not one plain path component ("../..", "b1/../../x", "") is refused
        # before it can name a directory outside the engines tree.
        if not _SAFE_TAG_RE.fullmatch(tag or "") or tag.strip(".") == "":
            raise EngineError(
                f"invalid engine tag {tag!r}: expected a llama.cpp build tag such as "
                "'b10425' (letters, digits, '.', '_' or '-' only)"
            )
        return self.engines_dir / tag

    @property
    def vendor_dir(self) -> Path:
        """Pre-existing llama.cpp checkout used to skip a fresh clone."""
        env = os.environ.get("SF_VENDOR_LLAMA_CPP")
        if env:
            return Path(env)
        return self.config.data_dir.parent / "vendor" / "llama.cpp"

    # ------------------------------------------------------------------
    # Discovery / selection
    # ------------------------------------------------------------------

    async def list_releases(
        self, limit: int = 30, *, include_prerelease: bool = False
    ) -> list[str]:
        """Newest ``limit`` *installable* release tags, newest build first.

        Filtered, not raw. On 2026-08-18 llama.cpp published a **prerelease**
        tagged ``v0.1.2`` carrying no prebuilt Windows CUDA archives at all,
        sitting at the top of the release list above the ordinary ``b10488`` /
        ``b10486`` builds. Returning it unfiltered made the Server tab offer
        "Engine b10425 -- v0.1.2 is available" behind a button that could only
        ever fail: ``no GPU-capable llama-server build ... available variants:
        <none>``. Three filters, each guarding a different assumption:

        * ``draft`` entries are not published at all and their assets 404;
        * a ``prerelease`` entry is excluded unless ``include_prerelease`` --
          **only when its tag is not a build tag** (D49-1). Upstream publishes
          ordinary ``bNNNN`` builds with the flag set, so honouring it there hid
          every newer engine; see :func:`_release_skip_reason`;
        * the tag must match :data:`ENGINE_TAG_RE`. This one is **unconditional**
          -- ``include_prerelease=True`` widens the release *kind*, never the tag
          scheme -- because ``pinned_tag``, the ``llama-bNNNN-bin-...`` asset
          parser, ``engines/<tag>/``, ``active.json`` and the source-build
          ``git clone --branch <tag>`` all assume ``bNNNN``. A ``vX.Y.Z`` tag is
          not an engine this manager can install under any flag.

        Sorted by build number descending rather than trusting the API's order.

        **Paged, and it can still return fewer tags than asked for (D49-2).**
        The single over-fetched page this used to do made the answer cliff on
        ``limit``: with the filter of the day rejecting 71 of the newest 100
        entries, ``limit=5`` fetched 20 and returned nothing, ``limit=20``
        fetched 40 and returned nothing, and ``limit=50`` fetched 100 and
        returned 26 -- the same repository, three different universes. It now
        walks ``page=1..`` at :data:`RELEASE_PAGE_SIZE` until ``limit`` eligible
        tags are in hand or :data:`RELEASE_MAX_PAGES` are exhausted, so a run of
        ineligible entries costs another request rather than the answer. Beyond
        that budget the honest contract is "fewer": what was filtered, and why,
        is recorded in :attr:`last_release_scan` for the caller to say so.
        """
        url = f"{GITHUB_API}/repos/{self.config.engine.repo}/releases"
        tags: list[str] = []
        seen: set[str] = set()
        reasons: dict[str, int] = {}
        examined = 0
        pages = 0
        for page in range(1, RELEASE_MAX_PAGES + 1):
            try:
                resp = await self.client.get(
                    url, params={"per_page": RELEASE_PAGE_SIZE, "page": page}
                )
                _raise_for_rate_limit(resp, "list llama.cpp releases")
                resp.raise_for_status()
                payload = resp.json()
            except httpx.HTTPError as exc:
                raise EngineError(f"could not list llama.cpp releases: {exc}") from exc
            if not isinstance(payload, list):
                raise EngineError("unexpected response listing llama.cpp releases")
            pages = page
            for entry in payload:
                if not isinstance(entry, dict):
                    continue
                tag = entry.get("tag_name")
                if not isinstance(tag, str) or not tag or tag in seen:
                    continue
                seen.add(tag)
                examined += 1
                reason = _release_skip_reason(entry, tag, include_prerelease=include_prerelease)
                if reason is not None:
                    reasons[reason] = reasons.get(reason, 0) + 1
                    continue
                tags.append(tag)
            # A short page is the last page: asking for page 2 of a repository
            # with 40 releases returns [] and costs a request to learn it.
            if len(tags) >= limit or len(payload) < RELEASE_PAGE_SIZE:
                break

        self.last_release_scan = {
            "examined": examined,
            "kept": len(tags),
            "skipped": sum(reasons.values()),
            "pages": pages,
            "reasons": dict(reasons),
        }
        if reasons:
            # Once, at debug: this is normal upstream traffic, not an incident,
            # but "why is b10488 not offered" needs an answer somewhere.
            log.debug("engine.releases.filtered", reasons=reasons, kept=len(tags), pages=pages)
        tags.sort(key=lambda t: build_number(t) or 0, reverse=True)
        return tags[:limit]

    async def check_update(self, *, limit: int = 5, probe_assets: int = 3) -> dict[str, Any]:
        """Is there a newer engine this box can actually install?

        Replaces the ``latest = releases[0]; latest != current`` check that was
        copy-pasted into the GUI, the ``/capabilities`` route and the CLI. That
        shape was wrong twice over: it offered whatever tag sorted first even
        when the release had no asset for this driver (the ``v0.1.2`` prerelease
        of 2026-08-18), and ``!=`` calls a *downgrade* an update -- ``b10441`` is
        installed here while ``b10425`` is active.

        So ``latest`` is the newest tag that has a **selectable** asset for this
        box, verified by actually reading its asset list. Only the newest
        ``probe_assets`` tags are checked, one GitHub call each: on release day a
        build can be tagged minutes before its Windows zips finish uploading, so
        the newest tag legitimately having no asset yet is a normal state that
        must not hide the perfectly good build underneath it.

        Returns ``checked``/``current``/``latest``/``update_available``/
        ``recent``/``latest_variant``/``skipped``/``filtered``/
        ``filter_summary``. ``current`` is the **active** tag (``active.json``
        wins over ``engine.pinned_tag`` -- see :meth:`check_pinned_tag`),
        falling back to the pin. A per-tag asset failure lands in ``skipped``
        (``[{tag, reason}]``) and never raises; only a failure to list releases
        at all raises :class:`EngineError`, so a caller can show it.

        ``filtered`` is :attr:`last_release_scan` -- how many releases were read
        and how many each filter reason dropped -- and ``filter_summary`` is
        that as one sentence (:func:`describe_release_filter`). Both exist
        because "no update available" and "every release was filtered out" look
        identical from the outside, and for ten days in August 2026 the second
        one was rendering as the first on every surface (D49-3).

        **The stable channel rides beside it (D62).** ``stable`` is
        :meth:`stable_release` (``{version, tag, published_at}`` or ``None``,
        with ``stable_error`` saying why), ``stable_variant`` the asset this box
        can install for that build (``source`` when only a build from source
        would, as for ``latest``), and ``update_channel`` / ``recommended_tag``
        / ``recommended_variant`` / ``update_recommended`` are the channel's
        verdict: on ``stable`` the blessed build, on ``latest`` the same tag as
        ``latest``. ``latest`` and ``update_available`` keep their pre-D62
        meaning on both channels, so a caller that never learned about channels
        reads exactly what it used to. A stable channel that cannot be read
        recommends nothing -- never ``latest`` in disguise -- and says why.
        """
        current = self._read_active() or self.config.engine.pinned_tag
        releases = await self.list_releases(limit)
        skipped: list[dict[str, str]] = []
        latest: str | None = None
        latest_variant: str | None = None

        gpus = self._gpus()
        driver = self._cuda_driver_version()
        probed: dict[str, tuple[str | None, str | None, bool]] = {}
        for tag in releases[: max(1, probe_assets)]:
            probed[tag] = await self._installable_variant(tag, gpus=gpus, driver=driver)
            variant, reason, _missing = probed[tag]
            if variant is None:
                skipped.append({"tag": tag, "reason": reason or "no installable asset"})
                continue
            latest = tag
            latest_variant = variant
            break

        if latest is None and releases and self.config.engine.allow_source_build:
            # Nothing prebuilt fits, but a source build is exactly the documented
            # fallback for that (D2/D3), and it clones by tag -- so the newest
            # release is installable after all, just slowly.
            latest = releases[0]
            latest_variant = "source"

        current_n = build_number(current)
        latest_n = build_number(latest)
        update_available = latest_n is not None and (current_n is None or latest_n > current_n)

        # D62: the stable channel, probed the same way, and the channel's verdict.
        channel = self.config.engine.update_channel
        stable = await self.stable_release()
        stable_tag = str(stable["tag"]) if stable else None
        stable_variant: str | None = None
        if stable_tag is not None:
            if stable_tag == latest:
                stable_variant = latest_variant
            else:
                # Reuse the loop's probe when it already covered this tag: one
                # GitHub call, and one ``skipped`` entry, per tag.
                seen_above = stable_tag in probed
                if seen_above:
                    stable_variant, reason, missing = probed[stable_tag]
                else:
                    stable_variant, reason, missing = await self._installable_variant(
                        stable_tag, gpus=gpus, driver=driver
                    )
                if stable_variant is None:
                    if not missing and self.config.engine.allow_source_build:
                        stable_variant = "source"
                    elif not seen_above:
                        skipped.append(
                            {"tag": stable_tag, "reason": reason or "no installable asset"}
                        )
        if channel == "latest":
            recommended_tag, recommended_variant = latest, latest_variant
        else:
            recommended_tag = stable_tag if stable_variant is not None else None
            recommended_variant = stable_variant
        recommended_n = build_number(recommended_tag)
        update_recommended = recommended_n is not None and (
            current_n is None or recommended_n > current_n
        )
        scan = dict(self.last_release_scan or {})
        return {
            "checked": True,
            "current": current,
            "latest": latest,
            "update_available": update_available,
            "recent": list(releases),
            "latest_variant": latest_variant,
            "skipped": skipped,
            "filtered": scan,
            "filter_summary": describe_release_filter(scan),
            "update_channel": channel,
            "stable": stable,
            "stable_variant": stable_variant,
            "stable_error": self.last_stable_error,
            "recommended_tag": recommended_tag,
            "recommended_variant": recommended_variant,
            "update_recommended": update_recommended,
        }

    async def stable_release(self, *, refresh: bool = False) -> dict[str, Any] | None:
        """The build upstream's newest version release blesses, or ``None`` (D62).

        ``{"version": "v0.4.0", "tag": "b10809", "published_at": ...}``: the
        newest non-prerelease, non-draft ``vX.Y.Z`` release -- GitHub's
        ``releases/latest`` is exactly that, see :data:`VERSION_TAG_RE` -- and
        the ``bNNNN`` its ``nightly-tag.txt`` names. Two GitHub reads, cached on
        this manager for :data:`STABLE_RELEASE_TTL_S`; a failure is cached for
        :data:`STABLE_RELEASE_RETRY_S`, logged, recorded in
        :attr:`last_stable_error` and returned as ``None``. ``GET /api/engine``
        reads this, and a status call must never raise or hang for a pointer
        file. ``refresh`` bypasses a still-fresh cache.
        """
        now = time.monotonic()
        if not refresh and self._stable_cache is not None and now < self._stable_cache[0]:
            cached = self._stable_cache[1]
            return dict(cached) if cached is not None else None
        found: dict[str, Any] | None
        error: str | None
        try:
            found, error = await self._read_stable_pointer(), None
        except EngineError as exc:
            found, error = None, str(exc)
        previous = self.last_stable_error
        self.last_stable_error = error
        ttl = STABLE_RELEASE_TTL_S if found is not None else STABLE_RELEASE_RETRY_S
        self._stable_cache = (now + ttl, found)
        if found is None:
            # Once per distinct reason: a poller retrying every minute while
            # GitHub is unreachable is one fact, not sixty warnings an hour.
            emit = log.debug if error == previous else log.warning
            emit("engine.stable.unavailable", error=error)
        else:
            log.debug("engine.stable", version=found["version"], tag=found["tag"])
        return dict(found) if found is not None else None

    async def _read_stable_pointer(self) -> dict[str, Any]:
        """``releases/latest`` -> its ``nightly-tag.txt`` -> the blessed build.

        Every failure is an :class:`EngineError` naming the step, so
        :meth:`stable_release` can record one reason and the surfaces can print
        it. A build tag at ``releases/latest`` (upstream stopped flagging builds
        prerelease) is a failure too: the channel would otherwise quietly turn
        into ``latest``, which is the one thing the operator opted out of.
        """
        repo = self.config.engine.repo
        timeout = httpx.Timeout(STABLE_LOOKUP_TIMEOUT_S)
        try:
            resp = await self.client.get(
                f"{GITHUB_API}/repos/{repo}/releases/latest", timeout=timeout
            )
            _raise_for_rate_limit(resp, "read the stable engine channel")
            if resp.status_code == 404:
                raise EngineError(f"{repo} has published no full (non-prerelease) release")
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError as exc:
            raise EngineError(f"could not read the stable engine channel: {exc}") from exc
        if not isinstance(payload, dict):
            raise EngineError("unexpected response reading the stable engine channel")
        version = payload.get("tag_name")
        if not isinstance(version, str) or not VERSION_TAG_RE.match(version):
            raise EngineError(
                f"the newest full release of {repo} is {version!r}, not a vX.Y.Z version "
                f"release carrying a {STABLE_POINTER_ASSET} pointer"
            )
        names = {
            entry.get("name")
            for entry in _as_iterable(payload.get("assets"))
            if isinstance(entry, dict)
        }
        if STABLE_POINTER_ASSET not in names:
            raise EngineError(f"{version} carries no {STABLE_POINTER_ASSET} asset naming its build")
        url = f"https://github.com/{repo}/releases/download/{version}/{STABLE_POINTER_ASSET}"
        try:
            pointer = await self.client.get(url, timeout=timeout, headers={"Accept": "text/plain"})
            pointer.raise_for_status()
        except httpx.HTTPError as exc:
            raise EngineError(f"could not read {version}'s {STABLE_POINTER_ASSET}: {exc}") from exc
        if len(pointer.content) > 4096:
            raise EngineError(
                f"{version}'s {STABLE_POINTER_ASSET} is {len(pointer.content)} bytes, "
                "not a one-line build tag"
            )
        lines = [line.strip() for line in pointer.text.splitlines() if line.strip()]
        tag = lines[0] if lines else ""
        if not ENGINE_TAG_RE.match(tag):
            raise EngineError(
                f"{version}'s {STABLE_POINTER_ASSET} names {tag[:40]!r}, not a bNNNN build tag"
            )
        return {"version": version, "tag": tag, "published_at": payload.get("published_at")}

    async def prebuilt_variant(self, tag: str) -> tuple[str | None, str | None]:
        """``(variant, reason)``: the prebuilt asset :meth:`install` would pick for ``tag``.

        ``variant`` is ``None`` when no prebuilt archive fits this box (or the
        release could not be read), with ``reason`` saying why -- the case in
        which :meth:`install` falls back to :meth:`build_from_source`. The same
        probe :meth:`check_update` runs per tag: one GitHub call, no download.
        """
        variant, reason, _missing = await self._installable_variant(
            tag, gpus=self._gpus(), driver=self._cuda_driver_version()
        )
        return variant, reason

    async def _installable_variant(
        self, tag: str, *, gpus: Sequence[GpuInfo], driver: tuple[int, int] | None
    ) -> tuple[str | None, str | None, bool]:
        """``(variant, reason, missing)`` for one tag: the asset this box can
        install, or why not. ``missing`` is true when the release itself could
        not be read -- a source build clones by tag, so that case must not fall
        back to one the way "no asset fits" may."""
        try:
            assets = await self.list_assets(tag)
            asset = self.select_asset(assets, gpus=gpus, cuda_driver=driver)
        except EngineError as exc:
            return None, str(exc), True
        if asset is None:
            variants = self._host_variants(assets)
            return (
                None,
                (
                    f"no asset for {self.os_token}/{self.arch_token} is compatible "
                    f"with this driver (CUDA {_fmt_version(driver)}); "
                    f"available variants: {', '.join(variants)}"
                ),
                False,
            )
        return asset.variant, None, False

    async def list_assets(self, tag: str) -> list[EngineAsset]:
        """Release archives for ``tag``, parsed into :class:`EngineAsset`."""
        url = f"{GITHUB_API}/repos/{self.config.engine.repo}/releases/tags/{tag}"
        try:
            resp = await self.client.get(url)
            if resp.status_code == 404:
                raise EngineError(f"llama.cpp release '{tag}' does not exist upstream")
            _raise_for_rate_limit(resp, f"fetch llama.cpp release '{tag}'")
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError as exc:
            raise EngineError(f"could not fetch llama.cpp release '{tag}': {exc}") from exc
        raw = payload.get("assets") if isinstance(payload, dict) else None
        if not isinstance(raw, list):
            raise EngineError(f"release '{tag}' returned no asset list")
        return build_assets(tag, raw)

    def select_asset(
        self,
        assets: Sequence[EngineAsset],
        *,
        gpus: Sequence[GpuInfo],
        cuda_driver: tuple[int, int] | None,
        backend: str | None = None,
    ) -> EngineAsset | None:
        """Pick the best prebuilt archive for this box, or ``None``.

        The backend is the GPU API the probe detected (``backend`` overrides
        it): CUDA archives for NVIDIA, ``rocm-*`` / ``hip-*`` for AMD,
        ``vulkan`` for Vulkan, the macOS arm64 archive for Metal. Only an
        archive for the detected backend is ever eligible -- a CPU archive never
        is -- so Vulkan/ROCm assets are reachable exactly when the probe says
        the box is driven through them.

        Eligibility rule (the one correctness rule that matters here): an asset
        built against CUDA *X.Y* runs only on a driver whose supported CUDA
        version is **>= X.Y**. CUDA has forward -- not backward -- minor-version
        compatibility, so a driver advertising CUDA 13.0 happily runs a 12.4
        build but cannot load a 13.3 one. We therefore keep assets where
        ``asset_cuda <= driver_cuda`` and take the highest of those.

        Returning ``None`` when nothing is eligible is deliberate. A CPU or
        Vulkan archive would "work" in the sense of starting, and then quietly
        violate the project's core GPU-only policy -- every VRAM estimate,
        eviction decision and rejection message assumes all layers are on the
        GPU. Better to hand ``ensure_engine`` a ``None`` so it can fall back to
        a source build against the actual compute capabilities.
        """
        matching = [
            a
            for a in assets
            if _os_matches(a.os_token, self.os_token) and a.arch == self.arch_token
        ]
        if not matching:
            return None

        requested = self.config.engine.cuda_variant.strip()
        if requested and requested.lower() != "auto":
            return self._select_explicit(matching, requested)

        chosen_backend = backend or detected_backend(gpus)
        if chosen_backend != "cuda":
            return self._select_non_cuda(matching, chosen_backend)

        cuda = [a for a in matching if a.is_cuda]
        if cuda:
            eligible = [a for a in cuda if _cuda_eligible(a.cuda_version, cuda_driver)]
            if eligible:
                best = max(eligible, key=lambda a: a.cuda_version or (0, 0))
                log.debug(
                    "engine.select_asset",
                    chosen=best.name,
                    driver_cuda=cuda_driver,
                    considered=[a.variant for a in cuda],
                )
                return best
            log.info(
                "engine.select_asset.no_eligible_cuda",
                driver_cuda=cuda_driver,
                available=[a.variant for a in cuda],
            )

        return None

    def _select_non_cuda(self, matching: Sequence[EngineAsset], backend: str) -> EngineAsset | None:
        """Best archive for a ROCm / Vulkan / Metal box, or ``None``.

        Highest ROCm release wins (``hip-*`` Windows builds carry no version and
        rank below any ``rocm-X.Y``). A box with no archive for its backend gets
        ``None`` -- the caller falls back to a source build -- never a CPU
        archive.
        """
        pool = [a for a in matching if a.backend == backend]
        if not pool:
            log.info(
                "engine.select_asset.no_asset_for_backend",
                backend=backend,
                available=sorted({a.variant for a in matching}),
            )
            return None
        if backend == "rocm":

            def rank(asset: EngineAsset) -> tuple[int, int]:
                return _parse_version(re.sub(r"^(?:rocm|hip)-?", "", asset.variant)) or (0, 0)

            return max(pool, key=rank)
        return sorted(pool, key=lambda a: a.name)[0]

    def _host_variants(self, assets: Sequence[EngineAsset]) -> list[str]:
        """The variants upstream ships for *this* os/arch, for a refusal message.

        Listing every variant in the release made a Linux refusal read "no
        build for ubuntu/x64 ... available variants: cuda-13.3" -- the
        Windows builds -- which points the reader at a download that does
        not exist for them. "<none>" is the honest answer there.
        """
        matching = {
            a.variant
            for a in assets
            if _os_matches(a.os_token, self.os_token) and a.arch == self.arch_token
        }
        return sorted(matching) or ["<none>"]

    def _select_explicit(self, matching: Sequence[EngineAsset], requested: str) -> EngineAsset:
        want = requested if not requested[0].isdigit() else f"cuda-{requested}"
        if want == "cpu":
            raise EngineError(
                "engine.cuda_variant='cpu' is not supported: StudioForge is GPU-only and "
                "every VRAM estimate assumes all layers are offloaded"
            )
        for asset in matching:
            if asset.variant == want:
                return asset
        available = sorted({a.variant for a in matching})
        raise EngineError(
            f"engine.cuda_variant={requested!r} matches no asset for "
            f"{self.os_token}/{self.arch_token}; available variants: {', '.join(available)}"
        )

    # ------------------------------------------------------------------
    # Local inventory
    # ------------------------------------------------------------------

    def installed(self) -> list[EngineInfo]:
        """Every engine directory that actually contains a server binary."""
        if self._stub:
            return [self.stub_info()]
        root = self.engines_dir
        if not root.is_dir():
            return []
        active_tag = self._read_active()
        found: list[EngineInfo] = []
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith(("src-", ".", "_")):
                continue
            binary = find_server_binary(entry)
            if binary is None:
                continue
            found.append(self._info_for(entry, binary, active_tag))
        found.sort(key=lambda info: info.installed_at)
        return found

    def _info_for(self, directory: Path, binary: Path, active_tag: str | None) -> EngineInfo:
        meta: dict[str, Any] = {}
        meta_path = directory / META_FILE
        if meta_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
        flags: list[str] = []
        flags_path = directory / FLAGS_FILE
        if flags_path.is_file():
            with contextlib.suppress(OSError):
                flags = sorted(
                    line.strip()
                    for line in flags_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
        installed_at = meta.get("installed_at")
        if not isinstance(installed_at, int | float):
            with contextlib.suppress(OSError):
                installed_at = directory.stat().st_mtime
        build_log = meta.get("build_log")
        variant = str(meta.get("variant") or "")
        if not variant or variant == "unknown":
            variant = guess_variant(directory)
        verified = meta.get("verified")
        warnings = meta.get("warnings")
        smoke_result = meta.get("smoke_result")
        if not isinstance(smoke_result, str) or not smoke_result:
            smoke_result = "passed" if meta.get("smoke_tested") else "not_run"
        elif smoke_result == "partial":  # the pre-2.0.0 spelling of binary-only
            smoke_result = SMOKE_BINARY_ONLY
        return EngineInfo(
            tag=directory.name,
            path=directory,
            server_binary=binary,
            variant=variant,
            version_string=meta.get("version_string"),
            smoke_tested=bool(meta.get("smoke_tested", False)),
            smoke_tested_at=meta.get("smoke_tested_at"),
            active=same_tag(directory.name, active_tag),
            installed_at=float(installed_at or time.time()),
            flags=flags,
            build_log=Path(build_log) if isinstance(build_log, str) else None,
            backend=str(meta.get("backend") or variant_backend(variant)),
            verified=verified if isinstance(verified, bool) else None,
            verified_by=str(meta.get("verified_by") or ""),
            smoke_result=smoke_result,
            warnings=[str(w) for w in warnings] if isinstance(warnings, list) else [],
            archive_sha256=(
                str(meta["archive_sha256"]) if isinstance(meta.get("archive_sha256"), str) else None
            ),
        )

    def list_engines(self) -> list[dict[str, Any]]:
        """One record per installed engine tag: the data behind ``engine list``.

        ``backend`` (cuda/rocm/vulkan/metal, ``""`` when unknowable),
        ``verified`` (``True`` = archive matched a published SHA-256, ``False``
        = installed without that guarantee, ``None`` = installed before
        verification existed), ``smoke_result`` (passed / binary-only / failed /
        not_run), ``installed_at`` (epoch seconds) and any install-time
        warnings. Oldest install first, like :meth:`installed`.
        """
        return [engine_record(info) for info in self.installed()]

    def real_tag(self, tag: str) -> str | None:
        """The installed folder ``tag`` means, spelled as it is on disk; ``None`` if none.

        Windows opens ``B100`` and ``b100.`` as the folder ``b100``, while every
        guard ("is this the default?", "does a model pin it?") compares text. So
        a tag is looked up among the names that exist, and what comes back is the
        one spelling everything else uses (D98).
        """
        self.engine_dir(tag)  # refuses what is not one plain folder name
        try:
            names = {entry.name for entry in self.engines_dir.iterdir()}
        except OSError:
            return None
        if tag in names:
            return tag
        if os.name != "nt":
            return None
        tag = tag.rstrip(". ")  # Windows drops these from the end of a name
        return next((name for name in names if same_tag(name, tag)), None)

    def get(self, tag: str) -> EngineInfo | None:
        """The installed build ``tag``; ``.tag`` of the answer is the folder's own name."""
        if self._stub:
            return self.stub_info() if tag == STUB_TAG else None
        real = self.real_tag(tag)
        if real is None:
            return None
        directory = self.engine_dir(real)
        if not directory.is_dir():
            return None
        binary = find_server_binary(directory)
        if binary is None:
            return None
        return self._info_for(directory, binary, self._read_active())

    def active(self) -> EngineInfo | None:
        """The engine new loads should use.

        Falls back to the configured pinned tag, then to the newest install, so
        a missing/stale ``active.json`` degrades instead of breaking startup.
        """
        if self._stub:
            return self.stub_info()
        tag = self._read_active()
        if tag:
            info = self.get(tag)
            if info is not None:
                return info
        info = self.get(self.config.engine.pinned_tag)
        if info is not None:
            return info
        found = self.installed()
        # Nothing names a default. A custom build (D98: it has an about.json with
        # a source of its own) was added for particular models and is the last
        # thing to hand to all of them.
        official = [entry for entry in found if build_number(entry.tag) is not None]
        return (official or found)[-1] if found else None

    def server_binary(self, tag: str | None = None) -> Path:
        """Absolute path to a specific engine's ``llama-server``."""
        if self._stub and tag in (None, STUB_TAG):
            return Path(sys.executable)
        if tag is None:
            info = self.active()
            if info is None:
                raise EngineError(
                    "no llama-server engine is installed, so nothing can be loaded. Install "
                    f"{self.config.engine.pinned_tag} from the Setup tab (llama.cpp engine -> "
                    "Install), or run `studioforge engine --update` "
                    f"(expected under {self.engines_dir})"
                )
            return info.server_binary
        # The same lookup as every guard uses, or a pin could run a build that the
        # guards do not know is in use.
        directory = self.engine_dir(self.real_tag(tag) or tag)
        binary = find_server_binary(directory)
        if binary is None:
            raise EngineError(
                f"engine '{tag}' is not installed (looked in {directory}). This model pins "
                f"engine_tag={tag!r}: install that build from the Setup tab, or clear the "
                f"model's engine_tag to use the active engine"
            )
        return binary

    def architecture_table(self, tag: str | None = None) -> ArchitectureTable | None:
        """Build ``tag``'s architecture table (``None`` = the active build), if readable (D66).

        Read off the installed files on first use, so a build installed before
        D66 needs no reinstall. ``None`` -- no engine, a pin naming a build that
        is not installed, a library that cannot be read -- means "cannot tell".
        """
        if self._stub and tag in (None, STUB_TAG):
            return None  # the stub loads no model: nothing to read, nothing to refuse
        try:
            binary = self.server_binary(tag)
        except Exception:  # noqa: BLE001 - "cannot tell" is never a refusal
            return None
        return architecture_table(binary)

    def knows_architecture(self, tag: str | None, arch: str | None) -> bool | None:
        """Does build ``tag`` (``None`` = active) include ``arch``? ``None`` = cannot tell."""
        table = self.architecture_table(tag)
        return None if table is None else table.knows(arch)

    def prune(self, keep: int | None = None) -> list[str]:
        """Delete old engine directories, newest ``keep`` retained.

        The active tag and the configured pinned tag are never removed however
        old they are -- pruning the engine currently in use, or the one config
        says to use, would break the next load rather than save disk. Neither is
        a build :attr:`protected` names: one a model pins, a rule uses or a child
        is running (D98).
        """
        limit = self.config.engine.keep_versions if keep is None else keep
        limit = max(0, limit)
        protected = {self.config.engine.pinned_tag}
        active_tag = self._read_active()
        if active_tag:
            protected.add(active_tag)
        if self.protected is not None:
            protected |= set(self.protected())
        protected = {tag_key(tag) for tag in protected}
        newest_first = sorted(self.installed(), key=lambda i: i.installed_at, reverse=True)
        removed: list[str] = []
        for index, info in enumerate(newest_first):
            if index < limit or tag_key(info.tag) in protected:
                continue
            try:
                shutil.rmtree(info.path)
            except OSError as exc:  # pragma: no cover - locked files on Windows
                log.warning("engine.prune.failed", tag=info.tag, error=str(exc))
                continue
            self.forget_caches(info.tag)
            removed.append(info.tag)
        if removed:
            log.info("engine.pruned", tags=removed, keep=limit)
        return removed

    # -- active marker --------------------------------------------------

    def _read_active(self) -> str | None:
        tag = self._active_record().get("tag")
        return tag if isinstance(tag, str) else None

    def _read_previous(self) -> str | None:
        tag = self._active_record().get("previous")
        return tag if isinstance(tag, str) else None

    def _active_record(self) -> dict[str, Any]:
        """``active.json``; ``{}`` when there is none or it is damaged.

        Held by another program for a moment (a backup, a scanner, a write of ours) is
        neither: read as "no default", the next load ran on the pinned or newest build
        and the default could be removed. The last answer stands instead.
        """
        path = self.engines_dir / ACTIVE_FILE
        for attempt in range(4):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (FileNotFoundError, NotADirectoryError, ValueError):
                self._active_seen = {}
                return {}
            except OSError as exc:
                if attempt == 3:
                    log.warning("engine.active.unreadable", error=str(exc), using=self._active_seen)
                    return self._active_seen
                time.sleep(0.03)
                continue
            self._active_seen = data if isinstance(data, dict) else {}
            return self._active_seen
        return self._active_seen  # pragma: no cover - the loop always answers

    def forget_caches(self, tag: str) -> None:
        """Drop everything remembered about build ``tag``: its files changed or are gone."""
        self._flag_cache.pop(tag, None)
        self._removed_cache.pop(tag, None)
        self._help_cache.pop(tag, None)
        self._features_cache.pop(tag, None)

    def check_pinned_tag(self) -> str | None:
        """Warn when ``engine.pinned_tag`` disagrees with ``active.json``.

        ``active.json`` wins -- :meth:`active` reads it first, so every load
        runs whatever it names. That is correct (a rollback has to survive a
        config that still points at the bad build) and it is also invisible:
        config.yaml said ``b10441`` for weeks while every child launched
        ``b10425``, so anyone reading the config to work out which engine was
        running got the wrong answer, including us.

        Returns the active tag when the two disagree, else ``None``. Called at
        startup rather than on every :meth:`active` lookup, because a warning
        that repeats on a hot path stops being read.
        """
        active_tag = self._read_active()
        pinned = self.config.engine.pinned_tag
        if not active_tag or active_tag == pinned:
            return None
        log.warning(
            "engine_tag_drift",
            pinned_tag=pinned,
            active_tag=active_tag,
            detail=(
                f"config.yaml pins engine {pinned} but engines/active.json says "
                f"{active_tag}, and active.json wins -- every load runs {active_tag}. "
                f"Set engine.pinned_tag to {active_tag} if the rollback was "
                f"deliberate, or re-activate {pinned} if it was not."
            ),
        )
        return active_tag

    def set_active(self, tag: str) -> None:
        """Persist the active tag as ``engines/active.json``.

        Not the SQLite registry: the engine must be resolvable during first-run
        bootstrap, before a database exists, and by the watchdog process.
        """
        self.engines_dir.mkdir(parents=True, exist_ok=True)
        path = self.engines_dir / ACTIVE_FILE
        tmp = path.with_suffix(".json.tmp")
        payload: dict[str, Any] = {"tag": tag, "updated_at": time.time()}
        # What "go back to the previous engine" goes back to (D98). Re-activating
        # the current build must not make it its own predecessor.
        before = self._read_active()
        previous = before if before and before != tag else self._read_previous()
        if previous and previous != tag:
            payload["previous"] = previous
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for attempt in range(5):
            try:
                tmp.replace(path)
                break
            except PermissionError:  # Windows: somebody is reading it this instant
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
        self._notify_engine_change(tag, "activate")

    def _notify_engine_change(self, tag: str, what: str) -> None:
        """Tell :attr:`on_engine_change`, if anyone is listening. Never raises."""
        callback = self.on_engine_change
        if callback is None:
            return
        try:
            callback(tag, what)
        except Exception as exc:  # noqa: BLE001 - bookkeeping must not fail an install
            log.warning("engine.change_listener_failed", tag=tag, what=what, error=str(exc))

    async def activate(self, tag: str) -> EngineInfo:
        """Make an installed build the live engine (D49-4/D49-5).

        The explicit half of the split that :meth:`install` gave up: installing
        unpacks a binary, activating decides that new loads should use it. The
        tag must already be installed -- activating a build that is not there
        would write an ``active.json`` every subsequent load falls back out of,
        which is drift wearing a success message.

        Writes ``active.json`` only. **The pin is the caller's job**: the config
        key ``engine.pinned_tag`` is what survives a restart, and the route
        (``POST /api/engine/activate``) and the GUI set it beside this call so
        the two cannot be written from two different places with two different
        opinions. Warms the flag cache (D49-12) so the first validation against
        the new build does not pay for a ``--help`` run.
        """
        info = self.get(tag)
        if info is None:
            installed = ", ".join(entry.tag for entry in self.installed()) or "none"
            raise EngineError(
                f"cannot activate engine '{tag}': it is not installed under {self.engines_dir} "
                f"(installed: {installed}). Install it first"
            )
        tag = info.tag
        self.set_active(tag)
        info.active = True
        await self._warm_flag_cache(tag)
        log.info("engine.activated", tag=tag, variant=info.variant)
        return info

    async def _warm_flag_cache(self, tag: str) -> None:
        """Populate ``engines/<tag>/flags.txt`` now rather than on first use.

        :attr:`EngineInfo.flags` is a view of that file and the only writer is
        :meth:`supported_flags`, reached only from flag validation -- so a fresh
        install reported "no flags" until somebody happened to validate an
        expert-tier flag string against it, which reads as a build that supports
        nothing. One ``--help`` run of a binary we have just smoke-tested fixes
        it (D49-12). Never fatal: the lazy path still works.
        """
        try:
            await self.supported_flags(tag)
        except Exception as exc:  # noqa: BLE001 - a cold cache is not an install failure
            log.debug("engine.flags.warm_failed", tag=tag, error=str(exc))

    async def revalidate_extra_flags(
        self, tag: str, records: Iterable[Any]
    ) -> list[dict[str, Any]]:
        """Re-check every saved ``extra_flags`` string against ``tag`` (D49-6).

        Expert-tier flags are validated once, at save time, against whichever
        engine was current then. llama.cpp renames and removes flags between
        builds -- ``b10425`` removed the entire ``--draft*`` surface -- and
        llama-server *ignores* what it does not recognise, so an engine switch
        can silently drop a setting the operator still believes is in force.
        That is the D2 failure exactly, and it is invisible: the model loads,
        just without speculative decoding.

        Takes the records rather than a registry on purpose: this module owns no
        database handle (see the module docstring), and the callers -- the
        activate route, the GUI, ``engine --update`` -- each already have one.
        Anything with ``.id`` and ``.settings.extra_flags`` will do.

        Returns ``[{"model_id", "errors"}]`` for the models that now have a
        problem, ``[]`` when everything still validates. A caller **warns**; it
        never refuses the activation, because the reload will launch either way
        and a silently-dropped flag is the thing being prevented.
        """
        offenders: list[dict[str, Any]] = []
        for record in records:
            settings = getattr(record, "settings", None)
            extra = str(getattr(settings, "extra_flags", "") or "").strip()
            if not extra:
                continue
            try:
                errors = await self.validate_extra_flags(
                    tag,
                    extra,
                    allow_partial_cpu_offload=bool(
                        getattr(settings, "allow_partial_cpu_offload", False)
                    ),
                )
            except EngineError as exc:  # an unreadable --help must not hide the rest
                errors = [f"cannot validate flags against {tag}: {exc}"]
            if errors:
                offenders.append({"model_id": getattr(record, "id", "?"), "errors": list(errors)})
        if offenders:
            log.warning(
                "engine.extra_flags.stale",
                tag=tag,
                models=[entry["model_id"] for entry in offenders],
            )
        return offenders

    def _write_meta(self, info: EngineInfo) -> None:
        payload = {
            "tag": info.tag,
            "variant": info.variant,
            "version_string": info.version_string,
            "smoke_tested": info.smoke_tested,
            "smoke_tested_at": info.smoke_tested_at,
            "installed_at": info.installed_at,
            "server_binary": str(info.server_binary),
            "build_log": str(info.build_log) if info.build_log else None,
            "backend": info.backend,
            "verified": info.verified,
            "verified_by": info.verified_by,
            "archive_sha256": info.archive_sha256,
            "smoke_result": info.smoke_result,
            "warnings": list(info.warnings),
        }
        with contextlib.suppress(OSError):
            (info.path / META_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Install
    # ------------------------------------------------------------------

    async def install(
        self,
        tag: str,
        *,
        progress: ProgressFn | None = None,
        force: bool = False,
        activate: bool = False,
    ) -> EngineInfo:
        """Download, extract and verify the best prebuilt engine for ``tag``.

        Serialised per tag (see ``_install_locks``): a second concurrent call
        waits, then finds the engine present and returns it.

        **``activate`` defaults to False, and that is a behaviour change
        (D49-4).** Installing used to flip ``active.json`` as its last step,
        unconditionally, which is how ``engine --update`` could smoke-test the
        new build, fail, print "keeping b10425" and exit -- with every
        subsequent load already running the build that had just failed. Install
        and activate are separate decisions now; the callers that genuinely mean
        "and use it" (bootstrap, an operator ticking the box) say so. See
        :meth:`activate`.

        Progress is mirrored onto :attr:`install_progress` for pollers whatever
        the caller passes (D49-10).
        """
        async with self._install_lock(tag):
            tracked = self._progress_tracker(tag, progress)
            try:
                info = await self._install_locked(
                    tag, progress=tracked, force=force, activate=activate
                )
            except BaseException as exc:
                self._note_progress(tag, "error", 1.0, error=str(exc) or type(exc).__name__)
                raise
            self._note_progress(tag, "done", 1.0, done=True)
            return info

    def _progress_tracker(self, tag: str, progress: ProgressFn | None) -> ProgressFn:
        """The caller's progress callback, with :attr:`install_progress` behind it."""

        def report(phase: str, fraction: float) -> None:
            self._note_progress(tag, phase, fraction)
            if progress is not None:
                progress(phase, fraction)

        return report

    def _note_progress(
        self,
        tag: str,
        phase: str,
        fraction: float,
        *,
        done: bool = False,
        error: str | None = None,
    ) -> None:
        self.install_progress = {
            "tag": tag,
            "phase": phase,
            "fraction": max(0.0, min(1.0, fraction)),
            "done": done or error is not None,
            "error": error,
            "updated_at": time.time(),
        }

    async def _install_locked(
        self,
        tag: str,
        *,
        progress: ProgressFn | None,
        force: bool,
        activate: bool,
    ) -> EngineInfo:
        dest = self.engine_dir(tag)
        existing = find_server_binary(dest)
        if existing is not None and not force:
            smoke = await self._smoke(tag, None)
            if smoke.ok or smoke.no_model:
                log.info("engine.install.already_present", tag=tag, smoke_ok=smoke.ok)
                _emit(progress, "done", 1.0)
                # The build on disk is NOT necessarily "prebuilt", and it was
                # not installed just now. Hardcoding both was how a reused
                # source build lost its ``cuda-*`` variant -- disarming
                # _warn_driver_too_old, which only warns for a CUDA variant --
                # and how a restamped installed_at reshuffled prune's ordering
                # so the *oldest* engine looked newest (D49-7).
                current = self._info_for(dest, existing, self._read_active())
                return self._finalize(
                    dest,
                    existing,
                    current.variant,
                    smoke,
                    activate=activate,
                    build_log=current.build_log,
                    installed_at=current.installed_at,
                    prior=current,
                )
            log.warning("engine.install.reinstall_after_failed_smoke", tag=tag, detail=smoke.detail)

        local = self.engine_dir(f"{tag}-local")
        local_binary = find_server_binary(local)
        if existing is None and local_binary is not None and not force:
            # D27's reuse rule for the explicit path too. On Linux the only
            # engine for a tag is the source build, so a repeat install(tag)
            # -- `engine --update` run twice, the Setup tab clicked again --
            # must find the binary it already has rather than recompile for
            # twenty minutes to reach the same one.
            smoke = await self._smoke(local.name, None)
            if smoke.ok or smoke.no_model:
                log.info("engine.install.local_build_present", tag=tag, smoke_ok=smoke.ok)
                _emit(progress, "done", 1.0)
                current = self._info_for(local, local_binary, self._read_active())
                return self._finalize(
                    local,
                    local_binary,
                    current.variant or "source-local",
                    smoke,
                    activate=activate,
                    build_log=current.build_log,
                    installed_at=current.installed_at,
                    prior=current,
                )

        # D49-7. Everything below re-extracts over ``dest``. On Windows a
        # running llama-server holds its own .exe and DLLs open, so the
        # extraction fails partway with WinError 32 and leaves the LIVE engine
        # directory half-overwritten -- the one failure mode that breaks models
        # which were working a second ago. Refuse while children hold the tag,
        # and name them, because "unload something" is not actionable.
        if existing is not None:
            holders = self._tag_holders(tag)
            if holders:
                raise EngineError(
                    f"engine {tag} is in use by {len(holders)} loaded model(s): "
                    f"{', '.join(holders)}. Reinstalling would overwrite the binary those "
                    "children are running. Unload them (Models tab, or POST "
                    "/api/models/unload-all) and try again"
                )

        assets = await self.list_assets(tag)
        gpus = self._gpus()
        backend = detected_backend(gpus)
        asset = self.select_asset(assets, gpus=gpus, cuda_driver=self._cuda_driver_version())
        if asset is None:
            variants = self._host_variants(assets)
            if self.config.engine.allow_source_build:
                # Upstream publishes no Linux CUDA archive at all, so on
                # Linux+NVIDIA this is the ordinary path, not an edge case:
                # the same fallback ensure_engine takes at boot, now also
                # behind `engine --update`, the Setup tab and the MCP install
                # (D2/D3). check_update already advertised "source" for it.
                log.info(
                    "engine.install.source_build",
                    tag=tag,
                    platform=f"{self.os_token}/{self.arch_token}",
                    prebuilt_variants=variants,
                )
                return await self.build_from_source(
                    tag,
                    arches=self.target_arches(backend, gpus),
                    progress=progress,
                    activate=activate,
                )
            raise EngineError(
                f"no GPU-capable llama-server build for {self.os_token}/{self.arch_token} at "
                f"{tag} is compatible with this driver "
                f"(CUDA {_fmt_version(self._cuda_driver_version())}); "
                f"available variants: {', '.join(variants)}. Building from source needs "
                f"{_TOOLCHAIN_HINT.get(backend, 'git and cmake')}; set "
                f"engine.allow_source_build: true to enable it"
            )

        self._check_disk_space(asset)
        self.config.downloads_dir.mkdir(parents=True, exist_ok=True)
        archive = self.config.downloads_dir / asset.name
        await self._download(asset.url, archive, asset.size_bytes, "download", progress)
        await _in_thread(_verify_archive, archive)
        _emit(progress, "verify", 0.0)
        verification = await self._verify_download(asset, archive)
        _emit(progress, "verify", 1.0)

        # Extract to a sibling and swap, never in place (D49-7): a failure --
        # a truncated archive, a locked file, a full disk -- must leave the
        # existing engine directory exactly as it was.
        # Underscore-prefixed: ``installed()`` skips those, so a staging tree
        # left behind by a crash is never mistaken for an installed engine.
        staging = dest.parent / f"_{dest.name}.new"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            _emit(progress, "extract", 0.0)
            await _in_thread(extract_engine_archive, archive, staging)
            _emit(progress, "extract", 1.0)

            if asset.needs_cudart and asset.cudart_url:
                cudart = self.config.downloads_dir / Path(asset.cudart_url).name
                await self._download(asset.cudart_url, cudart, 0, "cudart", progress)
                await _in_thread(_verify_zip, cudart)
                verification = await self._verify_companion(asset, cudart, verification)
                await _in_thread(extract_engine_zip, cudart, staging)

            _make_executable(staging)
            if find_server_binary(staging) is None:
                raise EngineError(f"{asset.name} contained no {BIN_NAME}")
            await _in_thread(_swap_engine_dir, staging, dest)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        binary = find_server_binary(dest)
        if binary is None:  # pragma: no cover - the swap just put one there
            raise EngineError(f"{BIN_NAME} is missing from {dest} after extraction")

        _emit(progress, "smoke", 0.0)
        smoke = await self._smoke(tag, None)
        _emit(progress, "smoke", 1.0)
        if not smoke.ok and not smoke.no_model:
            raise EngineError(
                f"engine {tag} ({asset.variant}) failed its smoke test: {smoke.detail}"
            )
        if smoke.no_model:
            log.warning("engine.install.smoke_binary_only", tag=tag, detail=smoke.detail)
        _emit(progress, "done", 1.0)
        info = self._finalize(
            dest,
            binary,
            asset.variant,
            smoke,
            activate=activate,
            backend=asset.backend,
            verification=verification,
        )
        await self._warm_flag_cache(tag)
        return info

    # ------------------------------------------------------------------
    # Checksum verification
    # ------------------------------------------------------------------

    async def _expected_digest(self, asset: EngineAsset) -> tuple[str | None, str]:
        """``(sha256, source)`` for an archive, or ``(None, why-not)``.

        Looked up in order: GitHub's per-asset ``digest`` field (``github-digest``),
        a ``<archive>.sha256`` sidecar asset (``sha256-sidecar``), a release-wide
        ``SHA256SUMS`` asset (``sha256sums``). All three come from the same
        release the archive does, so this detects a corrupt or truncated
        download or a tampered mirror -- it is NOT a signature and does not
        defend against a compromised release; see docs/ENGINES.md.
        """
        if asset.sha256:
            return asset.sha256, "github-digest"
        problems: list[str] = []
        for url, source in ((asset.checksum_url, "sha256-sidecar"), (asset.sums_url, "sha256sums")):
            if not url:
                continue
            try:
                resp = await self.client.get(url)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                problems.append(f"{source} {url} could not be fetched ({exc})")
                continue
            found = parse_sha256_text(resp.text, asset.name)
            if found:
                return found, source
            problems.append(f"{source} {url} has no entry for {asset.name}")
        if problems:
            return None, "; ".join(problems)
        return None, "the release publishes no checksum for this archive"

    async def _verify_download(self, asset: EngineAsset, archive: Path) -> Verification:
        """Check the downloaded archive against its published SHA-256.

        A mismatch deletes the archive and raises :class:`EngineChecksumError`.
        No published checksum is never silent: the install proceeds with
        ``verified: false`` and a warning (logged, returned, stored in
        ``engine.json``, shown by ``engine list``) -- unless
        ``engine.require_verified`` is on, which refuses it with
        :class:`EngineUnverifiedError`.
        """
        expected, source = await self._expected_digest(asset)
        if expected is None:
            if self.config.engine.require_verified:
                _discard(archive)
                raise EngineUnverifiedError(
                    f"{asset.name} has no published SHA-256 ({source}) and "
                    "engine.require_verified is on, so it was not installed. Turn that setting "
                    "off to install it unverified, or build from source",
                    details={"asset": asset.name, "reason": source},
                )
            warning = (
                f"{asset.name} was installed WITHOUT checksum verification: {source}. The archive "
                "passed its integrity check (it opens and is complete) but its origin is "
                "unverified; set engine.require_verified to refuse such installs"
            )
            log.warning("engine.install.unverified", asset=asset.name, reason=source)
            return Verification(False, f"none: {source}", None, (warning,))
        actual = await asyncio.to_thread(sha256_file, archive)
        if actual != expected:
            _discard(archive)
            raise EngineChecksumError(
                f"{asset.name} does not match its published SHA-256 (expected {expected}, got "
                f"{actual}, from {source}). The download was discarded; retry, and if it keeps "
                "failing do not install this build",
                details={
                    "asset": asset.name,
                    "expected": expected,
                    "actual": actual,
                    "source": source,
                },
            )
        log.info("engine.install.verified", asset=asset.name, sha256=actual, source=source)
        return Verification(True, source, actual)

    async def _verify_companion(
        self, asset: EngineAsset, path: Path, current: Verification
    ) -> Verification:
        """The CUDA runtime bundle: checked when a digest exists, else a warning."""
        if not asset.cudart_sha256:
            note = (
                f"{path.name} (CUDA runtime bundle) has no published checksum and was not verified"
            )
            log.warning("engine.install.cudart_unverified", asset=path.name)
            return Verification(
                current.verified, current.by, current.sha256, (*current.warnings, note)
            )
        actual = await asyncio.to_thread(sha256_file, path)
        if actual != asset.cudart_sha256:
            _discard(path)
            raise EngineChecksumError(
                f"{path.name} does not match its published SHA-256 (expected "
                f"{asset.cudart_sha256}, got {actual}); the download was discarded",
                details={"asset": path.name, "expected": asset.cudart_sha256, "actual": actual},
            )
        return current

    def _tag_holders(self, tag: str) -> list[str]:
        """Model ids whose running child uses engine ``tag`` (D49-7).

        ``[]`` when no hook is wired (the CLI, a test, bootstrap): this manager
        deliberately knows nothing about the supervisor, so the answer comes
        from :attr:`tag_in_use`. A hook that raises is treated as "cannot tell",
        and cannot-tell must not read as "nothing is running" -- the whole point
        is to avoid overwriting a binary in use -- so it reports a placeholder
        holder and the reinstall is refused.
        """
        hook = self.tag_in_use
        if hook is None:
            return []
        try:
            return [str(name) for name in hook(tag)]
        except Exception as exc:  # noqa: BLE001 - see the docstring: be conservative
            log.warning("engine.tag_in_use.failed", tag=tag, error=str(exc))
            return ["(could not check which models are loaded)"]

    def _check_disk_space(self, asset: EngineAsset) -> None:
        """Refuse an install that obviously cannot fit (D49-13).

        The archive lands in ``downloads/`` and is then extracted beside it, so
        the peak is the download plus the unpacked tree; 2.5x the asset is the
        rule of thumb for a CUDA zip (~600 MB compressed, ~1.4 GB unpacked).
        ENOSPC used to surface as a bare ``OSError`` from the middle of a stream
        with a ``.part`` file left behind and no number in the message, which is
        an expensive way to learn the disk is full. Unmeasurable is not full:
        :func:`studioforge.core.diskspace.disk_report` reports its own failure
        and this then says nothing rather than blocking on a guess.
        """
        if asset.size_bytes <= 0:
            return
        from studioforge.core.diskspace import disk_report

        report = disk_report(self.config.downloads_dir, 0)
        if report.get("error") or not report.get("free_bytes"):
            return
        required = int(asset.size_bytes * 2.5)
        free = int(report["free_bytes"])
        if free >= required:
            return
        raise EngineError(
            f"not enough free space on {report['drive']} to install {asset.tag}: "
            f"{_fmt_bytes(required)} required (the {_fmt_bytes(asset.size_bytes)} archive "
            f"plus room to unpack it), {_fmt_bytes(free)} free. Free some space, or point "
            f"the data directory at a larger volume"
        )

    def _finalize(
        self,
        dest: Path,
        binary: Path,
        variant: str,
        smoke: _SmokeResult,
        *,
        activate: bool,
        build_log: Path | None = None,
        installed_at: float | None = None,
        backend: str = "",
        verification: Verification | None = None,
        prior: EngineInfo | None = None,
    ) -> EngineInfo:
        """Write ``engine.json`` for a just-verified engine, activating on request.

        ``installed_at`` is passed by the already-present paths so a *reuse*
        keeps the original stamp: prune orders by it, and restamping it "now"
        made the oldest build look like the newest one (D49-7). Those paths
        also pass ``prior`` so the backend and the checksum verdict recorded at
        the original install survive the reuse instead of being forgotten.
        """
        stamp = time.time() if installed_at is None else installed_at
        if verification is None and prior is not None:
            verification = Verification(
                prior.verified, prior.verified_by, prior.archive_sha256, tuple(prior.warnings)
            )
        info = EngineInfo(
            tag=dest.name,
            path=dest,
            server_binary=binary,
            variant=variant,
            version_string=smoke.version_string,
            smoke_tested=smoke.ok,
            smoke_tested_at=time.time() if smoke.ok else None,
            active=activate,
            installed_at=stamp,
            build_log=build_log,
            backend=backend or (prior.backend if prior else "") or variant_backend(variant),
            verified=verification.verified if verification else None,
            verified_by=verification.by if verification else "",
            archive_sha256=verification.sha256 if verification else None,
            warnings=list(verification.warnings) if verification else [],
            smoke_result=smoke.label,
        )
        self._write_meta(info)
        self._notify_engine_change(info.tag, "install")
        if activate:
            self.set_active(info.tag)
        return info

    async def _download(
        self,
        url: str,
        target: Path,
        expected_bytes: int,
        phase: str,
        progress: ProgressFn | None,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> Path:
        """Stream ``url`` to ``target``, reusing a complete previous download.

        Both failure families end the same way -- no ``.part`` left behind, one
        :class:`EngineError` naming the URL (D49-13). ``OSError`` is in there
        because the write is the half that fails on a full disk: ENOSPC escaped
        as a raw ``OSError`` from inside ``handle.write``, which reached the GUI
        as an unhandled exception and left a half-gigabyte ``.part`` on the
        volume that had just run out of room.
        """
        if await _in_thread(_reuse_completed_download, target, expected_bytes):
            log.info("engine.download.cached", name=target.name, bytes=expected_bytes)
            _emit(progress, phase, 1.0)
            return target

        tmp = target.with_suffix(target.suffix + ".part")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        done = 0
        try:
            async with (client or self.client).stream("GET", url) as resp:
                resp.raise_for_status()
                header = resp.headers.get("content-length")
                total = int(header) if header and header.isdigit() else expected_bytes
                with tmp.open("wb") as handle:
                    async for chunk in resp.aiter_bytes(1024 * 1024):
                        handle.write(chunk)
                        done += len(chunk)
                        if total:
                            _emit(progress, phase, done / total)
        except (httpx.HTTPError, OSError) as exc:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            # Without any query: a signed address is a credential, and this text is served
            # as install_progress. httpx names the address it failed at, which after a
            # redirect is not the one asked for.
            reason = re.sub(r"(https?://[^\s'\"?]+)\?[^\s'\"]*", r"\1", str(exc))
            raise EngineError(f"download of {url.split('?', 1)[0]} failed: {reason}") from exc
        if expected_bytes and done != expected_bytes:
            tmp.unlink(missing_ok=True)
            raise EngineError(
                f"download of {target.name} is {done} bytes, expected {expected_bytes}"
            )
        tmp.replace(target)
        _emit(progress, phase, 1.0)
        return target

    # ------------------------------------------------------------------
    # Source build
    # ------------------------------------------------------------------

    def cuda_arches(self, gpus: Sequence[GpuInfo] | None = None) -> list[str]:
        """CMake ``CMAKE_CUDA_ARCHITECTURES`` values for the detected GPUs.

        Deduped and sorted numerically, so a mixed 2x5090 (sm_120) + 2x3090
        (sm_86) box yields ``["86", "120"]`` -- string sorting would emit
        ``120;86`` and produce a build missing the newer arch's fast paths.
        """
        pool = list(gpus) if gpus is not None else self._gpus()
        arches = {gpu.sm_arch for gpu in pool if gpu.sm_arch}
        return sorted(arches, key=lambda a: int(a) if a.isdigit() else 0)

    def target_arches(self, backend: str, gpus: Sequence[GpuInfo] | None = None) -> list[str]:
        """Build targets for ``backend`` from the detected GPUs -- never hardcoded.

        CUDA: ``sm`` numbers from the compute capability. ROCm: the ``gfxNNNN``
        targets the driver reported (``GpuInfo.gfx_target``). Vulkan and Metal
        need none.
        """
        pool = list(gpus) if gpus is not None else self._gpus()
        if backend == "cuda":
            return self.cuda_arches(pool)
        if backend == "rocm":
            return sorted({g.gfx_target for g in pool if g.gfx_target})
        return []

    async def build_from_source(
        self,
        tag: str,
        *,
        arches: Sequence[str],
        progress: ProgressFn | None = None,
        activate: bool = False,
        backend: str | None = None,
    ) -> EngineInfo:
        """Build ``llama-server`` from source for exactly this box's targets.

        ``backend`` defaults to the detected one (CUDA when nothing is
        detected); ``arches`` are that backend's targets (:meth:`target_arches`).
        The flags per backend are :func:`cmake_backend_flags`.

        The fallback path for a GPU too new for any prebuilt archive (or a
        driver too old for the newest CUDA build). Installs to
        ``engines/<tag>-local/`` so it never collides with a prebuilt ``<tag>``.

        ``activate`` follows :meth:`install` (D49-4): a build is not the live
        engine until somebody says so. ``ensure_engine`` says so, because the
        first engine on a box has to be usable.
        """
        backend = backend or detected_backend(self._gpus())
        backend_flags = cmake_backend_flags(backend, arches)
        holders = self._tag_holders(f"{tag}-local")
        if holders:
            raise EngineError(
                f"engine {tag}-local is in use by {len(holders)} loaded model(s): "
                f"{', '.join(holders)}. Building it again would replace the program they are "
                "running. Unload them and try again"
            )

        self.config.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.config.logs_dir / f"engine-build-{tag}.log"
        with contextlib.suppress(OSError):
            log_path.write_text("", encoding="utf-8")

        src = await self._prepare_source(tag, log_path, progress)
        build_dir = src / "build-studioforge"
        dest = self.engine_dir(f"{tag}-local")

        configure = [
            "cmake",
            "-S",
            str(src),
            "-B",
            str(build_dir),
            *backend_flags,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DLLAMA_BUILD_SERVER=ON",
            # ggml builds shared libraries by default on Linux, so llama-server
            # links libllama.so/libggml*.so, and ld.so never searches the
            # binary's own directory (or the cwd). CMake's default embeds the
            # BUILD-tree RPATH, so the copy in engines/<tag>-local/ only ran
            # while engines/src-<tag>/build-studioforge survived -- and with
            # the shared vendor checkout rebuilt for a newer tag it silently
            # loaded that tag's libraries instead of its own. $ORIGIN is what
            # upstream's own ubuntu release jobs bake in; USE_LINK_PATH keeps
            # the CUDA toolkit's lib dir too, since BUILD_WITH_INSTALL_RPATH
            # discards the build-tree entry that used to carry it and cudart/
            # cublas are linked dynamically. Passed literally (no shell) and
            # unconditionally: CMake ignores RPATH properties on Windows.
            "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
        ]
        hip_env = _hip_build_env() if backend == "rocm" else None
        if hip_env is not None:
            code = await self._run_logged(
                configure,
                cwd=src,
                log_path=log_path,
                phase="configure",
                progress=progress,
                env=hip_env,
            )
        else:
            code = await self._run_logged(
                configure, cwd=src, log_path=log_path, phase="configure", progress=progress
            )
        if code != 0:
            raise EngineError(f"cmake configure failed (exit {code}); see {log_path}")

        build = [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            "llama-server",
            "--parallel",
            str(os.cpu_count() or 4),
        ]
        if hip_env is not None:
            code = await self._run_logged(
                build, cwd=src, log_path=log_path, phase="build", progress=progress, env=hip_env
            )
        else:
            code = await self._run_logged(
                build, cwd=src, log_path=log_path, phase="build", progress=progress
            )
        if code != 0:
            raise EngineError(f"cmake build failed (exit {code}); see {log_path}")

        binary = await _in_thread(self._install_built_binaries, build_dir, dest)
        _make_executable(dest)
        smoke = await self._smoke(dest.name, None)
        if not smoke.ok and not smoke.no_model:
            raise EngineError(
                f"source-built engine {dest.name} failed its smoke test: {smoke.detail}"
            )
        info = self._finalize(
            dest,
            binary,
            "source-local",
            smoke,
            activate=activate,
            build_log=log_path,
            backend=backend,
            # A local compile has no archive to checksum: recorded as such, with
            # no warning (nothing was skipped; the source came from the git tag).
            verification=Verification(False, f"source-build ({backend}) from git tag {tag}"),
        )
        await self._warm_flag_cache(dest.name)
        return info

    async def _prepare_source(self, tag: str, log_path: Path, progress: ProgressFn | None) -> Path:
        vendor = self.vendor_dir
        if vendor.is_dir() and await _in_thread(self._git_at_tag, vendor, tag):
            log.info("engine.build.reuse_vendor", path=str(vendor), tag=tag)
            return vendor
        src = self.engines_dir / f"src-{tag}"
        if not (src / "CMakeLists.txt").is_file():
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(src, ignore_errors=True)
            clone = [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                tag,
                f"https://github.com/{self.config.engine.repo}.git",
                str(src),
            ]
            code = await self._run_logged(
                clone, cwd=None, log_path=log_path, phase="clone", progress=progress
            )
            if code != 0:
                raise EngineError(f"git clone of {tag} failed (exit {code}); see {log_path}")
        return src

    @staticmethod
    def _git_at_tag(repo: Path, tag: str) -> bool:
        try:
            result = subprocess.run(  # noqa: S603 - fixed argv, no shell
                ["git", "-C", str(repo), "describe", "--tags", "--exact-match", "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode == 0 and result.stdout.strip() == tag

    def _install_built_binaries(self, build_dir: Path, dest: Path) -> Path:
        """Copy the produced binaries/libraries out of the CMake build tree."""
        candidates = [build_dir / "bin" / "Release", build_dir / "bin", build_dir / "Release"]
        source = next((c for c in candidates if c.is_dir()), None)
        if source is None:
            raise EngineError(f"build produced no bin directory under {build_dir}")
        # Beside, then swapped, like a download: written over in place, the libraries
        # of a running model change under it (on Linux it dies on the next page it
        # reads), and a copy that stops halfway leaves two builds mixed.
        staging = dest.parent / f"_{dest.name}.new"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            for item in source.iterdir():
                if item.is_file():
                    shutil.copy2(item, staging / item.name)
                elif item.is_dir():
                    shutil.copytree(item, staging / item.name, dirs_exist_ok=True)
            if find_server_binary(staging) is None:
                raise EngineError(f"build produced no {BIN_NAME} in {source}")
            _swap_engine_dir(staging, dest)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        binary = find_server_binary(dest)
        if binary is None:  # pragma: no cover - the swap just put one there
            raise EngineError(f"{BIN_NAME} is missing from {dest} after the build")
        return binary

    async def _run_logged(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None,
        log_path: Path,
        phase: str,
        progress: ProgressFn | None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        """Run ``cmd``, tee-ing output to ``log_path`` and parsing ``[ NN%]``."""
        log.info("engine.build.run", phase=phase, cmd=list(cmd))
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(cwd) if cwd else None,
                # git asks for a name and password when a repository does not exist, and
                # nobody would ever answer.
                env={**(os.environ if env is None else env), "GIT_TERMINAL_PROMPT": "0"},
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                **_spawn_kwargs(),
            )
        except OSError as exc:
            raise EngineError(
                f"could not run '{cmd[0]}' for the {phase} step: {exc}. Building from source "
                "needs git, cmake and a compiler on the PATH"
            ) from exc
        try:
            end_with_this_process(proc.pid)
            with log_path.open("a", encoding="utf-8", errors="replace") as sink:
                sink.write(f"\n$ {' '.join(cmd)}\n")
                assert proc.stdout is not None
                while True:
                    try:
                        raw = await proc.stdout.readline()
                    except ValueError:  # a line over 64 KiB; the build goes on
                        continue
                    if not raw:
                        break
                    line = raw.decode("utf-8", "replace").rstrip()
                    sink.write(line + "\n")
                    match = _PERCENT_RE.search(line)
                    if match:
                        _emit(progress, phase, int(match.group(1)) / 100.0)
            return await proc.wait()
        except BaseException:
            # Cancelled, or the log could not be written: a compiler must not run on
            # for twenty minutes in the folder the next attempt uses.
            if proc.returncode is None:
                kill_process_tree(proc.pid)
            raise

    # ------------------------------------------------------------------
    # First-run resolution
    # ------------------------------------------------------------------

    async def ensure_engine(self, *, progress: ProgressFn | None = None) -> EngineInfo:
        """Guarantee a usable engine exists, installing or building if needed.

        **An installed engine is reused, never reinstalled, from here** (D27).
        This runs at every boot, before the API port is bound, so it has to
        be fast and it has to be deterministic. It used to run the full smoke
        test -- ``--version`` plus a real GPU micro-load -- and treat a failed
        micro-load as "the install is bad": it then went to GitHub, called
        :meth:`install` on the *same* tag, which ran the same micro-load
        again, failed again, and re-downloaded a 600 MB archive over a working
        engine, all with the port unbound. Every one of the ways that
        micro-load fails at boot -- every GPU full because ComfyUI is
        training, a corrupt or half-downloaded tiny model, a driver too old
        for the build -- is a condition a reinstall of the same archive cannot
        change, so the reinstall bought minutes of dead air and nothing else.

        The rule now: ``--version`` must run (a half-extracted zip or missing
        DLLs fail here, and *that* is a broken install worth replacing). The
        micro-load runs only for a build that has never passed one; if it
        fails, the engine is still activated with one WARNING carrying the
        detail, and the first real load reports the real error with the
        child's stderr tail. Reinstalling is an explicit act (Setup tab,
        ``engine --update``, ``install(force=True)``), not a boot side effect.
        """
        if self._stub:
            return await self._ensure_stub_engine()
        self.check_pinned_tag()
        tag = self.config.engine.pinned_tag
        for candidate in (tag, f"{tag}-local"):
            info = self.get(candidate)
            if info is None:
                continue
            smoke = await self._boot_check(candidate, info)
            if not smoke.version_ok:
                log.warning(
                    "engine.ensure.broken_install",
                    tag=candidate,
                    detail=smoke.detail,
                    action="reinstalling: the binary does not even run --version",
                )
                continue
            self.set_active(candidate)
            info.active = True
            if smoke.ok:
                info.smoke_tested = True
                info.smoke_tested_at = time.time()
                info.smoke_result = "passed"
            elif smoke.no_model:
                info.smoke_result = (
                    SMOKE_BINARY_ONLY if not info.smoke_tested else info.smoke_result
                )
            info.version_string = smoke.version_string or info.version_string
            self._write_meta(info)
            self._warn_driver_too_old(info)
            # Warm engines/<tag>/features.json while we are still before the
            # port bind. The supervisor reads that file synchronously on the
            # load path; without it the first load would either pay for a
            # ``--help`` run or fall back to "advertises nothing" and quietly
            # drop every optional flag (see EngineFeatures).
            with contextlib.suppress(Exception):
                features = await self.engine_features(candidate)
                log.info(
                    "engine.features",
                    tag=candidate,
                    known=features.known,
                    split_modes=list(features.split_modes),
                    spec_types=list(features.spec_types),
                )
            if smoke.ok or smoke.no_model or info.smoke_tested:
                log.info("engine.ensure.reused", tag=candidate, detail=smoke.detail)
            else:
                log.warning(
                    "engine.ensure.smoke_failed",
                    tag=candidate,
                    detail=smoke.detail,
                    action=(
                        "kept as the active engine: the binary runs, and a reinstall of the "
                        "same build cannot fix a failed micro-load. The first real load will "
                        "report the actual error; `studioforge engine --smoke-test` re-runs "
                        "the check by hand"
                    ),
                )
            return info

        assets: list[EngineAsset] = []
        error: str | None = None
        try:
            assets = await self.list_assets(tag)
        except EngineError as exc:
            error = str(exc)
        asset = (
            self.select_asset(assets, gpus=self._gpus(), cuda_driver=self._cuda_driver_version())
            if assets
            else None
        )
        if asset is not None:
            # activate=True: this is the bootstrap path (D49-4). Nothing is
            # running yet and there may be no other engine on the box at all, so
            # "installed but not live" would be a server that cannot load a
            # model. Every *later* install is an explicit decision.
            return await self.install(tag, progress=progress, activate=True)

        if self.config.engine.allow_source_build:
            if error:
                # The release lookup failed (GitHub's anonymous rate limit, no network): say so
                # BEFORE falling back, because a source build on a box without git/cmake/nvcc
                # fails with an unrelated-looking message.
                log.warning("engine.ensure.release_lookup_failed", tag=tag, detail=error)
            log.info("engine.ensure.source_build", tag=tag)
            try:
                return await self.build_from_source(
                    tag,
                    arches=self.target_arches(detected_backend(self._gpus())),
                    progress=progress,
                    activate=True,
                )
            except EngineError as exc:
                if error:
                    raise EngineError(
                        f"{exc} (the prebuilt-engine lookup had failed first, so a source "
                        f"build was tried: {error})"
                    ) from exc
                raise

        gpus = self._gpus()
        detected = ", ".join(f"{g.name} (sm_{g.sm_arch or '?'})" for g in gpus) or "no GPUs"
        variants = self._host_variants(assets)
        raise EngineError(
            f"no usable llama-server engine for {tag}: detected {detected} "
            f"({detected_backend(gpus)} backend) with driver CUDA "
            f"{_fmt_version(self._cuda_driver_version())} on {self.os_token}/{self.arch_token}; "
            f"upstream offered {', '.join(variants)}; engine.allow_source_build is disabled"
            + (f" ({error})" if error else "")
        )

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    async def version_string(self, tag: str) -> str | None:
        """The engine's own version line, e.g. ``version: ... (build 10425, ...)``."""
        code, text = await self._capture(self.server_binary(tag), ["--version"])
        if code != 0 and not text.strip():
            return None
        found = _version_line(text)
        if found is not None:
            return found
        return next((line.strip() for line in text.splitlines() if line.strip()), None)

    async def list_devices(self, tag: str) -> list[str]:
        """Devices the engine can actually see (``--list-devices``)."""
        code, text = await self._capture(self.server_binary(tag), ["--list-devices"])
        devices: list[str] = []
        seen_header = False
        for line in text.splitlines():
            if "available devices" in line.lower():
                seen_header = True
                continue
            if not seen_header:
                continue
            match = _DEVICE_RE.match(line)
            if match and line.startswith((" ", "\t")):
                devices.append(line.strip())
        if not devices and code != 0:
            log.warning("engine.list_devices.failed", tag=tag, exit_code=code)
        return devices

    async def smoke_test(self, tag: str, *, tiny_model: Path | None = None) -> tuple[bool, str]:
        """Verify an engine really runs: ``--version`` plus a real micro-load.

        A version check alone proves only that the DLLs resolve. The micro-load
        proves CUDA initialises, the arch is supported by this build, and the
        HTTP server reaches ``/health: ok`` -- which is the actual contract the
        gateway depends on. On failure the detail carries the tail of the
        child's stderr, without which a failure report is undiagnosable.
        """
        result = await self._smoke(tag, tiny_model)
        self._record_smoke(tag, result)
        return result.ok, result.detail

    async def smoke_check(
        self, tag: str, *, tiny_model: Path | None = None
    ) -> tuple[bool, str, str]:
        """:meth:`smoke_test` for callers that decide whether to *activate*.

        Returns ``(acceptable, smoke_result, detail)``. ``acceptable`` is true
        for a full pass and for the binary-only outcome (``smoke_result`` is
        :data:`SMOKE_BINARY_ONLY`: the library had no model to micro-load), so
        ``engine --update`` on a fresh box installs and activates instead of
        exiting 1 over a missing GGUF. A real failure is still ``False``.
        """
        result = await self._smoke(tag, tiny_model)
        self._record_smoke(tag, result)
        return result.passed, result.label, result.detail

    def _record_smoke(self, tag: str, result: _SmokeResult) -> None:
        """Persist a manual smoke test's outcome so ``engine list`` shows it.

        A pass also sets ``smoke_tested`` (the boot path then trusts the
        build); a failure only records ``smoke_result`` -- it never clears an
        earlier pass, which is a statement about the install, not about
        whether the GPUs happened to be free just now.
        """
        try:
            info = self.get(tag)
        except EngineError:
            return
        if info is None:
            return
        if result.ok:
            info.smoke_tested, info.smoke_tested_at, info.smoke_result = True, time.time(), "passed"
        elif result.no_model:
            info.smoke_result = SMOKE_BINARY_ONLY
        else:
            info.smoke_result = "failed"
        self._write_meta(info)
        self._notify_engine_change(info.tag, "smoke-test")

    async def _boot_check(self, tag: str, info: EngineInfo) -> _SmokeResult:
        """The startup verification of an installed engine (see :meth:`ensure_engine`).

        ``--version`` always: it is cheap, touches no GPU, and is what fails
        for a genuinely broken install (missing DLLs, a half-extracted
        archive). The GPU micro-load only for a build that has never passed
        one -- a build that passed on this box is trusted, because the
        micro-load fails at boot for reasons that have nothing to do with the
        install (every GPU full, a corrupt tiny model, a driver change) and
        each of those is reported far more usefully by the first real load.
        """
        binary = info.server_binary
        code, text = await self._capture(binary, ["--version"])
        version = _version_line(text) if code == 0 else None
        if version is None:
            tail = "\n".join(text.splitlines()[-40:])
            return _SmokeResult(
                False,
                f"'{binary.name} --version' exited {code} without a parsable version line. "
                f"Output tail:\n{tail}",
            )
        if info.smoke_tested:
            when = (
                time.strftime("%Y-%m-%d %H:%M", time.localtime(info.smoke_tested_at))
                if info.smoke_tested_at
                else "earlier"
            )
            return _SmokeResult(
                True,
                f"engine {tag}: {version}; micro-load passed {when}, not repeated at boot",
                version_ok=True,
                version_string=version,
            )
        return await self._smoke(tag, None)

    def _warn_driver_too_old(self, info: EngineInfo) -> str | None:
        """One WARNING when the driver cannot run the installed CUDA build.

        A driver downgrade after install (or an install copied from another
        box) is otherwise diagnosed only by the first load, as an opaque
        ``cuda error`` in a stderr tail. The comparison is the same one
        :meth:`select_asset` uses to *choose* a build (``_cuda_eligible``): a
        ``cuda-13.3`` binary needs a driver advertising CUDA 13.3 or newer.
        Returns the warning text, or ``None`` when the driver is fine.
        """
        needed = (
            _parse_version(info.variant[len("cuda-") :])
            if info.variant.startswith("cuda-")
            else None
        )
        driver = self._cuda_driver_version()
        if needed is None or driver is None or _cuda_eligible(needed, driver):
            return None
        detail = (
            f"engine {info.tag} is a {info.variant} build but this driver only "
            f"advertises CUDA {_fmt_version(driver)}; loads will fail to initialise "
            f"CUDA. Update the NVIDIA driver, or set engine.cuda_variant to a build "
            f"this driver can run and reinstall the engine (Setup tab, or "
            f"`studioforge engine --update`)."
        )
        log.warning(
            "engine.driver_too_old",
            tag=info.tag,
            variant=info.variant,
            driver_cuda=_fmt_version(driver),
            detail=detail,
        )
        return detail

    async def _smoke(self, tag: str, tiny_model: Path | None) -> _SmokeResult:
        try:
            binary = self.server_binary(tag)
        except EngineError as exc:
            return _SmokeResult(False, str(exc))

        code, text = await self._capture(binary, ["--version"])
        version = _version_line(text)
        if self._is_stub_binary(binary) and code == 0 and version is not None:
            return _SmokeResult(
                True,
                f"engine {tag}: {version}; stub engine, there is no model to micro-load",
                version_ok=True,
                version_string=version,
            )
        if code != 0 or version is None:
            tail = "\n".join(text.splitlines()[-40:])
            return _SmokeResult(
                False,
                f"'{binary.name} --version' exited {code} without a parsable version line. "
                f"Output tail:\n{tail}",
            )

        model = tiny_model or await _in_thread(self.find_tiny_model)
        if model is None:
            # An empty library (a fresh install) cannot micro-load anything.
            # The binary-only checks are the whole smoke test then: --version
            # above proved the libraries resolve, --list-devices shows what
            # the build sees (informational: a CPU-only CI box lists none).
            devices = await self.list_devices(tag)
            seen = f"{len(devices)} device(s) listed" if devices else "no devices listed"
            return _SmokeResult(
                False,
                f"engine {tag}: {version}; {SMOKE_BINARY_ONLY}: --version and --list-devices "
                f"ran ({seen}) but no GGUF was available for the micro-load. This is not a "
                "full pass; the next engine check with a model in the library (a restart, "
                "or `studioforge engine --smoke-test`) runs the real micro-load",
                version_ok=True,
                version_string=version,
                no_model=True,
            )

        ok, detail = await self._micro_load(binary, model)
        if ok:
            return _SmokeResult(
                True,
                f"engine {tag}: {version}; micro-load of {model.name} reached /health ok",
                version_ok=True,
                version_string=version,
                model_used=model,
            )
        return _SmokeResult(
            False,
            f"engine {tag}: {version}; micro-load of {model.name} failed: {detail}",
            version_ok=True,
            version_string=version,
            model_used=model,
        )

    async def _micro_load(self, binary: Path, model: Path) -> tuple[bool, str]:
        port = _free_port()
        cmd = [
            str(binary),
            "--model",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            "512",
            "--n-gpu-layers",
            "999",
            # Same GPU-only invariant as a real launch (DECISIONS.md D11).
            "--fit",
            "off",
            "--no-webui",
        ]
        timeout = max(10.0, float(self.config.engine.smoke_test_timeout_s))
        stderr_tail: deque[str] = deque(maxlen=200)
        stdout_tail: deque[str] = deque(maxlen=200)
        # The same environment rule as a real launch: an inherited
        # LLAMA_ARG_N_CPU_MOE would make the smoke test "pass" on a build that
        # then serves every real load half on the CPU.
        env, stripped = child_environment()
        if stripped:
            log.warning("engine.smoke.child_env_stripped", names=stripped)
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(binary.parent),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                **_spawn_kwargs(),
            )
        except OSError as exc:
            return False, f"could not launch {binary}: {exc}"
        end_with_this_process(proc.pid)

        readers = [
            asyncio.create_task(_drain(proc.stdout, stdout_tail)),
            asyncio.create_task(_drain(proc.stderr, stderr_tail)),
        ]
        healthy = False
        reason = "timed out"
        deadline = time.monotonic() + timeout
        try:
            async with httpx.AsyncClient(timeout=5.0) as probe:
                while time.monotonic() < deadline:
                    if proc.returncode is not None:
                        reason = f"process exited with code {proc.returncode} before /health ok"
                        break
                    try:
                        resp = await probe.get(f"http://127.0.0.1:{port}/health")
                        if resp.status_code == 200 and resp.json().get("status") == "ok":
                            healthy = True
                            break
                    except (httpx.HTTPError, ValueError):
                        pass
                    await asyncio.sleep(0.5)
                else:
                    reason = f"never reported /health ok within {timeout:.0f}s"
        finally:
            try:
                if proc.returncode is None:
                    await asyncio.to_thread(kill_process_tree, proc.pid)
                with contextlib.suppress(asyncio.TimeoutError, ProcessLookupError):
                    await asyncio.wait_for(proc.wait(), timeout=15)
                for task in readers:
                    task.cancel()
                await asyncio.gather(*readers, return_exceptions=True)
            except asyncio.CancelledError:
                # Cancellation can land on the cleanup's own first await (a
                # client aborting the smoke test, Ctrl-C during startup). The
                # child was spawned in its own process group, so abandoning it
                # here would leave a llama-server resident with a full CUDA
                # context -- permanently leaked VRAM. Finish the kill
                # synchronously; a short block on a dying path beats the leak.
                if proc.returncode is None:
                    with contextlib.suppress(Exception):
                        kill_process_tree(proc.pid, timeout=5.0)
                for task in readers:
                    task.cancel()
                raise

        if healthy:
            return True, "ok"
        tail = list(stderr_tail)[-40:] or list(stdout_tail)[-40:]
        return False, f"{reason}. Last stderr lines:\n" + "\n".join(tail)

    def find_tiny_model(self) -> Path | None:
        """A small GGUF suitable for a micro-load, or ``None``.

        Prefers a known 0.5B model, else the smallest plain GGUF in the library
        under ~2 GiB. mmproj/adapter files are skipped: they cannot be loaded
        with ``--model`` at all, so picking one would fail the smoke test for a
        reason that has nothing to do with the engine.
        """
        for directory in self.config.model_dirs():
            for relative in _PREFERRED_TINY_MODELS:
                candidate = directory / relative
                with contextlib.suppress(OSError):  # a drive that went away (WinError 433)
                    if candidate.is_file():
                        return candidate
        best: tuple[int, Path] | None = None
        for directory in self.config.model_dirs():
            try:
                if not directory.is_dir():
                    continue
                entries = list(directory.rglob("*.gguf"))
            except OSError:
                continue
            for path in entries:
                name = path.name.lower()
                if "mmproj" in name or "lora" in name or "adapter" in name:
                    continue
                if "-00002-of-" in name or "-of-0" in name and "-00001-of-" not in name:
                    continue
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                if size == 0 or size > _TINY_MODEL_MAX_BYTES:
                    continue
                if best is None or size < best[0]:
                    best = (size, path)
        return best[1] if best else None

    async def _capture(self, binary: Path, args: Sequence[str]) -> tuple[int, str]:
        """Run the engine with ``args`` and return ``(exit code, stdout+stderr)``."""
        command = (
            [*self.launch_prefix(), *args] if self._is_stub_binary(binary) else [str(binary), *args]
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(binary.parent),
                env=child_environment()[0],
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **_spawn_kwargs(),
            )
        except OSError as exc:
            return 127, f"could not launch {binary}: {exc}"
        try:
            out, err = await asyncio.wait_for(
                asyncio.gather(_read_some(proc.stdout), _read_some(proc.stderr)), timeout=120
            )
            await asyncio.wait_for(proc.wait(), timeout=30)
        except TimeoutError:
            await asyncio.to_thread(kill_process_tree, proc.pid)
            return 124, f"'{binary.name} {' '.join(args)}' timed out"
        except BaseException:  # the caller gave up; a build that hangs must not stay
            if proc.returncode is None:
                kill_process_tree(proc.pid)
            raise
        text = out.decode("utf-8", "replace") + err.decode("utf-8", "replace")
        return proc.returncode if proc.returncode is not None else 0, text

    # ------------------------------------------------------------------
    # Flag surface
    # ------------------------------------------------------------------

    async def help_text(self, tag: str) -> str:
        """The engine's ``--help`` output, cached in memory and on disk."""
        if self._stub and tag == STUB_TAG:
            from studioforge.testing import stub_llama_server

            return stub_llama_server.help_text()
        cached = self._help_cache.get(tag)
        if cached is not None:
            return cached
        directory = self.engine_dir(tag)
        path = directory / HELP_FILE
        if path.is_file():
            with contextlib.suppress(OSError):
                text = path.read_text(encoding="utf-8", errors="replace")
                if text.strip():
                    self._help_cache[tag] = text
                    return text
        _code, text = await self._capture(self.server_binary(tag), ["--help"])
        if not text.strip():
            raise EngineError(f"engine '{tag}' produced no --help output")
        self._help_cache[tag] = text
        with contextlib.suppress(OSError):
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        return text

    async def supported_flags(self, tag: str) -> set[str]:
        """Flags this engine actually honours.

        Flags the engine declares but reports as removed are excluded: they are
        parsed and ignored at runtime, so treating them as supported is exactly
        the failure mode this validation exists to prevent. Cached to
        ``engines/<tag>/flags.txt`` so a restart does not re-run the binary --
        the same file :attr:`EngineInfo.flags` reads, which is why install and
        activation warm this (D49-12) instead of leaving a fresh build looking
        as though it advertised no flags at all.
        """
        cached = self._flag_cache.get(tag)
        if cached is not None:
            return set(cached)

        directory = self.engine_dir(tag)
        flags_path = directory / FLAGS_FILE
        if flags_path.is_file():
            with contextlib.suppress(OSError):
                lines = {
                    line.strip()
                    for line in flags_path.read_text(encoding="utf-8").splitlines()
                    if line.strip().startswith("-")
                }
                if lines:
                    self._flag_cache[tag] = lines
                    return set(lines)

        text = await self.help_text(tag)
        removed = removed_flags_from_help(text)
        flags = flags_from_help(text) - set(removed)
        self._flag_cache[tag] = flags
        self._removed_cache[tag] = self._merge_removed(removed, flags_from_help(text))
        with contextlib.suppress(OSError):
            directory.mkdir(parents=True, exist_ok=True)
            flags_path.write_text("\n".join(sorted(flags)) + "\n", encoding="utf-8")
        return set(flags)

    @staticmethod
    def _merge_removed(
        detected: dict[str, str | None], declared: set[str]
    ) -> dict[str, str | None]:
        """Combine engine-reported removals with the hardcoded fallback table.

        A hardcoded entry is only applied when the engine does not declare the
        flag at all. In ``b10425`` several old spellings survive as *live
        aliases* (``--cache-type-k-draft`` -> ``--spec-draft-type-k``); those
        still work, so rejecting them would be a false positive.
        """
        merged: dict[str, str | None] = {}
        for flag, replacement in detected.items():
            merged[flag] = replacement or REMOVED_FLAG_HINTS.get(flag)
        for flag, replacement in REMOVED_FLAG_HINTS.items():
            if flag not in merged and flag not in declared:
                merged[flag] = replacement
        return merged

    async def engine_features(self, tag: str | None = None) -> EngineFeatures:
        """The optional-feature surface of ``tag``, cached on disk and in memory.

        The cache file lives next to the binary (``engines/<tag>/features.json``)
        so the supervisor can read it synchronously on the load path without
        importing this manager -- see :func:`probe_engine_features`.
        """
        if self._stub and tag in (None, "", STUB_TAG):
            return self.stub_features(STUB_TAG)
        resolved = tag or self.config.engine.pinned_tag
        cached = self._features_cache.get(resolved)
        if cached is not None:
            return cached
        directory = self.engine_dir(resolved)
        on_disk = read_features_file(directory, resolved)
        if on_disk is not None:
            self._features_cache[resolved] = on_disk
            return on_disk
        try:
            text = await self.help_text(resolved)
        except EngineError as exc:
            log.warning("engine.features.unavailable", tag=resolved, error=str(exc))
            return EngineFeatures.unknown(resolved)
        features = parse_engine_features(text, resolved)
        if features.known:
            write_features_file(directory, features)
        self._features_cache[resolved] = features
        return features

    async def removed_flags(self, tag: str) -> dict[str, str | None]:
        """Flags this engine no longer honours, mapped to their replacement."""
        cached = self._removed_cache.get(tag)
        if cached is not None:
            return dict(cached)
        text = await self.help_text(tag)
        merged = self._merge_removed(removed_flags_from_help(text), flags_from_help(text))
        self._removed_cache[tag] = merged
        return dict(merged)

    async def validate_extra_flags(
        self, tag: str, extra: str, *, allow_partial_cpu_offload: bool = False
    ) -> list[str]:
        """Validate the expert tier's free-text flag string. ``[]`` means ok.

        ``allow_partial_cpu_offload`` is the model's own opt-in; it legalises
        ``--n-cpu-moe`` / ``--no-kv-offload`` only while ``engine.strict_gpu``
        is also off (:func:`partial_offload_allowance`).

        Validated at *save* time against the pinned engine's own ``--help``, so
        a typo or a renamed flag is a form error instead of a load failure --
        or worse, a flag llama-server accepts and ignores.
        """
        errors: list[str] = []
        if not extra.strip():
            return errors
        if "\n" in extra or "\r" in extra:
            errors.append("extra flags must be a single line")
            extra = extra.replace("\n", " ").replace("\r", " ")

        try:
            tokens = shlex.split(extra, posix=(os.name != "nt"))
        except ValueError as exc:
            return [*errors, f"could not parse extra flags ({exc}); check your quoting"]

        try:
            supported = await self.supported_flags(tag)
            removed = await self.removed_flags(tag)
        except EngineError as exc:
            return [*errors, f"cannot validate flags: {exc}"]

        allow = partial_offload_allowance(
            strict_gpu=self.config.engine.strict_gpu,
            allow_partial_cpu_offload=allow_partial_cpu_offload,
        )
        previous = ""
        for token in tokens:
            base = normalize_flag_token(token).split("=", 1)[0]
            relaxed = previous in _RELAXED_VALUE_FLAGS or base in _RELAXED_VALUE_FLAGS
            banned = _RELAXED_METACHARS if relaxed else _SHELL_METACHARS
            bad = sorted(set(token) & banned)
            if bad:
                errors.append(
                    f"illegal shell character(s) {' '.join(repr(c) for c in bad)} in "
                    f"{token!r}: extra flags are passed straight to llama-server, not to a shell"
                )
            previous = base

            if not _FLAG_START_RE.match(base) or not re.match(r"^-{1,2}[A-Za-z]", base):
                continue  # a value (including negative numbers like -1)
            # Policy before existence: a CPU-offload flag EXISTS in every
            # engine's help, which is exactly why an existence check alone let
            # ``--cpu-moe`` through for as long as it did (audit 2026-09-09).
            refusal = policy_refusal(base, allow)
            if refusal is not None:
                errors.append(refusal)
            elif base in removed:
                hint = removed[base]
                suffix = f"; try {hint}" if hint else ""
                errors.append(
                    f"unknown flag '{base}' for engine {tag} (removed in this release{suffix})"
                )
            elif base not in supported:
                errors.append(f"unknown flag '{base}' for engine {tag}")
        return errors

    # ------------------------------------------------------------------
    # GPU facts (lazy: core.gpu is optional at import time)
    # ------------------------------------------------------------------

    def _gpus(self) -> list[GpuInfo]:
        """Detected GPUs, degrading to ``[]`` rather than failing.

        ``core.gpu`` is imported lazily so this module stays importable (and
        testable) without it, and an injected probe short-circuits detection
        entirely.
        """
        probe = self._probe
        if probe is None:
            try:
                from studioforge.core.gpu import get_probe
            except Exception:  # pragma: no cover - module may not exist yet
                return _nvidia_smi_gpus()
            with contextlib.suppress(Exception):
                probe = get_probe()
                self._probe = probe
        if probe is None:  # pragma: no cover - construction failed
            return _nvidia_smi_gpus()
        for attr in ("list_gpus", "gpus", "snapshot", "detect"):
            method = getattr(probe, attr, None)
            if callable(method):
                try:
                    result = method()
                except Exception:  # pragma: no cover - probe failure is non-fatal
                    continue
                gpus = [g for g in _as_iterable(result) if isinstance(g, GpuInfo)]
                if gpus:
                    return gpus
        return _nvidia_smi_gpus()

    def _cuda_driver_version(self) -> tuple[int, int] | None:
        """Highest CUDA version this driver can run, e.g. ``(13, 3)``."""
        probe = self._probe
        if probe is not None:
            for attr in ("cuda_driver_version", "driver_cuda_version", "cuda_version"):
                value = getattr(probe, attr, None)
                if value is None:
                    continue
                try:
                    resolved = value() if callable(value) else value
                except Exception:  # pragma: no cover
                    continue
                parsed = _coerce_version(resolved)
                if parsed is not None:
                    return parsed
        return _detect_cuda_driver_version()


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _as_iterable(value: Any) -> Iterable[Any]:
    if isinstance(value, list | tuple | set):
        return value
    gpus = getattr(value, "gpus", None)
    if isinstance(gpus, list | tuple):
        return gpus
    return ()


def _coerce_version(value: Any) -> tuple[int, int] | None:
    if isinstance(value, tuple) and len(value) >= 2:
        with contextlib.suppress(TypeError, ValueError):
            return int(value[0]), int(value[1])
    if isinstance(value, str):
        return _parse_version(value)
    if isinstance(value, int):
        # pynvml style: 13030 -> (13, 3)
        return value // 1000, (value % 1000) // 10
    return None


def _release_skip_reason(
    entry: dict[str, Any], tag: str, *, include_prerelease: bool
) -> str | None:
    """Why ``entry`` is not an installable engine release, or ``None``.

    Split out so the reason is a string both the debug log and a test can read,
    rather than a boolean that says a tag was dropped without saying why.

    **The prerelease flag does not decide anything for a ``bNNNN`` tag (D49-1).**
    The filter was written on 2026-08-18 against a ``v0.1.2`` prerelease that
    carried no prebuilt archives, and rejecting *every* prerelease looked like
    the cheap way to keep it out. Upstream then started publishing its ordinary
    build releases with ``prerelease: true``: measured live on 2026-08-28, 71 of
    the newest 100 entries were prerelease ``bNNNN`` builds, so this function was
    filtering out all 120 builds newer than the one installed and every surface
    -- the GUI, ``engine --check``, ``GET /api/engine/releases`` -- reported an
    empty universe. A tag matching :data:`ENGINE_TAG_RE` **is** a build release
    whatever the flag says; the ``v0.1.2`` case is still rejected by the tag
    scheme, and "does this release actually carry an asset for this box" was
    always the real gate (:meth:`EngineManager.check_update` probes it).
    Drafts stay rejected unconditionally: their assets genuinely 404.
    """
    if entry.get("draft") is True:
        return SKIP_DRAFT
    is_build_tag = bool(ENGINE_TAG_RE.match(tag))
    if entry.get("prerelease") is True and not include_prerelease and not is_build_tag:
        return SKIP_PRERELEASE
    if not is_build_tag:
        return SKIP_TAG_SCHEME
    return None


#: Short human labels for the skip reasons, for :func:`describe_release_filter`.
#: The reason strings themselves are explanations; a one-line summary needs
#: nouns it can count ("71 prerelease non-build tags").
_SKIP_LABELS: dict[str, str] = {
    SKIP_DRAFT: "draft",
    SKIP_PRERELEASE: "prerelease non-build tag",
    SKIP_TAG_SCHEME: "non-bNNNN tag",
}


def describe_release_filter(scan: Mapping[str, Any] | None) -> str:
    """One sentence for a :attr:`EngineManager.last_release_scan` (D49-3).

    ``"checked 100 releases; 74 filtered (71 prerelease non-build tags, 3
    non-bNNNN tags)"``. Empty string when there is nothing to say, so a caller
    can append it unconditionally.

    Written here rather than in each surface because the GUI update line, the
    List-releases dialog and ``engine --check`` were all rendering the same
    empty answer three different ways, and none of them could say *why* it was
    empty -- which is the only information a user can act on.
    """
    if not scan:
        return ""
    examined = int(scan.get("examined") or 0)
    if not examined:
        return ""
    reasons = scan.get("reasons") or {}
    parts: list[str] = []
    if isinstance(reasons, Mapping):
        for reason, count in sorted(reasons.items(), key=lambda kv: (-int(kv[1]), str(kv[0]))):
            label = _SKIP_LABELS.get(str(reason), str(reason))
            parts.append(f"{int(count)} {label}{'s' if int(count) != 1 else ''}")
    skipped = int(scan.get("skipped") or 0)
    text = f"checked {examined} release{'s' if examined != 1 else ''}"
    if skipped:
        text += f"; {skipped} filtered"
        if parts:
            text += f" ({', '.join(parts)})"
    return text


def describe_stable_channel(status: Mapping[str, Any] | None) -> str:
    """One phrase for the stable channel in a :meth:`EngineManager.check_update`
    payload (D62): ``"b10809 (v0.4.0, cuda-13.3)"``, ``"b10809 (v0.4.0)"`` when
    no asset was probed, ``"unavailable: <why>"`` when the pointer could not be
    read, and ``""`` for a payload from before the channel existed. One renderer
    for the CLI, the panel and anything else that quotes it, for the reason
    :func:`describe_release_filter` exists: three surfaces wording one fact
    three ways is how they come to disagree about it.
    """
    if not status:
        return ""
    stable = status.get("stable")
    if isinstance(stable, Mapping) and stable.get("tag"):
        inside = ", ".join(
            str(part) for part in (stable.get("version"), status.get("stable_variant")) if part
        )
        return f"{stable['tag']} ({inside})" if inside else str(stable["tag"])
    error = status.get("stable_error")
    if error:
        return f"unavailable: {error}"
    return "unavailable" if "stable" in status else ""


def _raise_for_rate_limit(resp: httpx.Response, action: str) -> None:
    """Turn GitHub's rate-limit 403/429 into an error that says what to do.

    Unauthenticated GitHub API calls get 60 requests an hour per IP, and a
    ``check for updates`` that pages releases and probes three tags' assets
    spends six of them. Exhausted, the API answers ``403`` with
    ``x-ratelimit-remaining: 0`` -- indistinguishable, through
    ``raise_for_status``, from a repository that has been made private, so the
    message was "could not list llama.cpp releases: Client error '403
    Forbidden'" and the fix (wait, or set a token) was nowhere in it. The two
    rate-limit headers are the whole diagnosis, so they go in the message
    (D49-13); :meth:`EngineManager._api_headers` has honoured ``GITHUB_TOKEN`` /
    ``GH_TOKEN`` since it was written without ever saying so anywhere a user
    would look.
    """
    if resp.status_code not in (403, 429):
        return
    remaining = (resp.headers.get("x-ratelimit-remaining") or "").strip()
    if remaining not in ("0", "-0"):
        return
    reset = (resp.headers.get("x-ratelimit-reset") or "").strip()
    when = "an unknown time"
    if reset.isdigit():
        when = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(int(reset)))
    raise EngineError(
        f"GitHub's API rate limit is exhausted, so StudioForge cannot {action}. "
        f"The limit resets at {when} (x-ratelimit-reset={reset or 'absent'}). "
        "Unauthenticated calls get 60 per hour per IP; set GITHUB_TOKEN or GH_TOKEN "
        "to a personal access token (no scopes needed for public repositories) and "
        "restart StudioForge to raise that to 5000"
    )


def _os_matches(asset_os: str, host_os: str) -> bool:
    if asset_os == host_os:
        return True
    return {asset_os, host_os} <= {"ubuntu", "linux"}


def _looks_nvidia(name: str) -> bool:
    lowered = name.lower()
    return "nvidia" in lowered or "geforce" in lowered or "rtx" in lowered or "tesla" in lowered


def _cuda_eligible(asset_cuda: tuple[int, int] | None, driver: tuple[int, int] | None) -> bool:
    """Whether a CUDA build can run on this driver.

    ``asset_cuda <= driver`` -- and not the reverse. CUDA is forward compatible
    within a major version: a driver reporting 13.0 runs binaries built against
    12.4 or 13.0, but a 13.3 binary needs a 13.3-capable driver. Inverting this
    comparison yields an engine that fails to initialise CUDA at load time with
    an opaque error, which is why it is spelled out here.
    """
    if asset_cuda is None:
        # Unversioned CUDA asset (Linux naming): cannot be checked, so allow it
        # and let the smoke test be the gate.
        return True
    if driver is None:
        return True
    return asset_cuda <= driver


def _fmt_version(version: tuple[int, int] | None) -> str:
    return "unknown" if version is None else f"{version[0]}.{version[1]}"


def _version_line(text: str) -> str | None:
    """The ``version: ... (build NNNN, ...)`` line out of ``--version`` output."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("version:") or _BUILD_RE.search(stripped):
            return stripped
    return None


def _reuse_completed_download(target: Path, expected_bytes: int) -> bool:
    """Whether an earlier download of ``target`` is complete and intact.

    Resume-by-verify: the API gives a size, so a byte-exact file that also opens
    as a zip is trusted. A truncated or corrupt one is deleted rather than
    reused, which is the difference between "re-download 500 MB" and "extract
    garbage and fail the smoke test for no visible reason".
    """
    if not (target.is_file() and expected_bytes):
        return False
    if target.stat().st_size != expected_bytes:
        return False
    try:
        _verify_archive(target)
    except EngineError:
        target.unlink(missing_ok=True)
        return False
    return True


_SHA256_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{64})(?![0-9a-fA-F])")
_BSD_SUM_RE = re.compile(r"^SHA256\s*\((?P<name>.+)\)\s*=\s*(?P<hash>[0-9a-fA-F]{64})\s*$", re.I)
_SUMS_NAMES = frozenset(
    {
        "sha256sums",
        "sha256sums.txt",
        "sha256sum.txt",
        "sha256sums.sha256",
        "checksums.txt",
        "checksums.sha256",
        "checksums.sha256.txt",
    }
)
_SIDECAR_SUFFIXES = (".sha256", ".sha256sum", ".sha256.txt")


def parse_digest(value: Any) -> str | None:
    """``"sha256:<hex>"`` (GitHub's asset ``digest`` field) -> lower-case hex."""
    if not isinstance(value, str):
        return None
    algo, _, hexdigest = value.strip().partition(":")
    if algo.lower() != "sha256" or not re.fullmatch(r"[0-9a-fA-F]{64}", hexdigest):
        return None
    return hexdigest.lower()


def parse_sha256_text(text: str, filename: str) -> str | None:
    """The SHA-256 for ``filename`` out of a sidecar or a ``SHA256SUMS`` file.

    Understands ``<hex>  <name>``, ``<hex> *<name>``, BSD ``SHA256 (name) =
    <hex>`` and a bare ``<hex>`` line. A bare hash counts only when the file
    holds exactly one hash (a sidecar): in a multi-entry sums file a line
    with no name cannot be attributed to ``filename``.
    """
    bare: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        bsd = _BSD_SUM_RE.match(line)
        if bsd:
            if Path(bsd.group("name")).name == filename:
                return bsd.group("hash").lower()
            continue
        found = _SHA256_RE.search(line)
        if found is None:
            continue
        rest = line[found.end() :].strip().lstrip("*").strip()
        if not rest:
            bare.append(found.group(1).lower())
        elif Path(rest.replace("\\", "/")).name == filename:
            return found.group(1).lower()
    return bare[0] if len(bare) == 1 else None


def _discard(path: Path) -> None:
    """Delete a file that failed verification; a failure to delete is not the story."""
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 of a file (archives are hundreds of MB)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Verification:
    """What was established about a downloaded archive.

    ``verified`` is ``True`` only when the archive's SHA-256 matched a
    published value. ``False`` means installed WITHOUT that guarantee (no
    checksum published, or a local source build); ``by`` says which, and
    ``warnings`` carries the sentences to show the operator. ``None`` is a
    legacy install that predates verification.
    """

    verified: bool | None
    by: str = ""
    sha256: str | None = None
    warnings: tuple[str, ...] = ()


def _verify_archive(path: Path) -> None:
    """Integrity check before extraction; which check depends on the suffix."""
    if _is_tarball(path):
        _verify_tar(path)
    else:
        _verify_zip(path)


def _verify_tar(path: Path) -> None:
    try:
        with tarfile.open(path, "r:*") as archive:
            for _member in archive:  # walks every header; a truncated gzip stream raises
                pass
    except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
        raise EngineError(f"{path.name} is not a valid tar archive: {exc}") from exc


def _verify_zip(path: Path) -> None:
    if not zipfile.is_zipfile(path):
        raise EngineError(f"{path.name} is not a valid zip archive")
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
    except (zipfile.BadZipFile, OSError, zlib.error, EOFError, RuntimeError) as exc:
        # zlib.error is what a damaged member raises, not BadZipFile; RuntimeError (and
        # NotImplementedError under it) an encrypted or unknown one.
        raise EngineError(f"{path.name} could not be read: {exc}") from exc
    if bad is not None:
        raise EngineError(f"{path.name} is corrupt (bad member {bad})")


def guess_variant(directory: Path) -> str:
    """Infer a backend from the shipped ggml libraries.

    Engine directories placed by hand (or by an older version) have no
    ``engine.json``; reporting "unknown" in the GUI for a perfectly good CUDA
    build is worse than reading it off the DLLs that are right there.
    """
    for variant, names in (
        ("cuda", ("ggml-cuda.dll", "libggml-cuda.so")),
        ("rocm", ("ggml-hip.dll", "libggml-hip.so")),
        ("vulkan", ("ggml-vulkan.dll", "libggml-vulkan.so")),
        ("metal", ("libggml-metal.dylib", "libggml-metal.so", "ggml-metal.metallib")),
    ):
        if any((directory / name).is_file() for name in names):
            return variant
    return "unknown"


def find_server_binary(directory: Path) -> Path | None:
    """Locate ``llama-server`` in an engine directory, however it is nested."""
    direct = directory / BIN_NAME
    if direct.is_file():
        return direct
    if not directory.is_dir():
        return None
    for candidate in ("bin", "build/bin", "build/bin/Release"):
        nested = directory / candidate / BIN_NAME
        if nested.is_file():
            return nested
    with contextlib.suppress(OSError):
        return next(iter(sorted(directory.rglob(BIN_NAME))), None)
    return None


def build_assets(tag: str, raw_assets: Sequence[Any]) -> list[EngineAsset]:
    """Turn a GitHub asset payload into :class:`EngineAsset` records.

    CUDA runtime bundles ship as separate ``cudart-*`` archives on Windows; they
    are matched to their engine archive here so ``install`` can fetch both
    without a second API round-trip (a CUDA engine without cudart fails to
    start with a missing-DLL error that looks nothing like the real cause).
    """
    cudart: dict[tuple[str, str, str], tuple[str, str | None]] = {}
    url_by_name: dict[str, str] = {}
    for entry in raw_assets:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        url = entry.get("browser_download_url")
        if not isinstance(name, str) or not isinstance(url, str):
            continue
        url_by_name[name] = url
        match = _CUDART_RE.match(name)
        if match:
            key = (match.group("os"), match.group("ver"), _norm_arch(match.group("arch")))
            cudart[key] = (url, parse_digest(entry.get("digest")))
    sums_url = next(
        (u for n, u in url_by_name.items() if n.lower() in _SUMS_NAMES),
        None,
    )

    assets: list[EngineAsset] = []
    for entry in raw_assets:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        url = entry.get("browser_download_url")
        if not isinstance(name, str) or not isinstance(url, str):
            continue
        parsed = parse_asset_name(name)
        if parsed is None:
            continue
        asset_tag, asset_os, variant, arch = parsed
        # Upstream's macOS arm64 archive has no backend token in its name but is
        # built with Metal; label it so a Metal box can select it. (macOS x64 is
        # left "cpu": not known to ship Metal, and a CPU archive is never picked.)
        if asset_os == "macos" and arch == "arm64" and variant == "cpu":
            variant = "metal"
        cudart_url: str | None = None
        cudart_sha: str | None = None
        if variant.startswith("cuda-"):
            found = cudart.get((asset_os, variant[len("cuda-") :], arch))
            if found is not None:
                cudart_url, cudart_sha = found
        sidecar = next(
            (url_by_name[name + sfx] for sfx in _SIDECAR_SUFFIXES if name + sfx in url_by_name),
            None,
        )
        size = entry.get("size")
        assets.append(
            EngineAsset(
                tag=asset_tag or tag,
                name=name,
                url=url,
                size_bytes=int(size) if isinstance(size, int) else 0,
                variant=variant,
                needs_cudart=cudart_url is not None,
                cudart_url=cudart_url,
                os_token=asset_os,
                arch=arch,
                sha256=parse_digest(entry.get("digest")),
                checksum_url=sidecar,
                sums_url=sums_url,
                cudart_sha256=cudart_sha,
            )
        )
    return assets


def _nvidia_smi_gpus() -> list[GpuInfo]:
    """Last-resort GPU enumeration when ``core.gpu`` is unavailable."""
    query = "index,name,memory.total,memory.free,compute_cap"
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            creationflags=NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    gpus: list[GpuInfo] = []
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            index = int(parts[0])
            total = int(float(parts[2])) * 1024 * 1024
            free = int(float(parts[3])) * 1024 * 1024
        except ValueError:
            continue
        gpus.append(
            GpuInfo(
                index=index,
                name=parts[1],
                total_bytes=total,
                free_bytes=free,
                used_bytes=max(0, total - free),
                compute_capability=_parse_version(parts[4]),
            )
        )
    return gpus


def _detect_cuda_driver_version() -> tuple[int, int] | None:
    """Max CUDA version the installed driver supports."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            raw = int(pynvml.nvmlSystemGetCudaDriverVersion_v2())
        finally:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()
        if raw > 0:
            return raw // 1000, (raw % 1000) // 10
    except Exception:  # pragma: no cover - nvml missing or no driver
        pass
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            creationflags=NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = _CUDA_VER_RE.search(result.stdout)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None
