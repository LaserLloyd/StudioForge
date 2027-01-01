"""Where every setting lives in the Settings tab, and what it is called there.

Pure data and pure functions (no NiceGUI), like :mod:`studioforge.gui.nav`. One
:class:`Row` per config key, so the panel has one control per setting (DECISIONS D26):
``tests/unit/test_settings_map.py`` fails when a new key has no row, or two.

The words here are for the person using the panel: what a setting does, never its config
name. The config key and the developer's note stay one step away, in the label's tooltip
and on "All settings". ``keywords`` are what somebody might type into the search field
without finding it in the visible words: the names older panels used, and jargon.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Final, Literal

#: How a control saves. ``now``: as soon as it is changed (switches and ordinary menus).
#: ``bar``: with the "Unsaved changes" bar (typed values, and choices that can cut
#: somebody off).
SaveMode = Literal["now", "bar"]

NO_VALUES: Final[Mapping[str, str]] = {}


@dataclass(frozen=True)
class Row:
    """One setting: its config key and the words around its control."""

    key: str
    label: str
    help: str = ""
    unit: str = ""
    #: Plain words for a menu's values, by config value. A value with none shows as it is.
    options: Mapping[str, str] = field(default_factory=dict)
    keywords: str = ""
    save: SaveMode | None = None
    #: ``host``: this computer / the network / another address. ``model``: a model menu.
    #: Everything else follows from the key's type.
    control: Literal["", "host", "model"] = ""
    #: Asked before saving, by the value being chosen ("true"/"false" for a switch):
    #: ``(title, what will happen, button)``.
    confirm: Mapping[str, tuple[str, str, str]] = field(default_factory=dict)
    #: What an empty field means, shown inside it.
    empty: str = ""


@dataclass(frozen=True)
class Group:
    """Rows under one heading. ``more`` puts them in a named drop-down, closed at first."""

    title: str
    rows: tuple[Row, ...]
    note: str = ""
    more: bool = False


@dataclass(frozen=True)
class Panel:
    """Something that is not a row of controls: a table, a live view, a set of buttons.

    ``builder`` is a name in ``settings_panels.PANELS``. It is called the first time the
    section is shown (``eager``: as soon as Settings opens, for a panel that costs nothing).
    Until then the search finds the panel by ``title``, ``hint`` and ``keywords``, through a
    row of its own. A ``quiet`` panel writes its own headings.
    """

    id: str
    title: str
    builder: str
    hint: str = ""
    keywords: str = ""
    eager: bool = False
    quiet: bool = False


Item = Group | Panel

# ---------------------------------------------------------------------------
# Shared choices
# ---------------------------------------------------------------------------

THIS_COMPUTER: Final = "127.0.0.1"
EVERY_ADDRESS: Final = "0.0.0.0"  # noqa: S104 - a menu value, not a bind
HOST_LABELS: Final[Mapping[str, str]] = {
    THIS_COMPUTER: "Only this computer",
    EVERY_ADDRESS: "Every device on your network",
}

_SECONDS = "seconds"
_MB = "MiB"
_FRACTION = "of 1"
_ON_SPLIT = {
    "fallback": "Only when nothing else fits",
    "never": "Never",
    "any": "Whenever it helps",
}

# ---------------------------------------------------------------------------
# The sections, in the order nav.SETTINGS_SECTIONS lists them
# ---------------------------------------------------------------------------

CONNECT: Final[tuple[Item, ...]] = (
    Panel(
        "address",
        "Address for your programs",
        "address",
        "Paste it into any program that asks for an OpenAI-compatible address.",
        keywords="base url endpoint openai localhost",
    ),
    Panel(
        "snippets",
        "Settings to copy",
        "snippets",
        "One entry per program: open it, copy the text, paste it there.",
        keywords="snippets integrations python curl openai sdk continue cline open webui "
        "example code key picker",
    ),
    Panel(
        "openclaw",
        "OpenClaw",
        "openclaw",
        "The whole configuration, ready to paste.",
        keywords="companion sfctl pair pin point openclaw at this server reveal secrets",
    ),
    Group(
        "Agents",
        (
            Row(
                "mcp.enabled",
                "Let agents manage this server",
                "Agents that speak MCP can load models and change settings here, after they "
                "pair with the PIN or a key.",
                keywords="mcp endpoint model context protocol tools",
            ),
        ),
    ),
    Group(
        "Agent connection",
        (
            Row(
                "mcp.path",
                "Address path",
                "The part after the port that agents connect to.",
                keywords="mcp url path mount",
            ),
            Row(
                "mcp.advertise",
                "Print the agent address at start-up",
                "Shows the address and the pairing PIN in the start-up text of the server.",
                keywords="mcp advertise banner console pin",
            ),
        ),
        more=True,
    ),
)

NETWORK: Final[tuple[Item, ...]] = (
    Panel("start_warning", "Start-up warning", "start_warning", eager=True, quiet=True),
    Group(
        "This server",
        (
            Row(
                "server.port",
                "Port",
                "Your programs connect to this number. 1234 is what LM Studio uses, so most "
                "need no change.",
                keywords="gateway port server port api port listen 1234",
            ),
            Row(
                "server.host",
                "Who can reach it",
                "Opening it to your network needs an owner account or an admin key first.",
                keywords="bind address host 0.0.0.0 127.0.0.1 lan tailnet expose listen "
                "interface server bind address",
                save="bar",
                control="host",
            ),
        ),
    ),
    Group(
        "HTTPS",
        (
            Row(
                "server.tls.mode",
                "Encrypt traffic (HTTPS)",
                "Protects what travels between other computers and this server.",
                options={
                    "off": "Off",
                    "self_signed": "On, with a certificate made here",
                    "cert": "On, with my own certificate files",
                },
                keywords="tls ssl certificate https mode encryption self-signed",
                save="bar",
            ),
            Row(
                "server.tls.cert_file",
                "Certificate file",
                "The full path of a PEM file on this server.",
                keywords="tls ssl pem crt",
                empty="Only with your own certificate",
            ),
            Row(
                "server.tls.key_file",
                "Private key file",
                "The full path of the PEM file with its private key.",
                keywords="tls ssl pem key",
                empty="Only with your own certificate",
            ),
        ),
    ),
    Panel(
        "fingerprint",
        "Certificate fingerprint",
        "fingerprint",
        keywords="sha-256 tls certificate valid until",
    ),
    Panel(
        "reachable",
        "Reachable at",
        "reachable",
        "The addresses this server answers on now.",
        keywords="ip address url lan tailnet",
    ),
    Group(
        "Control panel and watchdog addresses",
        (
            Row(
                "gui.enabled",
                "Serve this control panel",
                "Off removes this panel at the next restart. The API keeps working.",
                keywords="gui web ui",
                confirm={
                    "false": (
                        "Turn off this control panel?",
                        "After the next restart this page is gone, on every computer. To get it "
                        "back, set gui.enabled to true in config.yaml and restart. Your models "
                        "and programs keep working.",
                        "Turn off the panel",
                    )
                },
            ),
            Row(
                "gui.port",
                "Panel port",
                "The number in this page's address.",
                keywords="control panel port gui",
            ),
            Row(
                "gui.host",
                "Who can open the panel",
                "Opening it to your network needs an owner account or an admin key first.",
                keywords="bind address control panel bind address host gui",
                save="bar",
                control="host",
            ),
            Row(
                "watchdog.port",
                "Watchdog port",
                "The watchdog is the small program that restarts this server when it is stuck.",
                keywords="recovery sidecar port",
            ),
            Row(
                "watchdog.host",
                "Who can reach the watchdog",
                keywords="bind address watchdog bind address recovery host",
                save="bar",
                control="host",
            ),
            Row(
                "gui.refresh_interval_s",
                "Refresh this panel every",
                "How often the live numbers on these pages are read again.",
                unit=_SECONDS,
                keywords="refresh interval poll live",
            ),
        ),
        more=True,
    ),
    Group(
        "Websites and other computers",
        (
            Row(
                "server.cors_origins",
                "Websites that may call this server",
                "Only for web pages that run in a browser. Separate addresses with commas.",
                keywords="cors origins browser access allowed websites",
                empty="None",
            ),
            Row(
                "server.cors_allow_credentials",
                "Let those websites send sign-ins",
                "Needs at least one website above.",
                keywords="cors allow credentials cookies",
            ),
            Row(
                "server.behind_proxy",
                "This server is behind a proxy",
                "Turn it on when requests arrive through a reverse proxy or tailscale serve, "
                "so nobody passes for this computer.",
                keywords="reverse proxy tailscale serve nginx caddy",
            ),
            Row(
                "server.allowed_hosts",
                "Other names for this computer",
                "Host names accepted as this computer. Separate them with commas.",
                keywords="allowed hosts host header dns rebinding",
                empty="None",
            ),
        ),
        more=True,
    ),
    Group(
        "Timeouts and replies",
        (
            Row(
                "server.request_timeout_s",
                "Give up on a request after",
                unit=_SECONDS,
                keywords="request timeout 504",
            ),
            Row(
                "server.drain_timeout_s",
                "On shutdown, wait for replies up to",
                "Time for running replies to finish before the server stops.",
                unit=_SECONDS,
                keywords="drain timeout graceful stop",
            ),
            Row(
                "gateway.stream_keepalive_interval_s",
                "While a model loads, tell the program every",
                "Keeps a waiting program from giving up while a large model loads.",
                unit=_SECONDS,
                keywords="stream keepalive sse comment interval",
            ),
            Row(
                "server.identity_headers",
                "Say which version and model answered",
                "Adds it to every reply, which helps when something goes wrong.",
                keywords="identity headers x-sf-model x-request-id server header",
            ),
            Row(
                "server.public_capabilities_brief",
                "Show the version without a key",
                "Only the version and the list of features.",
                keywords="public capabilities brief",
            ),
        ),
        more=True,
    ),
    Group(
        "Pictures in requests",
        (
            Row(
                "gateway.max_images_per_request",
                "Most pictures in one request",
                keywords="vision images limit",
            ),
            Row(
                "gateway.max_image_bytes",
                "Largest picture",
                unit="bytes",
                keywords="vision image size limit",
            ),
            Row(
                "gateway.max_image_dim",
                "Shrink pictures wider or taller than",
                unit="pixels",
                keywords="vision image dimension downscale resize",
            ),
            Row(
                "gateway.image_fetch_timeout_s",
                "Give up fetching a picture after",
                unit=_SECONDS,
                keywords="vision image url fetch timeout",
            ),
            Row(
                "gateway.allow_private_image_hosts",
                "Fetch pictures from your own network",
                "Off is safer: a program could otherwise use this server to look around your "
                "network.",
                keywords="private image hosts ssrf lan vision",
            ),
        ),
        more=True,
    ),
)

ACCOUNTS: Final[tuple[Item, ...]] = (
    Panel(
        "accounts",
        "Accounts, keys and history",
        "accounts",
        "Owner accounts, API keys, stored secrets, use by key and the audit log.",
        keywords="users password create key revoke rotate renew scope owner audit log security "
        "posture lockout locked out usage tokens history",
        quiet=True,
    ),
    Group(
        "Passwords",
        (
            Row(
                "server.min_password_length",
                "Shortest password allowed",
                "Applies to new passwords. It can only be changed from this computer, signed "
                "in as an owner or with an admin key.",
                unit="characters",
                keywords="minimum password length",
            ),
        ),
    ),
    Group(
        "Older ways to sign in",
        (
            Row(
                "server.api_key",
                "Shared API key",
                "One key for everything, from before separate keys. It still works; a key per "
                "program is safer.",
                keywords="legacy api key server api key deprecated bearer token credential",
            ),
            Row(
                "mcp.pin",
                "Pairing PIN for agents",
                "Agents pair with it, and the watchdog asks for it when no shared key is set.",
                keywords="mcp pairing pin code deprecated",
            ),
            Row(
                "mcp.pin_required",
                "Ask agents for the PIN or a key",
                "Off lets any program that reaches this server manage it as an agent.",
                keywords="mcp pin required require the pin",
                confirm={
                    "false": (
                        "Let agents in without a PIN?",
                        "Any program that can reach this server could then load models and "
                        "change settings through the agent connection.",
                        "Stop asking for the PIN",
                    )
                },
            ),
        ),
        more=True,
    ),
)

_KV = {
    "auto": "Automatic (recommended)",
    "f32": "f32 (largest)",
    "f16": "f16 (full quality)",
    "bf16": "bf16 (full quality)",
    "q8_0": "q8_0 (half the memory)",
    "q4_0": "q4_0 (a quarter of the memory)",
}

MODELS: Final[tuple[Item, ...]] = (
    Group(
        "Where your models are",
        (
            Row(
                "models.dir",
                "Model folder",
                "Your GGUF files stay where they are: they are listed, never copied or moved.",
                keywords="model directory library path gguf models dir",
                empty="Not set yet",
            ),
            Row(
                "models.extra_dirs",
                "More model folders",
                "Separate folders with commas.",
                keywords="extra model directories dirs",
                empty="None",
            ),
        ),
    ),
    Panel(
        "library",
        "Find and read models again",
        "library",
        keywords="detect lm studio library rescan scan now show what was probed folder",
    ),
    Group(
        "Default model",
        (
            Row(
                "models.default_model",
                "When a program names no model, use",
                keywords="default model local-model auto alias",
                control="model",
            ),
            Row(
                "models.preload_default_model",
                "Load it when the server starts",
                "The first request then does not wait for it.",
                keywords="preload default model startup",
            ),
            Row(
                "models.auto_load_pinned",
                "Load pinned models at start-up and keep them loaded",
                "Off: a pinned model is only never unloaded for being idle.",
                keywords="auto load pinned resident pin",
            ),
        ),
    ),
    Group(
        "Unloading idle models",
        (
            Row(
                "models.default_ttl_s",
                "Unload after",
                "Time without a request before a model leaves the card. 0 keeps it loaded.",
                unit=_SECONDS,
                keywords="ttl idle unload timeout keep alive default ttl jit",
            ),
            Row(
                "models.auto_unload_idle_s",
                "Unload every idle model after",
                "One time for all models, instead of the time above and the timers for each "
                "priority. A time set on a model or in a request still wins.",
                unit=_SECONDS,
                keywords="auto-unload ttl automatic any model",
                empty="Off",
            ),
        ),
    ),
    Group(
        "Timers for each priority",
        (
            Row(
                "models.ttl_by_priority.1",
                "Chat models: unload after",
                "Priority 1. Empty uses the time under Unload after.",
                unit=_SECONDS,
                keywords="ttl by priority tier interactive idle unload per load priority",
                empty="Same as Unload after",
            ),
            Row(
                "models.ttl_by_priority.2",
                "Agent models: unload after",
                "Priority 2.",
                unit=_SECONDS,
                keywords="ttl by priority tier agent idle unload",
                empty="Same as Unload after",
            ),
            Row(
                "models.ttl_by_priority.3",
                "Background models: unload after",
                "Priority 3, and any load that names no priority.",
                unit=_SECONDS,
                keywords="ttl by priority tier background batch idle unload",
                empty="Same as Unload after",
            ),
            Row(
                "gateway.ttl_sweep_interval_s",
                "Look for idle models every",
                unit=_SECONDS,
                keywords="ttl sweep interval",
            ),
        ),
        more=True,
    ),
    Group(
        "Conversation length",
        (
            Row(
                "models.default_ctx",
                "Shortest conversation length",
                "A model is never loaded with less than this.",
                unit="tokens",
                keywords="context floor default ctx window minimum",
            ),
            Row(
                "models.target_ctx",
                "Longest conversation length",
                "Every load tries for this and takes what fits on the card.",
                unit="tokens",
                keywords="context target ctx window maximum aim",
            ),
            Row(
                "models.thinking_default_ctx",
                "Shortest length for thinking models",
                "They use part of the conversation to think before they answer.",
                unit="tokens",
                keywords="thinking-model floor reasoning context",
            ),
        ),
        note="A token is about three quarters of a word. A length set on one model always wins.",
    ),
    Group(
        "Conversations and memory quality",
        (
            Row(
                "models.default_parallel",
                "Conversations at once",
                "A number, or auto to fit as many as the model and card allow.",
                keywords="conversation slots parallel concurrency default parallel",
            ),
            Row(
                "models.ctx_per_slot_default",
                "Length to plan for each conversation",
                "Used only to work out how many conversations fit.",
                unit="tokens",
                keywords="context per slot estimator",
            ),
            Row(
                "models.default_kv_cache_type",
                "Conversation memory quality",
                "Lower quality fits longer conversations on the same card.",
                options=_KV,
                keywords="kv cache type quantization k v f16 q8_0",
            ),
            Row(
                "models.default_flash_attn",
                "Flash attention",
                "Saves memory and time on every supported card.",
                options={"on": "On", "off": "Off", "auto": "Let the engine decide"},
                keywords="flash attn fa",
            ),
            Row(
                "models.default_cache_reuse",
                "Reuse a repeated beginning longer than",
                "Skips reading the same start of a conversation again. 0 turns it off.",
                unit="tokens",
                keywords="prompt cache reuse prefix",
            ),
            Row(
                "models.auto_ctx_checkpoints",
                "Saved points for each conversation",
                "Only for models that cannot step back in a conversation. Uses ordinary "
                "memory, not the card's.",
                keywords="context checkpoints swa hybrid iswa",
                empty="The engine's own number",
            ),
            Row(
                "models.auto_checkpoint_min_step",
                "Least distance between saved points",
                unit="tokens",
                keywords="checkpoint min step spacing",
                empty="The engine's own number",
            ),
        ),
        more=True,
    ),
    Group(
        "Thinking output",
        (
            Row(
                "models.default_reasoning_format",
                "Where a model's thinking goes",
                options={
                    "none": "In the answer (works with every program)",
                    "deepseek": "In a separate field",
                    "deepseek-legacy": "In both places",
                },
                keywords="reasoning format reasoning_content deepseek think tags",
            ),
            Row(
                "gateway.merge_reasoning_into_content",
                "If a reply is only thinking, show it as the answer",
                "Otherwise such a reply looks empty.",
                keywords="merge reasoning into content",
            ),
        ),
        more=True,
    ),
    Group(
        "Starting a model",
        (
            Row(
                "gateway.load_timeout_s",
                "Give up on a load after",
                unit=_SECONDS,
                keywords="load timeout slow disk",
            ),
            Row(
                "gateway.health_poll_interval_s",
                "While loading, check every",
                unit=_SECONDS,
                keywords="health poll interval",
            ),
            Row(
                "gateway.max_restarts",
                "Restart a crashed model up to",
                unit="times",
                keywords="max restarts crash",
            ),
            Row(
                "gateway.restart_backoff_s",
                "Wait before a restart",
                "Grows with each try.",
                unit=_SECONDS,
                keywords="restart backoff crash",
            ),
            Row(
                "gateway.child_port_start",
                "First internal port",
                "Each loaded model uses one port, on this computer only.",
                keywords="child port start range llama-server",
            ),
            Row(
                "gateway.child_port_end",
                "Last internal port",
                keywords="child port end range llama-server",
            ),
        ),
        more=True,
    ),
)

GPUS: Final[tuple[Item, ...]] = (
    Panel(
        "cards",
        "Your cards",
        "cards",
        "A card is known by its number. After adding, removing or moving a card, look for cards "
        "again and check these switches: the numbers can change.",
        keywords="gpu excluded devices never place models here reserve mib reserved memory "
        "re-probe detect driver planner.excluded_devices planner.reserved_mb vram comfyui",
    ),
    Group(
        "How models are placed",
        (
            Row(
                "planner.headroom_fraction",
                "Memory kept free",
                "The part of every card that models leave alone. 0.1 is a tenth.",
                unit=_FRACTION,
                keywords="vram headroom fraction percent safety margin",
            ),
            Row(
                "planner.preference",
                "Aim for",
                options={
                    "quality": "The best quality",
                    "throughput": "Longer and more conversations",
                },
                keywords="optimise loads for planner preference throughput quality",
            ),
            Row(
                "planner.on_insufficient",
                "When a model does not fit",
                options={
                    "evict": "Unload others to make room",
                    "reject": "Refuse to load it",
                },
                keywords="on insufficient evict reject vram full",
            ),
            Row(
                "planner.prefer_single_gpu",
                "Keep each model on one card when it fits",
                "Faster than spreading it over several.",
                keywords="prefer single gpu split",
            ),
            Row(
                "planner.min_commit_free_gb",
                "System memory a load must leave free",
                "A model that would leave less is not started. 0 switches this off.",
                unit="GiB",
                keywords="commit ram system memory reserve insufficient_memory 507",
            ),
            Row(
                "planner.rebalance",
                "Move idle models to a better card",
                options={
                    "auto": "Do it when nothing is running",
                    "suggest": "Only suggest it",
                    "off": "Never",
                },
                keywords="rebalance relocate placement stale",
            ),
        ),
    ),
    Panel(
        "holders",
        "What is using the memory",
        "holders",
        "Every program with memory on a card. Memory a stopped server left can be taken back.",
        keywords="vram holders reclaim process pid kill orphan",
    ),
    Panel(
        "leases",
        "Sharing with other programs",
        "leases",
        "Cards that other programs have reserved, and the programs that share them.",
        keywords="gpu leases release lease tenants warm render benchmark reservation registered "
        "tenants",
    ),
    Panel(
        "affinity",
        "Which cards suit which model files",
        "affinity",
        keywords="quant affinity prefer require hardware tuned planner.quant_affinity nvfp4 fp8",
    ),
    Group(
        "Spreading a model over cards",
        (
            Row(
                "planner.mixed_generation_split",
                "Mix older and newer cards for one model",
                options=_ON_SPLIT,
                keywords="mixed generation split blackwell ampere layer split",
            ),
            Row(
                "planner.loop_contained_split",
                "Keep looped models whole on the last card",
                "Faster when it fits. For a rare kind of model.",
                keywords="loop contained split looped stacks",
            ),
        ),
        more=True,
    ),
    Group(
        "Memory estimates",
        (
            Row(
                "planner.observed_correction",
                "Learn from earlier loads",
                "Uses what a model really took last time.",
                keywords="observed correction measured estimate",
            ),
            Row(
                "planner.post_load_headroom_check",
                "Undo a load that took too much",
                "Unloads a model that used more than planned and left a card too full.",
                keywords="post load headroom check",
            ),
            Row(
                "planner.compute_overhead_fraction",
                "Working memory to add",
                "Raising it is safer and gives shorter conversations.",
                unit=_FRACTION,
                keywords="compute overhead fraction buffer planner arithmetic",
            ),
            Row(
                "planner.compute_overhead_floor_mb",
                "Least working memory on a card",
                unit=_MB,
                keywords="compute overhead floor buffer",
            ),
            Row(
                "planner.cuda_context_mb",
                "Fixed cost of using a card",
                unit=_MB,
                keywords="cuda context",
            ),
            Row(
                "planner.image_tokens_default",
                "Length to plan for a picture",
                unit="tokens",
                keywords="image tokens vision",
            ),
            Row(
                "planner.mmproj_compute_mb",
                "Memory for reading pictures",
                unit=_MB,
                keywords="mmproj compute vision projector",
            ),
        ),
        more=True,
    ),
    Group(
        "Sharing rules",
        (
            Row(
                "leases.plan_ahead",
                "Plan with bookings",
                keywords="schedule booking reservation plan move",
            ),
            Row(
                "leases.vacate_timeout_s",
                "Time a program gets to give a card back",
                unit=_SECONDS,
                keywords="lease vacate timeout release",
            ),
            Row(
                "leases.vacate_retry_after_s",
                "Tell the one waiting to ask again after",
                unit=_SECONDS,
                keywords="lease vacate retry after",
            ),
            Row(
                "leases.vacate_callback_timeout_s",
                "Wait for that program to answer",
                unit=_SECONDS,
                keywords="lease vacate callback timeout webhook",
            ),
            Row(
                "tenants.health_interval_s",
                "Check sharing programs every",
                unit=_SECONDS,
                keywords="tenant health interval",
            ),
            Row(
                "tenants.health_timeout_s",
                "Wait for each check",
                unit=_SECONDS,
                keywords="tenant health timeout",
            ),
            Row(
                "tenants.allowed_hosts",
                "Computers that may share the cards",
                "Besides this one and your tailnet. Separate addresses with commas.",
                keywords="tenant allowed hosts webhook",
                empty="None",
            ),
            Row(
                "benchmark.lease_priority",
                "Priority of this server's own speed tests",
                "2 may ask a background render to make room; 3 asks nobody.",
                keywords="benchmark lease priority",
            ),
            Row(
                "broker.mode",
                "GPU broker (preview)",
                "Watch only shows what it would decide and changes nothing. Let it decide: it "
                "gives out the cards and may ask models and leases to leave, as soon as you save.",
                options={"off": "Off", "observe": "Watch only", "enforce": "Let it decide"},
                keywords="broker mode observe enforce decide",
            ),
            Row(
                "broker.policy_file",
                "GPU broker rules file",
                "Read once, the first time the broker starts.",
                keywords="broker policy file json",
                empty="None",
            ),
        ),
        more=True,
    ),
    Group(
        "Load monitor",
        (
            Row(
                "monitor.enabled",
                "Allow programs to watch their models",
                "A program can ask this server to check a loaded model and fix a slow one.",
                keywords="monitor load monitor",
            ),
            Row("monitor.interval_s", "Check every", unit=_SECONDS, keywords="monitor interval"),
            Row(
                "monitor.min_gen_tps",
                "Slow means under",
                unit="tokens a second",
                keywords="monitor min gen tps tok/s slow generation",
            ),
            Row(
                "monitor.slow_fraction",
                "Or under this part of its own speed",
                unit=_FRACTION,
                keywords="monitor slow fraction baseline",
            ),
            Row(
                "monitor.history_slow_fraction",
                "Or under this part of its earlier speed",
                unit=_FRACTION,
                keywords="monitor history slow fraction",
            ),
            Row(
                "monitor.min_free_mb",
                "A card is full with less free than",
                unit=_MB,
                keywords="monitor min free mb",
            ),
            Row(
                "monitor.strikes_to_fix",
                "Slow checks in a row before a fix",
                keywords="monitor strikes to fix",
            ),
            Row(
                "monitor.fix_cooldown_s",
                "Wait between fixes",
                unit=_SECONDS,
                keywords="monitor fix cooldown",
            ),
            Row("monitor.max_fixes", "Most fixes for one load", keywords="monitor max fixes"),
            Row(
                "monitor.min_slots",
                "Fewest conversations a fix may leave",
                keywords="monitor min slots drop",
            ),
            Row(
                "monitor.min_ctx_per_slot",
                "Shortest conversation a fix may leave",
                unit="tokens",
                keywords="monitor min ctx per slot context",
            ),
            Row(
                "monitor.history",
                "Checks to remember for each model",
                keywords="monitor history reports",
            ),
            Row(
                "monitor.report_file",
                "Write every check to a file",
                keywords="monitor report file monitor.jsonl",
            ),
        ),
        more=True,
    ),
    Group(
        "How cards are found",
        (
            Row(
                "gpu.backend",
                "Ask the cards through",
                options={
                    "auto": "Whatever answers first",
                    "nvml": "NVIDIA (NVML)",
                    "cuda": "NVIDIA (CUDA)",
                    "rocm": "AMD (ROCm)",
                    "vulkan": "Vulkan",
                    "metal": "Apple (Metal)",
                    "null": "Nothing (no cards)",
                    "fake": "Made-up cards, for testing",
                },
                keywords="gpu probe backend nvml rocm vulkan metal fake null",
            ),
            Row(
                "gpu.probe_cache_s",
                "Remember an answer for",
                "0 asks every time. NVIDIA cards are always asked.",
                unit=_SECONDS,
                keywords="gpu probe cache",
            ),
            Row(
                "gpu.probe_timeout_s",
                "Wait for an answer up to",
                unit=_SECONDS,
                keywords="gpu probe timeout",
            ),
        ),
        more=True,
    ),
)

ENGINES: Final[tuple[Item, ...]] = (
    Panel(
        "engine_library",
        "Installed engines",
        "engine_library",
        "llama.cpp builds live side by side. A model uses the default one unless its details or a "
        "rule say otherwise.",
        keywords="library default engine make default remove clean up rules add custom engine "
        "details check back to previous smoke test pin",
    ),
    Panel(
        "engine_install",
        "Install and update",
        "engine_install",
        keywords="install build list releases check for update tag b10425 official",
    ),
    Group(
        "Choices",
        (
            Row(
                "engine.update_channel",
                "Updates to offer",
                options={
                    "stable": "Tested releases (recommended)",
                    "latest": "The newest build",
                },
                keywords="engine update channel stable latest nightly",
            ),
            Row(
                "engine.auto_select",
                "Pick another engine when the default cannot run a model",
                "Off: such a model is refused, with the name of an engine that can.",
                keywords="auto select architecture",
            ),
        ),
    ),
    Panel(
        "engine_restart",
        "Restart engines",
        "engine_restart",
        keywords="restart llama-server reload models",
    ),
    Panel(
        "capabilities",
        "What the engine can run",
        "capabilities",
        "Every model family and option the current build knows.",
        keywords="capabilities supported architectures features kv types",
    ),
    Group(
        "Builds",
        (
            Row(
                "engine.pinned_tag",
                "Build to use at start-up",
                "To switch now, use Make default in the list above.",
                keywords="configured engine pinned tag version llama.cpp",
            ),
            Row(
                "engine.cuda_variant",
                "NVIDIA version of the build",
                "auto matches your driver. Otherwise a version such as 12.4.",
                keywords="cuda variant cuda build driver",
            ),
            Row(
                "engine.allow_source_build",
                "Build from source when nothing ready-made fits",
                keywords="allow source build compile cmake",
            ),
            Row(
                "engine.keep_versions",
                "Newest engines a clean-up keeps",
                "Also the number of old versions of this program an update keeps.",
                keywords="keep versions clean up old",
            ),
            Row(
                "engine.repo",
                "Where builds come from",
                "A GitHub repository, as owner/name.",
                keywords="engine repo github llama.cpp",
            ),
            Row(
                "engine.custom_engines",
                "Who may add an engine of their own",
                "An engine is a program this server runs, so keep this narrow.",
                options={
                    "local": "Admins on this computer",
                    "admin": "Admins anywhere",
                    "off": "Nobody",
                },
                keywords="custom engines fork url",
            ),
            Row(
                "engine.require_verified",
                "Refuse builds that cannot be verified",
                "Some builds publish no checksum. Off installs them and says so.",
                keywords="require verified sha-256 checksum",
            ),
            Row(
                "engine.smoke_test_timeout_s",
                "Time a new build gets to pass its test",
                unit=_SECONDS,
                keywords="smoke test timeout",
            ),
        ),
        more=True,
    ),
    Group(
        "How engines run",
        (
            Row(
                "engine.preference",
                "When several kinds work, favour",
                options={
                    "balanced": "A balance",
                    "fastest_replies": "Fast replies",
                    "fastest_long_prompts": "Fast reading of long texts",
                },
                keywords="engine preference backend balanced",
            ),
            Row(
                "engine.cache_ram_mb",
                "Ordinary memory for earlier conversations",
                "auto uses up to a quarter of this computer's memory. 0 turns it off.",
                unit=_MB,
                keywords="cache ram prompt cache host memory",
            ),
            Row(
                "engine.ubatch_size",
                "Text read in one go",
                "Larger reads long texts faster and takes more memory on the card.",
                unit="tokens",
                keywords="ubatch size micro batch",
                empty="The engine's own number",
            ),
            Row(
                "engine.ubatch_many_slots",
                "Text read in one go, with many conversations",
                "Used for models with more than four conversations at once.",
                unit="tokens",
                keywords="ubatch many slots micro batch",
                empty="Same as others",
            ),
            Row(
                "engine.strict_gpu",
                "Keep models entirely on the cards",
                "Off only lets a model use ordinary memory when its own setting says so.",
                keywords="strict gpu cpu offload partial",
            ),
            Row(
                "engine.backend_sampling",
                "Choose words on the card (experimental)",
                keywords="backend sampling gpu sampling",
            ),
            Row(
                "engine.stub",
                "Pretend engine, for testing",
                "Every load answers with made-up text. Never on a real server.",
                keywords="stub engine staging fake no-gpu",
                confirm={
                    "true": (
                        "Use the pretend engine?",
                        "After the next restart no real model runs: every reply is made-up text. "
                        "The server refuses to start this way unless the cards are made up too.",
                        "Use the pretend engine",
                    )
                },
            ),
        ),
        more=True,
    ),
)

DOWNLOADS: Final[tuple[Item, ...]] = (
    Group(
        "Hugging Face",
        (
            Row(
                "hf.token",
                "Access token",
                "Only for models that ask you to sign in. Public models need none.",
                keywords="huggingface token hugging face hf gated",
            ),
            Row(
                "hf.max_concurrent_downloads",
                "Downloads at the same time",
                keywords="concurrent downloads parallel",
            ),
            Row(
                "models.download_min_free_gb",
                "Always leave this much disk space",
                "A download that would leave less is refused. Never less than 10.",
                unit="GiB",
                keywords="minimum free disk space download",
            ),
        ),
    ),
    Panel("disk", "Disk space", "disk", keywords="free space drive volume"),
    Panel(
        "protocol",
        "Download buttons on web pages",
        "protocol",
        "Opens a model page's download button here.",
        keywords="studioforge:// lmstudio:// protocol handler register links hugging face use "
        "this model restore lm studio",
    ),
    Group(
        "Download details",
        (
            Row(
                "hf.chunk_bytes",
                "Size of each piece",
                unit="bytes",
                keywords="chunk size range",
            ),
            Row(
                "hf.cache_dir",
                "Folder for model details",
                "What was read about models on Hugging Face, so it is not fetched again.",
                keywords="hf cache dir metadata",
                empty="In the data folder",
            ),
        ),
        more=True,
    ),
)

NOTICES: Final[tuple[Item, ...]] = (
    Group(
        "Notices",
        (
            Row(
                "notices.enabled",
                "Tell me when something needs attention",
                "Notices appear on the Status page.",
                keywords="notices inbox alerts",
            ),
            Row(
                "notices.low_disk_gb",
                "Warn when a drive has less free than",
                "0 never warns.",
                unit="GiB",
                keywords="low disk space",
            ),
            Row(
                "notices.webhook_url",
                "Also send notices to",
                "One address on this computer, your tailnet, or a computer allowed under "
                "Graphics cards, Sharing rules.",
                keywords="webhook address url post send notices json",
            ),
        ),
    ),
    Panel(
        "logs",
        "Live log",
        "logs",
        "What the server and its engines write, as it happens.",
        keywords="logs log viewer tail errors filter level source",
    ),
    Panel(
        "metrics",
        "Numbers for monitoring tools",
        "metrics",
        "The text that Prometheus reads.",
        keywords="metrics prometheus grafana",
    ),
    Group(
        "What is written down",
        (
            Row(
                "logging.level",
                "Detail in the log",
                options={
                    "DEBUG": "Everything (debug)",
                    "INFO": "Normal",
                    "WARNING": "Warnings and errors",
                    "ERROR": "Errors",
                    "CRITICAL": "Only when it stops working",
                },
                keywords="log level debug info warning error critical",
            ),
            Row(
                "logging.json",
                "Write the log as JSON",
                keywords="log json format",
            ),
            Row(
                "logging.file_max_mb",
                "Start a new log file at",
                "0 never does.",
                unit=_MB,
                keywords="log rotate file size max",
            ),
            Row(
                "logging.file_backups",
                "Old log files to keep",
                keywords="log rotation backups",
            ),
            Row(
                "logging.audit_file_max_mb",
                "Start a new history file at",
                "The history (audit log) records who changed what.",
                unit=_MB,
                keywords="audit log rotate size",
            ),
            Row(
                "logging.audit_file_backups",
                "Old history files to keep",
                keywords="audit log rotation backups",
            ),
            Row(
                "usage.enabled",
                "Count requests and tokens",
                "Only numbers, never what was said.",
                keywords="usage statistics counting",
            ),
            Row(
                "usage.retention_days",
                "Keep those numbers for",
                unit="days",
                keywords="usage retention",
            ),
            Row(
                "notices.check_interval_s",
                "Look for new notices every",
                unit=_SECONDS,
                keywords="notices check interval",
            ),
        ),
        more=True,
    ),
)

RECOVERY: Final[tuple[Item, ...]] = (
    Panel(
        "autostart",
        "Start by itself",
        "autostart",
        keywords="autostart start with windows systemd tray enable disable boot login service",
    ),
    Panel(
        "stuck",
        "When something is stuck",
        "stuck",
        keywords="unload all models free gpu restart server recovery reboot",
    ),
    Group(
        "Watchdog",
        (
            Row(
                "watchdog.enabled",
                "Restart this server when it stops answering",
                "A small separate program (the watchdog) keeps an eye on it.",
                keywords="run the watchdog recovery sidecar",
            ),
        ),
    ),
    Group(
        "Health checks",
        (
            Row(
                "watchdog.poll_interval_s",
                "Check the server every",
                unit=_SECONDS,
                keywords="watchdog poll interval",
            ),
            Row(
                "watchdog.health_timeout_s",
                "Wait for an answer up to",
                unit=_SECONDS,
                keywords="watchdog health check timeout",
            ),
            Row(
                "watchdog.wedged_after_failures",
                "Failed checks before it counts as stuck",
                keywords="watchdog wedged after failures treat the server as stuck",
            ),
            Row(
                "gateway.deep_probe_timeout_s",
                "Test reply from each model: wait up to",
                "The full check asks every loaded model for a short reply.",
                unit=_SECONDS,
                keywords="deep probe timeout health",
            ),
            Row(
                "gateway.deep_probe_max_tokens",
                "Test reply from each model: length",
                unit="tokens",
                keywords="deep probe max tokens health",
            ),
        ),
        more=True,
    ),
)

APPEARANCE: Final[tuple[Item, ...]] = (
    Panel(
        "theme",
        "Theme",
        "theme",
        keywords="dark light colour color contrast glacier paper purple midnight gold forest "
        "daylight look skin",
        eager=True,
        quiet=True,
    ),
    Panel(
        "language",
        "Language",
        "language",
        keywords="english japanese 日本語 translation",
        eager=True,
        quiet=True,
    ),
)

ABOUT: Final[tuple[Item, ...]] = (
    Panel(
        "version",
        "This version",
        "version",
        keywords="version build uptime config file about setup guide first run peers",
    ),
    Panel(
        "updates",
        "Updates",
        "updates",
        keywords="check for updates install roll back rollback release",
    ),
    Group(
        "Update choices",
        (
            Row(
                "update.channel",
                "Updates to offer",
                options={"stable": "Finished releases", "prerelease": "Early releases too"},
                keywords="release channel prerelease stable beta",
            ),
        ),
    ),
    Panel(
        "backup",
        "Backup and restore",
        "backup",
        "Your settings in one file, without keys, tokens or passwords.",
        keywords="download a backup restore from a backup export import",
    ),
    Panel(
        "checklist",
        "Is everything set up?",
        "checklist",
        keywords="readiness checklist first-run ready to serve re-check setup",
    ),
    Panel(
        "checks",
        "Checks and support file",
        "checks",
        "Looks for problems, and packs what a helper needs into one file.",
        keywords="diagnostics doctor run checks support bundle health problem",
    ),
    Panel(
        "places",
        "Where things are kept",
        "places",
        keywords="data directory data dir folder paths config.yaml logs open data dir open logs",
    ),
    Group(
        "Update details",
        (
            Row(
                "update.repo",
                "Where updates come from",
                "The GitHub repository that publishes this program, as owner/name.",
                keywords="update repo github self-update",
                empty="Not set: no update checks",
            ),
            Row(
                "update.health_check_timeout_s",
                "Time a new version gets to start",
                "After that the old one is put back.",
                unit=_SECONDS,
                keywords="update health check timeout rollback",
            ),
        ),
        more=True,
    ),
)

ALL: Final[tuple[Item, ...]] = (
    Panel("every", "Every setting", "every", quiet=True),
    Group(
        "Nightly model checks (not active yet)",
        (
            Row(
                "verify.nightly",
                "Check a few models each night",
                "Saved, but this version does not run it yet.",
                keywords="verify nightly",
            ),
            Row(
                "verify.window_start_hour",
                "Start at this hour",
                "0 to 23, this computer's clock.",
                keywords="verify window start hour",
            ),
            Row(
                "verify.window_end_hour",
                "Stop at this hour",
                "The same as the start means all day.",
                keywords="verify window end hour",
            ),
            Row(
                "verify.models_per_night",
                "Models each night",
                keywords="verify models per night",
            ),
            Row(
                "verify.recheck_days",
                "Leave a checked model alone for",
                unit="days",
                keywords="verify recheck days",
            ),
        ),
        more=True,
    ),
)

SECTIONS: Final[Mapping[str, tuple[Item, ...]]] = {
    "connect": CONNECT,
    "network": NETWORK,
    "accounts": ACCOUNTS,
    "models": MODELS,
    "gpus": GPUS,
    "engines": ENGINES,
    "downloads": DOWNLOADS,
    "notices": NOTICES,
    "recovery": RECOVERY,
    "appearance": APPEARANCE,
    "about": ABOUT,
    "all": ALL,
}

#: Keys whose controls are drawn by a panel, not by a :class:`Row`: the per-card switches
#: and reserves, and the per-family placement rules. ``(section, panel id)``.
PANEL_KEYS: Final[Mapping[str, tuple[str, str]]] = {
    "planner.excluded_devices": ("gpus", "cards"),
    "planner.reserved_mb": ("gpus", "cards"),
    "planner.quant_affinity": ("gpus", "affinity"),
}

#: Keys with no control: lists and maps edited in config.yaml by hand, and why.
FILE_ONLY_KEYS: Final[Mapping[str, str]] = {
    "schema": "The version of the file's layout. The server keeps it.",
    "tenants.registry": "Programs register themselves, or are listed in config.yaml.",
    "leases.holder_kinds": "Edited in config.yaml.",
}

#: Config keys whose value is a map with one typed row per entry: ``key.1``, ``key.2``.
COMPOSITE_KEYS: Final[tuple[str, ...]] = ("models.ttl_by_priority", "planner.reserved_mb")


def rows(slug: str | None = None) -> Iterator[tuple[str, Group, Row]]:
    """``(section, group, row)`` for every row, in the order shown."""
    for section, items in SECTIONS.items():
        if slug is not None and section != slug:
            continue
        for item in items:
            if isinstance(item, Group):
                for row in item.rows:
                    yield section, item, row


def panels() -> Iterator[tuple[str, Panel]]:
    """``(section, panel)`` for every panel, in the order shown."""
    for section, items in SECTIONS.items():
        for item in items:
            if isinstance(item, Panel):
                yield section, item


def base_key(key: str) -> str:
    """The config key a row saves: ``models.ttl_by_priority.2`` saves the whole map."""
    for whole in COMPOSITE_KEYS:
        if key.startswith(whole + "."):
            return whole
    return key


def row_id(key: str) -> str:
    """The element id of a setting's row, and what ``?setting=`` names."""
    return "set-" + key.replace(".", "-").replace("_", "-")


def panel_id(panel: str) -> str:
    return "panel-" + panel.replace("_", "-")


def pane_id(slug: str) -> str:
    """The element id of a section."""
    return "settings-" + slug


def home(key: str) -> tuple[str, str] | None:
    """``(section, element id)`` of the control for a config key, or ``None``."""
    if key in PANEL_KEYS:
        section, panel = PANEL_KEYS[key]
        return section, panel_id(panel)
    for section, _group, row in rows():
        if row.key == key or base_key(row.key) == key:
            return section, row_id(row.key)
    return None


def label_for(key: str) -> str:
    """The plain name of a setting ("Port"), or the key itself when it has no row."""
    for _section, _group, row in rows():
        if row.key == key:
            return row.label
    return {
        "schema": "Format of this file",
        "models.ttl_by_priority": "Timers for each priority",
        "planner.excluded_devices": "Cards models may use",
        "planner.reserved_mb": "Memory to leave alone on a card",
        "planner.quant_affinity": "Which cards suit which model files",
        "tenants.registry": "Programs that share the cards",
        "leases.holder_kinds": "Kinds of programs that reserve cards",
    }.get(key, key)


__all__ = [
    "COMPOSITE_KEYS",
    "FILE_ONLY_KEYS",
    "HOST_LABELS",
    "PANEL_KEYS",
    "SECTIONS",
    "Group",
    "Item",
    "Panel",
    "Row",
    "SaveMode",
    "base_key",
    "home",
    "label_for",
    "pane_id",
    "panel_id",
    "panels",
    "row_id",
    "rows",
]
