# StudioForge

A local LLM server for a PC with one or more NVIDIA GPUs: it runs GGUF models behind an OpenAI-compatible API, works out where each model fits before it loads, and lets several programs share the GPUs.

[![CI](https://github.com/LaserLloyd/StudioForge/actions/workflows/ci.yml/badge.svg)](https://github.com/LaserLloyd/StudioForge/actions/workflows/ci.yml)
[![License: MIT-0](https://img.shields.io/badge/License-MIT--0-green.svg)](LICENSE)

![The StudioForge Status tab: the server is ready, the address for your programs with a Copy button, two notices, and two loaded models with their speed](docs/images/status.png)

The screenshots on this page come from the real program with demo data. The GPUs, the models and the llama.cpp engine behind them are stand-ins, so sizes, speeds and temperatures in the pictures are not measurements.

**Status:** v2.4.0. Windows is the reference platform and runs it daily. Linux is supported and tested in CI, but less used. Some of what is described here is newer than the last release: see "Unreleased" in [`CHANGELOG.md`](CHANGELOG.md). Changes in `2.4.0` are listed in [`docs/WHATS-NEW.md`](docs/WHATS-NEW.md); release tags look like `v2.4.0`. To check what a server runs, `curl -s <host>/api/version`.

## Contents

- [What it is and who it is for](#what-it-is-and-who-it-is-for)
- [Highlights](#highlights)
- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Configuration and keys](#configuration-and-keys)
- [How it fits with other tools](#how-it-fits-with-other-tools)
- [API](#api)
- [Troubleshooting](#troubleshooting)
- [Security](#security)
- [Status and limits](#status-and-limits)
- [How it compares](#how-it-compares)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License and contact](#license-and-contact)

## What it is and who it is for

StudioForge is a server, not a chat app. It is for a person with one or more NVIDIA cards who wants a chat app, a coding agent, an image server and a speech server to use the same machine at the same time.

- It runs GGUF models with llama.cpp's `llama-server`, one process per loaded model.
- It listens on LM Studio's port (`1234`), so an existing client needs only a new host.
- It is GPU-only. A model that does not fit is refused with the numbers and a suggested fix, not quietly run on the CPU.
- It has no telemetry.

## Highlights

### See whether a model fits before you load it

The planner picks the cards, the context size, the KV cache type and the number of parallel slots. The panel pre-fills that choice and draws the fit on each GPU before you press Load. A request that names a model loads it on demand, and idle models unload on a timer. [How placement works](docs/HOW-IT-WORKS.md#loading-and-placement).

![A model's details: the recommended placement on two GPUs, the conversation length filled in, a memory bar per GPU showing that it fits, and the Load button](docs/images/model-fit.png)

To ask without loading, use `sfctl models plan <model>` or `POST /models/load?dryRun=true`.

### Share the GPUs

Another GPU program takes a lease on whole cards before it allocates memory, and StudioForge plans around it. Priority tiers (a person chatting, an agent, background work) decide who may evict whom, and only idle models are evicted. [Leases](docs/HOW-IT-WORKS.md#gpu-leases), [tiers](docs/HOW-IT-WORKS.md#priority-tiers), [the tenant protocol](docs/TENANTS.md).

![Two loaded models, one ready and one answering a request, each with tokens per second, above four GPU cards showing free memory, what is on each, and one reserved for a speech server](docs/images/gpu-sharing.png)

### One page for the library

Search, filter and sort your models, see the quant, size and family, and where each one fits. Add a model by Hugging Face repo id, link or search; downloads resume and the quant is picked to fit your cards. An existing LM Studio library is indexed in place. [Catalog](docs/CATALOG.md).

![The Models tab: a table of eight demo models with quant, size, family, the GPUs each fits on, and whether it is loaded](docs/images/models.png)

### Keep more than one llama.cpp build

StudioForge installs and checks llama.cpp builds, and keeps several side by side with one default. A model can be pinned to another, a rule can cover a whole architecture, and you can add a fork or your own build for the one model that needs it. [Engines](docs/ENGINES.md).

![Settings, Engines: the default llama.cpp build, a custom fork and the previous default, each with Check, Details and Remove](docs/images/engines.png)

### Give each program its own key

Keys have a scope (`read`, `inference`, `models`, `admin`), an optional expiry and a rate limit. You can test, renew, rotate (with an overlap, so a client does not break) and revoke them. Usage is counted per key, model and day. [Security](docs/SECURITY.md), [accounts](docs/ACCOUNTS.md).

![Settings, Accounts and keys: the API keys, each with what it may do in plain words and when it was last used, and advice for an admin key with no expiry](docs/images/keys.png)

### Hear about trouble

An inbox on the Status tab reports things you would otherwise find too late: a model that keeps crashing, a model drive that went away, a nearly full disk, a key about to lapse, a failed download or backup. Each is raised once, with what to do. The same list is at `GET /api/notices` and `sfctl notices`, and can be sent to one webhook.

![The notices inbox on the Status tab with two notices: a download that stopped and a drive low on space, each with what to do](docs/images/notices.png)

### Try a model in the panel

Test chat streams a reply from a model, shows time to first token and tokens per second, and copies the request as `curl`.

![The Test chat tab with a short question, the reply, and timing figures under it](docs/images/test-chat.png)

### Find any setting

Settings is one page of sections named after what you want to do, with a search over every setting: by its label, its config key or its old name. A switch saves when you change it; typed values wait in one bar with Discard and Save. [The panel](docs/panel.md).

![Settings, Graphics cards: a list of sections with a search field on the left, and the cards and placement settings on the right](docs/images/settings.png)

The panel also works on a narrow screen. Reaching it from a phone means putting it on your network, so read [Security](#security) first.

<img src="docs/images/phone-status.png" width="300" alt="The Status tab at phone width: server health, the address for your programs, and the notices">

### Also

- `sfctl`, a remote control that installs on a machine without CUDA, and 47 MCP tools so an AI agent can load, pin, download, lease and recover: [command line and MCP tools](docs/SFCTL-AND-MCP.md)
- OpenAI, Anthropic Messages, LM Studio native and `llama-server` routes: [API](docs/API.md)
- Several copies of one model under separate leases: [multi-instance](docs/MULTI-INSTANCE.md)
- A watchdog that can restart a wedged server: [runbook](docs/RUNBOOK.md)
- Verify model files, add your own tags and notes, see disk use
- Back up and restore settings (`studioforge backup`); secrets are never in the zip
- A benchmarking harness: [benchmarking](docs/BENCHMARKING.md)

## Quick start

You need an NVIDIA driver (580 series or newer on Windows), [`uv`](https://docs.astral.sh/uv/) and `git`.

Before you start, stop anything that uses port `1234`, `8080` or `1235`: LM Studio, or another StudioForge. On Windows a second server can start next to one that already listens on the network and take over its local traffic, without an error.

Windows (PowerShell):

```powershell
git clone https://github.com/LaserLloyd/StudioForge.git
cd StudioForge
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
.venv\Scripts\studioforge.exe serve --open
```

Linux:

```bash
git clone https://github.com/LaserLloyd/StudioForge.git
cd StudioForge
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/studioforge serve --open
```

The first start installs a llama.cpp engine. On Windows it downloads a prebuilt one (several hundred MB). On Linux it builds from source, so you also need `cmake`, a compiler and a CUDA toolkit that matches your driver.

The panel opens at <http://127.0.0.1:8080>.

**Set a model folder.** If StudioForge finds an LM Studio library it uses it. Otherwise no folder is set, and a download is refused until you set one: press **Open the setup guide** on the Status tab and choose the model library folder.

Then, in a second terminal in the same folder, get a model and ask it something. Windows:

```powershell
.venv\Scripts\studioforge.exe get unsloth/Qwen3-8B-GGUF
.venv\Scripts\studioforge.exe ls

$body = @{ model = "<id from the ls output>"; messages = @(@{ role = "user"; content = "hello" }) } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:1234/v1/chat/completions -Method Post -ContentType "application/json" -Body $body
```

Linux:

```bash
.venv/bin/studioforge get unsloth/Qwen3-8B-GGUF
.venv/bin/studioforge ls

curl http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "<id from the ls output>", "messages": [{"role": "user", "content": "hello"}]}'
```

The model loads on the first request and then replies. Any OpenAI client works the same way with the base URL `http://127.0.0.1:1234/v1`.

Docker, service installs and the Windows double-click launchers (tray icon, start at sign-in) are in [`docs/INSTALL.md`](docs/INSTALL.md).

## Requirements

- One or more NVIDIA GPUs. ROCm and Vulkan builds start but have not been run on AMD or Intel cards ([`docs/ENGINES.md`](docs/ENGINES.md)).
- Windows or Linux. macOS is not a supported platform.
- Python 3.12 or newer (`uv` can fetch it).
- Disk space for GGUF models.

## Configuration and keys

Everything StudioForge writes is in one data directory: `SF_DATA_DIR` if set, else `data` inside a checkout, else your platform's application-data folder. `studioforge config --path` prints the location of `config.yaml`. Settings are also in the panel under **Advanced**. See [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md), [`config.example.yaml`](config.example.yaml) and [`docs/CLI.md`](docs/CLI.md).

**API keys** (what your programs use to reach the server):

- Manage them under **Settings > Accounts and keys**, with `studioforge keys` on the server, or with `sfctl keys` from another machine.
- A new key is shown once. Only its hash is stored.
- Creating the first key turns sign-in on. From then on every client needs a key, and the panel asks you to sign in with an owner account or an admin key. So make the account first.

```powershell
.venv\Scripts\studioforge.exe users add owner
.venv\Scripts\studioforge.exe keys create --name my-agent --scope inference
```

**Secrets the server holds** (the Hugging Face token and the like):

- They are listed on the same page under **Secrets this server holds**, with where each one is kept and buttons to set, replace, test and remove. Values are never shown.
- On the command line: `studioforge secrets list`, `set`, `test`, `remove`. A value is typed at a prompt or read from standard input, never passed as an argument.
- The Hugging Face token is in `config.yaml`, readable by your account only, or in the OS keyring if you install the `keyring` extra. The machine's own admin key is the file `cli.key` in the data directory. A GitHub token is read from the `GITHUB_TOKEN` environment variable.

## How it fits with other tools

- Any client that speaks the OpenAI, Anthropic or LM Studio API can use it. [Connecting clients](docs/CONNECT.md), [moving from LM Studio](docs/MIGRATION.md).
- [SpeechForge](https://github.com/LaserLloyd/SpeechForge), a GPU speech server, takes a lease before it uses a card. An image-generation front end or a video pipeline can do the same through the [tenant protocol](docs/TENANTS.md).
- [DisPatch](https://github.com/LaserLloyd/DisPatch_Chat) is a self-hosted chat app that works with it.
- An agent can manage the server through `sfctl mcp`. For OpenClaw: [setup](docs/OPENCLAW-SETUP.md), [reference](docs/OPENCLAW.md), [whole rig](docs/OPENCLAW-RIG.md), [long context](docs/OPENCLAW-LONG-CONTEXT.md).
- The panel theme is [ThemeForge](https://github.com/LaserLloyd/ThemeForge).

## API

| Base URL | Routes |
| --- | --- |
| `http://127.0.0.1:1234/v1` | OpenAI-compatible |
| `http://127.0.0.1:1234` | Anthropic Messages (`/v1/messages`), `llama-server` routes, `/health`, `/mcp` |
| `http://127.0.0.1:1234/api/v1` | LM Studio native |
| `http://127.0.0.1:1234/api` | StudioForge's own management API |

Ask where a model would go, without loading it:

```bash
curl -X POST "http://127.0.0.1:1234/models/load?dryRun=true" \
  -H "Content-Type: application/json" \
  -d '{"model": "<id from the ls output>"}'
```

Once keys exist, add `-H "Authorization: Bearer <key>"`. The full contract, including what is only partly supported, is in [`docs/API.md`](docs/API.md).

## Troubleshooting

| What you see | What to do |
| --- | --- |
| The server does not start because a port is taken | Quit LM Studio (it uses `1234`), or change `server.port`. The panel uses `8080` and the watchdog `1235`. |
| On Windows, programs reach the wrong server | Two servers share a port, one bound to `127.0.0.1` and one to `0.0.0.0`. Stop one of them. |
| "no model directory configured" when downloading | Set the model folder in the setup guide, or `models.dir` in `config.yaml`. |
| A load is refused with `insufficient_vram` | The message gives the numbers and suggestions. Try a smaller quant or context, or unload another model. |
| The panel suddenly asks you to sign in | A key was created, which turns sign-in on. Sign in with your owner account, or paste an admin key with the username left empty. With neither, run `studioforge users add <name>`. |
| The server refuses to start after you bind it to the network | It needs a credential first: `studioforge setup`, or `studioforge keys create --name admin --scope admin`. |
| Forgotten panel password | `studioforge users passwd`, or the `RESET_LOGIN` file: [`docs/ACCOUNTS.md`](docs/ACCOUNTS.md). |
| A model keeps failing | Read the notice on Status, then the model's log under **Settings > Notices and logs**. |
| Anything else | `studioforge doctor` checks ports, GPU, engine, disk, permissions and auth. `studioforge support-bundle` writes a redacted zip for a bug report. |

More in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Security

- The gateway, the panel and the watchdog bind `127.0.0.1` until you change it. To use the server from another machine, run `studioforge setup` and give each client its own key.
- It refuses to listen on the network without an owner account or an admin key.
- Traffic is plain HTTP unless you turn TLS on (`server.tls`). Do that, or use a private network you trust, before sending keys between machines.
- Keys are scoped and stored as hashes. Changes by an admin are written to an audit log.
- Outbound requests go to Hugging Face (search and downloads), GitHub (llama.cpp builds and update checks), image URLs that a request names, and any webhook or callback address that you or your programs set.
- A custom engine is a program the server runs. By default you can add one only from the server's own machine.

Details: [`docs/SECURITY.md`](docs/SECURITY.md). To report a vulnerability: [`SECURITY.md`](SECURITY.md).

## Status and limits

- Windows with NVIDIA cards is the tested path. Linux is tested in CI without a GPU and is less used. AMD and Intel are untested on hardware. A server uses one GPU backend at a time.
- GPU-only by design. If you want CPU offload, this is the wrong server.
- The memory estimate before a load is an estimate. It is corrected from what each load really used.
- Speed figures in the model catalog are calculated, not benchmarked.
- The panel's language switch (English, Japanese) covers the menus, not yet the page contents.

The full list is in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## How it compares

As of December 2026, from each product's own documentation.

| | StudioForge | LM Studio | Ollama | llama.cpp `llama-server` | vLLM |
| --- | --- | --- | --- | --- | --- |
| How you use it | Web panel, `sfctl` command line, MCP tools | Desktop app with a chat window; `llmster` is a headless version | Command line and REST API | Command-line server with a built-in chat page and REST API | `vllm serve` command, or as a library |
| OpenAI-compatible API | Yes (also Anthropic Messages and LM Studio native) | Yes | Yes | Yes (also Anthropic Messages) | Yes (also Anthropic Messages and gRPC) |
| Platforms | Windows, Linux (NVIDIA verified) | macOS, Windows, Linux | macOS, Windows, Linux | Linux, macOS, Windows, Docker images | Listed by hardware: NVIDIA, AMD, Intel, Apple Silicon |
| Several GPUs | Plans cards, context and KV type, and shows the fit before loading | Switches for which GPUs to use and an allocation order | Loads on one GPU if the model fits, otherwise spreads it across all | Options for which devices to use and how to split the model; `--fit` adjusts unset options to device memory | Tensor, pipeline and other kinds of parallelism, from one GPU to a multi-node cluster |
| Sharing the GPUs with other programs | Leases and priority tiers | Not documented | Not documented | Not in its server README | Not found in the pages we read |
| Source | Open, MIT-0 | The app has its own terms; its command line and SDKs are MIT | Open, MIT | Open, MIT | Open, Apache-2.0 |

LM Studio is the better pick if you want a desktop app to browse models and chat, or you run an Apple Silicon Mac (it runs MLX models there). Ollama is the better pick for a simple command-line tool on macOS, Windows or Linux. llama.cpp's own `llama-server` is the better pick when you want the engine with nothing around it. vLLM is the better pick when serving throughput matters most, from one GPU up to a multi-node cluster. StudioForge is for a PC with several GPUs where more than one program needs them at once. Longer notes are in [`docs/COMPARISON.md`](docs/COMPARISON.md).

Four more sit close by, described here from each project's own README.

| | What it is | Pick it when | Licence |
| --- | --- | --- | --- |
| [Jan](https://github.com/janhq/jan) | A desktop app that runs models offline, with a local OpenAI-compatible server | You want a desktop chat app whose source is open | Apache-2.0 |
| [LocalAI](https://github.com/mudler/LocalAI) | Open models for chat, images, speech and video behind one OpenAI-compatible API, with a distributed mode over several machines | You want all of those from one server | MIT |
| [llama-swap](https://github.com/mostlygeek/llama-swap) | One binary and one configuration file that hot-swaps models on demand in front of any OpenAI-compatible server | You already run a model server and only need the swapping | MIT |
| [GPUStack](https://github.com/gpustack/gpustack) | A GPU cluster manager that serves models with vLLM or SGLang across on-premises servers, Kubernetes clusters and cloud providers, on Linux worker nodes | You run a cluster | Apache-2.0 |

## Documentation

| Topic | Where |
| --- | --- |
| Install, ports, data directory, launchers | [`docs/INSTALL.md`](docs/INSTALL.md), [`docs/SETUP.md`](docs/SETUP.md) |
| Configuration | [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md), [`config.example.yaml`](config.example.yaml), [`docs/CLI.md`](docs/CLI.md) |
| How it works: request flow, placement, leases, tiers, tenants | [`docs/HOW-IT-WORKS.md`](docs/HOW-IT-WORKS.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/TENANTS.md`](docs/TENANTS.md), [`docs/MULTI-INSTANCE.md`](docs/MULTI-INSTANCE.md) |
| Security, keys, accounts | [`docs/SECURITY.md`](docs/SECURITY.md), [`SECURITY.md`](SECURITY.md), [`docs/ACCOUNTS.md`](docs/ACCOUNTS.md) |
| API and clients | [`docs/API.md`](docs/API.md), [`docs/CONNECT.md`](docs/CONNECT.md), [`docs/MIGRATION.md`](docs/MIGRATION.md) |
| Panel, `sfctl`, MCP | [`docs/panel.md`](docs/panel.md), [`docs/SFCTL-AND-MCP.md`](docs/SFCTL-AND-MCP.md) |
| Running it with an MCP agent | [`docs/OPENCLAW-SETUP.md`](docs/OPENCLAW-SETUP.md), [`docs/OPENCLAW.md`](docs/OPENCLAW.md), [`docs/OPENCLAW-RIG.md`](docs/OPENCLAW-RIG.md), [`docs/OPENCLAW-LONG-CONTEXT.md`](docs/OPENCLAW-LONG-CONTEXT.md) |
| Engines, catalog, benchmarking | [`docs/ENGINES.md`](docs/ENGINES.md), [`docs/ENGINE-FEATURES.md`](docs/ENGINE-FEATURES.md), [`docs/CATALOG.md`](docs/CATALOG.md), [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) |
| Operations and limits | [`docs/RUNBOOK.md`](docs/RUNBOOK.md), [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md), [`docs/COMPARISON.md`](docs/COMPARISON.md) |
| Development | [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`docs/RELEASING.md`](docs/RELEASING.md), [`DECISIONS.md`](DECISIONS.md) |
| What changed | [`docs/WHATS-NEW.md`](docs/WHATS-NEW.md), [`CHANGELOG.md`](CHANGELOG.md) |

There is also [a write-up](https://www.laserlloyd.com/projects/studioforge-gpu-only-llm-server/) on LaserLloyd.com.

## Contributing

[`CONTRIBUTING.md`](CONTRIBUTING.md) has the setup and the checks. Run `pytest tests/unit`, never a bare `pytest`: the contract tests load real models onto real GPUs.

<!-- themeforge:start -->
## Interface

The look, the controls and some of the scripts come from [CoreForge](https://github.com/LaserLloyd/CoreForge) and are committed here, so nothing has to be downloaded. How the interface works and how to change it: [docs/UI.md](docs/UI.md).
<!-- themeforge:end -->

## License and contact

**MIT-0** (MIT No Attribution), copyright 2026 Laser Lloyd. See [`LICENSE`](LICENSE). Some dependencies are copyleft, all installed unmodified by pip: `pystray` (LGPL-3.0, the Windows tray icon) and the MPL-2.0 packages `certifi`, `orjson`, `tqdm`, `bidict` and, in development only, `pathspec`. The diagrams embed two fonts under the SIL Open Font License. Details: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Built and maintained by Laser Lloyd, [LaserLloyd.com](https://laserlloyd.com). [Open an issue](https://github.com/LaserLloyd/StudioForge/issues), email [Lloyd@LaserLloyd.com](mailto:Lloyd@LaserLloyd.com) <!-- scrub-ok: the maintainer's published contact address, deliberate -->, or see [github.com/LaserLloyd](https://github.com/LaserLloyd). Releases: [`CHANGELOG.md`](CHANGELOG.md).

## Recent updates

- **2027-01-02:** On Windows, a client that vanished while it connected could close the API port until the next restart. The server now goes on listening.
- **2027-01-02:** The Status page shows the plan of the graphics cards, agents can read it with `gpu_plan`, and programs that hold a card are told when a disk is almost full.
- **2027-01-01:** `sfctl plan` shows who has which GPU until when and what is booked next. Programs can ask for the kind of card they need instead of a card number, bookings can start later, and with `leases.plan_ahead` on, a program that has to leave a card is told which free one fits it.
- **2026-12-31:** Test chat reads better: replies come in steadily, tables sort, selected text stays selected, and the model's thinking is one quiet line you can open. A View button switches to role-play text and shows or hides the thinking. Reloading the page keeps the conversation.
- **2026-12-24:** The panel's Settings are grouped by what you want to do, with a search box, one save bar and errors shown beside the field they belong to. The look and controls now come from ThemeForge 2.2.0, committed in this repo and checked offline, so nothing is downloaded; switches show a tick or a cross.

Older changes are in the [changelog](CHANGELOG.md).
