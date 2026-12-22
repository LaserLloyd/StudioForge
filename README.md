# StudioForge

A local model server for a PC with one or more NVIDIA GPUs. It runs GGUF models behind an OpenAI-compatible API, works out where each model fits before it loads, and lets several programs share the GPUs without pushing each other out.

[![CI](https://github.com/LaserLloyd/StudioForge/actions/workflows/ci.yml/badge.svg)](https://github.com/LaserLloyd/StudioForge/actions/workflows/ci.yml)
[![License: MIT-0](https://img.shields.io/badge/License-MIT--0-green.svg)](LICENSE)

**Status:** v2.4.0. Windows is the reference platform and runs it daily. Linux is supported and tested in CI, but less used. NVIDIA (CUDA) is verified on real hardware; ROCm and Vulkan builds boot but have not been run on AMD or Intel cards ([`docs/ENGINES.md`](docs/ENGINES.md)). Changes in `2.4.0` are listed in [`docs/WHATS-NEW.md`](docs/WHATS-NEW.md) and [`CHANGELOG.md`](CHANGELOG.md); release tags look like `v2.4.0`. To check what a server runs, `curl -s <host>/api/version`.

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/readme/panel-status.png" alt="StudioForge Status tab: health, four GPU cards with VRAM bars, and two loaded models with busy or idle state and tokens per second"><br><sub><b>Status.</b> Health, every GPU and what is on it, and the loaded models.</sub></td>
    <td width="50%"><img src="docs/screenshots/readme/panel-model-drawer.png" alt="StudioForge Models tab with a model's details drawer open: recommended GPUs, context and KV type are pre-filled and a VRAM bar per GPU is drawn before the Load button"><br><sub><b>Models.</b> The planner's recommended load is pre-filled and the fit is drawn per GPU before you press Load.</sub></td>
  </tr>
</table>

## Why StudioForge

- You can see whether a model fits, and on which cards, before you press Load. A model that does not fit is refused with the numbers and a fix, never quietly run on the CPU.
- A chat app, a coding agent, an image server and a speech server can use one machine at the same time. Each program that needs a card takes a lease, and nobody's card is taken away.
- Your existing clients keep working: it listens on LM Studio's port (`1234`), so switching over is a change of host.
- It is private. There is no telemetry; the only outbound requests are the ones you ask for (Hugging Face for search and downloads, GitHub for llama.cpp builds).

## Features

**Fit planning across GPUs.** Before a load, the planner picks the cards, the context size, the KV cache type and the number of parallel slots, and draws the fit per GPU in the panel (`studioforge load`, `sfctl models plan <model>`, or `POST /models/load?dryRun=true`). Naming a model in a request loads it on demand, and idle models unload on a timer. [How placement works](docs/HOW-IT-WORKS.md#loading-and-placement).

**Sharing the GPUs.** Other GPU programs take a lease on whole cards before they allocate, and StudioForge plans around it. Priority tiers (a person chatting, an agent, background work) decide who may evict whom, and only idle models are ever evicted. [Leases](docs/HOW-IT-WORKS.md#gpu-leases), [tiers](docs/HOW-IT-WORKS.md#priority-tiers), [the tenant protocol](docs/TENANTS.md).

**A panel, a command line and agent tools.** The web panel shows health, every GPU and the loaded models, and has a test chat. `sfctl` is a remote control that installs on any machine without CUDA. 43 MCP tools let an AI agent load, pin, download, lease and recover. [Panel](docs/panel.md), [command line and MCP tools](docs/SFCTL-AND-MCP.md).

**Additionally:**

- Scoped API keys (`read`, `inference`, `admin`), an owner login and an audit log: [Security](docs/SECURITY.md)
- OpenAI, Anthropic Messages, LM Studio native and `llama-server` routes: [API](docs/API.md)
- Several copies of one model under separate leases: [Multi-instance](docs/MULTI-INSTANCE.md)
- Resumable downloads that pick the quant that fits your cards, and a model catalog: [Catalog](docs/CATALOG.md)
- A watchdog that can restart a wedged gateway: [Runbook](docs/RUNBOOK.md)
- llama.cpp engine builds installed and smoke-tested for you, several side by side, with a fork or your own build for the one model that needs it: [Engines](docs/ENGINES.md)
- Usage per key, and backup and restore of settings: [API](docs/API.md)
- A benchmarking harness: [Benchmarking](docs/BENCHMARKING.md)

## Quick start

You need an NVIDIA driver (580 series or newer on Windows), [`uv`](https://docs.astral.sh/uv/) and `git`. On Linux the pinned llama.cpp engine is built from source on the first start, so you also need `cmake`, a compiler and a CUDA toolkit that matches your driver.

```bash
git clone https://github.com/LaserLloyd/StudioForge.git
cd StudioForge
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/studioforge serve --open
```

The panel opens at <http://127.0.0.1:8080>. In a second terminal, get a model and ask it something:

```bash
.venv/bin/studioforge get unsloth/Qwen3-8B-GGUF
.venv/bin/studioforge ls
curl http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "<id from studioforge ls>", "messages": [{"role": "user", "content": "hello"}]}'
```

You should see the model load on the first request and a reply come back. Any OpenAI client works the same way with base URL `http://127.0.0.1:1234/v1`.

Everything binds `127.0.0.1` until you say otherwise. To use it from another machine, run `studioforge setup` and give each client its own key (`studioforge keys create --name my-agent --scope inference`). Its own secrets (Hugging Face token and the like) are set and tested under Advanced > Accounts & keys or with `studioforge secrets`; they live in `config.yaml` in the data directory (`studioforge config --path`), readable by you only, or in the OS keyring. Locked out? See "Accounts and lockout recovery" in [`docs/ACCOUNTS.md`](docs/ACCOUNTS.md) (the `RESET_LOGIN` file).

Windows, Docker and service installs: [`docs/INSTALL.md`](docs/INSTALL.md). Windows has double-click launchers ([what each does](docs/INSTALL.md#windows-launchers)).

## Requirements

- One or more NVIDIA GPUs and a folder of GGUF models (an existing LM Studio library can be used in place).
- Windows or Linux. macOS is not a supported platform.
- Works with [SpeechForge](https://github.com/LaserLloyd/SpeechForge) (GPU speech server, takes a lease before it uses a card) and [DisPatch](https://github.com/LaserLloyd/DisPatch_Chat) (a self-hosted chat app). The panel theme is [ThemeForge](https://github.com/LaserLloyd/ThemeForge).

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

LM Studio is the better pick if you want a desktop app to browse models and chat, or you run an Apple Silicon Mac (it runs MLX models there). Ollama is the better pick for a simple command-line tool on macOS, Windows or Linux. llama.cpp's own `llama-server` is the better pick when you want the engine with nothing around it: one program with a chat page and the API. vLLM is the better pick when serving throughput matters most, from one GPU up to a multi-node cluster. StudioForge is for a PC with several GPUs where more than one program needs them at once. The longer notes on what was taken from each are in [`docs/COMPARISON.md`](docs/COMPARISON.md).

Four more sit close by, described here from each project's own README.

| | What it is | Pick it when | Licence |
| --- | --- | --- | --- |
| [Jan](https://github.com/janhq/jan) | A desktop app that runs models offline, with a local OpenAI-compatible server | You want a desktop chat app whose source is open | Apache-2.0 |
| [LocalAI](https://github.com/mudler/LocalAI) | Open models for chat, images, speech and video behind one OpenAI-compatible API, with a distributed mode over several machines | You want all of those from one server | MIT |
| [llama-swap](https://github.com/mostlygeek/llama-swap) | One binary and one configuration file that hot-swaps models on demand in front of any OpenAI-compatible server | You already run a model server and only need the swapping | MIT |
| [GPUStack](https://github.com/gpustack/gpustack) | A GPU cluster manager that serves models with vLLM or SGLang across on-premises servers, Kubernetes clusters and cloud providers, on Linux worker nodes | You run a cluster | Apache-2.0 |

## License and contact

**MIT-0** (MIT No Attribution), copyright 2026 Laser Lloyd. See [`LICENSE`](LICENSE). Some dependencies are copyleft, all installed unmodified by pip: `pystray` (LGPL-3.0, the Windows tray icon) and the MPL-2.0 packages `certifi`, `orjson`, `tqdm`, `bidict` and, in development only, `pathspec`. The diagrams embed two fonts under the SIL Open Font License. Details: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Built and maintained by Laser Lloyd, [LaserLloyd.com](https://laserlloyd.com). [Open an issue](https://github.com/LaserLloyd/StudioForge/issues), email [Lloyd@LaserLloyd.com](mailto:Lloyd@LaserLloyd.com) <!-- scrub-ok: the maintainer's published contact address, deliberate -->, or see [github.com/LaserLloyd](https://github.com/LaserLloyd). Releases: [`CHANGELOG.md`](CHANGELOG.md).
