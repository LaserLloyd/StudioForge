# Architectural decisions

Running log of decisions made while building StudioForge, with the reasoning that produced them.
Newest sections appended as the build progresses.

---

## D1. Inference is llama.cpp's `llama-server`, one child process per loaded model

**Decision:** never implement inference. Each loaded model is a supervised `llama-server` child on
an internal port (`18100–18200`); the gateway reverse-proxies to it.

**Why:** llama.cpp already implements OpenAI-compatible chat completions, SSE streaming, tool
calling, `json_schema` grammars, multimodal projectors, LoRA hot-scaling, and speculative
decoding. Reimplementing any of that would be strictly worse. One process per model (rather than
one process hosting many) gives per-model crash isolation, per-model engine version pinning, and
`SIGKILL` as a guaranteed VRAM-reclaim path — all three are hard requirements here.

---

## D2. Engine pinned to llama.cpp `b10425`, verified against the real binary

**Decision:** pin `b10425` and download the official `llama-b10425-bin-win-cuda-13.3-x64` build
(Linux: the matching `ubuntu-cuda` asset). Update path documented in [D3](#d3-engines-are-versioned-artifacts-under-enginestag-never-whatever-is-on-path).

**Why:** the box has 2×RTX 5090 (Blackwell, sm_120) + 2×RTX 3090 (Ampere, sm_86). The prebuilt
CUDA 13.3 binary was verified to enumerate all four devices:

```
CUDA0: NVIDIA GeForce RTX 5090 (32606 MiB, 30991 MiB free)
CUDA1: NVIDIA GeForce RTX 5090 (32606 MiB, 30991 MiB free)
CUDA2: NVIDIA GeForce RTX 3090 (24575 MiB, 23332 MiB free)
CUDA3: NVIDIA GeForce RTX 3090 (24575 MiB, 23332 MiB free)
```

so sm_120 is covered by the official binary and the source-build fallback is genuinely a
*fallback*, not the primary path. It is still implemented, because a future arch (or a driver too
old for the newest CUDA build) will need it.

**Critical finding — flag names must be read from the binary, not from memory.** `b10425` renamed
the entire speculative-decoding surface:

| Old spelling | `b10425` | Status |
| --- | --- | --- |
| `--draft` / `--draft-n` / `--draft-max` | `--spec-draft-n-max` | **removed** — accepted then ignored |
| `--draft-min` / `--draft-n-min` | `--spec-draft-n-min` | **removed** — accepted then ignored |
| `--cache-type-k-draft` | `--spec-draft-type-k` | still a live alias |
| `--n-gpu-layers-draft` | `--spec-draft-ngl` | still a live alias |
| `--model-draft` / `-md` | `--spec-draft-model` | still a live alias |
| *(n/a)* | `--spec-type {none,draft-simple,draft-eagle3,ngram-*,...}` | **required** to enable drafting at all |

Only the `--draft*` spellings are genuinely gone; the rest are current aliases, so the flag
validator deliberately accepts them — rejecting a live alias would be a false positive.

Passing the old names does not fail loudly; `llama-server` prints "the argument has been removed"
and continues, which would look like speculative decoding silently doing nothing. Two consequences
for the design:

1. The expert-tier "extra flags" box is validated against the **pinned engine's own `--help`
   output** at save time, so an unknown or removed flag is a save-time error rather than a mystery
   at load time.
2. `--flash-attn` now takes a value (`on|off|auto`, default `auto`), and `--jinja` is enabled by
   default. Both are modelled as tri-state/explicit rather than bare booleans.

---

## D3. Engines are versioned artifacts under `engines/<tag>/`, never "whatever is on PATH"

**Decision:** each engine build lives in `<data_dir>/engines/<tag>/`, is smoke-tested before being
marked active, and keeps `engine.keep_versions` previous versions. There is a global default tag
plus an optional **per-model pin**.

**Why:** new llama.cpp releases periodically break older GGUFs or rename flags (see D2 —
`b10425` did exactly this). Without a per-model pin, one engine update can break one model and the
only recovery is downgrading globally. Updating the engine deliberately does **not** touch running
instances; new loads pick up the new engine and the GUI offers an explicit "reload on new engine".

**Update procedure:** bump `engine.pinned_tag` in `config.yaml` (or use the Server tab / `sfctl
update engine`), which fetches, extracts, smoke-tests, and activates. Rollback = set the tag back;
the previous directory is still there.

---

## D4. `--ctx-size` is the **total** KV budget across slots, not per-slot

**Decision:** the planner treats `ctx_size` as the per-slot context the user asked for and
launches `llama-server` with `--ctx-size (ctx_size * parallel)`, sizing the KV estimate off that
total. `models.default_parallel` is **1**.

**Why:** verified against the running binary. A load with `--ctx-size 4096` and no `--parallel`
reported `total_slots: 4` and `n_ctx: 4096` in `/props` — i.e. llama.cpp divides the context among
slots, giving 1024 tokens each. Two bugs follow if this is modelled wrong: a planner that
multiplies KV by slots over-estimates by 4× and rejects loads that fit, and a user who asks for
"8192 context" silently gets 2048 per conversation. Defaulting `parallel` to 1 means the number the
user typed is the context they get; raising it is an explicit advanced choice that visibly raises
the VRAM estimate.

---

## D5. Errors are OpenAI-shaped, with diagnostics in an additive namespace

**Decision:** every API error renders as `{"error": {"message", "type", "code", "param"}}`. Extra
diagnostics (planner numbers, suggestions, `llama-server` stderr tail) go under
`error.studioforge`.

**Why:** the `openai` client parses that envelope to build its exception hierarchy, so the four
keys must stay exactly where it looks for them; anything extra is ignored by the client but
available to our own GUI/CLI. A failed load therefore returns a clear `502` whose message contains
the stderr tail — never a hang.

Status code choices: `404` unknown model, `400` bad request (including "image sent to a non-vision
model"), `502` load failure / upstream death, `503` model busy or evict-refused, **`507`
insufficient VRAM** (closest standard code to "no room", and distinguishable from a transient
`503`).

---

## D6. Secret redaction is a log processor, not a call-site discipline

**Decision:** the API key and HF token are registered as secret *values* at config load; a
structlog processor scrubs them from every event, including inside strings and nested dicts.

**Why:** config objects and `llama-server` launch command lines get logged wholesale in several
places. A missed call site is a leaked token; a missed processor is impossible.

---

## D7. Data directory lives outside the code tree

**Decision:** `config.yaml`, `registry.sqlite3`, `engines/`, `logs/`, `downloads/` all live in
`<data_dir>` (`%LOCALAPPDATA%\studioforge` on Windows, `~/.local/share/studioforge` on Linux),
overridable via `SF_DATA_DIR`.

**Why:** app self-update installs into `releases/vX.Y.Z/` and flips a `current` symlink. Anything
inside the release directory is destroyed by an update. Config and registry must survive it, so
they are never under the code tree.

---

## D8. Gateway defaults to port 1234

**Decision:** the OpenAI-compatible API listens on `1234` by default; the GUI is a separate port
(`8080`), the watchdog another (`1235`).

**Why:** `1234` is LM Studio's default, so migrating OpenClaw is a *host* change rather than a
host-and-port change — which is the stated acceptance criterion ("works by only changing its base
URL"). Config validation rejects collisions between these three ports and the child port range,
because that class of mistake otherwise surfaces as a confusing bind error at startup.

---

## D9. FP4 quants *prefer* Blackwell; the 3090s are never excluded

**Question raised:** should NVFP4 models be restricted to the Blackwell cards, possibly via a
separate backend?

**Measured answer — no restriction is warranted.** NVFP4 loads and generates correctly on an RTX
3090 (sm_86): verified by loading the real 17.99 GiB `gemma-4-Ortenzya-...-NVFP4.gguf` on `CUDA2`,
healthy in 12s, coherent output. llama.cpp's CUDA backend handles the format on Ampere; it is not
a Blackwell-only file format, and no separate backend is needed.

It is, however, worth *steering*. `llama-bench` (b10425, gemma-4-31B, `-p 512 -n 128 -r 2`):

| Quant | pp512 sm_120 (5090) | pp512 sm_86 (3090) | Blackwell speedup |
| --- | --- | --- | --- |
| **NVFP4** | **5991.6 tok/s** | 987.4 tok/s | **6.07x** |
| Q4_0 | 4108.8 tok/s | 1367.2 tok/s | 3.01x |

| Quant | tg128 sm_120 | tg128 sm_86 |
| --- | --- | --- |
| NVFP4 | 68.8 tok/s | 35.1 tok/s |
| Q4_0 | 74.3 tok/s | 40.3 tok/s |

Two things fall out. NVFP4 gets roughly **double** the relative Blackwell benefit that a plain Q4_0
does (6.07x vs 3.01x), which is native FP4 tensor-core acceleration showing up. And on Ampere,
NVFP4 is **~28% slower than Q4_0** at prompt processing (987 vs 1367) — so an FP4 file on a 3090 is
a worse trade than an ordinary Q4 would have been. Token generation is bandwidth-bound and tracks
file size instead (NVFP4 is the larger file here), so the FP4 win is a prefill win, not a
generation win.

**Decision:** `planner.quant_affinity` maps a quant family to a minimum compute capability plus a
mode. Defaults ship as `NVFP4: {min_compute_capability: "12.0", mode: prefer}` and the same for
`MXFP4`.

* `prefer` (default) — capable GPUs are tried first; if none has room the model still loads on the
  3090s, with a note on the plan explaining the expected slowdown. **The 3090s are fully usable for
  every model, FP4 included.**
* `require` — only capable GPUs are offered, and a rejection explains which knob to change.

A per-model `device_override` outranks affinity entirely: an explicit choice is the user's.

This lives in the planner rather than the engine because it is a *placement* question. A separate
backend would only be justified if the format did not run at all on Ampere, and it does.

---

## D10. `json_object` is upgraded to a grammar-backed schema

**Decision:** a request with `response_format: {"type": "json_object"}` is rewritten to
`{"type": "json_schema", "json_schema": {"name": "json_object", "schema": {"type": "object"}}}`
before it reaches llama-server.

**Why:** llama.cpp only compiles a grammar for `json_schema`; it treats `json_object` as a hint.
The contract test caught the consequence — `Qwen2.5-0.5B` answered with a markdown-fenced
```` ```json ```` block, which `json.loads` rejects. OpenAI's contract is that `json_object`
*guarantees* parseable JSON, and clients rely on that, so the gateway closes the gap rather than
passing an unenforced hint through. Callers see the OpenAI-standard field on the wire either way.

---

## D11. `--fit off` on every launch: the engine must not re-plan around us

**Decision:** every `llama-server` launch passes `--fit off`, and `--fit` / `--fit-target` /
`--fit-ctx` / `--n-gpu-layers` are all manager-owned flags that the expert "extra flags" box
refuses.

**Why:** the pinned build ships `-fit, --fit [on|off]` — *"whether to adjust unset arguments to
fit in device memory"* — **defaulting to on**, and the same upstream change makes unset arguments,
`--n-gpu-layers` among them, subject to that fitting. It is not a `b10425` invention: it landed in
[llama.cpp PR #16653](https://github.com/ggml-org/llama.cpp/pull/16653) ("automatically set
parameters not set by the user in such a way that maximizes GPU utilization"), merged 2025-12-15;
`b10425` is simply the build this project pinned and measured against. Because StudioForge always
pins `--n-gpu-layers 999` and an explicit `--ctx-size`, there is nothing left for `--fit` to adjust
today. But the combination `-ngl auto` + `--fit on` is precisely a silent
partial-offload path, and this project's central promise is that a model either runs fully in VRAM
or is rejected with numbers. Leaving an engine-side autofit enabled would mean a future flag change,
or one stray entry in the extra-flags box, could quietly turn a rejection into a degraded load.

Turning it off also keeps the planner authoritative: predicted-vs-actual VRAM logging is only
meaningful if the engine did not silently change context or offload behind our back. A genuine
over-commit now fails loudly, which is the correct outcome — the planner should have caught it, and
if it did not, we want to see that in the calibration data rather than hide it.

Verified accepted by the real binary (`--fit off` + `-ngl 999` + `--ctx-size 2048` loads healthy,
`/props` reports `n_ctx: 2048`).

---

## D12. `--reasoning-format none` by default: thinking models must not return empty replies

**Decision:** every launch passes `--reasoning-format none` unless overridden per model
(`models.default_reasoning_format`, plus per-model `reasoning_format` / `reasoning` /
`reasoning_budget` in the advanced settings tier).

**Why — measured, not assumed.** llama.cpp defaults `--reasoning-format` to `auto`, which for a
reasoning model puts the thoughts in `message.reasoning_content` and leaves `message.content`
**empty**. Verified against the real `DeepSeek-R1-0528-Qwen3-8B-Q4_K_M` on b10425, same prompt,
same everything except the flag:

| `--reasoning-format` | `content` length | `reasoning_content` length | client sees |
| --- | --- | --- | --- |
| *(default `auto`)* | **0** | 316 | **an empty reply** |
| `none` | 323 | 0 | the text |

`message.reasoning_content` is not part of the OpenAI chat-completions schema, so a standard
client — OpenClaw included — reads `choices[0].message.content`, finds `""`, and concludes the
model said nothing. On a reasoning model with a modest `max_tokens` that is the *normal* case, not
an edge case, because the budget is spent thinking.

`none` also keeps streaming honest: thoughts arrive as ordinary content deltas, so the SSE stream
still passes through byte-for-byte (D1) instead of needing the gateway to rewrite chunks.

Clients that *want* structured reasoning can opt back in per model by setting `reasoning_format`
to `deepseek`. The default favours "never silently returns nothing", which is the behaviour the
compatibility requirement actually depends on.

---

## D13. Virtual-model presets are applied per request, never per launch

**Decision:** a virtual model may carry a *preset* — a system prompt plus sampler defaults
(`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `max_tokens`). The gateway applies the
preset to each request payload; none of it ever reaches the `llama-server` argv. A virtual model
whose settings are otherwise default therefore **shares its base model's instance** — the manager
routes its requests to the base's child. Any launch-time delta (an adapter set, a `ctx_size` /
`kv_cache_type` override, anything in `ModelSettings`) still costs a dedicated instance, because it
changes the child's command line.

**Why per-request rather than per-launch:** `llama-server` *does* accept `--temp`/`--top-p`/... as
launch flags, and per-model settings already use them. But baking a preset into the launch would
make every persona a separate multi-GiB load — ten personas over one 30B base would need ten
children — which is exactly backwards for the OpenClaw use case (many named personas, one resident
model). Applied per request, N presets cost zero extra VRAM. Verified against the real engine: two
preset virtual models over `Qwen2.5-0.5B` chat successfully while `/api/status` shows exactly one
resident instance, keyed by the base id.

**Precedence rules, chosen to never surprise a client:**

* The preset's system prompt is **prepended**; a client's own system message is kept after it.
  Silently replacing a client's instructions would make identical requests behave differently
  against base vs. preset in a way the client cannot see or debug.
* Sampler defaults fill only *absent* request fields, with the alias spellings
  (`repetition_penalty`, `max_completion_tokens`) counting as present — an explicit client value
  always wins. Verified on the wire: a preset with `max_tokens: 2` yields
  `usage.completion_tokens == 2` when the request omits the field and `12` when the request says
  `max_tokens: 12`.

**Persistence:** inside the existing `virtual_models.adapters_json` column (a
`{"adapters": [...], "preset": {...}}` object when a preset exists, the legacy plain list
otherwise), so no schema migration and a rollback build still reads its own rows.

## D14 — Context is a ladder, not a constant

**Problem.** OpenClaw ran out of context. Every load without an explicit
`ctx_size` got `models.default_ctx` (8192 on this rig, chosen from the smallest
GPU); only *thinking* models were tried at a larger size, falling straight back
to 8192 if it did not fit. Agent workloads carry long tool transcripts and 8k is
nowhere near enough.

**Decision.** `models.target_ctx` (default 131072) is what every model *aims*
for. The planner walks a halving ladder from the aim down to `models.default_ctx`
and takes the largest rung that fits, clamped to the model's trained window
(`n_ctx_train`) because going past it needs RoPE scaling and silently degrades
quality.

**Invariants kept.**
- An explicit `ctx_size` — per-model or per-request — is honoured exactly. Asking
  for 4096 gives 4096, never a helpful upgrade.
- Every rung above the floor is tried with eviction DISABLED: a roomier window is
  a nicety and must never be the reason someone else's model is unloaded. Only
  the floor may evict, and only if policy allows.
- Therefore aiming high can never turn a load that would have worked into a
  rejection.

**Measured on this rig** (2× 5090 + 2× 3090): the 26B MoE and small models reach
131072; a 31B dense placed on one card steps down to 65536. With other models
resident the ladder steps down further, which is the point.

`models.default_ctx` is now the FLOOR that hardware tuning sets, not the target.

## D15 — KV cache is sized per layer, because half the library is iSWA

**Problem.** The planner sized every layer at full context. Gemma 3/4 use interleaved
sliding-window attention: only every 6th layer holds the full context; the rest keep a
1024-token window and use half the head dimension. The estimate therefore claimed
`gemma-4-31B` needed **480 GiB** of KV at 262144 and capped it at 65536. The server's
own calibration log had been recording the discrepancy for weeks
(`predicted_mb=95615 actual_mb=40037`).

**Decision.** `estimate_kv_bytes_iswa` sums per layer, reading `attention.sliding_window`,
`sliding_window_pattern`, `key_length_swa`/`value_length_swa` and the per-layer
`head_count_kv` array from the GGUF. Non-iSWA models keep the uniform estimate.

**The SWA depth must mirror llama.cpp exactly**, not approximate it:
`GGML_PAD(min(full_ctx, n_swa * n_seq_max + n_ubatch), 256)`. A flat 1.25 multiplier was
wrong in the dangerous direction — 1280 cells against a real 1536 at one slot, and 3.6x
under at four. Over-estimating merely refuses a context that would have fit;
under-estimating is an OOM at load.

**Measured.** `gemma-4-31B-it-QAT` at 262144: predicted vs real 38 GiB across two 5090s,
engine reporting `n_ctx=262144`, 3090s idle. 65536 -> 262144, a 4x unlock, and the whole
Gemma-4 fleet with it.

**Related:** the auto KV ladder is `f16 -> q8_0 -> q4_0` only. `q5_1`/`q5_0`/`q4_1` are
excluded because the prebuilt CUDA engines are not built with `GGML_CUDA_FA_ALL_QUANTS`;
with flash attention on, llama.cpp would silently run attention on the CPU — breaking the
GPU-only promise without failing loudly.

## D16 — Once eviction is decided, re-plan the whole ladder

**Problem.** D14 made context a ladder and gave it one hard invariant: rungs above the
floor are tried with eviction disabled, so a roomier window can never be the reason
someone else's model is unloaded. The implementation drew the wrong conclusion from that.
It walked the ladder without eviction, then allowed eviction **at the floor** — so the
decision to evict and the choice of context were made by the same rung.

Measured, 12:03 on this rig. Available 79,832 MB, reclaimable 19,423 MB from one idle
model. Together that is 99,255 MB, which fits:

| Context / KV | Needs | Verdict |
| --- | --- | --- |
| 262144 / q4_0 | 96,004 MB | fits |
| 65536 / f16 | 95,236 MB | fits |
| **8192 / f16** | **89,860 MB** | **what it actually loaded** |

The model paid the full price of the eviction and got the smallest window on the ladder.
Twenty-six minutes earlier the same code did the mirror image: a 27B landed at 8192 on one
card after 92.7 GB had been freed.

**Decision.** Split the two questions the floor rung was answering at once.

1. **Pass 1** walks the whole ladder — floor included — with eviction disabled. If
   anything fits, it loads and nothing is evicted. D14's invariant is *strengthened* here:
   previously the floor rung could evict during the first walk; now no rung can.
2. Eviction is decided only when pass 1 fails at every rung, i.e. not even the floor fits
   in free VRAM. That is the same trigger as before.
3. **Pass 2** re-walks the same ladder against `available + reclaimable` and takes the
   highest rung that fits. Having already paid for the eviction, taking 8192 when 65536
   costs exactly the same is simply worse.

Logged at INFO as `evicting X frees N MB -> re-planned ctx=... kv=...`.

**Invariants kept.** An explicit `ctx_size` is a one-rung ladder, so both passes honour it
verbatim. Aiming high still cannot turn a load that would have worked into a rejection —
pass 1 is a strict superset of what the old first walk tried. Nothing is evicted that
pass 1 could have avoided.

**Cost.** A failing load walks the ladder twice. The rung rejections are pure arithmetic;
the expensive part — the NVML per-process enumeration behind `vram_holders` — is computed
only for the one refusal that reaches the caller. That is also what fixed the
`load rejected` INFO spam: fifteen lines per ordinary walk, none of them the outcome.
There is now exactly one `load planned` (or one `load rejected`) INFO line per plan,
carrying the rungs tried and the choice made.

## D17 — Parallel slots are estimated, not fixed at 1

**Problem.** D4 established that `--ctx-size` is the total across slots and set
`models.default_parallel: 1`, which was right at the time: it made "the number you typed
is the context you get" true. It also froze concurrency at one conversation for every
model on a 113 GB rig. llama.cpp's own default is `-np -1` (auto), which D4 measured as 4
slots. OpenClaw runs several agents at once, and each queued behind the others.

Nothing in the memory model needed to change — `estimate()` already sizes KV off
`ctx_size * parallel`, `max_ctx_for_budget` already divides by slots, and the iSWA path is
already parallel-aware. What was missing was a *policy* for choosing the number.

**Decision.** `models.default_parallel` accepts `"auto"` (the new code default), and the
planner sizes the slot count per model **and per candidate device set**. Two independent
bounds; the smaller wins:

```
kv_bytes_per_token = n_layer * n_head_kv * (head_dim_k*bpe(kv_k) + head_dim_v*bpe(kv_v))

by_vram  = kv_budget_bytes // (ctx_per_slot * kv_bytes_per_token)

ctx_used = ctx_per_slot * CTX_FILL_FRACTION            # 0.5
by_knee  = active_weight_bytes / (ctx_used * kv_bytes_per_token)
           * (0.5 if MoE else 1.0)                     # MOE_KNEE_DERATE

max_parallel = clamp(min(by_vram, round(by_knee)), 1, MAX_PARALLEL_CAP=8)
```

`by_vram` is capacity: the KV cache is the one term that scales with slots. `by_knee` is
bandwidth: decode reads the active weights once per step whatever the batch size, plus
every busy slot's KV. Once KV traffic matches weight traffic, another slot buys no
throughput and costs VRAM and latency. `active_weight_bytes` is all the weights for a
dense model and `weights * n_expert_used / n_expert` for a MoE; the MoE knee is derated by
half because experts fan out with batch size instead of staying flat. Both the fill
fraction and the derate are deliberate approximations in the safe direction (fewer slots),
not measurements — the real curves want a benchmark this rig has not run.

Worked, on the reference rig:

| Model | KV/token (f16) | Placement | Slots | Bound |
| --- | --- | --- | --- | --- |
| Qwen3.5-122B-A10B (48L, 2 KV heads, head_dim 256) | 96 KiB | 4 GPUs, 32k/q8_0 | 4 | knee |
| Qwen3.8-27B (64L, 8 KV heads, head_dim 128) | 256 KiB | one 5090, 32k/f16 | 1 | vram |
| Qwen3.8-27B | 256 KiB | two 5090s, 32k/f16 | 4 | knee |
| 8B dense (36L, 8 KV heads, head_dim 128) | 144 KiB | one 5090, 32k/f16 | 4 | vram |

**Explicit always wins, verbatim.** A `parallel` from the request, from per-model
settings, or an integer `default_parallel` switches the estimator off entirely and is
never capped — D14's "explicit value is honoured" invariant, extended to concurrency. The
estimator also *starts* at one slot and verifies its own answer by re-estimating at the
chosen count and stepping down until it really fits (the analytic bound assumes a uniform
per-token cost, which an iSWA model does not obey). So auto can never turn a load that one
slot would have allowed into a rejection.

**Placement interacts with concurrency.** The estimator runs inside the per-device-set
planning, so a split can be judged on the slots it buys. `prefer_single_gpu` still holds
except when all three of these are true: the single-GPU placement is starved at exactly
one slot, the split at least doubles it, and every added device is at least as capable as
the chosen one. The 27B row above is that case — 8 GiB of KV per 32k slot means one 5090
serves one conversation. The capability condition matters because a split runs at its
slowest member's pace, so buying slots by dragging a 5090-resident model onto a 3090
trades latency everyone feels for throughput only a batch would notice.

**Launch flags that follow from the slot count** — emitted from the plan, not from stored
settings, so they track whatever was decided:

* `--batch-size 4096` above 4 slots. The default 2048 logical batch is *shared*, so many
  slots ingesting prompts serialise behind it. Only when no explicit `batch_size` is set:
  llama.cpp takes the last occurrence of a flag, so appending would otherwise silently
  overrule the user.
* `--slot-prompt-similarity 0.3` above 1 slot. The 0.10 default scatters an agent's
  near-identical prompts across slots and loses the `--cache-reuse 256` prefix each time.
* `--ubatch-size` stays at its 512 default: that one is a VRAM term the planner models.

**`--kv-unified` is off, and stays off until it is measured.** llama.cpp enables it only
when the slot count is auto, and we always pass an explicit `--parallel`, so it is off in
practice today. Turning it on costs no extra VRAM and lets one request use the whole KV
pool instead of its slice — plausibly better for a mixed agent workload. It is exposed as
a per-model `kv_unified` opt-in and **is not recommended anywhere yet**: the standard in
this document is that a flag's behaviour is verified against a real load before it is
advised, and `-kvu` has not been. Confirm with `/props` and a long single request against
a multi-slot load before changing that.

**Also dropped:** `--defrag-thold` is deprecated in b10425 and is no longer emitted. The
`defrag_thold` setting still loads — stored rows and the GUI settings form both read it —
but is inert. Passing a deprecated flag to make a saved value look honoured is how a
setting quietly stops meaning anything.

**Not changed:** `data/config.yaml` still says `default_parallel: 1`. Flipping a live
service that is serving OpenClaw from one slot to auto is a behaviour change that wants a
deliberate moment and a look at predicted-vs-actual afterwards (`--ctx-checkpoints` is 32
*per slot* and is not modelled). The code default is `"auto"`; changing that one yaml key
is the switch.

## D18 — Calibration measures our own child, and the loop is closed

**Problem.** Two halves of the calibration story were broken, and each hid the other.

`_record_actual_vram` summed **whole-device** `used_bytes` across the plan's devices. On a
box that also runs a desktop, a browser and ComfyUI, that number is mostly other people's
memory. Over 540 recorded rows the median actual/predicted ratio is **2.97** and p90 is
**12.0**, against the 0.81–1.23 this project's own LIMITATIONS.md claimed.

And `suggest_overhead_fraction()` — the function that turns that history into a tuned
factor — was never called from `src/` at all, only from tests. The documentation said the
factor self-tunes. It did not.

Wiring the second half to the first would have been actively harmful: contaminated rows
fed to the calibrator peg `compute_overhead_fraction` at its ceiling and start refusing
loads that fit.

**Decision.** Fix the measurement, mark the fixed rows, and only then close the loop.

* `actual_bytes` is now **our child's own VRAM, attributed per pid** via the existing
  `vram_processes` helper, summed over the plan's devices. When NVML cannot enumerate
  per-process usage (containers, WSL, MIG) the observation is *skipped* rather than
  falling back to the device total — no data beats data that means something else.
* Rows measured this way carry `note = "per_pid"`. That marker is the only thing
  separating them from the contaminated history, so calibration reads nothing else.
* At startup (once, not per load) the manager reads the last 200 observations, keeps the
  clean ones, and applies `suggest_overhead_fraction()` **clamped to [0.03, 0.15]**, with
  a minimum of 5 clean rows and an INFO line naming the old and new values. Below the
  floor the compute term stops covering real graph buffers; above the ceiling it eats
  enough VRAM to refuse loads that fit. A calibration loop with no clamp is a way to make
  the planner slowly wrong with nobody noticing, so the clamp is the point.
* The tuned value lives in memory only; `config.yaml` is never rewritten. A calibration
  that turns out badly is undone by a restart rather than by editing a file. Applying it
  once at startup rather than after every load also keeps the arithmetic stable for the
  lifetime of a process — a planner whose numbers shift under a running server is much
  harder to reason about than one that is wrong in a fixed way.

**Consequence.** `load_observations` rows written before this change are contaminated and
are ignored by the calibrator. See docs/LIMITATIONS.md.

## D19 — VRAM can be reserved for the neighbours

**Decision.** `planner.excluded_devices` (a list of CUDA indices the planner may never
place on) and `planner.reserved_mb` (index → MiB held back, subtracted inside
`usable_bytes()` alongside the headroom). Both default **empty**: reserving hardware is a
policy decision about a specific box, and a shipped default must not make one.

**Why.** This rig runs ComfyUI on the same four GPUs. `headroom_fraction` could not
express "leave CUDA3 alone" — it is a percentage of *every* card, so reserving enough for
a neighbour on one card starved all four. Without a knob, the only lever was
`device_override` on every model, which is a per-model answer to a per-machine question.

**Precedence.** A per-model `device_override` naming an excluded device **wins**, with a
WARNING and a plan note. Exclusion is our placement policy; the user naming a device is
the user deciding, and silently ignoring either half would hide a real contradiction.
`reserved_mb` is different and applies even to a forced placement: it describes memory the
*neighbour* needs, which does not stop being true because someone forced a placement.

Rejections name whichever of the two is holding memory back, so a refusal caused by our
own config says so instead of looking like missing hardware.

**Removed in passing:** `models.max_loaded`. Declared, never read by anything — a config
key that silently does nothing is worse than no key, because it reads as a working cap
while VRAM is the only real limit. An existing `config.yaml` carrying it still loads.

## D20 -- The catalog is a table of loadable rows, and its speed column is calibrated

**Problem.** An agent choosing a model had to answer four questions -- which model, what context,
how many slots, will it fit -- from four different places, and could not answer the fourth at all
without trying. `/v1/models` gave identity, `/profiles` gave a per-hardware-mode fit, D17 gave a
slot count nothing exposed, and speed was not modelled anywhere. Every one of those is a number the
agent must *have* before it calls `load_model`, so it guessed, and a guess that does not fit comes
back as a 507 several seconds later.

**Decision.** `core/catalog.py` builds one table: every model, **sorted by download date descending**
(the newest mtime across its GGUF shards -- a multi-part download finishes on its last file), each
with one row per context tier from `{16k ... 1M}` capped at `n_ctx_train`, plus any pinned
`ctx_size`. Each row carries `fits`, `devices`, `kv_cache_type`, `vram_mb`, `max_parallel` +
`parallel_limited_by`, estimated and measured tokens/second, a `confidence` word, and **`load_args`
-- the exact argument object `load_model` accepts**. An agent that has chosen a row is done
choosing.

Three properties the shape depends on:

* **The planner is the only authority on placement.** A row is one
  `plan_load(ctx_size=tier, allow_evict=False)` call, so exclusions (D19), reservations, quant
  affinity (D9), `device_override` and live free VRAM are respected by construction rather than
  re-implemented. `allow_evict=False` is what makes `fits` mean "loads now without disturbing
  anything".
* **One VRAM snapshot per build.** A catalog built against a live probe would query NVML once per
  model per tier, and an early row could disagree with a late one about the same card -- a table no
  single load matches. The snapshot also caps the cost: the per-process enumeration behind a
  rejection is expensive, and a catalog produces many rejections.
* **`if_gpus_idle` beside every row**, computed against total-minus-headroom. It separates
  "impossible on this hardware" from "possible once you unload something", which is the difference
  between an agent giving up and an agent calling `unload_model`.

`max_parallel` is recomputed here rather than read off `plan.max_parallel`, because the plan only
carries an estimated count when `models.default_parallel` is `"auto"`. This rig runs an explicit
`1`, under which every plan reports one slot and the concurrency column would collapse. "What could
this placement sustain" is well defined whatever the current policy is.

**The speed estimator.** `core/throughput.py`. Decode is bandwidth-bound and a layer split is
sequential, so the per-device times add:

```
t_token         = SUM_dev (active_bytes_dev / BW_dev) + SUM_dev (kv_bytes_dev / BW_dev)
gen_tps         = eff / t_token,    eff = 0.75 - 0.05 * (n_devices - 1)
t_step(N)       = t_weights + N * t_kv
gen_tps_batched = eff * N / t_step(N)          # saturates at D17's knee
prompt_tps      = 0.35 * SUM_dev (FLOPS_dev * share_dev) / (2 * active_params)
```

`active_bytes` is `planner.active_weight_bytes` -- the same definition D17 uses, so the bandwidth
term and the FLOP term cannot disagree about what "active" means.

**The GPU constants are NOMINAL VENDOR FIGURES, NOT MEASUREMENTS.** RTX 5090 `{1792 GB/s, 209
TFLOPS fp16}`, RTX 4090 `{1008, 165}`, RTX 3090 `{936, 71}`. They sit in one table with a
deliberately pessimistic unknown-GPU fallback. They are peak numbers no kernel reaches, and the gap
is not a constant -- it depends on the model's shape, the quantization and the split.

**Measured, against the resident model, and it found a bug worth naming.** The check was run
against the real `mradermacher/Qwen3.5-122B-A10B-heretic-v2.i1-Q5_K_M` on all four GPUs at ctx 8192
/ parallel 1, whose child reports 37.05 tok/s generation and 1149 tok/s prompt over 254,420 tokens.
The first estimate came back at **249 tok/s** -- 6.7x optimistic -- and the cause was not the GPU
table.

Its GGUF says `n_expert=256, n_expert_used=8`. `planner.active_weight_bytes` applies that 3.1%
routed share to the **whole file**, including attention and the output embedding, which are not
routed. So it charged 2.7 GB of active weights for a model whose own name says ~10B parameters are
active out of 122B:

| Active weights per token | Bytes | Estimate |
| --- | --- | --- |
| flat routed share (`planner.active_weight_bytes`) | 2.7 GB | 249 tok/s |
| dense trunk + routed experts (`throughput.active_params`) | 7.0 GB | 143 tok/s |
| what the model's name implies (~A10B) | ~7.2 GB | ~100 tok/s |
| **measured** | | **37.0 tok/s** |

**So the speed path does not reuse `planner.active_weight_bytes`.** It derives the dense trunk from
metadata the GGUF already carries -- `n_layer * n_embd * (n_head*head_k + n_head_kv*head_k +
n_head_kv*head_v + n_head*head_v)` for attention, plus `n_vocab * n_embd` for the output projection
-- charges that in full, and applies the routed share only to the remainder. The input embedding is
deliberately excluded: it is a row lookup, not a matmul, so it costs one row of bandwidth per token.

The planner's version is not wrong *for the planner*. It feeds D17's knee, where under-counting
active weights means proposing **fewer** slots, which cannot cause an OOM. In a speed estimate the
same under-count means advertising a model as 2.6x faster than it is, which is the unsafe direction.
Two callers, two correct answers; the difference is now documented at both call sites.

**What remains is real, and calibration owns it.** After the trunk fix:

| | Measured (`/metrics`) | Estimate | Ratio |
| --- | --- | --- | --- |
| Generation | **37.05 tok/s** | 143.5 tok/s | 0.26 |
| Prompt | **1149 tok/s** | 3752 tok/s | 0.31 |

Still ~4x optimistic, and that part *is* the nominal numbers: peak memory bandwidth is not reached
by a batch-1 MoE decode that gathers eight scattered expert tensors per layer, and a four-way
mixed-generation layer split pays PCIe synchronisation on every token. No constant is being invented
to paper over it -- the ratio is one data point on one model, and inventing a general derate from it
is exactly the mistake this document exists to prevent. Calibration learns it per model, per
placement, from measurement. `tests/unit/test_throughput.py` pins the ratio band so a formula change
that moves it fails visibly.

**Calibration policy.** Every child already launches with `--metrics`. The existing TTL sweeper
scrapes each ready child and records tokens/second **between two scrapes** into a new
`throughput_observations` table, at most once every two minutes per model.

* **Counters, not the `*_seconds` gauges.** A gauge averages over the child's whole lifetime and
  cannot distinguish "fast now" from "was fast an hour ago". Two samples of a counter give the rate
  between them.
* **The estimate is stored beside the measurement.** Calibration needs `measured / estimated`, and
  re-deriving the estimate later would need the per-device byte split the plan had at the time --
  gone once the model is unloaded. Storing both makes a row self-contained.
* **`gpu_class` is recorded, not derived from device indices**, because CUDA ordinals are not stable
  across driver updates or a card being moved.
* Factor = **median** over three tiers: this model on these devices -> this hardware class -> 1.0.
  The median, because one sample taken while ComfyUI was hammering the same card is an outlier and a
  mean would let it move every model on the box. Minimum two rows; one is noise.
* **Clamped to [0.1, 3.0].** A ratio outside that means the two numbers describe different things (a
  mis-parsed metric, a model swapped underneath its id), and applying it would make the catalog
  confidently wrong rather than roughly right. Same reasoning as D18's clamp.
* A window with no decodes, or one where a counter went backwards (the child restarted), records
  **nothing**. A zero would poison the median.

`confidence` is `"measured"` only when this exact placement and context were observed, so an agent
can read the word literally; `"calibrated"` when a factor was applied; `"estimated"` otherwise.

**Collection runs on the timer, not on request completion.** Hooking completion was the first choice
and was rejected: responses stream, so "complete" is several code paths (normal return, client
disconnect, upstream error), and each would pay an HTTP round-trip to the child *inside* the request
path to read counters that only mean something averaged over a window. On the sweeper it is one
localhost GET per loaded model per sweep and cannot slow a request down.

**The recommendation rule.** Exactly one row per model, so "pick the recommended one" always has an
answer: for a chat-class model the highest context that fits **and sustains at least 2 slots**,
otherwise the highest context that fits, otherwise the highest reachable with every GPU idle. One
slot means every concurrent request queues behind the one before it, which on an agent host is worse
than a smaller window.

**Also.** `Planner(log_plans=False)` -- the catalog runs one plan per model per tier per hardware
state, which at INFO would be several hundred lines describing loads nobody requested. D16 removed
exactly this class of spam and a new surface must not reintroduce it; the lines still go to DEBUG.
`/v1/models` gains vendor `ctx_per_slot` / `max_parallel` for loaded models (`--ctx-size` is the
total across slots, so `loaded_context_length` alone is ambiguous above one slot), and `/api/status`
gains `requests_deferred` per loaded model -- llama.cpp queues an overflow request rather than
refusing it (D17), so a server that looks healthy and feels slow shows it only in that counter.

---

## D21 -- One watchdog, adopted across restarts; the main process is the only thing that dies

**Problem.** `POST /api/restart/server` answered `{"restarting": true, "via": "watchdog"}` and did
not restart the server. Both of its paths were broken, and each hid the other.

*The handoff was refused.* `_ask_watchdog_to_restart` sent `Authorization: Bearer
<server.api_key>` and nothing else. The watchdog enforces auth when **either** `server.api_key` or
the MCP pairing PIN is set, and accepts either -- so on the default install (key null, PIN set)
the app sent no credential at all and was answered `401` by the watchdog's ASGI
wrapper. That reply is generated *before any watchdog code runs*, which is why `watchdog.log` was
empty at the time and the failure read as silent. The `ERROR` line existed in `studioforge.log`, one
second before the drain that followed it.

*The fallback could not work, by construction.* Refused, the app fell back to `_self_restart`:
drain, `Updater._respawn_detached()`, wait, exit. The replacement runs `_preflight_ports` while the
old process still holds `server.port` and `gui.port`, and the old process's **watchdog child** still
holds `watchdog.port`. So the replacement exited `rc 3` -- `startup port conflict ports=[1234, 8080,
1235]` -- every single time, and the parent, finding its replacement already dead, correctly stayed
up. A restart-by-self-respawn could never succeed while the process it was replacing was alive.

*And the drain flag stuck.* `manager.stop()` latches `_draining` and cancels the TTL sweeper,
because it is written for "this process is going away". After a restart that did not happen,
`/health` reported `draining: true` on a server that went on serving and loading models for hours,
and nothing was ever evicted again.

**Decision.** There is **exactly one watchdog per config file, and it outlives the main process.**
The watchdog is the supervisor; supervisors do not get restarted by the thing they supervise.

* **The watchdog is adopted, never duplicated.** `ports.inspect_running_watchdog` asks whatever
  holds `watchdog.port` for `GET /health` and adopts it when the body is watchdog-shaped and its
  `config_path` is ours. `_preflight_ports` then drops that conflict and `_spawn_watchdog` returns
  `None` instead of starting a second one.
* **Identity comes from `/health`, not from `psutil`.** `/health` needs no credential and no
  elevation, and answers while the server it watches is down -- during a restart it reports `503`
  `down`, which is a *healthy watchdog* and must still be adoptable. Process inspection is the
  fallback for naming the pid in a log line, never the gate.
* **`kill_process_tree` takes an `exclude` set, and it excludes those pids only -- not their
  descendants.** The watchdog is normally a child of the main server, so `restart_server` kills a
  tree it is standing in; without the exclusion it killed itself mid-restart. Excluding descendants
  too would be the opposite bug: after one watchdog-driven restart the new server *is* the
  watchdog's child, and the next restart must still be able to kill it.
* **The self-respawn fallback gets a handshake instead of a race.** `_respawn_detached` passes
  `SF_RESPAWN_PARENT_PID` (and a wait budget derived from `server.drain_timeout_s`). A process that
  finds that variable set **waits** for its conflicting ports instead of refusing to start, and the
  parent sets `state.handing_over` so its exit path leaves the watchdog running for the replacement
  to adopt. The wait deliberately does not check *who* holds each port: identifying a holder needs
  `psutil.net_connections`, which is exactly the call that fails without elevation on this platform,
  and gating on it would turn "wait for my parent" into "fail because I am not an administrator".
  Without the variable, a busy port still fails instantly -- an operator's mistake must not sit in a
  45-second wait.

**Every branch logs, and the failure is readable from the API.** `POST /restart/server` has to
answer *before* it acts, so its 200 is a statement of intent. `GET /api/restart/status` says how the
last attempt went, and a `failed` outcome is echoed into `/health` as `restart_failed` -- a
non-`never` answer from a live server is itself the diagnosis, because a restart that worked takes
the process that would have answered with it. And a failed restart calls `manager.resume()`: a drain
flag that cannot come back down is worse than no flag, since it is the signal an operator reads to
decide whether killing the process is safe.

**Cost, accepted.** An adopted watchdog keeps running the code it started with, so an update that
changes the watchdog itself needs a full stop/start rather than a restart. `SF_ADOPT_WATCHDOG=0` is
the escape hatch: it makes a running watchdog a hard conflict again.

**Also.** The startup banner writes through `_console`, which swallows a dead stream. `print` raises
`ValueError: I/O operation on closed file` on a detached or closed console and took the whole
process with it, after startup had otherwise finished -- the last log line was "management MCP
mounted" and there was no traceback anywhere. (`sys.stdout is None` under `pythonw.exe` is currently
survivable -- CPython's `print` and click's `echo` both no-op -- but nothing should depend on that.)

---

## D23 -- VRAM cannot outlive its owner, and every holder is named

**Incident (2026-08-18).** ~10 GiB on GPU0 and ~15.6 GiB on GPU1 were unavailable with
"everything stopped". The holders were three `data\engines\b10425\llama-server.exe` processes --
Qwen2.5-VL-7B on port 18101, Qwen3-Embedding-8B on 18102, DeepSeek-R1-8B on 18103 -- children of a
`python -m pytest tests -q` run started by a coding agent. StudioForge's own `/api/status` listed
them as `llama-server.exe` with `is_ours: false` and `used_bytes: 0`, alongside seventeen desktop
processes reporting the same zero. Nothing in the product could say who launched them, how much
each held, or whether killing them was safe. They exited when pytest finished; had pytest been
killed hard, they would have survived, because the only cleanup was an `atexit` hook.

Four independent failures had to line up, and each is fixed separately.

**1. Nothing enforced "a child dies with its parent".** `core/supervisor.py` registered an `atexit`
handler that tree-kills tracked pids. `atexit` runs on a *clean* interpreter exit and on nothing
else -- not `SIGKILL`, not Task Manager's "End task", not a segfault, not a hard kill of the
interpreter. On a GPU-only server every one of those leaks VRAM that nothing on the box knows how
to attribute.

*Decision: a Windows job object per Supervisor, with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.* Every
child is assigned to it, so the kernel terminates them when our last handle closes -- which happens
however the process dies. The job is anonymous (a named job could be opened and closed by anyone
who guessed the name) and nesting is fine on Windows 8+, which matters because the serve process
routinely already lives in the tray launcher's or the terminal's job.

Children are spawned `CREATE_SUSPENDED` and resumed after assignment, so the window between "the
process exists" and "the process is in the job" contains no executed instruction. Assigning
straight after `Popen` would leave a sub-millisecond gap; it is avoidable, and the failure mode of
the chosen path is strictly milder (a child that is never resumed has allocated nothing, and it is
killed and reported as a load failure rather than left suspended).

**The safety net is never load-bearing.** `AssignProcessToJobObject` returning `ERROR_ACCESS_DENIED`
(a pre-Win8 job, or one without `BREAKAWAY_OK`) logs one WARNING -- once, not once per load -- and
the load proceeds unprotected. Same for a box with no pywin32: `create_child_job()` returns `None`.
A net that refuses to be hung must not be the reason a model will not load. `atexit` and
`kill_process_tree` stay exactly as they were; this is an additional guarantee, not a replacement.
Non-Windows is a no-op (process groups plus `atexit` remain the answer there).

**2. Nothing swept up what earlier runs left behind.** A leaked child was invisible until someone
noticed the GPU was full, and the first symptom was usually an insufficient-VRAM rejection with no
cause named.

*Decision: `core/vram_holders.py`, swept once at gateway startup* (from `api/app.py`, after the
supervisor exists and before models auto-load -- the ordering matters, a leak found later has
already broken the first pinned load). `find_engine_processes()` reports every `llama-server` whose
executable lives under **our** engines directory, with its parent named and classified:

| classification | meaning | swept? |
| --- | --- | --- |
| `ours` | a child of this supervisor | never |
| `child-of-live-process` | somebody else's live llama-server | **never** |
| `orphan` | our binary, parent gone or its pid recycled | yes |

Only `orphan` is killed, and that is safe *by construction*: nothing else on the box launches
binaries out of our engines tree, and no live process is waiting on it. `child-of-live-process` is
the incident's own case -- a pytest run that was legitimately using those models -- and killing it
to recover memory nobody was short of yet would have been the second bug. It is reported, with the
parent named, and left alone.

The parent check carries a pid-reuse guard identical to `supervisor.process_is_alive`: a process
that started *after* its supposed child did not spawn it. Without it, the boxes that recycle pids
fastest are exactly the ones where a leak is filed as "somebody's live child" and survives every
sweep.

Surfaces: `GET /api/vram/holders`, `POST /api/vram/reclaim` (`{"dry_run": bool}`), a Dashboard
panel with a Reclaim button on orphan rows only, and a `reclaim_orphan_engines` watchdog MCP tool
so the sweep still works when the main app is wedged. The watchdog re-implements the rule locally
rather than importing `vram_holders`, for the reason its module docstring already gives for
`kill_process_tree` and `safe_log_name`: the recovery process must not import the stack it repairs.

**3. Per-process VRAM was blank, so every holder was anonymous.** NVML reports `usedGpuMemory` as 0
for every process on Windows under WDDM -- video memory is owned by the OS there, so NVML can
enumerate the holders but cannot size them. That is why the incident's status payload showed three
llama-servers at zero bytes.

*Decision: read the Windows performance counters.* `pdh_process_dedicated_bytes()` sums
`\GPU Process Memory(*)\Dedicated Usage` per pid -- the same counter Task Manager's "Dedicated GPU
memory" column reads. Verified read-only against this box: `dwm.exe` 0.306 GiB,
`msedgewebview2.exe` 0.279 GiB, `explorer.exe` 0.104 GiB, matching Task Manager. Cached 2 s (the
status endpoint and the Dashboard poll continuously), never raises, and latches off after one
failure with a single warning. A real NVML number is never overwritten: on Linux NVML is
authoritative *and* per-GPU, which is strictly better.

**What the PDH number is not:** it is a per-process total across adapters. The PDH instance name
carries an adapter LUID (`pid_19544_luid_0x00000000_0x0000E5F5_phys_0`), NVML exposes no LUID, and
inventing a split per GPU would be worse than saying so. Hence `used_bytes_source` on every
reported holder, and hence `holders_view()` aggregating one row per **pid** rather than per
(gpu, pid) -- summing the per-GPU rows of one pid would report a 15 GiB split model as 30 GiB.

`/api/status.vram_processes` keeps all its existing keys and gains `parent_pid`, `parent_name`,
`parent_cmdline`, `classification` and `used_bytes_source`. The ~20 rows of compositor and browser
noise collapse into `desktop_processes_count` / `desktop_processes_bytes`; a holder survives the
filter if it is ours, an engine binary, named like a GPU workload (`python`, `ComfyUI`, `ollama`,
...), or holds more than 256 MiB. Nothing is hidden -- what is dropped is counted.

**4. The contract suite took the GPUs by accident.** `pyproject.toml` had `testpaths = ["tests"]`,
so a bare `pytest` collected `tests/contract`, whose `conftest.py` starts the **real** gateway
in-process against `DEV_DATA_DIR = <repo>/../data` -- the LIVE data dir, live `registry.sqlite3`,
live engines -- and the real model library at `<models-dir>`. Its only gates were `skipif`s on the
engine and the models being present, which are always true on this box. An agent running the whole
tree therefore loaded three real models onto the real GPUs, and the tests wrote the production
registry while doing it.

*Decision: two independent gates plus a temporary data dir.* Every item under `tests/contract` is
marked `contract` by that directory's `conftest.py` (applied by hook, so a new test cannot be added
*without* the mark), `addopts = "-m 'not contract'"` deselects it by default, **and**
`SF_RUN_CONTRACT=1` must be set or every item skips with a reason. Belt and braces deliberately: a
marker is one `-m` away from being overridden, and `-m contract` alone must not be enough for a
stray CI job to reach live hardware. `just test-contract` / `make test-contract` set both.

The fixture now builds `Config(data_dir=<tmp>)` and links only `engines/<tag>` into it (a Windows
directory junction: 670 MB per engine makes copying absurd, and `shutil.rmtree` was verified not to
follow junctions, so cleaning up the temp dir cannot delete the installed engine). Where the link
cannot be made the suite **skips** rather than falling back to the live directory. The engine
manager still writes its own `engine.json` next to the binary it verified, which lands inside the
linked directory -- a knowingly accepted, idempotent write to shared state, and the only
alternative to copying 670 MB per session. A unit test asserts the `addopts` string, because
deleting it would restore the incident with no other test failing.

**What stays a limitation.**

* A live *foreign* holder -- ComfyUI, another install's llama-server, a test run -- is reported and
  never killed. Reclamation is deliberately restricted to processes nothing can still be using.
* Per-process VRAM is Windows-only via PDH and per-GPU only via NVML. Where neither answers
  (containers, WSL, MIG) holders are listed with an unknown size, which the payload says outright
  rather than reporting zero as if it were a measurement.
* The job object is a Windows guarantee. On Linux a `kill -9` of the server still leaves children
  behind until the next startup sweep finds them.
* An engine process launched through a wrapper whose process *name* is not `llama-server` is not
  matched by `find_engine_processes` (the watchdog's own argv-based matcher still finds it).

---

## D22 -- The catalog's numbers were wrong for the models the rig actually runs

(Recorded after D23; the decision it corrects is D20.)

**Problem.** D20's catalog built in 50 ms and every column in it was believable except the ones that
mattered. Five faults, each hiding the others, and all five landed hardest on the models this box
actually serves.

*The KV cache was charged as if every model were uniform.* `LoadPlan.kv_bytes_per_token` for a
Gemma-4 31B said 1,966,080 B/token while `Planner.estimate` -- iSWA-aware since D15 -- allocated
2.42 GiB at 16k and 21.17 GiB at 262k on the same model, an effective 80-155 KiB/token. Two numbers
for one quantity, and the wrong one fed both consumers. The VRAM slot bound came out as
`34.5 GB // (16384 x 1.9 MB) = 1`, so **every Gemma-4 row read `max_parallel: 1 (vram)` with 34 GB
free**; the throughput KV term charged `131072 x 1.9 MB = 258 GB` per token at 262k, so the same row
read **`est_gen_tps: 1.9`** for a 31B on two 5090s.

*Half the library is not uniform, and part of it is not even attention.* Qwen3.5/3.6/3.8 (`qwen35`,
`qwen35moe`) declare `{arch}.full_attention_interval = 4`: only layers where `(il + 1) % 4 == 0`
hold a KV cache, and the rest are Gated-DeltaNet recurrent layers with a fixed per-sequence state.
The planner charged KV for all of them -- a straight 4x -- which spread Dark-Scarlett-27B across all
four GPUs at 262k (65 GB planned against ~16 GB real) and forced the 122B onto a q4_0 cache it did
not need.

*Calibration cross-contaminated.* The `gpu_class` tier pooled every observation on the box. The
registry holds 84 rows for the 122B MoE (median measured/est 0.411) and 3 for a dense Gemma-4 (ratio
9.2, rejected by the `[0.1, 3.0]` clamp -> zero usable). So the pooled median *was* the MoE's number,
and it was applied to every dense model on the rig. With the KV term fixed, that dense 31B estimates
~41 t/s against a measured 39.4 -- the dense physics was fine all along; the MoE derate was leaking
onto it.

*Small models were fiction.* A pure bandwidth roofline has no per-token latency term, so a 0.92 GB
Qwen2.5-1.5B "should" decode in 0.5 ms and the catalog said **927 tok/s** (SmolVLM: 2063). Nothing
on this rig has ever produced those numbers.

*And the recommendation picked 16k for the 122B*, because the knee gave two slots there and one at
32k -- a knee that was itself wrong, from the same KV bug. 16k is below the D14 floor an agent host
needs. A queued second conversation is a latency problem; a window that cannot hold an OpenClaw tool
transcript is a failed task.

**Decision.**

**1. Per-layer KV geometry is the single source of truth.** `planner.kv_layers(meta)` returns one
`KvLayer` per block (`full` / `swa` / `none`) and everything folds over it: `kv_alloc_bytes` (what
llama.cpp allocates), `kv_read_bytes_per_slot` (what one slot re-reads per decode step) and
`effective_kv_bytes_per_token` (the allocation divided by the window, which is what `LoadPlan` now
carries -- a context-dependent figure, so nothing may cache one value per model and reuse it across
tiers). `estimate_kv_bytes` and `estimate_kv_bytes_iswa` survive as thin wrappers over the same
arithmetic, so the uniform, iSWA and hybrid answers cannot drift apart again -- that gap *was* the
bug. `attention_kind(meta)` reports the shape (`full` / `iswa` / `hybrid` / `unknown`) as a catalog
column, derived from the geometry rather than from `general.architecture`, which is not a reliable
predictor: `gemma4` covers both a dense iSWA model and a MoE one. **`"unknown"` means "distrust every
KV number for this model", never "assume the cheap case".**

**2. The VRAM slot bound is an exact walk, not a quotient.** `Planner.max_slots_by_vram` starts at
the cap and asks `Planner.estimate(parallel=N)` -- the same function a real load asks -- until one
fits. At most eight pure-arithmetic calls, and it cannot disagree with itself. The analytic form
survives in `max_parallel_for` for callers that want arithmetic, and its knee now divides by real
read bytes rather than `ctx_used * uniform_per_token`. The catalog stopped carrying its own copy of
that walk; `catalog.slots_for_plan` is one call into `Planner.size_slots`, because a copy is exactly
how a table starts advertising four slots where a load would settle for two.

**3. Two speed columns, because one number cannot describe a row.** `est_gen_tps` is quoted at
`REFERENCE_FILL_TOKENS = 8192` -- one ordinary turn, and below every catalog tier so the quote never
exceeds its own row's window -- and `est_gen_tps_full_ctx` at the row's whole `ctx_per_slot`.
Quoting only the first flatters a 262k row nobody experiences at 262k; quoting only the second
condemns it for a cost only its last token pays. The truth is between them, and now both ends are
visible.

**4. Four new constants, each with a stated direction of error.** They are approximations, not
measurements, and they are labelled as such in the source; calibration owns what remains.

| Constant | Value | Models | Errs |
| --- | --- | --- | --- |
| `T_TOKEN_OVERHEAD_S` | 1.5 ms | sampling, the logit/grammar pass, llama-server slot + HTTP bookkeeping, CUDA graph launch at batch 1 | small models stay slightly fast -- a larger floor would drag 20-30 ms/token models slow for no physical reason |
| `MOE_DECODE_EFFICIENCY` | 0.45 | `MUL_MAT_ID` gathering `n_expert_used` scattered expert matrices per layer: occupancy- and launch-bound, not bandwidth-bound | low = a MoE looks slower than it is, the safe direction; calibration corrects upward |
| `DECODE_EFFICIENCY_PER_EXTRA_DEVICE_MOE` | 0.10 (dense stays 0.05) | a MoE routes to experts that may not live on the device the previous layer used, so the pipeline stalls harder | slow |
| `MOE_PROMPT_EFFICIENCY` | 0.4 | routing shreds a ubatch across `n_expert`, degrading one GEMM into many skinny ones plus gather/scatter | slightly optimistic, matched to the decode side so one calibration factor is not pulled in two directions |

The efficiency divides **only** the weight term. The weight read is the scattered, kernel-bound one;
the KV re-read is a long contiguous stream that lands much closer to peak, and folding the derate
into both would make the estimate wrong in the same direction twice at long context -- which is
where the catalog is read most. Prefill also stopped averaging device *rates* and now adds device
*times*: a layer split is a pipeline, and the arithmetic mean claims a 5090+3090 pair delivers 140
TFLOPS where it delivers 106.

**5. Calibration gets four tiers, a density filter and a version gate.** `model+devices` -> `model`
-> `peers` -> `none`. **The string `gpu_class` is gone.** `peers` means *other* models on the same
hardware class with the **same density** (dense vs MoE) and the **same device count**, taken as a
**median of per-model medians**, each contributing model needing its own two rows. Never a raw pool
median: one chatty model must not outvote the rest, which is exactly how 84 MoE rows outvoted 3 dense
ones. The catalog looks calibration up **per device set**, because one model's 16k and 262k rows are
routinely placed on different cards and a four-way split's measurements say nothing about a
single-GPU row.

**Only rows stamped with the current `ESTIMATOR_VERSION` contribute a ratio** (migration 004 adds
the column; pre-existing rows are NULL and excluded by construction). A calibration factor is
`measured / estimated` -- a correction to one specific formula -- so carrying v1's ratios into v2
would teach the new estimator the difference between two dead arithmetics. The *measurement* half of
each row is still true, so the rows stay and `measured_for()` still reports them; only the ratio is
retired. The cost is that the rig is uncalibrated until fresh samples accumulate, and that is
acceptable precisely because the raw v2 estimate is now in the right neighbourhood.
`manager._sample_one` predicts at the same `REFERENCE_FILL_TOKENS` the catalog quotes, so the
learned factor is exactly "real traffic divided by what we promised" rather than a comparison of two
different questions.

**6. The recommendation has a floor, and the floor outranks the second slot.**
`floor = models.default_ctx`, raised to `models.thinking_default_ctx` for a thinking model -- the
same floor the planner's own context ladder never walks below (D14). In order: the highest ctx at or
above the floor that also sustains two slots (chat-class only), else the highest at or above the
floor, else the highest that fits with `"(below floor)"` said out loud in `recommended_basis`, else
the same three-way preference applied to the `if_gpus_idle` column.

**Anchors** (measured on the live rig, 2026-08-18, from the children's own `/metrics` counters):

| Model | Placement | Measured | v2 estimate | v1 estimate |
| --- | --- | --- | --- | --- |
| Dark-Scarlett-v2.0-31B-Q8_0 (`gemma4` dense, 30.4 GiB, 60 layers) | 2x RTX 5090, ctx 262144 f16, 1 slot | **39.4** gen / **2053** pp | 36.1 / 1190 | 1.9 gen |
| Qwen3.5-122B-A10B Q5_K_M (`qwen35moe`, 81 GiB, 48 layers, 8/256 experts) | 5090x2 + 3090x2, ctx 262144 q4_0, 1 slot | **37.3** gen / **869** pp | 47.4 / 1124 | ~143 gen |

Measured/estimated for the 122B moves from 0.26 to 0.775 on generation, and its prefill from ~0.23 to
0.77 (1124 estimated vs 869 measured -- the harmonic split plus the MoE prefill derate); the dense
Gemma-4's generation lands within 9% with no calibration at all, while its prefill is estimated at 1190
against a measured 2053 -- the 0.35 dense prefill efficiency is deliberately conservative (llama.cpp's Q8_0
path uses int8 tensor cores and beats the fp16 roofline), and the per-model prompt factor calibration learns
closes that.

**What remains, and who owns it.** The constants above are the whole remaining error budget, and
calibration owns the rest -- per model, per placement, from measurement. Three gaps are known and
deliberate:

* **Two anchors, both at one slot, both on this rig.** Nothing here is validated at 4 or 8 slots, on
  another GPU generation, or on a dense model above 31B. `--ctx-checkpoints` is still unmodelled.
* **The `peers` tier cannot help yet.** It needs a second measured model of each density on this
  hardware; with one measured MoE and no measured dense model it correctly reports `none` rather
  than guessing. That is the right failure, but it means a freshly scanned library stays
  `"estimated"` for longer than D20 implied.
* **The hybrid recurrent-state term is derived, not weighed.** `nextn_predict_layers` are excluded
  from the recurrent count -- an MTP head is neither an attention block nor a mixer, and llama.cpp
  does not run it during ordinary decoding -- and that reading reproduces both the 157 MB (27B) and
  156 MB (122B) anchors exactly. If a real load measures ~3.3 MB/slot more than predicted, that
  exclusion is the line to flip.

**What pins it.** `tests/unit/test_kv_geometry.py` (the four layer shapes, byte-for-byte equality
with both legacy KV functions, the 1 GiB / 157 MB / 156 MB anchors, the exact VRAM walk),
`tests/unit/test_throughput.py` (both measured anchors, the small-model latency floor, the harmonic
prefill, all four calibration tiers and the version gate), `tests/unit/test_db.py` (migration 004),
`tests/unit/test_catalog.py` (both speed columns, `attention_kind`, each of the floor rule's four
branches, the device-order-insensitive idle dedupe, and that `_sample_one` stamps the estimator
version and predicts at the fill the catalog quotes) and `tests/unit/test_mcp.py` (`limit`, and that
no row says the same thing twice). A formula change that moves any anchor fails visibly.

---

## D24 -- A download has one writer, and completion is proven on disk

**Amended (2026-08-23): a repo's MTP draft modules and imatrix files are not quants.**
`logical_models()` treated every non-projector `.gguf` in a repo as a base model, so
unsloth's `MTP/mtp-*.gguf` speculative-decoding modules and `imatrix_*.gguf` became quant
rows in the Download tab -- a 27B repo offering "Q4_0 2.14 GiB" beside its real 13 GiB
weight file, each badged as fitting one GPU, and the MTP rows undownloadable anyway because
`safe_filename` refuses the `MTP/` separator. `looks_like_auxiliary_gguf` now excludes them
from `logical_models()` (and so from `header_file_for`, which reads the *smallest* logical
download and could pick the imatrix). It matches on path segments and name **tokens**, never
substrings: `MTP/` as a directory or a leading `mtp-` is a draft module, whereas `-MTP-` in
the middle of a name is how a full model with an MTP head is published
(`Qwen3.8-27B-NVFP4-MTP-Q6_K`, 20 GiB) and must stay selectable. The ambiguous middle case is
settled by size only when a size is known -- keeping a stray row is cosmetic, hiding a model
is not.

**Incident (2026-08-18).** A 19.27 GB download of `unsloth/Qwen3.8-27B-GGUF` (Q5_K_S, main file
19,270,036,448 B plus its mmproj) was enqueued by the live server at 22:01:48 and started
transferring. At 22:04:45 and again at 22:07:09 `data/logs/studioforge.log` records
`downloader.resumed groups=2` from a **second Downloader** -- a test process that had built
`create_app` against the *live* data directory, loaded the live download queue out of
`registry.sqlite3`, and begun writing the same `Qwen3.8-27B-Q5_K_S.gguf.part`.

At 22:08:24 the live server's transfer died:

```
PermissionError: [WinError 32] The process cannot access the file because it is being
used by another process: '...\Qwen3.8-27B-Q5_K_S.gguf.part'   -> status=failed
```

The other writer then "completed" the file. What landed in the library was
**22,576,551,872 bytes where 19,270,036,448 were declared** -- 3.3 GB of interleaved chunks -- and it
passed `_verify`, because `_verify` compared the *streamed* byte counter and the *streamed* sha256:
both describe what that process sent to `write()`, neither describes what the filesystem held. The
`part.replace(dest)` that followed removed the `.part`, so when the user pressed Resume at 22:12:19
there was no partial left and the download **started again from zero**. The corrupt file kept its
`.gguf` name, so the registry scanned it and listed it as a model;
`test_gguf.py::test_real_library_tensor_bytes...` fails against it for the same reason.

Four independent failures, each fixed separately.

**1. Nothing owned the `.part`.** Two processes opened it, both succeeded (Python's `open()` on
Windows shares deny-none), and their chunks interleaved. The `WinError 32` that killed the live
transfer was not the bug -- it was the *only* symptom, arriving four minutes late and blaming the
victim.

*Decision: the `.part` is opened once per transfer, under an exclusive OS byte-range lock, and held
for the whole of it.* `_PartFile` (`core/downloader.py`) takes `msvcrt.locking(LK_NBLCK)` on Windows
and `fcntl.flock(LOCK_EX|LOCK_NB)` on POSIX. A second writer is refused **immediately** with
`PartFileLockedError` naming the cause and the fix, and that error is deliberately *not* retryable:
a held lock is another writer doing its job, not a hiccup, and backing off for eight seconds does
not improve anybody's situation.

The lock spans the retry budget, not one attempt -- a backoff pause is precisely the window a second
writer would walk into. It also spans the resume re-hash and verification, which forced two
mechanics: the locked byte sits at offset `1 << 62`, past the end of any real file, because on
Windows a locked range is unreadable to every other handle and a diagnostic reading a 40 GiB partial
must not trip over our bookkeeping; and deleting or renaming the file is driven from `_PartFile`
itself (`discard()` marks it for deletion at close, `publish()` closes then renames), because
Windows refuses both while the file is open. The single uncovered instant is between that close and
the rename -- documented in `publish()`, survivable because the bytes are already verified, and
belt-and-braces against `InstanceLock` below.

**2. Verification trusted the stream, never the disk.** This is the failure that turned a messy
collision into a corrupt library entry. The check that would have caught it -- `stat` the file --
was never made.

*Decision: fsync, then prove it on disk, then publish.* Before any rename, `_verify` compares
`part.stat().st_size` against the streamed count (catching a foreign writer, a short write, a
truncation) **and** against the declared total, and keeps the streamed sha256 check on top. A
partial that fails either is unknowable garbage -- there is no way to say which bytes are ours -- so
it is deleted rather than kept for a resume that would append to rubbish.

`_adopt_complete` got the same treatment from the other end, because the corrupt file was already
*at* the destination and the old code simply declined to adopt it and moved on, leaving a 22.58 GB
`.gguf` for the scanner to find. A file at the destination is now adopted only if its size equals
the declared total, plus its sha256 when HuggingFace published one and the file is under
`ADOPT_HASH_MAX_BYTES` (2 GiB); above that the size is checked and the checksum is not, logged as
`downloader.adopted_by_size_only` rather than reported as verification that did not happen. A file
that fails is renamed to `<dest>.corrupt-<timestamp>` -- out of the scanner's way, still on disk for
a human, **never deleted** -- and the download proceeds. Renaming is refused, loudly, when a loaded
model has the file open.

Quarantine happens when the transfer starts, not at enqueue: queueing a download must not rearrange
someone's model library before it has begun, and a stale blob listing must not cost a user their
file on the strength of a size the API got wrong.

**3. One dropped connection was one dead download.** A transfer had exactly one attempt. Over an
hour of streaming that is not a policy, it is a coin flip -- and the incident's own `PermissionError`
would have been survived by a single retry.

*Decision: five attempts, exponential backoff from 2 s to a 60 s cap, jittered ±20%, each resuming
from the `.part` through the existing `Range` logic.* Transport errors, 5xx, 429 (honouring
`Retry-After`, still capped) and momentary `OSError`/`PermissionError` on the `.part` retry;
404/401/403, size mismatch, checksum mismatch, a full or read-only disk and a locked `.part` fail
immediately. Retrying a 404 five times turns "that file does not exist" into "the download hung".

The backoff is a plain `asyncio.sleep` inside the group's task, so `pause`/`cancel` cancel it on the
spot; a polled deadline would leave the Pause button inert for up to a minute. `attempt`,
`max_attempts`, `next_retry_at`, `retry_in_s`, `last_error` and `part_bytes` are on the progress
snapshot and in the queue payload, and the Download tab now says `retrying in 8s (attempt 2/5):
<error>` instead of showing a "running" bar that has not moved in thirty seconds.

`part_bytes` answers the question this incident left unanswerable. It is captured once, in `_fail`,
and the queue says either **"Resume continues from 17.9 GiB"** or **"Resume will restart from the
beginning (no partial file)"**. On the day, the answer was the second one and nothing in the product
was willing to say so.

**4. Two app instances shared one data directory.** The root cause. The port preflight (D21) catches
a duplicate `serve`, but the second writer here never bound a port: it was an in-process embedder --
`create_app` inside a test -- and nothing else stood in its way.

*Decision: `core/instance_lock.py`.* `InstanceLock(data_dir)` takes an exclusive OS lock on
`<data_dir>/.instance.lock` and writes `{pid, create_time, started_at, data_dir}` inside it.
`create_app(start_background=True)` acquires it; when another **live** process holds it, this one
becomes `secondary` and **starts no background work at all** -- no download resume, no TTL sweeper,
no auto-load, no orphan sweep -- logs one ERROR naming the holder's pid, and reports
`"instance": "secondary"` plus `instance_holder_pid` from `/health`. A secondary still serves reads:
the failure mode to avoid is a process that is silently inert, not one that is honest about it.

The kernel is the authority, not the file. A lock is released however the holder dies -- clean exit,
`SIGKILL`, Task Manager, a bluescreen -- so a lock file left by a crash is taken over automatically.
The recorded pid and creation time exist for the error message and for `holder()`; the creation time
is the pid-reuse guard, so a stranger wearing a dead process's number cannot keep a startable server
in secondary mode. Where the lock cannot be taken at all (a network share with no working locks),
acquisition degrades to today's behaviour with a warning rather than refusing to boot.

**Deliberately, the lock is taken in `create_app`, not in `build_state`.** The stdio MCP server and
every `start_background=False` test compose the same object graph; if composing it took the lock,
running one of them would demote the real server and turn a safety feature into an outage. The lock
is about *acting* on a data directory, not about describing one.

**Also fixed: the in-use guard had never run.** `_file_in_use_check` in `api/app.py` called
`supervisor.all()`, which does not exist -- the method is `supervisor.list()`. Every invocation
raised `AttributeError`, so the one thing standing between a forced re-download (which unlinks the
destination) and the weights of a *running* model was a method name that had never been executed. It
now calls `list()`, and a supervisor or registry that raises answers **conservatively**: "I cannot
tell" must not read as "go ahead and delete it".

**What remains.**

* **`ADOPT_HASH_MAX_BYTES` is a real gap.** A >2 GiB file at the destination whose size matches but
  whose contents are wrong is adopted. The alternative -- re-reading 20 GB on every enqueue of a
  model the user already has -- is worse, and the size check alone would have caught this incident.
  The log line says which check ran.
* **The publish window.** Between `close()` and `replace()` the `.part` name is momentarily
  unlocked. Sub-millisecond, after verification, and covered by `InstanceLock` in the case that
  actually happened.
* **The lock is per data directory, not per model library.** Two instances with *different* data
  dirs pointing at one `models.dir` are still two writers; the `.part` lock catches the collision
  and refuses, which is a clean failure rather than a corrupt file, but nothing prevents the
  situation.
* **`data/registry.sqlite3` still lists the corrupt Qwen3.8 file** until the live server next
  processes it. The fix is in the adopt path, which will quarantine it to
  `Qwen3.8-27B-Q5_K_S.gguf.corrupt-<ts>` on the next enqueue of that quant; nothing was renamed by
  hand.
* **Advisory on POSIX.** `flock` binds cooperating processes. A third-party tool writing into our
  `.part` is not stopped on Linux -- but nothing else knows the name, and the on-disk size check
  catches the result regardless.

**What pins it.** `tests/unit/test_instance_lock.py` (two locks on one directory, stale-lock
takeover, pid reuse, the payload staying readable while locked, and the app path: a secondary starts
no downloader and says `"instance": "secondary"`, a primary starts one and releases the lock at
shutdown, and `start_background=False` claims nothing). `tests/unit/test_downloader.py` (a second
writer refused with the partial untouched and not one request made, the refusal not retried, the
lock released on completion; a `.part` that grows behind the stream never published and discarded --
the incident reproduced with the stream hash and byte count both correct; wrong-size and
wrong-checksum files quarantined rather than adopted, size-only adoption above the ceiling, enqueue
moving nothing; 5xx retried then succeeding, retries exhausted at exactly `DOWNLOAD_MAX_ATTEMPTS`, a
404 requested once, a retry resuming from the same offset, the retry fields reaching the payload,
pause interrupting a backoff in under a second, `part_bytes` recorded on failure; the transient/fatal
split, the backoff's growth, cap and jitter; the queue panel's two sentences; and
`_file_in_use_check` calling the method that exists and answering conservatively when it cannot).

---

## D25 -- The data directory has exactly one story: `SF_DATA_DIR`, else `<repo>/data`

**Problem.** The same question had three answers. The `.bat` launchers defaulted `SF_DATA_DIR` to
`%~dp0..\data` -- a sibling of the checkout, outside it. `justfile`/`Makefile` defaulted to
`../data`, the same place, but only when invoked through them. And
`config.default_data_dir()`, which is what `studioforge serve` actually uses when nothing sets the
variable, returned the platform directory (`%LOCALAPPDATA%\studioforge`). So a user who
double-clicked the launcher and a user who typed the command got **different installs**: different
`config.yaml`, different registry, a second copy of the engine, and a model library that appeared
empty because the config that pointed at it was the other one.

**Decision.** One rule, in this order, everywhere:

1. `SF_DATA_DIR` if it is set;
2. `<repo>/data` when the package is running from a source checkout;
3. the platform data directory, for an installed wheel.

Step 2 is what makes the launchers and the CLI agree without either of them setting the variable
behind the other's back. A checkout is recognised structurally -- `pyproject.toml` two levels above
`config.py`, alongside `src/studioforge/` -- so an editable install is a checkout and a wheel in
site-packages is not. `data/` is in `.gitignore`, so the directory the app writes into is never
something git can offer to commit.

**D7 still holds.** The data dir is out of the *release* directories, which is what self-update
destroys; a git checkout is not a release directory, and `git pull` does not delete ignored files.

**The escape hatch is a file, not a flag.** Every launcher runs `if exist "%~dp0local-env.bat" call
"%~dp0local-env.bat"` before anything else, and `local-env.bat` is gitignored. Pointing a fresh
checkout at an existing install is one line in a file that can never be committed by accident:

```bat
set "SF_DATA_DIR=D:\path\to\an\existing\data"
```

**Two instances on one data directory is still one instance.** D24's `InstanceLock` makes the
second process a *secondary*: it serves reads and starts no downloader, no TTL sweeper and no
auto-load. That is a deliberate, visible degradation (`GET /health` reports
`"instance": "secondary"` and names the holder's pid), not a failure -- but it means "point the new
checkout at the old data dir" requires stopping the old server first, and the README says so where
the hook is documented.

---

## D26 -- Setup is a tab, not a YAML file

**Problem.** Every setting existed; none of them were reachable. `config.yaml` carried 81 keys and
the GUI exposed **twelve** of them, scattered down the Server tab between a health panel and an
engine panel. The other 69 were editable only by finding the data directory, opening a YAML file
and knowing which key to change -- including the two knobs this rig actually needed
(`planner.excluded_devices` and `planner.reserved_mb`, D19), the context target that decides every
plan (`models.target_ctx`, D14), the slot estimator's inputs (D17), the CUDA-build override that is
the fix when auto-detection picks wrong (D2/D3), and the MCP PIN, which is *displayed* in three
places and could be rotated from none of them. A first-run user had to read the source to find out
what they were being asked to decide.

**Decision.** A **Setup** tab, second in the strip and the landing tab on a fresh install, holding
every user-facing setting grouped by the decision being made -- model library, GPUs and memory,
engine, network and access, downloads, startup -- with a computed first-run checklist on top. The
Server tab keeps its compact four-item readiness strip and its panels; the Setup tab is the full
surface, and both read the same helpers.

### The checklist rule: required versus optional

A check is **required** when the server cannot serve inference without it: a writable data
directory, a model library with GGUFs in it, an indexed registry, at least one GPU (this system is
GPU-only), an installed engine, and something listening on the gateway port. It is **optional**
when it changes what you can *do* rather than whether the thing works: a HuggingFace token (public
repositories download fine without one), autostart, and the MCP PIN whenever `mcp.pin_required` is
off.

Only required checks gate "Ready to serve". This is the entire point of the distinction: a
checklist that shows a warning triangle next to an unset HuggingFace token on a machine that will
never download a gated model is a checklist people learn to scroll past, and then they scroll past
the amber line that says no engine is installed. Optional items render grey and say "optional" out
loud.

Every unmet item names exactly one action and renders the button for it -- Install engine, Detect
LM Studio library, Rescan, Generate PIN, Enable autostart -- because "your model directory is not
set" without a control next to it is a diagnosis, not a fix.

The checklist is **computed, never remembered**: no "setup complete" flag is stored anywhere. A
library on a drive that later fails to mount goes amber again by itself, which a stored flag could
not do. It is also deliberately not on a timer -- each item costs a directory walk, a socket bind
or a stat, and none of them change on their own.

**Fresh installs land on Setup.** "Fresh" is measured, not remembered: no `models.dir`, or no
models indexed, or no engine installed. On such a box the Dashboard is four empty panels, and the
Setup tab is the whole answer. Once the server can serve, the landing tab reverts to the Dashboard
for good.

### The advanced-section rule: generated, with three exclusions

The long tail (`gateway.*` alone is 16 keys, plus `update.*`, `watchdog.*` and the planner's
calibration constants -- 49 in total against 30 with a purpose-built control, out of 81 keys in
`config.example.yaml`) is **generated from the pydantic model** rather than hand-listed, with
type-aware widgets
derived from the annotation: `Literal` becomes a select carrying its own choices, `bool` a
checkbox, `int`/`float` a number, `list[...]` a comma-separated field, `Path` and `str` text. A key
added to `config.py` therefore appears in the GUI with no second edit, and "every setting is
reachable" stays true instead of being true on the day it was written.

Three exclusions, each stated as a rule so it keeps holding as the config grows:

1. **Keys with a purpose-built control above.** One control per key, always. Two forms for one
   value is how a user changes a setting and watches it change back.
2. **Secrets** (`server.api_key`, `hf.token`, `mcp.pin`). They need the masked/reveal widget and
   the "did this really change" guard, because a generated field drawn with the redacted
   placeholder would post `"abcd...yz"` straight back over the real credential.
3. **Types with no honest scalar rendering** -- `planner.reserved_mb` (`dict[int, int]`) and
   `planner.quant_affinity` (`dict[str, QuantAffinity]`). A mapping rendered as a text box silently
   destroys the entries the user did not retype. Both get row widgets instead:
   `reserved_mb` as a MiB field per GPU, next to that GPU's live free VRAM.

A test asserts that the only keys the generator drops are exactly those two mappings, and that the
union of "has its own control" and "is in Advanced" is every remaining key. That is what makes the
claim checkable rather than aspirational.

### One implementation of "change a setting"

Every field on the tab -- generated or hand-built, including the per-GPU maps -- saves through
`gui.tabs.apply_config_updates`, which calls the management route `PATCH /api/config` in-process.
So the Setup tab, the Server tab, the HTTP API and the MCP `set_config` tool all run the same
`apply_overrides` validation, the same atomic write, the same live-apply of the sections that can
change without a restart, and report the same `restart_required` list. The Server tab's private
copy of that logic was deleted in the process; it had drifted -- it did not apply the `mcp` section
live, which the route had already been fixed to do.

**Secrets are never rendered in clear.** The form is drawn from `state.redacted_config()`, one
function that masks all three keys, so no surface can leak one by forgetting. The OpenClaw snippets
legitimately contain the key and the PIN -- that is what makes them paste-ready -- so they are
masked on screen behind an explicit "reveal secrets" switch while the copy buttons copy the real
text. Displaying a credential on a screen someone may be sharing and putting it on that person's
clipboard are different acts, and only the second one was asked for.

**What is still not in the GUI, and why:** `data_dir` and `source_path`. The first is derived from
the environment (D25) and a form that edits it would fight whatever set `SF_DATA_DIR`; the second
is bookkeeping. Both are shown read-only in "Where things live", together with which of D25's three
rules produced the directory in force.

---

## D27 -- Boot reuses an installed engine; it never reinstalls one

**Problem.** `EngineManager.ensure_engine` runs at every boot, inside the lifespan, *before the
API port is bound*. It ran the full smoke test on the installed engine -- `--version` plus a real
GPU micro-load of the smallest GGUF in the library -- and read a failed micro-load as "this
install is broken". It then went to GitHub for the asset list, called `install()` on the **same
tag**, which ran the same micro-load again, logged `reinstall_after_failed_smoke`, re-downloaded
the ~600 MB archive (or reused a cached one), extracted it over the working engine, ran the
micro-load a third time, failed a third time, and raised. `smoke_test_timeout_s` is 180 s, so a
micro-load that hangs rather than exits costs up to nine minutes of a server that answers
nothing on any port -- the tray says "Starting...", the watchdog's restart reports
`restart_unhealthy` at 120 s, and OpenClaw sees connection refused.

Every way that micro-load fails at boot is a condition a reinstall of the same archive cannot
change: every GPU full because ComfyUI is training on the same box; the tiny model it picked is
corrupt or half-downloaded; the driver was downgraded under a CUDA 13.3 build. The reinstall
bought minutes of dead air and a rewritten engine directory, and diagnosed nothing.

**Decision.**

* **`--version` must run; that is the whole boot check for a build that has already passed a
  micro-load on this box.** It is cheap, touches no GPU, and is exactly what fails for a genuinely
  broken install (a half-extracted archive, a missing `ggml-cuda.dll`). Only that failure sends
  boot to the network, and it is logged as `engine.ensure.broken_install` with the reason.
* **The micro-load runs at boot only for a build that has never passed one** (`smoke_tested`
  false in its `engine.json`) -- the case where nothing yet proves CUDA initialises with this
  binary. A pass is written back so the next boot skips it. A failure keeps the engine active,
  logs one WARNING with the detail and the next action (`studioforge engine --smoke-test`), and
  lets the first real load report the real error with the child's stderr tail -- which is where
  "CUDA error: out of memory" or "driver version is insufficient" is actually legible.
* **Reinstalling is an explicit act** -- the Setup tab's Install button, `engine --update`,
  `install(force=True)` -- never a boot side effect. `install()` on an already-present tag still
  re-runs the smoke test and reinstalls after a failure, because there someone asked.
* **A driver too old for the installed CUDA build is one WARNING at boot**, using the same
  `_cuda_eligible` comparison `select_asset` uses to choose a build: "engine b10425 is a cuda-13.3
  build but this driver only advertises CUDA 12.4 ... update the driver, or set
  `engine.cuda_variant` and reinstall". Before this it surfaced only as the first load's opaque
  `cuda error`.
* **Installs are serialised per tag.** The Setup tab's Install button clicked while boot was
  already installing (or clicked twice) had both callers streaming into the same
  `downloads/<asset>.zip.part` and extracting into the same directory; the second finished with a
  corrupt archive or a half-overwritten engine. Behind one `asyncio.Lock` per tag, the second
  caller waits, finds the engine present, and passes through `already_present`.

**Cost.** A driver downgrade under a build that once passed is no longer caught at boot by a
failed micro-load -- it is caught by the driver warning above and by the first load. That is
the trade: boot is fast and deterministic, and the failure moves to the place that can explain
it.

**What pins it.** `tests/unit/test_engine.py`: a verified engine boots without a micro-load and
without a network call; an unverified one is micro-loaded and the pass persisted; a failed boot
micro-load keeps the engine and never calls `install()`; a binary that cannot run `--version`
is reinstalled; the driver warning names the knob and stays silent when the driver is fine; two
concurrent installs of one tag run in turn.

---

## D28 -- Exactly one process respawns the server, and a deliberate restart is not a crash

**Problem (recorded live, WP4, 2026-08-18 23:24).** With the tray supervising the server -- the
normal Windows deployment: login -> tray -> `serve` -> watchdog -- a GUI **Restart server** went
`POST /api/restart/server` -> watchdog `POST /restart` -> the watchdog killed the process tree
and spawned a replacement. The tray saw its child exit, counted crash attempt 1 of 3, notified
"The server exited unexpectedly; restarting it", waited five seconds and spawned a second
replacement. Two servers then raced for 1234/8080; the loser's port preflight exited **3**, which
the tray counted as crash 2, waited, spawned again, exited 3, crash 3, "server keeps dying; giving
up" -- and the tray sat on **Crashed -- see the logs folder** beside a perfectly healthy server it
no longer supervised and could not stop ("Stop server" then said "stopped; VRAM released" about a
process that kept running). Every intentional restart from the GUI, from `sfctl recover
--restart` or from an agent's `restart_server` produced that.

Three things were wrong at once: two supervisors both believed they owned the respawn; the tray
had no way to tell a restart it did not initiate from a crash; and an exit on a port conflict --
which no respawn can fix -- was retried three times and then misdescribed.

**Decision.** *The process that launched the server respawns it, and nothing else does.*

* **A tray-launched server restarts by exiting.** The tray sets `SF_SUPERVISOR=tray` on the
  child it spawns. `POST /api/restart/server` in such a process neither asks the watchdog nor
  respawns itself: it drains, sets `exit_code`, and shuts both uvicorn servers down gracefully;
  `serve` then exits **75** (`EXIT_RESTART_REQUESTED`, sysexits' `EX_TEMPFAIL`: "try again"). The
  tray reads that code, respawns without spending a crash attempt, and says "Restarting the
  server". One hop, a real drain, one respawner. Measured on this box: 1.0 s from the request to
  the exit, the watchdog left running for the replacement to adopt (D21).
* **The watchdog defers to a tray it can see.** Its own `restart_server` -- the wedged-server path,
  where the app cannot cooperate -- still kills the tree, but when the killed process was the
  direct child of a live tray (`supervising_tray_pid`: parent argv is `studioforge tray`, parent
  predates the child) it does **not** spawn; it waits for `/health` and reports
  `respawned_by: "tray"`. For the whole operation its `/health` carries `restart_in_progress`, and
  the tray asks that endpoint (open, no credential) before it counts an exit as a crash.
* **The tray never respawns onto a taken port.** A child that exits `EXIT_PORT_CONFLICT` (3)
  spends no crash attempt: for up to `PORT_HOLDER_GRACE` (120 s) the tray waits for whoever holds
  the port to answer `/health` as a StudioForge server -- a replacement still scanning its library
  -- and attaches to it; otherwise the status line reads **"Port 1234 is held by another program
  (LM Studio?) -- quit it, then Start server"** instead of "see the logs folder". Before any
  crash-respawn it also checks whether a server already answers, and attaches rather than fights.
* **Attached is a state, not a lie.** `TrayApp.adopted` is set when the tray attaches to a server
  it did not launch (found at startup, or one that took over the port). "Stop server" on an adopted
  server refuses with "not started by the tray" rather than declaring VRAM released; on a server it
  launched, Stop also takes down a watchdog left over from an earlier restart (`find_watchdog_pids`,
  same `--config` only), because "stop" from the outermost owner means the whole deployment.
* **Shutdown is `should_exit`, not `os.kill`.** The restart paths ended with
  `os.kill(os.getpid(), SIGINT)`, which on Windows is not a signal: `os.kill` with anything but
  the two CTRL events is `TerminateProcess`, exit code 2, no handler, no drain, no lifespan
  shutdown -- verified on this box with a handler installed. `__main__._serve` now installs
  `state.request_shutdown`, which flips uvicorn's `should_exit` on both servers exactly as its
  own signal handler does; the signal remains only as the fallback for an embedder without
  `_serve`.

**Exit codes are now vocabulary**, in `core/ports.py`: `2` config error, `3` port conflict,
`75` restart requested. The tray reads them; nothing else may reuse them.

**Cost.** A tray-supervised deployment now depends on the tray to bring the server back after a
restart, which is what supervising means. If the tray has been quit, `SF_SUPERVISOR` is not set
on the next launch and the watchdog path applies unchanged.

**What pins it.** `tests/unit/test_tray.py` (exit-code and watchdog-driven classification, no
crash attempt spent on a requested restart, a port-conflict exit waits then adopts or names the
fix, a crash-respawn attaches to a server already up, Stop refuses an adopted server and takes a
leftover watchdog down, `SF_SUPERVISOR=tray` on the child); `tests/unit/test_watchdog.py` (a
tray-owned server is killed but not respawned and `restart_in_progress` is published and
cleared; the watchdog still spawns when no tray owns the server; tray-argv recognition);
`tests/unit/test_restart_handover.py` (the route exits for the tray instead of asking the
watchdog, `_exit_for_supervisor` drains/sets 75/hands the watchdog over, the graceful hook is
preferred and the signal remains the fallback).

---

## D29 -- One model load at a time

**Problem.** The planner decides against *live* free VRAM (D14/D16/D20: the numbers are always
the machine's, never a bookkeeping copy). A `llama-server` child that is still loading has not
yet taken the memory its plan says it will -- weights stream in over 10-90 s -- so two different
cold models requested at the same moment were each planned as if the other did not exist. Both
children launched onto the same cards; one died with `CUDA error: out of memory`; that failure
is classified transient, so its one retry evicted the LRU idle model -- which was the *other*
new model, idle for the instant between "ready" and its client's first request -- and that
client's request then landed on a dead child as a `502`. Two agents asking for two big models at
once could ping-pong like this indefinitely, each load "succeeding" and each request failing.

**Decision.** `ModelManager` serialises loads behind one `asyncio.Lock` (`_load_gate`), taken
inside the per-model lock and around the whole plan -> evict -> spawn -> healthy sequence. The
second load plans only after the first child has actually allocated, and then either fits
beside it or is refused with the numbers -- which is the documented worst case ("a refusal with
numbers, never a degraded load"). Waiting is logged once per waiter at INFO; a streaming client
sees the same keep-alive comments it sees for its own load.

**Why not account for in-flight plans in the planner instead.** Subtracting a loading child's
planned footprint from usable VRAM double-counts whatever it has already allocated (free VRAM
already reflects that), so for the duration of every load the planner would refuse loads that
fit. Charging only the unallocated remainder needs per-pid attribution that Windows cannot give
(D23). Serialising is exact, needs no arithmetic, and costs only concurrency between cold loads
-- which share one disk and one PCIe bus and were not faster in parallel anyway.

**Order, so it cannot deadlock.** Per-model lock, then the gate, on every path (`ensure_loaded`,
`load`, `load(force=True)`, the pinned auto-load, `restart_backend`). Nothing under the gate ever
starts another load: eviction stops children, the transient retry re-plans and re-spawns the
same model.

**What pins it.** `tests/unit/test_load_retry.py`: a second cold load is not planned until the
first child is up, and neither evicts the other.

---

## D30 -- A forced reload plans before it unloads, and a refusal offers the real context

**Problem (seen live, WP12).** `ModelManager.load(force=True)` -- the GUI's per-model
*Restart*, `POST /api/models/{id}/restart`, `POST /restart/backend` after an engine update,
the MCP `load_model(force=true)`, the Models tab's "save then load" -- stopped the running child
first and planned second. Both call sites carried a comment promising the opposite ("a failure
never leaves the model unloaded when it was working a moment ago"), and both were wrong: a
reload whose arguments no longer fit -- VRAM had moved to ComfyUI, a bigger context was asked
for, the engine had been swapped for one that would not start -- came back as a 507 with the
model gone. Every refused reload was an outage that the code had specifically been written to
avoid.

The eviction ladder is why it was done in the wrong order: the resident instance was, to the
planner, either a pinned obstacle ("unpin X" as the first suggestion for X's own reload) or an
LRU candidate that pass 1 (no eviction) could not touch, so the only way to make room for a
model was to remove it before asking.

**Decision.** `Planner.plan_load(..., reload_of=<model_id>)` plans *as if that child were
already gone*: its planned per-GPU footprint (`_instance_footprint`, the same figure the
eviction ladder credits for a victim) is added back to the free VRAM of the cards it sits on,
it is neither an eviction candidate nor a pinned obstacle, and its pid still counts as ours in
the VRAM-holder attribution so a refusal cannot blame the model for its own reload. The
returned plan lists it *first* in `evict_model_ids`, and the manager stops it there -- after
the plan exists, before the spawn. A refusal raises with the numbers, appends "the running
instance of X was left loaded with its previous settings; nothing was unloaded", and the child
keeps serving. If the resident died while the caller waited for the load gate (D29) the hint
is dropped and it is an ordinary load.

The credit is the estimate, not a measurement; the truth is whatever the driver releases when
the child exits, and a plan made on the estimate meets the same one-retry transient-OOM path
(`_start_with_retry`) a post-eviction plan does.

**Also: `max_ctx_that_fits` is computed on the per-layer geometry.** A refusal's "reduce
context to N" walked the uniform per-token formula, which D22 established is wrong for half the
library: an iSWA model was offered a 4k window when 65k fit, a hybrid a quarter of what it could
have. `max_ctx_for_budget_geometry` walks the context ladder against `kv_alloc_bytes` -- the
number a load is actually charged -- so the offer is one the next load accepts. The uniform
formula remains only for metadata that cannot support a per-layer answer.

**What pins it.** `tests/unit/test_planner_reload.py` (the footprint is credited back; a pinned
resident is not its own obstacle; the resident pid is ours in a refusal; a reload still evicts
other idle models when it must; a device-override reload credits that device; the geometry
walk beats the uniform figure for Gemma-4 by 8x and its offer re-plans successfully),
`tests/unit/test_load_retry.py` (a refused forced reload stops nothing; the planner is told
`reload_of`; a plain load never passes it).

---

## D31 -- `data_dir` is never inside config.yaml; a named config file lives in its data dir

**Problem.** D25 says the data directory has one story -- `SF_DATA_DIR`, else `<repo>/data` --
but `Config.save()` wrote every field, `data_dir` included, and pydantic-settings ranks
constructor arguments above the environment. So the moment Setup saved anything, the file
carried `data_dir: <wherever this process was>` and that value outranked `SF_DATA_DIR` on the
next load. Two consequences, both silent: `local-env.bat` (the documented way to point a
checkout at an existing data directory) stopped working after the first save; and copying an
old install's `config.yaml` into a new checkout re-pointed the whole install -- registry, engines,
logs, downloads -- back at the old data directory. Verified on this box with the real 0.1.0 file:
`SF_DATA_DIR=E:/should_win` lost to the file.

**Decision.**

* **`data_dir` is not persisted.** `Config.UNPERSISTED_KEYS = {source_path, data_dir}` is what
  `to_yaml_dict()` excludes, so no dump, save or `apply_overrides` round-trip carries it, and
  `apply_overrides({"data_dir": ...})` refuses with a pointer to `SF_DATA_DIR`.
* **On load, a `data_dir` key in the file is ignored** -- with one WARNING naming the value in the
  file and the directory actually used, when they differ. It got there from an older build's
  save; the warning is the whole migration.
* **The data directory of a load is `resolve_data_dir()`:** `SF_DATA_DIR` if set; else, when the
  config file was *named* (`--config`, `SF_CONFIG`), the directory the file lives in; else the
  checkout / platform default. The second rule is what keeps every spawn coherent: the tray, the
  watchdog and autostart all pass `--config <data_dir>/config.yaml`, so a child without the
  environment lands in the same data directory as its parent -- which is what the file's own
  `data_dir` key used to do, without the trap. The watchdog's own loader applies the same rule.
* **`config.yaml` therefore lives in the data directory, by construction.** A config file kept
  elsewhere and pointed at with `--config` makes *that* directory the data directory (unless
  `SF_DATA_DIR` says otherwise). The test harnesses that used to save the file beside the data
  dir now save it inside, which is the production layout.

**Also in the same commit, because a stranger's file hits them first:** every port is bounded
(`server.port: 70000` used to reach `socket.bind` as an `OverflowError` traceback from the very
preflight whose job is "a sentence instead of a traceback"), every count/timeout has its sign
checked, `logging.level` is a `Literal` (case-insensitive, `warn` accepted) instead of a string
that silently downgraded a typo to INFO, `mcp.path` is normalised to a rooted route (a bare
`mcp` made the Starlette mount assert, which the app swallowed as "MCP not mounted" -- so MCP was
absent, the PIN was never enforced and the banner advertised a 404), `models.dir` naming a file
is refused, unknown keys are ignored *loudly* (one WARNING listing them), an empty
`config.yaml` is treated as missing (WARNING + regenerated) instead of "every setting silently
default forever", and `save()` fsyncs the temp file before the rename and keeps the previous
file as `config.yaml.bak`. `update.repo` defaults to `null` and the shipped placeholder is
treated the same, so the self-update check reports "not configured" without a network call.

**What pins it.** `tests/unit/test_config_hardening.py`; `tests/unit/test_updater.py` (the
unconfigured check makes no request); `tests/unit/test_watchdog.py` (harness layout).

---

## D32 -- On an open install, routes that change the box need a local caller or the PIN

**Problem.** The shipped default is `server.host: 0.0.0.0` with no `server.api_key`, and
`check_request` returned unconditionally when no key was set. So on the default install anyone
on the LAN or tailnet could, with no credential, `PATCH /api/config` (set `server.api_key`
themselves and lock the owner out; set `hf.token`; disarm `mcp.pin_required`), delete GGUF files
(`DELETE /api/models/{id}?delete_files=true&confirm=true`), install an engine or an app update,
restart the process, queue downloads and kill processes. Meanwhile the MCP `set_config` tool --
same capability, same process -- demanded the PIN. The `confirm=true` flags were footgun guards,
not authorisation. WP17 F4 made the Setup checklist *say* this; it did not close it.

**Decision.** *Reads, inference and residency stay open; changing the box does not.* When
`server.api_key` is unset, a mutating request to `/api/config`, `/api/restart/*`,
`/api/engine/*`, `/api/update/*`, `/api/vram/reclaim`, `/api/downloads*`, or a `DELETE` under
`/api/models/`, `/api/adapters/`, `/api/virtual-models/` is accepted only from a caller on this
machine (loopback peer, or an in-process call with no peer -- the GUI invoking a handler
directly) or with the MCP PIN, sent as `X-MCP-Pin` or as the bearer token (which is how `sfctl`
already sends it). Anything else is **403 `remote_admin_requires_credential`** with a message that
names the two ways in and the setting that lifts the rule (`server.api_key`). With a key set,
nothing changes: the key is the credential everywhere, as before.

Not guarded, deliberately: `/v1/*`, every `GET`, load/unload/unload-all/pin/test/benchmark,
per-model settings, scans, virtual-model creation. JIT loading from any client on the LAN is the
product (LM Studio parity), and a per-model setting is bounded by `ModelSettings` validation and
the engine's flag allow-list.

**Limits, stated.** A peer-address check trusts whatever is on loopback, which behind a reverse
proxy is the proxy: put a proxy behind `server.api_key`. The GUI's own control channel is a
WebSocket, which the same-origin policy does not cover; the gate now refuses a browser upgrade
whose `Origin` host differs from the `Host` header (a page on any site the operator visits could
otherwise drive the panel on `http://<lan-ip>:8080`), with a log line naming the fix for a proxy
that rewrites `Host`.

**Addendum (2026-08-22): the panel applies the same rule.** The GUI calls the box-changing code
in-process (no route, no auth middleware), so on the default install every action above was one
click away for any LAN host on `:8080`. Now each such GUI action -- config saves (every path goes
through `apply_config_updates`), engine install/activate, restarts, VRAM reclaim, lease release,
pin and saved settings (per the D41 addendum), deletes, download queueing, plus the GUI-only
URL-handler and autostart registrations -- runs `require_local_admin`, which with no
`server.api_key` accepts only a loopback viewer (from NiceGUI's client peer) and otherwise refuses
with the same `remote_admin_requires_credential` text. The Setup tab withholds the PIN's reveal
and copy from that viewer too, as `/api/mcp/info` already did. Reads, chat, load/unload stay open;
with a key set, the key is the credential as before. Behind a reverse proxy the peer is the proxy
-- the limit stated above, same answer: put the proxy behind `server.api_key`.

**Also in the same commit.** Load arguments are validated once, in `ModelManager.load` (every
caller): `ctx_size` and `parallel` must be positive and bounded, `kv_cache_type` must be one of
the known types -- `0` used to mean "default" by accident and `-1` reached `--ctx-size -1`.
`ModelSettings` refuses counts of 0, negative device indices and an `engine_tag` with path
characters, and `EngineManager.engine_dir` refuses any tag that is not one plain path component
(the install route's body named a directory under `engines/`). A `messages` element that is not
an object is a 400, not a 500. The non-streamed completion decrements `active_requests` in one
`finally` (a cancellation used to leave it stuck, blocking TTL unload and eviction), and a read
timeout there is a 504 `upstream_timeout` naming `server.request_timeout_s`. `mcp.enabled: false`
really leaves the endpoint unmounted. The MCP `set_config` tool live-swaps the `mcp` section like
the HTTP route; the MCP `delete_model` uses the same "is anything serving these files" guard as
the HTTP route and lists the virtual models removed with the base. `DELETE /api/models/{id}` on
an unloaded model no longer 500s on `supervisor.all()`, a method that never existed. The
image-URL SSRF guard resolves once and connects to the vetted address with the original `Host`
and SNI (the DNS-rebinding TOCTOU, WP17 open item 2).

**What pins it.** `tests/unit/test_api_hardening.py`, `tests/unit/test_vision_fetch.py`,
`tests/unit/test_gui.py` (websocket origin), `tests/unit/test_mcp_access.py` (unchanged: the PIN
still does not reach `/v1` or `/api` reads when a key is set).

---

## D33 -- Bind first, boot after; the boot has phases and every request but liveness waits for the index

**Problem.** Uvicorn binds the port only after the lifespan's startup half returns, and that half
ran the library scan, the orphan sweep, `ensure_engine` (on a fresh box: a ~600 MB download), the
manager start and the download resume. Until all of it finished, `/health` was connection-refused:
the tray said "Starting..." with nothing to show, the watchdog's restart timed out at 120 s on a
cold library, OpenClaw retried into a closed port, and a fresh clone's very first start looked
hung for minutes with no way to ask it what it was doing (WP12 left this as the remaining piece of
"every fresh-box case ends in the Setup tab").

**Decision.**

* **The lifespan yields at once.** It creates the HTTP client, a `BootStatus`, and one background
  task (`_boot`) that runs the slow half in order -- `scanning models` -> `sweeping orphaned
  engines` -> `checking engine <tag>` (`installing engine <tag>: <step> <n>%` while it downloads)
  -> `starting model manager` -> download resume -> `ready`. Each step is individually non-fatal,
  and `finish()` always runs (a failure records `failed: <why>`; a shutdown mid-boot records that
  too), so nothing waiting on the boot can wait forever. Shutdown cancels a boot still in flight
  before the ordinary teardown.
* **`/health` carries `boot: {phase, ready, elapsed_s, error}`** and, until ready, `can_serve:
  false` with `cannot_serve_reason: "still starting (<phase>) ..."`. `status` stays `ok` -- the
  process is alive, which is what liveness pollers ask -- so the tray, the watchdog and the
  `--open` waiter attach as soon as the port answers, and can now show *what* it is doing.
* **Every request except liveness and the docs waits for the first library scan** (the auth
  middleware, bounded by `SCAN_WAIT_S` = 60 s), so a client that connects the moment the port
  answers is not told the library is empty or that its model does not exist. `ModelManager.load` /
  `ensure_loaded` additionally wait for the *whole* boot (bounded by `gateway.load_timeout_s`):
  a JIT load during an engine install waits for the engine rather than failing with "no engine",
  and the streaming path's keep-alives cover the wait. After the bound the ordinary errors apply.
* **The Setup tab shows the phase.** While the boot is installing the engine, the checklist's
  engine row reads the live progress and offers no second Install button (which would have raced
  the first behind the per-tag lock).

**Also in the same commit.** A dead stderr can no longer take the process down through a log
line: the root stream handler detaches on failure instead of printing a traceback to the stream
that just failed (which is how `ValueError: I/O operation on closed file` escaped from
`log.info`), and under `pythonw` no stream handler is installed at all; both uvicorn servers use
`log_config=None` so their own loggers go through the same handlers. The GUI's uvicorn server has
a `timeout_graceful_shutdown` (its signal handler ran first on Ctrl+C and waited without bound
for every NiceGUI websocket, so one wedged browser tab held the whole process). `SF_SUPERVISOR`
is honoured only when a live tray is this process's direct parent, and it is never inherited by
the watchdog or by the replacements the watchdog spawns (a watchdog-spawned server used to exit 75
into the void on its next restart). The API's watchdog-restart client outlives the watchdog's own
120 s budget, so a slow cold start no longer produces two replacements. On Linux, `llama-server`
children are launched through a tiny `PR_SET_PDEATHSIG` shim (a separate single-threaded
interpreter that sets the flag and execs, not `preexec_fn`), the POSIX half of D23. The orphan
sweep re-verifies a pid's identity right before killing it, and the crash watcher tears down a
child that `stop()` overtook while `create_subprocess_exec` was in flight. A model root that is not
a directory right now (a dropped drive) keeps its models in the index as `stale` instead of
removing them, and the TTL sweeper unloads an instance only when its file is *removed* -- its root
was walked and it was not there -- never when it is merely unreachable (WP17 R3).

**What pins it.** `tests/unit/test_lifecycle_hardening.py` (health during boot, a listing waits
for the scan, shutdown mid-boot, the manager waits for the gate, the safe handler, the pdeathsig
prefix, the reclaim recheck), `tests/unit/test_restart_handover.py` (stale supervisor variable,
children never inherit it), `tests/unit/test_registry_sticky.py` (unreachable vs removed; the
sweeper), `tests/unit/test_gui_setup_tab.py` (install phase, no second button),
`tests/unit/test_startup_resilience.py` (readiness after the boot).

---

## D34 -- Process identity is read through venv launcher stubs

**Problem (seen live, WP13, 2026-08-19 04:46).** On Windows a virtual environment's
`Scripts/python.exe` -- the one `uv venv` and `python -m venv` both install, the one every
launcher, the tray and `sys.executable` name -- is a 270 KB *redirector*: it starts the real
interpreter as its child with the same arguments, waits, and the two are tied by a job object, so
killing the stub kills the interpreter. Two D21/D28 rules were written for a tree without the stub:

* The watchdog kills the server's process tree with only its **own** pid excluded. Under the stub
  the watchdog is the server's *grandchild*; the tree kill took its stub parent, the stub's job took
  the watchdog, and `POST /restart` ended with the server dead, the watchdog dead and nothing
  spawned -- the exact outcome D21 was written to prevent, one process further up. Reproduced live
  on 1252/1253: the watchdog log ends at `killing pid N`.
* "The tray launched this server" was decided by looking at the server's *direct parent*, which
  under the stub is a redirector whose argv is the server's own. So the watchdog would not defer to
  the tray, and the new `supervising_tray_is_alive` gate would never see the tray -- both halves of
  D28 quietly off on the deployment they were made for.

**Decision.** *A process's launcher is the nearest ancestor whose argv (past the executable)
differs from its own.* `watchdog.server.launch_parent` and `core.ports.supervising_tray_is_alive`
walk up through same-argv ancestors (bounded, with the pid-reuse guard at every hop) before asking
"is this a tray". And the watchdog's tree kill protects `own_launcher_chain(root)`: its own pid
plus every ancestor of its own between it and the target root -- never the root itself, and never
its own descendants (the next server it spawns is one, and the next restart must be able to kill
it). Verified live after the fix: kill pid 26116 -> `spawned the replacement server (pid 25032)`
-> `POST /restart finished: ok=True`; one server on 1252/8098, the watchdog still on 1253, the old
child gone.

**What pins it.** `tests/unit/test_restart_handover.py::TestKillProcessTreeExclusion` (the chain
protects the direct parent and never the root; `launch_parent` sees through a same-argv stub and
refuses a recycled pid), and the live record above.

---

## D35 -- "Is anything listening?" is answered by connecting, and a port conflict names its port

**Problem.** The first `POST /api/restart/server` after switching the rig to V2 left the rig
without a server for two minutes and then blamed LM Studio. Serve drained, exited 75 and (D28/D34)
deliberately left the watchdog running on `0.0.0.0:1235` for the replacement to adopt. The
replacement's `inspect_running_watchdog()` first asked "is anything on 1235?" by trying to **bind
`127.0.0.1:1235`** -- and on Windows that bind *succeeds* beside a wildcard listener unless the
listener set `SO_EXCLUSIVEADDRUSE`. Verdict: "nothing is listening on port 1235"; the watchdog was
never asked `/health`; adoption was skipped; the wildcard-bind conflict check then correctly said
1235 was in use, and serve exited 3. The tray, which rightly never crash-respawns a port conflict,
assumed the conflict was on **1234**, waited its 120 s grace watching a port that was free, and
reported "Port 1234 is held by another program (LM Studio?)".

**Decision.**

* `ports.port_has_listener(port, host)` **connects**; `inspect_running_watchdog` uses it for the
  "nothing there" gate. Binding answers "can *I* take this address", connecting answers "is someone
  *serving* here" -- different questions, and only the second one is the adoption question. Pinned by
  a test that starts a real `0.0.0.0` listener and asserts the probe gets past the gate.
* The tray's port-conflict path no longer assumes the server port. While the grace runs, if the
  server port is bindable the child is respawned after `PORT_CONFLICT_RETRY_DELAY` (5 s), bounded by
  `MAX_PORT_CONFLICT_RESPAWNS` (3; the counter resets once the server is RUNNING) so a port that is
  genuinely held elsewhere still ends in a report, not a spawn loop. At the deadline the report is
  built from a **fresh probe of all three ports** and names the port that is really taken and its
  holder ("Port 1235 (watchdog) is held by python.exe (pid 25684)"); the "LM Studio?" line is only
  the fallback when nothing can be named.

**Why this was not caught earlier.** The scratch-data-dir restart tests ran serve and watchdog fresh
in the same process tree; the failing case needs a watchdog that *survives* the previous serve --
which is exactly what D28/D34 made happen for the first time on the rig itself.

Tests: `tests/unit/test_ports_preflight.py` (wildcard listener), `tests/unit/test_tray.py`
(retry, bound, report names the real port).

---

## D36 -- The catalog answers "which GPUs, at what quality", and a load never interrupts a stream

**Problem.** Four faults, all visible on the live rig on 2026-08-19, and each of them made the
others harder to see. What the user wanted instead was one sentence: *"these should be the optimal
settings to run on either the 5090s, the 3090s, a single 5090, or all"* -- and, on what to assume
about the machine, *"quality is more important than speed; when possible get max quality on dual
5090s (assume you can fill them both) and dual 3090s (assume both free)"*.

*A loaded model's own VRAM was counted against it.* `HauhauCS/Gemma4-31B-QAT-...-Q4_K_M` (17.4 GB,
`gemma4` iSWA) was resident at ctx 262144 f16 on `[1, 0, 2]`, with the four GPUs at 5.6 / 7.4 / 6.5
/ 22.9 GiB free. Its own catalog rows were computed with `loaded=<everything including itself>`, so
the model that *was* loaded was told it fitted only at 262144 with a **q4_0** cache spread over
three cards:

```
16384  dev=[1,3]   f16  np=1  gen 34.3        131072 dev=[1,3,2] q8_0 np=1
262144 dev=[1,3,2] q4_0 np=1  gen 32.8  <- RECOMMENDED
```

A reload frees its allocation before the replacement takes any, so those rows were judged against
37 GB the row itself would release.

*The per-hardware view was hard-coded, live, and used a second rule.*
`ModelManager.PLACEMENT_MODES` listed `(0, 1)`, `(2, 3)` and "all" as literals -- no single-GPU
mode, and false labels on any other box. Each was planned against **live** free VRAM, so "what can
this model do on the two 5090s" was answered as "...given whatever is on them this second". And it
asked the planner for the largest context that fits, which is not the rule `/api/catalog` used --
so the two surfaces could recommend different loads for the same model on the same hardware.

*No surface looked at KV cache quality.* The auto ladder walked `f16 -> q8_0 -> q4_0` over matched
K/V pairs and the recommendation took the largest window, so **262144 on a q4_0 cache outranked
131072 on f16**. That is backwards for this box.

*And nothing said who was doing what.* Between 21:11 and 21:14 an external client loaded a 27B at
32768 on `[1, 0]`, then the 31B at 262144 on `[1, 0, 2]`, then fetched `/profiles` for every model
in the library (three planner walks each, at INFO). Not one log line named a requester, and nothing
stopped a `test_model` call from doing a full planner-sized load, on whatever cards were free,
while other agents were mid-conversation.

**Decision.**

**1. A resident model's rows are credited with its own footprint.** `catalog.CreditedProbe` adds
`Planner.instance_footprint(instance)` back to each GPU's free bytes and the entry is planned with
itself removed from `loaded` -- exactly the view D30's `reload_of` takes when the same reload is
really performed, so the table and the load cannot drift apart. The credit reaches
`slots_for_plan` too, which measures capacity off the planner's own probe: a credited fit with an
uncredited capacity would have advertised one slot. `_instance_footprint` became public
`instance_footprint` because three surfaces now credit the same figure.

**2. Hardware modes are derived, idle, and ordered by what is asked for first.** New
`core/placements.py`. `hardware_modes(gpus)` reads the inventory: `dual_<best class>`,
`dual_<second class>`, `all_gpus`, `single_<best class>` -- on this rig `dual_5090` `[0,1]`,
`dual_3090` `[2,3]`, `all_gpus` `[0,1,2,3]`, `single_5090` `[0]`, deduplicated on the device set so
a two-card box gets one dual mode rather than two names for it. Each mode is planned against **its
own cards, idle** ("assume you can fill them both"); `headroom_fraction`, `reserved_mb` and
`excluded_devices` still apply, because those describe memory that is never ours. What stands in
the way *right now* is reported separately -- `fits_now` (planned at exactly the slots `load_args`
asks for), `would_evict`, `fits_now_ctx` -- plus a `ranking` of `fastest` / `largest_context` /
`cheapest`.

`placements[0]` becomes the entry's `recommended`: a complete load recipe naming the GPUs, with
`recommended_basis` reading `2x RTX 5090: f16 KV, highest ctx 131072, 1 slot`. The per-context
table stays as the drill-down and its flag is renamed `recommended` -> `best_now`, which is the
narrower claim it was always making: "this row loads on the machine exactly as it stands".

Measured, reference rig, 17.4 GB Gemma-4 31B: `dual_5090` 131072/f16, `dual_3090` 65536/f16,
`all_gpus` 262144/f16, `single_5090` 32768/f16 -- no quantized cache anywhere, where the live
catalog had recommended 262144/q4_0.

**3. Quality first, and the KV ladder stops at a cache that works.** One function,
`catalog.choose_row`, serves the per-context table and every placement. Order: **the best KV cache
quality that reaches the context floor** at one slot or more, then the highest context at that
quality, then whatever slots that placement sustains -- reported, never bought.

The auto ladder is now `f16/f16 -> q8_0/q8_0 -> q8_0 K + q4_0 V`. **Symmetric `q4_0` is gone from
every automatic path.** K and V are not equally sensitive: llama.cpp discussion #23470 measures a
q4_0 **K** cache alone dropping Qwen2.5-7B to **11.7%** token agreement with its f16 self, a q4_0
**V** cache alone as nearly free, and the matched `q8_0/q8_0` pair at KL 0.0018. So fanning out
over matched pairs skipped the one useful cheap rung and offered the one that ruins the model --
and because a q4_0 cache reaches the biggest window, that was the rung the catalog recommended. A
q4_0 K cache remains reachable by asking for it explicitly, like every other explicit value.

Families differ by a factor of ten, and `core/kv_sensitivity.py` carries the measurements (KL over
top-40 logprobs, ~250k tokens, against a BF16 GGUF with an f16 KV cache;
`localbench.substack.com/p/kv-cache-quantization-benchmark`):

| Family | q8_0 KV | q4_0 KV | Verdict |
| --- | --- | --- | --- |
| Gemma-4 31B dense (`gemma4`) | 0.108 | 0.524 | sensitive |
| Gemma-4 26B-A4B MoE (`gemma4`) | 0.377 | 1.088 | sensitive |
| Qwen 3.6 (`qwen35` / `qwen35moe`) | 0.024 | 0.039 | tolerant |

A tolerant family may take `q8_0` when it buys a **full doubling** of the window; a sensitive one
never does, and **every unmeasured architecture is treated as sensitive**. Three measurements on
two families do not describe a library of forty models, and guessing "tolerant" is the guess whose
failure mode is a server that quietly answers worse. Gemma's iSWA layout is the plausible reason it
minds: only every sixth layer holds the full window, so each retained KV element carries more of
the model's memory of the conversation.

D20's rule survives as `planner.preference: "throughput"` -- the largest window at or above the
floor, preferring one that also sustains two slots. It is right for a host serving many short
conversations. The default is `"quality"`, and the Setup tab exposes the switch.

A record that *pins* `kv_cache_type` (the two Gemma-4 QAT records on this rig pin `q8_0`) gets a
`quality_notes` entry naming what the pin costs, and every placement carries an `if_unpinned` block
showing what the same cards reach at f16. Nothing here rewrites a saved setting: an explicit value
is honoured verbatim, and the only correct action is to show the size of the choice.

**4. `devices` is a load argument.** `load_model(..., devices=[0, 1])`, `POST
/api/models/{id}/load` and `ModelManager.load` accept a one-shot placement, applied as a
`device_override` on a *copy* of the record so the persisted settings are never touched. A CUDA
index this box does not have is a `400` naming the parameter, validated before the planner or the
supervisor is reached. `kv_cache_type_v` rides the same path, for the ladder's asymmetric rung; it
appears in `load_args` only when it differs from K, because the tool defaults V to K.

**5. Busy-aware loading and testing.** Three parts:

* **Every load carries a `source`** -- `"mcp:load_model"`, `"jit:/v1/chat/completions"`, `"gui"`,
  `"autoload"`, `"benchmark"`, `"restart-resume"`... It is stamped on `InstanceInfo.loaded_by` (so
  `/api/status`, `server_status` and the dashboard show it) and carried into the `load planned`,
  `model_spawn` and `model_ready` log lines. "A 262144-token model appeared on three GPUs" is not a
  diagnosable event without a requester.
* **The eviction ladder never kills a busy model.** It already skipped `active_requests > 0`; what
  was missing is that the *refusal* now says so. A rejection blocked by a serving model carries
  `busy_models` (id and in-flight count), `retry_after_s = 15`, and a suggestion naming it with
  "pass force=true to evict it anyway". `force=true` is the only override and a JIT load can never
  set it: an inference request arriving mid-stream for somebody else must queue or be refused,
  never win by killing the stream. A refusal that is *not* about a busy model carries no
  `retry_after_s`, because "try again later" is bad advice when nothing is going to change. An
  instance that is still `loading` is not an eviction candidate either -- it has not taken the VRAM
  its plan promises, so evicting it frees a figure that does not exist yet.
* **`test_model` is one-at-a-time, idle-only, small, and leaves the rig as found.** A second
  concurrent call is refused rather than queued (a queued smoke test answers about a server that
  has since moved). Any instance serving a request, any load in flight, or a running benchmark
  refuses the call with `retry_after_s`. A cold model is loaded at
  `min(models.default_ctx, n_ctx_train)` with **one** slot -- a canned one-sentence prompt proves
  nothing extra at 262144 -- and unloaded again unless `keep_loaded=True` or it was already
  resident. The result says what it did: `loaded_for_test`, `unloaded_after`, `ctx_size_used`. The
  docstring says out loud that this is a smoke test and `load_model` is how you pre-warm.

`/health` and `server_status` gain `busy: {active_requests, busy_models, loading, testing}`, built
from in-memory state only -- the watchdog polls `/health` constantly, so it must not touch NVML or
a child. The MCP instructions tell an agent to read it before loading or testing on a shared box.

**Also.** `placement_profiles` and the placement report run a `Planner(log_plans=False)`. Planning
is not loading (D16/D20 made that rule for the catalog); one `/profiles` sweep of the library was
several hundred INFO lines describing loads nobody requested.

**Cost, measured.** A 33-model catalog against four hardware modes builds in **806 ms** (was ~150
ms), behind the existing 20-second cache and off the event loop, with a new INFO line above
`SLOW_BUILD_MS = 1000`. The compact `list_models` payload roughly doubles per model. It is held
down deliberately: the non-recommended modes carry settings and devices but **no `load_args`**
(repeating one recipe per mode costs ~40% of a compact entry to describe four loads of which at
most one happens), `would_evict` collapses to a count, and the default `limit=25` stands. The
budget test is re-anchored with that reasoning written into it.

**What pins it.** `tests/unit/test_placements.py` (the four modes and their dedupe on other
inventories, each mode against its own idle cards, `fits_now` / `would_evict`, the rankings, the
pinned-KV pair, and that no placement ever writes back to a record),
`tests/unit/test_catalog.py` (the credit and that another model does not get it, the quality rule's
branches, both KV-sensitivity verdicts, the throughput preference, `best_now`),
`tests/unit/test_busy_loads.py` (the requester on every load, a busy model is never evicted, the
refusal names it, `force` is the one override, `busy_snapshot`, and every `test_model` rule),
`tests/unit/test_load_retry.py` (`devices` is one-shot and never persisted; a bogus index is a
structured 400), `tests/unit/test_gui_models_tab.py` (the "Optimal settings" lines).

**What remains.**

* **The KV numbers are three measurements on two families**, from one published benchmark, and this
  rig has reproduced none of them itself. The conservative default (unmeasured = sensitive) is what
  makes that acceptable; measuring a third family is the next thing that would improve it.
* **`fits_now` is an estimate of an estimate.** It plans against live free VRAM at build time and
  the catalog is cached for twenty seconds, so a `true` can go stale exactly as `fits` always
  could. The refusal path is what makes that safe, and it now carries `retry_after_s` when the
  cause is transient.
* **The per-context table still shows the planner's own minimal placement**, so "8 slots at 16384
  on two 5090s" is visible through `placements` but not in `options`. Giving every context tier a
  per-mode row would multiply the payload by four to answer a question `placements` already
  answers.
* **`busy` cannot see a request that has not reached the supervisor yet.** A load and a request
  racing inside the same millisecond can still interleave; D29's gate bounds the damage, and
  nothing here promises more than "the box was idle when we looked".

---

## D37 -- How many slots are worth running, and loading at exactly the context you asked for

**Problem.** Two things the server could not say, and a user's sentence that named both:

> *"do research and implement recommended parallel for processing (example benchmark); also include
> a Load Recommended option, for 64k, 128, 256, 512k. So it can simply specify the model and context
> needed, and the server works the rest, or returns an error if it can't load the requested context
> for some reason."*

*The slot count was arithmetic pretending to be advice.* D17 gave every placement a `max_parallel`
-- the smaller of an exact VRAM bound and a **knee** derived from memory bandwidth -- and said so
out loud: `CTX_FILL_FRACTION = 0.5` and the MoE derate of 0.5 are "deliberate approximations in the
safe direction, not measurements -- the real curves want a benchmark this rig has not run". That
number then went into `load_args.parallel`, so every catalog row was quietly advising a slot count
nobody had ever checked. `scripts/bench_parallel.py` existed to check it and had to be driven by
hand against an already-loaded model.

*And loading meant knowing the hardware.* Every path into a load was shaped around "which cards, at
what settings". An agent whose actual problem is "my transcript is 200k tokens long" had to read a
table, pick a placement, and hope. Worse, D14's context ladder is a *halving* ladder: ask for a
window that does not fit anywhere and you silently get half of it, which for a transcript-sized
request is a failure discovered mid-conversation.

### The research

Batch-1 decode is memory-bandwidth bound. Each step streams the active weights through the memory
system **once** regardless of how many sequences are in the batch, then reads each busy slot's KV
cache on top. So while weight traffic dominates, N busy slots amortise one weight read across N
tokens: aggregate throughput rises close to linearly and per-slot throughput falls slowly. Once the
N slots' KV reads match the weight read, another slot buys nothing and costs VRAM and latency --
D17's knee, `active_weights / (ctx_fill * kv_bytes_per_token)`.

Sources, all of which say the useful slot count is workload- and hardware-specific:

* <https://github.com/ggml-org/llama.cpp/discussions/4130> -- llama.cpp's own explanation of why
  continuous batching scales the aggregate.
* <https://markaicode.com/architecture/llamacpp-system-design-architecture-1158/> -- a system-design
  writeup measuring roughly **3.8x aggregate** over sequential decode from slot batching on a single
  T4.
* <https://manpages.debian.org/testing/llama.cpp-tools/llama-server.1.en.html> -- `--parallel`,
  `--cont-batching`, `/slots`, and the `/metrics` counter `llamacpp:n_busy_slots_per_decode`.
* <https://www.promptsicle.com/tips/boosting-llama-server-performance-with-batch-settings/> --
  the `--batch-size` / `--ubatch-size` dimension that sits underneath all of it.

MoE complicates it: expert fan-out grows with batch (at batch N roughly
`min(N * n_expert_used, n_expert)` experts are touched), so weight traffic stops being flat and the
knee arrives sooner. D17 derates it by half. That is still a guess, and a guess a measurement
replaces.

**Quality is not involved.** A slot count changes nothing about the answer a model gives; what each
conversation gets is `ctx_per_slot`, and that is per slot by construction (D4). "Recommended
parallel" is a throughput-and-latency decision only, which is why it can be benchmarked and why it
never touches the quality-first KV choice (D36).

### Decision

**1. `recommended_parallel` beside `max_parallel`, everywhere.** `max_parallel` is how many slots
**fit**; `recommended_parallel` is how many are **worth running**, and it is the number
`load_args.parallel` now asks for -- on every `options` row, every `placements[*].optimal` and the
entry's `recommended`. `fits_now` is planned at that same number, so the table still describes
exactly the call it hands the caller. `recommended_parallel_basis` is `"measured"` or `"estimated"`,
and `"measured"` is meant literally: a sweep on other cards, or at another context, is not used,
because the knee is set by the KV bytes a busy slot reads per step.

**The rule** (`core/parallel.py`): the largest level in 1 / 2 / 4 / 8 whose per-stream rate is still
at least **65%** of the solo rate **and** whose aggregate is at least **1.15x** the level below,
walked upward and stopping at the first failure. Stopping is the substantive part -- past the knee
the aggregate flattens, so a higher level can still beat its own depressed predecessor by 15%, and
promoting it would mean the run arguing against itself. The two thresholds are a stated *priority*,
not a measurement: aggregate can always be bought with per-stream latency, and this server's answer
is that a conversation at under two-thirds of its solo speed is one the user notices.

**With no measurement, `recommended_parallel` equals `max_parallel`,** because D17's knee is already
folded into `max_parallel`. That is written down rather than hidden: the field earns its keep the
moment a run exists, and until then the compact catalog view drops both keys so they cost nothing.

**2. The parallel benchmark** (`core/parallel_bench.py`), productising the D17 harness. It loads the
model **once** at the placement being measured with as many slots as it holds, then fires N
concurrent non-streamed completions for each N and records per-stream t/s (median of the streams'
own rates, not the aggregate over N -- one straggler would otherwise read as a knee), aggregate t/s,
p50/p95 latency, and a row per level in the new `parallel_observations` table (migration 005).

Three method decisions:

* **One load for the sweep.** Reloading between levels measures four cold caches and spends most of
  the run on loading. The one load asks for the *maximum* slots, and levels above what was launched
  are reported as **not measured**: N requests against fewer than N slots measure a queue.
* **Unique prompts per stream.** llama.cpp routes by prompt similarity (`--slot-prompt-similarity`,
  which D17 raises above one slot), so identical prompts would land several streams on one slot's
  prefix cache and the level would report the cost of a cache hit.
* **The engine's decode counter is the control.** A client that sends 8 requests to a 1-slot server
  still gets 8 answers, just serialized, and no throughput table can tell those runs apart. Each
  level takes the delta in `llamacpp:n_decode_total` and reports `completion_tokens / decode_steps`
  as `achieved_batch`. The `n_busy_slots_per_decode` gauge is recorded too but is *not* the control:
  it is a cumulative average over the child's whole life, so every earlier level drags it down. A
  run whose batch never rose says so in its notes.

It refuses while anything is serving, loading, testing or benchmarking (D36's rule, and here the
contention *is* the measurement), shares the placement benchmarker's one lock through a new
`Benchmarker.exclusive()`, is cancelable between levels, and leaves the rig as it found it: a model
it loaded is unloaded, a model that was resident is reloaded with the plan it had.

**3. `load_recommended(model, ctx)`.** Name the model and the window. The manager walks the hardware
modes in headline order (`dual_5090` -> `dual_3090` -> `all_gpus` -> `single_5090`, or
`prefer_modes`), asks the planner for **exactly** that context per slot under the quality-first KV
ladder with `parallel = recommended_parallel`, and loads the first placement that fits. **Every mode
is tried with eviction off before any is tried with it on** -- D14's "a roomier window must never be
the reason somebody else's model is unloaded", extended from context rungs to hardware modes -- and
a busy model is never a candidate either way.

**This is the one load path that is strict about context**, and that is the whole point of it. A
window that does not fit is a `507` listing, per mode, the largest context that *would* work and
what is in the way, with `retry_after_s` only when a model that is serving right now is the cause.
Above `n_ctx_train` it is a `400` carrying the number that would be accepted. `kv_min` is the other
half of strict: "give me 262144, but not at the cost of the cache" refuses a placement that only
reaches the window by quantizing and walks on to one that can afford f16.

Surfaces: MCP `load_recommended` / `benchmark_parallel`, `POST
/api/models/{id}/load-recommended`, `POST /api/models/{id}/benchmark-parallel` (a background job on
the existing `/api/benchmark/jobs` machinery), `GET /api/models/{id}/parallel-observations`, and in
the Models tab a slot line per mode, a "Measure parallel" button per mode, and 64k / 128k / 256k /
512k buttons plus a free-form field. The MCP benchmark tool is **synchronous**: there was no
existing MCP benchmark job/poll pair to mirror, and adding two tools so an agent can poll something
it runs once per model is worse than one tool that answers.

### The example run

Measured 2026-08-19 on the reference rig, on a scratch instance (ports 1256/8102/1257, its own data
directory, engine `b10425` copied read-only) so the live server was never touched. Both 5090s were
busy serving the live rig's embedding models, so this used the free 3090s.
`Qwen2.5-1.5B-Instruct-Q4_K_M`, **one RTX 3090**, 8192 tokens/slot, f16 KV, launched with 8 slots,
512-token prompts, 192 generated tokens per request:

| N | per-stream t/s | aggregate t/s | p50 (s) | p95 (s) | achieved batch |
| --- | --- | --- | --- | --- | --- |
| 1 | 302.8 | 302.8 | 0.41 | 0.41 | 1.00 |
| 2 | 225.3 | 425.3 | 0.46 | 0.49 | 1.84 |
| 4 | 134.5 | 436.0 | 0.83 | 1.00 | 3.46 |
| 8 | 83.3 | 576.9 | 1.57 | 1.77 | 6.03 |

**`recommended_parallel: 2` (measured)** -- *"at 4 each stream drops to 44% of its solo speed (floor
65%)"*. **The estimate for this placement was 8.** Reproduced across three runs within 2%.

This is the whole argument for the work package in one table. `achieved_batch` rising 1.00 -> 6.03
proves the requests really shared decode steps. And the aggregate **never stops climbing** -- 8
slots move 1.9x the tokens 1 slot does -- while a single conversation collapses to 27% of its solo
speed. A rule that maximised aggregate would have picked 8 and every user would have experienced a
model three times slower than the card can run it. D17's knee, which is a bandwidth crossover,
lands at 8; the knee in the *useful* sense is at 2. Only a measurement could have found that gap.

The same model on **two RTX 3090s** at that placement's own optimal (32768/slot, f16) holds two
slots, so the sweep is two rows (301.7 -> 230.5 per stream, 301.7 -> 433.8 aggregate) and the answer
is `2 (measured)`, *"2 is the most this placement can hold"*, with levels 4 and 8 reported as not
measured. Afterwards `/profiles` showed `dual_3090` at basis `measured` and every other mode still
`estimated` -- the strictness above, working on live data.

**An incidental confirmation.** Before run B, `/profiles` predicted `dual_3090` at
`est_gen_tps 308.0` for this model at 32768/f16. Run B measured **301.7 t/s** at one stream on that
exact placement -- 2% out. D22's throughput estimator, with its 1.5 ms per-token floor, is doing
well on a case (a 1.5B, where the roofline alone claimed 927 t/s) that used to be its worst.

Live checks of the load path on the same instance: `{"ctx_size": 32768}` loaded at exactly 32768 on
`[0, 1]` with 2 slots and f16; `{"ctx_size": 65536}` against a 32768-token model returned the `400`;
`{"ctx_size": 12345, "prefer_mode": "dual_3090"}` loaded at exactly 12345 on `[2, 3]` with 6 slots.

**Two bugs the live run found that no unit test would have.** The busy re-check *inside* the
exclusive lock read the `benchmarking` marker that lock had just set for this very run, so every
sweep refused itself with a message about itself -- the first real run failed on it. And the
observation rows recorded a null `engine_tag`, because `InstanceInfo.engine_tag` is only set when a
record *pins* an engine, which is almost never; migration 005 stores that column precisely so a run
can be retired when the llama.cpp build changes, and the code was not keeping the promise. Both are
now pinned by tests that name the incident.

**`scripts/bench_parallel.py` is kept as-is**, not rewritten as a thin CLI. It is a standalone
single-file harness that talks to a *running* gateway over HTTP and needs nothing from this
codebase, which is exactly what makes it useful against a server this build does not control -- an
older install, a different machine, a hand-launched `llama-server`. Its header now points at the
in-server benchmark as the thing to use here.

### What pins it

`tests/unit/test_parallel.py` (the rule's branches, the walk-stopping-at-the-knee case, the
thresholds, the strict definition of "measured"), `tests/unit/test_parallel_bench.py` (the busy
refusal, the shared lock, the decode-counter control, leave-as-found in all three of its shapes, the
two live bugs), `tests/unit/test_load_recommended.py` (the mode walk, fits-now before eviction,
never a busy model, the trained-window 400, the refusal's per-mode detail, `kv_min` both ways),
`tests/unit/test_db.py` (the new table and its device filter), `tests/unit/test_catalog.py` and
`tests/unit/test_placements.py` (the column, that a sweep on other cards does not steer it, that
`load_args` follows the recommendation), `tests/unit/test_catalog_routes.py` and
`tests/unit/test_mcp.py` (the surfaces), `tests/unit/test_gui_models_tab.py` (the slot line and the
context buttons).

### What remains

* **One model measured, on one card.** A 1.5B is the *easy* case: its weights are small, so weight
  traffic stops dominating early and the knee is near. A 30B dense and a big MoE would test the
  interesting half of the curve, and the MoE derate of 0.5 remains entirely unmeasured.
* **The thresholds are a policy with no knob.** 65% and 1.15x are hard-coded. A host that genuinely
  wants maximum aggregate throughput (D20's `planner.preference: "throughput"` audience) should
  arguably get different ones, and does not.
* **A measurement never expires.** Rows carry `engine_tag` and `gpu_class` so a stale run *can* be
  retired, but nothing retires one yet: swap the engine for a build with different batching and the
  old sweep goes on steering the recommendation. The throughput table solved the same problem with
  `estimator_version` (migration 004) and this one should follow.
* **`load_recommended` re-plans between deciding and loading.** The mode walk plans, then
  `manager.load` plans again with the winner's arguments, so a VRAM change in that gap turns into a
  refusal rather than a wrong load. D29's gate bounds it; it is still two decisions where one would
  be better.
* **`ctx_size` is not remembered.** Asking for 262144 loads at 262144, and the next unqualified load
  goes back to the planner's ladder. That is deliberate -- this path never writes settings -- but a
  user who wants 262144 *every* time still has to pin `ctx_size` in the model's settings.

---

## D38 -- The engine's newer features, each one measured before it was switched on

**Problem.** `b10425` shipped a pile of things StudioForge was not using: MTP and n-gram
speculative decoding (`--spec-type` grew from two useful values to eleven), tensor parallelism
(`-sm tensor`), a host-RAM prompt cache (`-cram`), GPU-side sampling (`-bs`), an explicit unified-KV
switch. Two of them are large wins on this rig. One of them is a loss. Nothing in the codebase
could tell them apart, and worse, nothing could tell whether a flag it passed was even *read* --
D2 recorded `b10425` accepting the renamed `--draft*` family and silently ignoring it, which looks
exactly like a feature that does not help.

Everything below was measured on a **scratch** instance: the engine copied read-only out of the
live data directory, port 1258, the 3090 pair (which `nvidia-smi` showed idle), and every child
killed and verified gone afterwards. The live rig was never touched.

### 1. A flag is passed only when the active engine advertises it

`EngineFeatures` parses each build's own `--help` into `engines/<tag>/features.json`: the flag list
**and the value lists** -- `--split-mode {none,layer,row,tensor}`, `--spec-type`'s eleven types,
`--flash-attn [on|off|auto]` -- plus the defaults that decide what we must *not* re-emit
(`--spec-draft-n-max 3`, `--cache-ram 8192`, `--ctx-checkpoints 32`). Warmed at boot by
`ensure_engine`, readable synchronously next to the binary so the supervisor needs no dependency on
the engine manager, and readable *without spawning anything* by the capabilities report.

The important case is the one that is easy to get wrong: **"the help could not be read" is not "the
engine has nothing".** An unknown build advertises nothing and the launch falls back to the flag
surface that predates this gating -- a draft model still drafts, no new flag appears. Guessing
either way is how a feature silently stops working.

### 2. `spec_type: auto` -- MTP where it exists, n-grams where they pay, nothing otherwise

Speculative decoding is distribution-preserving: the draft proposes, the full model verifies,
rejected tokens are resampled from the true distribution. It is the rare feature that is pure speed
with no quality cost, so `auto` is allowed to turn it on by itself. The ladder:

1. `draft-mtp` when the GGUF carries `nextn_predict_layers >= 1` -- the model's own head, no second
   model, no extra VRAM;
2. `draft-simple` when a `draft_model_id` is attached (the previous behaviour);
3. `ngram-mod` for thinking and MoE models -- draftless, ~16 MiB of host state;
4. `none`.

Measured on **Qwen3.8-27B Q5_K_S** (`qwen35`, `nextn_predict_layers=1`), one RTX 3090, 8k context,
four *distinct* 256-token prose prompts, greedy, `cache_prompt: false`:

| `--spec-type` | tok/s | vs none | acceptance (`draft_n_accepted/draft_n`) |
| --- | --- | --- | --- |
| `none` | 37.75 | -- | -- |
| `draft-mtp`, n_max 3 | **50.70** | **+34.3%** | 0.528 |
| `draft-mtp`, n_max 4 | 47.48 | +25.8% | 0.446 |
| `ngram-mod` | 37.91 | +0.4% | no drafts emitted at all |
| `draft-mtp,ngram-mod`, n_max 4 | 47.05 | +24.6% | 0.446 (draft counts identical to mtp alone) |

On a code-rewrite turn the same model measured +95% with `draft-mtp` and +114% with `ngram-mod`.
That inversion is the reason for a ladder rather than one answer: the strategies are good at
different things, and `ngram-mod` is free when it is wrong. Combining them added nothing
measurable, so `auto` picks exactly one.

**`ngram-mod` clears the "does not slow a non-repetitive request by ~10%" bar with room to spare**
(+0.4%, and `timings.draft_n` is null on unseen prose -- it does not even try), so it ships on for
thinking/MoE models. On the 1.5B the same check gave parity on the first, cold request.

**Benchmarking trap worth writing down.** `ngram-mod` learns from what it has already generated.
Sending the *same* prompt three times measured **+751%** on the 27B and +20% on the 1.5B; four
distinct prompts measured +0.4%. Every ngram number in this section is from distinct prompts.

**`--spec-draft-n-max` is 3, not 16.** The constant here was 16 under a comment claiming that was
the b10425 default; the help text says `(default: 3)`. Depth is not free: at n_max 4 acceptance
fell from 0.528 to 0.446 and throughput with it, because every extra rejected token was verified
for nothing. The flag is emitted only for `draft-*` types -- the n-gram types read
`--spec-ngram-*-n-max` instead, and emitting it there would be a flag that looks like it does
something.

**Reading it.** `/props` is still not to be trusted (it reports `speculative.types: "none"` while
drafting). `/slots[].speculative` came back `true` for `ngram-mod` too, so it means "configured",
not "working"; only `timings.draft_n` / `draft_n_accepted` mean working. Both signals were read off
the scratch loads above; `/props` was not relied on for any of them.

**Amendment (2026-08-23): `auto` is off above four slots.** Every measurement above is a *single
stream* (`--parallel 1`), where decode is memory-bound: the weights are read to produce one token
regardless, so the drafted tokens are verified almost for free and the win is real. That reasoning
inverts under concurrency. A CrucibleForge run loaded Dark-Scarlett-27B at `--parallel 8` and `auto`
still chose `draft-mtp` (it saw the MTP head, not the slot count) -- but eight concurrent streams
already saturate the GPU, so the drafted-then-rejected tokens are pure extra compute that slows
*every* request. `resolve_spec_type` now takes the launch's slot count and returns `none` from
`auto` above `SPEC_AUTO_MAX_SLOTS = 4` (the same "many slots" line the batch size uses). An
explicit `spec_type` is still honoured at any concurrency -- a benchmark that wants to measure
speculation at eight slots sets it and means it. The crossover is model- and hardware-specific;
four is a deliberately conservative default, not a measured knee, and is the natural thing to
calibrate per model later.

### 3. Tensor split is opt-in, gated, and was *slower* here

Qwen2.5-1.5B Q4_K_M, two RTX 3090s, 8k context, three runs each, median:

| placement | generation | prompt |
| --- | --- | --- |
| one 3090 | 352.5 tok/s | 2803.6 tok/s |
| two, `-sm layer` | 344.4 tok/s | 2722.5 tok/s |
| two, `-sm tensor` | **294.3 tok/s** | **1182.0 tok/s** |
| two, `-sm row` | fails to load | -- |

A small model is tensor mode's worst case -- the per-layer all-reduce is fixed while the halved
weight read shrinks with the model -- so a 31B may well win. That is precisely why this is a
*benchmark dimension* (every multi-GPU mode now has a `-tensor` variant for an eligible model) and
not a default. `layer` stays the default and `split_mode: auto` resolves to `layer` unless every
gate passes.

`throughput.estimate` grew a `split_mode`: layer sums the per-device times (a pipeline), tensor
takes their `max` and adds `n_layer * T_TENSOR_SYNC_S` with `T_TENSOR_SYNC_S = 60e-6` -- two PCIe
all-reduces per layer, an approximation calibrated to reproduce the crossover above, not a
measurement of this bus. Prefill is deliberately modelled *identically* for both modes: a parallel
roofline would advertise a prefill win and the rig measured a 57% prefill loss, so claiming either
would be inventing a constant.

**The gates**, all checked before the child is spawned, because llama.cpp enforces one of them by
exiting -- `-fa off -sm tensor` dies with `SPLIT_MODE_TENSOR requires flash_attn to be enabled`:
at least two devices; the engine lists `tensor`; flash attention on; an unquantized KV cache; a
dense, non-hybrid model. An explicit `tensor` that fails a gate is **refused with the reasons**;
`auto` downgrades to `layer` and records why on the plan. Someone who typed "tensor" and quietly
got "layer" would go on to benchmark the wrong thing.

Two findings the gates are *not* derived from a crash: `-sm tensor` with a `q8_0` KV cache
**started and answered correctly** on b10425 (upstream documents quantized KV as unimplemented
there, so declining it is StudioForge policy and is the gate most likely to be relaxed), and
`--backend-sampling` under tensor mode logs `backend sampling not supported with
SPLIT_MODE_TENSOR; using CPU` and carries on.

`-sm row` is dead on CUDA: `error loading model: device CUDA2 does not support split buffers`. It
stays in the `SplitMode` type only because the engine still lists it; it is documented in
LIMITATIONS.

### 4. Unified KV: verified, and deliberately turned *off* -- explicitly

D17 left this "unverified, and not recommended anywhere until it is". Measured with the 0.5B,
`--parallel 2 --ctx-size 16384`:

| | engine log | `n_ctx` per slot | VRAM | one 12k-token request | two concurrent 12k requests |
| --- | --- | --- | --- | --- | --- |
| nothing passed | `kv_unified = 'false'` | 8192 | 997 MiB | **400** up front, naming the limit | **400** each, up front |
| `--kv-unified` | `kv_unified = 'true'` | 16384 | 1005 MiB | **accepted** | **500 "Context size has been exceeded"**, mid-generation |
| `--no-kv-unified` | `kv_unified = 'false'` | 8192 | -- | 400 | -- |

So the working assumption going in was wrong in a useful way: StudioForge passing nothing does
**not** leave unified on. The engine's help says "default: enabled if number of slots is auto", and
StudioForge always passes an explicit `--parallel`, so the partitioned pool was already what
happened -- by accident of another setting.

**Decision: keep the partitioned pool, and say so.** Multi-slot launches now pass
`--no-kv-unified` explicitly. That makes the catalog's `ctx_per_slot` literally true rather than
true-by-coincidence, and it survives an engine release changing its default. The quality-first
argument decides the tie between the two things worth wanting: unified buys a lone conversation the
whole pool at the same VRAM, but it buys it by over-committing, and the way an over-commit surfaces
is a **500 during generation** on an agent that had already spent a minute thinking. A 400 before
any work starts is the better failure. `kv_unified: true` remains a per-model opt-in for a
single-user long-context model, now documented with the number above instead of a shrug.

Same VRAM either way is now measured, not assumed: 997 vs 1005 MiB.

### 5. `--cache-ram` on by default; `-ub` measured and left alone

`--cache-ram` keeps evicted prompt prefixes in *system* memory. It is the other half of
`--cache-reuse` -- reuse recovers a prefix still in the slot, this recovers one that left it, which
is exactly what happens to an OpenClaw agent's system prompt while another model borrows the slot.
Measured VRAM at `-cram 8192` and `-cram 32768`: **identical, 1492 MiB**. No token can change. On
by default at `min(32 GiB, 25% of system RAM)`.

`-ub` was measured and deliberately **not** turned on (1.5B, one 3090, 5166-token prompt):

| `-ub` | prompt processing | VRAM |
| --- | --- | --- |
| 512 (default) | 15232 tok/s | 1492 MiB |
| 1024 | 17307 tok/s (+13.6%) | 1562 MiB (+70) |
| 2048 (with `-b 2048`) | 18061 tok/s (+18.6%) | 1702 MiB (+210) |

The compute buffer grows with `-ub` and `planner.compute_overhead_fraction` does not model it.
Raising `-ub` globally would make every VRAM estimate optimistic by roughly that much, scaled to
the model -- on a GPU-only server that turns a fit into an OOM. So `engine.ubatch_size` exists,
defaults to unset, and the benchmark can measure it (`ubatch_sizes=(1024, 2048)`); making the
planner ubatch-aware is left for whoever owns `planner.py` next.

**Amendment (2026-08-23): the automatic many-slots raise, now that the planner is aware.** D40
made `Planner.estimate` charge `ubatch_scratch_bytes` for the micro-batch, which removed the OOM
objection above ("the error direction is now a refused context, not an OOM"). The one piece still
missing was an *automatic* raise -- `engine.ubatch_size` had to be set by hand. A CrucibleForge run at
`--parallel 8` made the case: eight cold slots re-prefilling a shared prompt is exactly the large
combined prefill a bigger micro-batch speeds up, and it was running at the engine's 512. So
`engine.ubatch_many_slots` (default **1024**, the measured +13.6% rung) now applies above
`UBATCH_MANY_SLOTS_THRESHOLD = 4` slots, through one policy (`planner.effective_ubatch`) that both
`Planner.ubatch_for(record, slots)` and `Supervisor.ubatch_for(record, slots)` call -- so the
micro-batch the estimate charges is the one the child launches with, at the slot count it commits
to (`max_slots_by_vram` re-estimates per candidate, so the raise cannot under-charge). A
single-stream load is byte-identical; an explicit per-model or `engine.ubatch_size` still wins;
`null` turns it off. 2048 (+18.6%) is available and worth a per-rig measurement before adopting as
the default -- 1024 is the conservative starting point, not a measured knee for this hardware.

`--backend-sampling` stays off: b10425 labels it experimental, and under the quality-first rule
"experimental with no measured quality claim" is itself the reason.

`--sleep-idle-seconds` is never passed -- StudioForge owns model lifetime through TTL, and a second
idle timer inside the child would unload state the supervisor believes is resident. `--fit off`
stays (D11). `--flash-attn on` stays, and tensor mode now depends on it.

**What pins it.** `tests/unit/test_engine_features.py` parses a *verbatim* trimmed excerpt of
b10425's help (`tests/unit/data/b10425_help_excerpt.txt`) -- a parser tested only against a fixture
its author invented would pass and then drop every flag in production.
`tests/unit/test_supervisor_features.py` covers the whole spec-type matrix, the refusal for a type
the engine lacks, the tensor gates one by one, refuse-vs-downgrade, and that no new flag reaches an
engine that does not advertise it. `test_throughput.py` pins the tensor arithmetic including the
crossover; `test_benchmark.py` pins that the default mode list did not change length.

**What remains.**

* **Calibration does not know about split mode.** Throughput observations key on model, device set
  and GPU class. A model benchmarked in tensor mode teaches the layer-mode estimate a correction it
  should not have. Rare enough that medians absorb it; a `split_mode` column would fix it.
* **The planner's compute-buffer term is not ubatch-aware** (above).
* **MTP was measured at one slot only.** `draft-mtp` with `--parallel > 1` is untested here; there
  is no reason to expect trouble and no evidence either.
* **`help.txt` is written with translated newlines on Windows**, so the cached copy is
  double-spaced. Harmless -- `parse_help_entries` skips blank lines -- but it is why the fixture
  generator had to filter them.
* **The catalog, placements and the Setup tab do not show any of this yet.** `LoadPlan` and
  `InstanceInfo` carry `speculative` and the resolved `split_mode`, and
  `capabilities.engine_feature_rows` renders the Engine card, but the surfaces themselves belong to
  work packages running alongside this one.

---

## D39 -- Which GPU the memory is on: LUID -> PCI bus -> CUDA ordinal

**Problem (2026-08-19).** The Dashboard's holders panel said this:

```
llama-server.exe (pid 32188) · 30.44 GiB · CUDA0,1,2,3 · ours · alias Qwen3.8-27B-ABLITERATED-…
llama-server.exe (pid 31140) · 21.43 GiB · CUDA0,1,2,3 · ours · alias Gemma4-31B-QAT-…
llama-server.exe (pid 27376) · 18.95 GiB · CUDA0,1,2,3 · foreign
```

Every size was right and every device list was wrong. Measured on the same box at the same moment:
pid 32188 held 15.52 GiB on CUDA0 and 14.48 GiB on CUDA1 and **nothing** on the two 3090s; pid
31140 10.89 + 10.10 on CUDA0/1; the "foreign" one held 18.97 GiB on CUDA2 alone. The device column
came from NVML's `nvmlDeviceGetComputeRunningProcesses`, which enumerates the devices a process has
a CUDA **context** on -- and llama.cpp opens one on every visible device at startup, whether or not
a byte of the model lands there. So three models on two cards read as three models on four cards,
which is the opposite of the answer this panel exists to give: it made the 3090s look occupied when
they were free, and hid the fact that the "foreign" 19 GiB was sitting on exactly one of them.

D23 had already looked at this and concluded it could not be done: PDH knows the bytes and the
adapter **LUID**, NVML knows the CUDA ordinals and no LUID, and "inventing a split per GPU would be
worse than saying so". That reasoning was right about NVML and wrong about the conclusion, because
the two sides can be joined through a third identifier neither of them is named after.

**Decision: join on the PCI address.**

| Step | Call | Gives |
| --- | --- | --- |
| PDH instance name | `pid_32188_luid_0x00000000_0x00013C35_phys_0` | pid + adapter LUID + bytes |
| LUID -> handle | `D3DKMTOpenAdapterFromLuid` (gdi32) | a kernel adapter handle |
| handle -> address | `D3DKMTQueryAdapterInfo(KMTQAITYPE_ADAPTERADDRESS=6)` | `BusNumber`/`DeviceNumber`/`FunctionNumber` |
| ordinal -> address | `nvmlDeviceGetPciInfo(h).bus` | the same bus, per CUDA ordinal |

Measured on the reference rig: LUID `0x13C35` -> bus `0x01` -> CUDA0 (RTX 5090), `0x155BF` ->
`0x42` -> CUDA1, `0x1671A` -> `0xC1` -> CUDA2 (RTX 3090), `0x175FB` -> `0xC2` -> CUDA3. A fifth
LUID, `0x1852C`, is the Microsoft Basic Render adapter; it opens but answers `0xFFFFFFFF` for its
address, so it resolves to nothing and its bytes land under device `-1` rather than being guessed
onto a card.

Three details are load-bearing:

* **The bus in `busId` is hex.** `"00000000:42:00.0"` is bus 66, not 42. Reading it as decimal
  silently attributes one card's memory to whatever sits at bus 42, which is the worst possible
  failure here -- a confident wrong answer, indistinguishable from a right one.
* **The map is rebuilt, never persisted.** `CUDA_VISIBLE_DEVICES`, a driver reset and a hot-plugged
  eGPU all renumber CUDA ordinals, and the whole value of this is that the number matches what
  `--device CUDA<n>` means *to this process, now*. Cached 30 s, and rebuilt immediately when a LUID
  turns up that the current map has never seen. An adapter that failed to resolve is remembered as
  tried, so the Basic Render adapter does not force a rebuild on every poll.
* **`phys_<n>` is not part of the key.** It is the physical adapter *within* a LUID (linked display
  adapters); a linked pair is one CUDA device and its instances fold into one bucket.

**What the payload says now.** Every holder carries `per_gpu_bytes`
(`{"0": 16664092672, "1": 15550488576, "2": 234725376, "3": 234721280}`) whose values always add
back up to `used_bytes` -- nothing is dropped or spread -- and `gpu_indices` lists only the devices
holding at least `HOLDER_MIN_BYTES` (256 MiB), which is what removes llama.cpp's ~0.22 GiB
per-device context and leaves the cards the weights are on. `gpu_indices_source` says which
question was answered: `pdh` is a measurement, `nvml-context` means only NVML could answer and the
list is contexts, not placement. `used_bytes` keeps its D23 meaning exactly -- a per-process total,
still not summable across per-GPU rows. `/api/status` entries additionally carry `device_bytes`,
what that row's pid holds on **that** row's `gpu_index`, which is the one figure in the payload
that may be summed across rows.

The Dashboard row therefore reads
`llama-server.exe (pid 32188) · 30.44 GiB · CUDA0 15.5 GiB, CUDA1 14.5 GiB · ours · alias …`,
verified against the live rig on 2026-08-19.

**And a "foreign" holder that knew who it was.** The third row above was a `llama-server` child of a
*scratch* StudioForge -- `--alias scratch --port 1258`, the binary copied to a temp directory by a
measurement run -- and its own argv said so the whole time. `foreign` is true and useless. A
`llama-server` binary that is **not** under our engines directory is now classified
`other-instance`, with `detail` naming its alias, port and directory. This changes nothing about
safety: `find_engine_processes` still scopes kill candidates to our own engines tree exactly as D23
requires, and an `other-instance` is never a kill candidate. `foreign` now means what it says --
ComfyUI, a browser, a game.

**What pins it.** `tests/unit/test_vram_holders.py`: the LUID parse (including `phys_1` folding and
the unparseable cases), the four-card map built over the real ctypes structures against a fake
gdi32 and a fake NVML, the hex `busId` trap, an adapter with no CUDA ordinal, the cache and its
rebuild-on-unseen-LUID, the live per-adapter aggregation (two LUIDs -> two ordinals, unmapped ->
-1, and that the split still sums to the D23 total), the four branches of the device column, the
`other-instance` classification from a fake cmdline, `device_bytes` on status rows, and the rendered
Dashboard line.

**What remains.**

* **Windows only.** D3DKMT is a Windows kernel-mode thunk and PDH is a Windows counter. On Linux
  NVML reports real per-process, per-GPU bytes and needs none of this; in a container, in WSL or
  under MIG neither side answers and the column falls back to `nvml-context`, which the payload and
  the panel both say out loud.
* **The per-device split is not yet fed back into calibration.** `process_gpu_bytes(pid)` exists for
  exactly that and nothing calls it: `load_observations` records the plan's intended
  `per_gpu_bytes` and could now record the achieved one beside it (D18, per device). It matters --
  the load above planned `--device CUDA1,CUDA0 --tensor-split 0.5079,0.4921`, i.e. *more* on CUDA1,
  and CUDA0 ended up holding 15.52 against CUDA1's 14.48, because llama.cpp puts the output layer
  and its scratch on one end of the device list. A tight card can OOM on exactly that delta, and
  today nothing learns it. Left out here because `planner.py`/`manager.py` are WP18's.
* **A holder measured only on unresolvable adapters shows no device at all.** It reports
  `gpu_indices: []` with source `nvml-context` and its bytes under `-1`; that is honest and it is
  also the least useful row in the payload.

---

## D40 -- Where a load's bytes land: observed per device, the output layer charged to the last card, `-ub` modelled

**Problem (WP22 review, 2026-08-20).** Three things that were one thing, found while closing the
follow-ups D38 and D39 left open.

*D18's calibration had been reading a number that was wrong by the device count.*
`ModelManager._record_actual_vram` summed `vram_processes` rows over the plan's devices. On Windows
every row of a pid carries the **same** PDH per-process total (D23's back-fill, one total written
onto each NVML `(gpu, pid)` row), so a two-GPU load was recorded at twice its footprint and a
four-GPU one at four times. The live registry held 29 `per_pid` rows on 2026-08-19 and every
multi-device load sat at a ratio of its device count -- a 17.4 GB model "measuring" 134 GB across
three cards, 104 GB across four -- and even a single-card 1.5B read 1.30 because the per-process
total includes the ~0.22 GiB CUDA context the child opens on every *other* card. `calibrate()`
takes the worst shortfall over weights, so on every boot of the reference rig
`compute_overhead_fraction` was pegged at its 0.15 ceiling: ~9% of every model's weights silently
subtracted from every estimate, which is the direction that refuses loads that fit.

*Nothing knew which card the bytes were on.* D39 left `process_gpu_bytes(pid)` with no caller, and
its evidence standing: the live 27B planned at `--device CUDA1,CUDA0 --tensor-split 0.5079,0.4921`
landed 15.52 GiB on CUDA0 and 14.48 on CUDA1 -- 0.76 GiB *more* on the card the split gave less to.

*And `-ub` could not be raised safely* (D38): the compute term was calibrated at the engine's 512
and did not move with the micro-batch.

**Measured** on a scratch `llama-server` (engine `b10425` copied read-only, port 1260, the 3090
pair, per-GPU bytes through D39's PDH LUID->CUDA join; every child killed and verified gone):

| model | `--device` / `--tensor-split` | `-ub` | first card | last card |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B Q8_0 | `CUDA3,CUDA2` / `0.6,0.4` | 512 | 576 MiB | **608 MiB** |
| Qwen2.5-0.5B Q8_0 | `CUDA2,CUDA3` / `0.6,0.4` | 512 | 576 MiB | **608 MiB** |
| Qwen2.5-0.5B Q8_0 | `CUDA2,CUDA3` / `0.5,0.5` | 512 | 542 MiB | **646 MiB** (+104) |
| Qwen2.5-0.5B Q8_0 | `CUDA2,CUDA3` / `0.5,0.5` | 2048 | 712 MiB | **816 MiB** (+104) |
| Qwen2.5-1.5B Q4_K_M | `CUDA2,CUDA3` / `0.5,0.5` | 512 | 820 MiB | **930 MiB** (+110) |
| Qwen2.5-1.5B Q4_K_M | `CUDA2,CUDA3` / `0.5,0.5` | 2048 | 1090 MiB | **1200 MiB** (+110) |

Two facts fall out. **The last device of the list holds more**, whichever physical card it is, and
the card given the *smaller* fraction still ends up heavier: llama.cpp assigns the output layer to
`dev_output`, the device holding layer `n_layer`, which the split arithmetic always makes the last
one. **The delta does not move with `-ub`** (+104 at both 512 and 2048), so it is weights, not the
logits scratch -- 0.75x (0.5B) and 0.6x (1.5B) of the tied-embedding tensor; the 27B's 0.76 GiB
sits between its Q6_K and Q8_0 output-tensor sizes. Meanwhile the micro-batch grows *both* cards:
+170 MiB each for +1536 tokens on the 0.5B (113 B/token/`n_embd`), +270 MiB each on the 1.5B
(180 B/token/`n_embd`), against +114 / +198 MiB on a single card (76-94 and 132 B/token/`n_embd`).

**Decision.**

1. **`measure_child_vram(probe, pid, devices)`** answers `(total, {device: bytes} | None)` in this
   order: PDH per adapter joined to CUDA ordinals (Windows, D39), restricted to the plan's devices
   so a context on a card the model is not on is left out exactly as the plan leaves it out; NVML's
   genuine per-process, per-GPU rows (Linux) -- recognised by *not* all equalling the PDH total,
   which is how the back-fill betrays itself; the PDH total **once**, with no split claimed. The
   observation carries `per_gpu_planned` and `per_gpu_actual` (migration 006, JSON text per CUDA
   index) beside the totals, and is marked `note = "per_pid_v2"`. **Calibration reads only
   `per_pid_v2` rows**, as D18 did with `per_pid` against the device-total rows before it; the old
   rows stay for the record and are inert.
2. **A device holding more than 1.15x its planned share is a WARNING** naming the card and both
   numbers (`planner.per_device_overruns`). 15%: under the 10% headroom plus the per-card CUDA
   context charge a smaller overrun is noise; above it the card was genuinely planned too tight.
3. **The planner charges the output layer to the last device** of a multi-GPU plan.
   `output_layer_bytes(meta)` is `n_vocab * n_embd` at the file's average bytes per weight (from
   `general.parameter_count`; 6.5 bpw when undeclared -- quantizers keep the embedding tensors at
   Q6_K/Q8_0 in a Q4 file). The split fractions are taken from the cards' capacities with that
   charge removed from the last one, so `--tensor-split` leans a little toward the first card and
   `per_gpu_bytes[last]` carries its block share plus the layer. It is an approximation in the
   safe direction for the card that OOMs (the first card's share is under-stated by at most the
   same figure, well inside headroom), and the per-device observation now measures it.
4. **`Planner.estimate` is micro-batch aware.** `ubatch_for(record)` resolves per-model, then
   `engine.ubatch_size`, then 512 (the supervisor's precedence); `kv_alloc_bytes` gets the real
   `-ub` for the iSWA cell formula it always took as a parameter, and `ubatch_scratch_bytes`
   charges `128 B x (ub - 512) x n_embd` **per device** -- covering the two-card figure with a
   little room. `engine.ubatch_size` is therefore safe to raise; it stays unset because it is a
   VRAM-for-prefill trade the operator should make knowingly. The supervisor raises the automatic
   `--batch-size` to at least the micro-batch, because llama.cpp clamps `n_ubatch` to `n_batch`
   silently and `-ub 4096` against the default `-b 2048` would be a flag that looks like it did
   something; an explicit `batch_size` is still the user's.

**What pins it.** `tests/unit/test_planner_parallel.py` (the Windows total counted once, the PDH
split restricted to plan devices, Linux rows summed per device, the overrun bar, the stored split,
`per_pid` rows no longer trusted), `tests/unit/test_planner.py` (the output-layer charge and the
tilted split, a last card too tight for its layer, `ubatch_scratch_bytes`, the estimate's
precedence), `tests/unit/test_supervisor_features.py` (`--batch-size` follows `-ub`),
`tests/unit/test_db.py` (migration 006 round-trip).

**What remains.**

* The output-layer charge is derived from `n_vocab * n_embd * bpw`, not read from the tensor
  table; the scanner could record the real `output.weight` / `token_embd.weight` byte count and
  make it exact. The observation rows now say how far off it is per model.
* The existing `per_pid` rows are not re-interpretable: a single-card row is only inflated by the
  other cards' contexts, a multi-card row by its device count, and the row does not say which.
  They are ignored rather than corrected.
* `UBATCH_SCRATCH_BYTES_PER_TOKEN_PER_EMBD = 128` is two models on two cards; a 30B at `-ub 2048`
  on a 4-way split is unmeasured. The direction of error is refusal, not OOM.

**Also, from the same scratch run.** D39's device column named the two idle RTX 5090s as holding
a model that lived on the 3090s: llama.cpp's per-device CUDA context is ~0.22 GiB on a 3090 but
**~0.43 GiB on a 5090**, above the 256 MiB floor. The placement column now has its own floor,
`DEVICE_PLACEMENT_MIN_BYTES = 512 MiB` (the listing floor `HOLDER_MIN_BYTES` stays 256 MiB, a
different question), which clears the Blackwell context and is still under the smallest real
placement seen here (568 MiB, the lighter card of a 0.5B pair at 4k).

## D41 -- A pin is a desired state, and a reconciler enforces it

**Problem.** `pinned` promised "keep this model loaded" and delivered only half of it. What it
did: effective TTL 0 (never idle-unloaded), excluded from every eviction ladder, warmed once at
startup by `_autoload_pinned`. What it did not: nothing ever *re*-loaded a pinned model. A child
that crash-looped past `gateway.max_restarts` sat at `state="failed"` holding nothing; a pin set
while the model was unloaded did nothing until the next boot; an autoload that failed was one log
line and gone. Worse, two paths silently *broke* an existing pin: LM Studio's request-level `ttl`
was written straight onto `instance.ttl_s` -- and `ttl_s == 0` is the wire representation of
pinned everywhere, so any client sending `{"ttl": 60}` unpinned the model the owner pinned. And
the GUI toggle saved the setting without `refresh_ttl`, so a pin clicked on a resident model was
not seen by the sweeper or the planner until the next load -- exactly when it was not needed.

**Decision.** Pinned is a *desired state*: "resident at all times", reconciled, not just
exempted.

1. **A reconcile pass rides the TTL sweep** (every `gateway.ttl_sweep_interval_s`). A pinned
   model with no `ready`/`loading` instance -- never loaded, crashed out, failed at boot -- is
   reloaded, `source="pin-reconcile"`. The pass runs as its own task so a multi-minute cold load
   never stalls the sweeper, at most one pass is in flight, and the loads carry no special
   licence: idle unpinned models may be evicted per policy, a busy model never (D36).
2. **A deliberate unload outranks the pin.** `manager.unload` / `unload_all` mark the stopped id
   suppressed; the reconciler leaves it down. Anything else is a 15-second illusion of an unload
   and a panic button that frees nothing. Any successful load of the model, or pinning it again,
   lifts the mark. The pin *setting* is never silently changed -- suppression is in-memory and
   dies with the process, so a restart restores "pinned means resident".
3. **Failures back off per model**: 60 s doubling to a 900 s ceiling, seeded also by a failed
   boot autoload. A pinned model that no longer fits is a WARNING per attempt and a longer wait,
   not a sweep-rate retry storm; the backoff resets on success or re-pin.
4. **A request-level `ttl` cannot unpin.** `_apply_ttl_override` leaves an instance whose
   `ttl_s == 0` alone. The request itself still works; only its idle-timer wish is ignored.
5. **One implementation of "set the pin"** (the D26 rule): `manager.set_pinned` does
   save-settings + `refresh_ttl` + re-arm-reconciler, and the HTTP route, the GUI toggles (Models
   row, Dashboard card) and the new MCP `pin_model` tool all call it. The GUI's own
   save-without-refresh copy is gone.
6. **Pin and saved settings join the D32 gate.** On an open install, `POST /api/models/{id}/pin`
   and `PUT /api/models/{id}/settings` need a local caller or the PIN: both outlive the instance
   -- a pin drives the boot autoload and the reconciler; saved settings shape every future load
   -- so they are box changes, not residency. Load/unload stay open (LM Studio parity).

`models.auto_load_pinned` now gates the whole promise: startup warm-up *and* the reconciler. Off,
a pin degrades to what it used to be -- no idle TTL, never evicted.

**Invariants kept.** The wire representation stays `ttl_s == 0`, nothing new travels on the
instance. Reconcile loads serialise behind the load gate (D29) and plan like any other load (D14/
D16); an explicit unload still frees VRAM immediately and stays freed (the GUI's unload-all
dialog now says so). Several models may be pinned at once; the planner's refusal text already
names pins as the obstacle when they crowd the cards.

**Tests.** `tests/unit/test_gateway_lifecycle.py` (reconciler wants/skips/backs off, suppression
round-trip, ttl-override guard, `set_pinned`), `tests/unit/test_mcp.py` (`pin_model` tool,
surface pinned exactly), `tests/unit/test_api_hardening.py` (D32 gate moves),
`tests/unit/test_catalog_routes.py` (`GET /v1/models/{id}` now carries the same runtime fields as
the list -- the two shapes had diverged), `tests/unit/test_gui.py` (filtering on "pinned").

## D42 -- A placement is a moment's answer, and the sweep re-asks the question

**Problem.** Placements accrete. Measured on this rig, 2026-08-20: at 13:42 a 27B was planned onto
`[1, 3]` -- a 5090/3090 cross-tier split sharing GPU1 -- because the 31B then held `[1, 0, 2]` and
the image gateway held 7.5 GiB of GPU2, so that genuinely was the best fit at that instant. At 13:53 the
31B was reloaded with a q8_0 cache and shrank to `[0, 1]`. From that moment `[2, 3]` sat free and
strictly better -- no shared card, no cross-tier hop -- and the 27B stayed on `[1, 3]` anyway,
contending with the 31B on GPU1 for every request either of them served. Every plan was optimal
for the instant it was made; nothing ever revisited one after the world changed. (Prior art has
the same shape: ollama's scheduler evicts and retries on pressure but never re-places a resident;
the datacenter answer is live KV migration, whose home-rig equivalent is exactly "reload an idle
model while nobody is watching".)

**Decision.** A rebalance pass rides the TTL sweep, beside D41's pin reconciler and built the
same way: single-flight task, so a multi-minute reload never stalls the sweeper.

1. **Two triggers, both standing costs, neither a throughput guess.** An idle resident is moved
   when a no-evict plan at its exact current settings (per-slot context, KV types, slot count --
   a one-rung ladder, D14) lands it (a) off every card it shares with another resident, or
   (b) on strictly fewer cards. Estimated tok/s never justifies a move: chasing estimates is
   churn, removing a standing misplacement is not.
2. **Quiet box only, and really idle.** The pass runs only when nothing is serving, loading,
   testing or benchmarking (`_busy_reason`), and only for a model idle >= 300 s -- because a
   relocation is a reload, and a reload drops the child's prompt cache. On a long-conversation
   workload that cache was 93% of a 98k-token prompt; moving a model between turns would trade
   a permanent contention win for a multi-minute reprocess loss. Five minutes idle means the
   conversation has plausibly gone away.
3. **The preview is the D30 machinery verbatim**: `plan_load(reload_of=self, allow_evict=False)`
   credits the model's own footprint back and may evict nobody. The move itself is a forced
   reload onto the previewed devices (`force=True, evict_busy=False` -- the reload licence
   without the interrupt licence, D36), so a refusal at the gate leaves the resident serving.
4. **Hysteresis**: one move (or one `suggest` log line) per model per 30 min, and a persisted
   `device_override` -- the user said "run it here" -- is never second-guessed.
5. **`planner.rebalance: auto | suggest | off`**, default `auto`. `suggest` logs the opportunity
   and acts on nothing; the MCP instructions tell agents a quietly changed placement is
   housekeeping, not something they did.

**What this is not.** Not joint planning: two models loaded in sequence still each plan against
the other's residency, and a globally-optimal *pair* placement (bin-packing both at once) remains
future work -- the rebalancer converges the layout after the fact instead. Not an eviction
change: nothing new may evict anything, in either pass.

**Tests.** `tests/unit/test_gateway_lifecycle.py` (the measured `[1,3]`-beside-`[0,1]` layout
moves to `[2,3]`; suggest/off modes; idle, cooldown, busy-box and device_override gates; a
refusal or an evicting candidate is ignored; same-placement answer means no move).


### D42, amended the same day: the rebalancer looks once a minute, and only when the world changed

The first cut asked the planner every 15-second sweep for every idle resident -- an NVML read
plus estimate arithmetic per model, for an answer that cannot change while nothing moves. Now:
the pass runs at most once per `REBALANCE_CHECK_S` (60 s); a model alone on one card is never
asked about (no move could improve it); and each model's answer is keyed to a *layout
fingerprint* -- who sits where, plus the standing leases -- so the planner is consulted again
only when that fingerprint changes, or after `REBALANCE_RECHECK_S` (600 s) for the slow drift
that free VRAM from outside processes represents. Steady state: zero planner calls. Everything
else on the sweep (idle TTL, lease expiry, the pin reconciler's wants-list) is in-memory
bookkeeping over a handful of instances; the one network touch, the per-child `/metrics` scrape,
predates this work and is one localhost GET per loaded model (D22).

## D43 -- A card can belong to one model: GPU leases

**Problem.** Two things on this rig wanted a card to themselves and had no way to say so.
Benchmarks: every mode's number is supposed to be the *card's*, but a JIT load from another
client could land beside the subject mid-measurement, and the only defence was "refuse to start
while busy". And the agent's workhorse: "give this model the two 5090s and keep everything else
off them" was expressible only as a persisted `device_override` -- which steers *that* model and
says nothing to the others. `planner.excluded_devices` is the static cousin (D19): a config
edit, for every model, forever.

**Decision.** A **lease** is a runtime claim on specific CUDA devices, kept in an in-memory book
shared by the planner and the manager.

1. **Planner.** A card leased to someone other than the model being planned is *absent* from
   its GPU view -- not ranked last, not an option (the D19 rule, per model and per moment). A
   `device_override` naming such a card is refused with the lease named; a plan or a refusal
   that lost cards to a lease says so in its notes / suggestions, with the lease id and how it
   ends. A lease with no models holds its cards for something outside this server entirely.
2. **The owner gets the measured-fastest shape.** A load of a leased model is forced onto the
   lease's devices; its slot count is sized by the estimator even when
   `models.default_parallel` is an integer (`parallel_auto` -- the cards are its alone, the
   rig-wide caution does not apply); and its split mode and micro-batch come from the model's
   latest benchmark **on exactly those devices** when one exists. Tensor split is never
   assumed: it measured *slower* than layer split here (D38 S3) and is unmeasured for large
   models, so only a measurement may choose it. Explicit per-model settings still win.
3. **Granting one.** Idle residents on the cards that are not the new owner are unloaded --
   that is what "the card is yours" means. A resident mid-request is never interrupted (D36):
   the grant refuses with `retry_after_s`. A pinned idle resident refuses too unless
   `force=true`, because a pin is a standing wish; forced, it is evicted and the D41 reconciler
   brings it back elsewhere if it fits, or on these cards once the lease ends. A card already
   leased is a conflict (409), never a takeover. A load in flight refuses the grant: it may be
   about to land on those cards.
4. **Ending one.** Explicitly (`DELETE /api/leases/{id}`, `release_gpus`, the Dashboard), or
   by the sweep once idle for `idle_ttl_s` (default 3600 s; `null` = until released). The
   owner model's own requests count as activity; an outside holder touches the lease
   (`POST /api/leases/{id}/touch`). In-memory on purpose: a lease describes a live situation
   and a restart is a clean slate; the idle TTL is what keeps a crashed benchmark or a
   forgotten reservation from holding a card forever.
5. **Benchmarks are the first client.** The placement benchmark takes a lease on each mode's
   devices for that mode; the parallel benchmark takes one on its run's devices. A neighbour
   that lands on the cards between modes is unloaded by the next grant; one that is busy fails
   that mode by name instead of contaminating its number.
6. **Surfaces.** `GET/POST /api/leases`, `DELETE /api/leases/{id}`, `POST .../touch` (the
   mutations under the D32 gate); MCP `reserve_gpus` / `release_gpus`, `server_status.leases`;
   `ServerStatus.leases`; a Dashboard panel with a release button.

**What this is not.** Not an eviction licence: a grant unloads only *idle* residents, and the
planner evicts nothing it could not evict before. Not persistence: pin the model too if it
must also come back after a restart.

**Tests.** `tests/unit/test_leases.py` (the book; the planner's refusal and the owner's right,
auto slots under an integer default; the grant's idle/busy/pinned/in-flight rules; expiry
with owner activity; the performance profile incl. measured split mode on exactly those
cards), `tests/unit/test_mcp.py` (`reserve_gpus`/`release_gpus` through `server_status`),
`tests/unit/test_catalog_routes.py` (the routes), `tests/unit/test_api_hardening.py` (D32).

### D32 and D41, amended 2026-08-22: the browser is a loopback peer, the MCP plane is a box, a request ttl cannot pin

Corrections from review; none is a new rule. **D32, browser origin.** The operator's own
browser is a loopback peer, and with `server.cors_origins: ["*"]` any page it shows can
preflight and send `PATCH /api/config` to `http://127.0.0.1:1234` looking local. So on an open
install the admin gate and the PIN reveal (`/api/mcp/info`, `/api/openclaw-setup`) apply the
websocket gate's rule: a request whose `Origin` is not this server's own origin -- host *and*
port, because another local web app is also a loopback peer and is not this server; `Origin:
null` counts as foreign -- is not "this machine" and gets the same 403 / withheld PIN. CORS
itself is unchanged: it governs what a page may *read*, never whom the server trusts.
**D32, MCP plane.** With no key, a mutating request on the MCP path from off the box needs the
PIN even when `mcp.pin_required` is off: every streamable-HTTP call is a POST and the tools
behind it (`set_config`, `delete_model`, `download_model`, `reserve_gpus`) are the box changes
the routes gate. The toggle relaxes same-machine callers only, and `/api/mcp/info` reports the
`pin_required` a caller will actually be held to. **D41 item 4, mirrored.** A request-level
`ttl` cannot pin either: `0` (and anything `int` rounds to it) is the wire form of pinned, so it
is treated as no override rather than written onto the instance. **Also:** `/api/mcp/info` and
the 401 text no longer advertise `?pin=` (still parsed, for URL-only connectors; a URL lands in
proxy logs and shell history), and the vision SSRF guard refuses CGNAT space (`100.64.0.0/10`,
the tailnet it names in its own reason for existing -- `is_private` never covered it).

### 2026-08-22 review amendments (D2, D41, D42, D43) -- code brought in line with the decisions

* **D2.** Upstream publishes no Linux CUDA archive at any tag (the ubuntu set is cpu/vulkan/rocm/
  sycl/openvino, all `.tar.gz`), so "(Linux: the matching `ubuntu-cuda` asset)" never existed.
  Linux+NVIDIA is the source build, and `install()` -- `engine --update`, the Setup tab, the MCP
  install -- now takes the same `allow_source_build` fallback `ensure_engine` always took, reuses
  an existing `<tag>-local` (D27), and names the prerequisites (git, cmake, a CUDA toolkit with
  nvcc matching the driver) when building is off. The asset parser accepts `.tar.gz` so the ROCm
  tarball serves AMD Linux. The source build bakes `$ORIGIN` into the RUNPATH (D3's
  self-contained engine dir: the copied binary used to resolve its `.so` files through the
  CMake build tree, and through a *newer* tag's once the shared vendor checkout was rebuilt).
* **D41.** Housekeeping unloads -- the placement benchmark's fresh process per mode and its
  teardown, the parallel benchmark's leave-as-found, `test_model` -- pass `deliberate=False` and
  do not suppress the pin; a pinned model benchmarked or tested is brought back by the
  reconciler within a sweep. The reconciler leaves a model under test or benchmark alone until
  the run ends, so it cannot race the run's own unload -> lease -> load swap.
* **D42.** Item 3 is now enforced rather than described: the busy check is repeated at the gate
  (after the possibly minutes-long wait behind another load), the real move carries the
  preview's `allow_evict=False`, and `require_resident` makes it a relocation only -- a resident
  the TTL sweep unloaded meanwhile is not cold-loaded. A lease owner (D43) is never a candidate:
  its placement is forced on a copy of the record, so the persisted-override gate could not see
  it, and the cards are its alone. A one-shot `load(devices=...)` placement remains eligible,
  per item 5.
* **D43.** The grant writes the book entry *before* the awaited evictions (and releases it if one
  fails): the planner reads the book, each `supervisor.stop` yields for a child teardown, and a
  load planning in that window saw the cards free. Two overlapping grants now conflict at the
  book before either unloads anything, and a victim that picked up a request between the scan
  and its stop refuses the grant (D36) instead of being torn down.

## D44 -- An eight-digit PIN is only a secret while guessing is slow

The MCP pairing PIN is eight digits by design: its whole job is to be read off
the startup banner and typed into a connector, the way a TV shows a code. A
10^8 keyspace is a fair trade for that -- but only if an attacker gets a few
attempts, not a few million.

Measured on the live rig on 2026-08-24: eight wrong PINs in a row, every one
answered in about 13 ms, no counter, no lockout, and the correct PIN still
worked immediately afterwards. One machine walks the whole keyspace in hours.
That PIN is the only thing in front of `restart_server`, `nuke_all_models`,
`rollback_update`, `reclaim_orphan_engines` and `set_config` on an install
with no `server.api_key` -- which is the shipped default.

Two changes.

**A doubling lockout, per client address** (`studioforge.credential_guard`).
Three wrong answers are free -- a mistyped PIN and a retry -- and every failure
after that locks that address out for 1s, 2s, 4s … capped at five minutes. The
record is dropped after fifteen quiet minutes, or immediately on any success,
so an operator who fat-fingers it is barely inconvenienced. A locked-out client
is refused *before* the comparison runs, so a correct guess arriving mid-lockout
wins nothing. At the cap that is under 300 guesses a day from one address:
hours becomes geological time. The refusal is a `429` carrying both
`Retry-After` and `retry_after_s`, the shape `sfctl` already parses.

The main server and the watchdog get **separate** counters. They are separate
processes and separate doors; a spray at one must not lock the operator out of
the other, and the watchdog exists precisely for when the main server is not
answering. It is a rate limiter keyed on a client-supplied address, so a caller
with many source addresses degrades it -- `server.api_key` remains the answer
for anything reachable off the box. This makes the default install defensible,
not perfect.

**`?pin=` is refused, not merely unadvertised.** The previous decision (D32,
amended 2026-08-22) stopped advertising the query form but kept parsing it for
connectors configurable only by URL. That was the wrong side of the trade: a
URL is written to reverse-proxy access logs, browser history, shell history,
referrer headers and crash reports -- none of which expire -- for a credential
that does not expire either. The `X-MCP-Pin` header costs a connector one
configuration field. Both the main app and the watchdog now take the PIN from
a header or the bearer slot only, and both detect the retired form so the 401
can say *why* a URL that used to work no longer does, rather than looking like
a wrong PIN.

---

## D45 -- The 92 assistant trailers in published history stay

Ninety-two of the commits already on the public remote carry a
`Co-Authored-By:` trailer naming the assistant that helped write them. The
repository's own `commit-msg` hook rejects that trailer, and the house style is
that finished work does not announce its tooling. So every audit of this
repository finds them and proposes the same remedy: rewrite the history and
force-push.

The remedy is worse than the finding, and the finding is smaller than it looks.

**What is actually there.** All ninety-two are the same trailer form. There are
no `claude.ai/code/session` URLs and no `Claude-Session:` lines anywhere in the
published log -- those are the entries that would link a private transcript of
the machine this was built on, and that is the class this rule exists to catch.
A trailer naming a co-author leaks nothing: no path, no host, no credential, no
person. It is a style violation in a log, not a disclosure.

**What removing them costs.** Rewriting them means rewriting every commit from
the first one that carries a trailer, which invalidates every sha in the
published history. Every clone, fork, issue reference, release tag, bisect
result and permalink into this repository breaks at once, and anyone who
already fetched keeps the old objects anyway -- so the trailers remain
reachable from every existing copy regardless. A force-push over a public
history is also the operation with no undo: a mistake in it is unrecoverable
from the remote side.

Trading a permanent break in a public history for the cosmetic removal of a
line that discloses nothing is not a good trade. **The published trailers
stay.**

**This is not a relaxation.** The `commit-msg` hook still rejects the trailer,
so no *new* commit can carry one, and the session-URL and transcript rules are
untouched and remain hard failures. The decision is narrow: do not rewrite
history that is already public for this.

Recorded here so the next sweep reads a decision instead of re-filing the
finding.

## D46 -- Three tiers of model loads: the chat model outranks the agent's, which outranks background

**Problem.** Every load was equal. The model the user is mid-conversation with, a model an agent
was dispatched with, and a background batch job all queued FIFO at the D29 gate, all evicted by
the same LRU rule, and all competed for cards and PCIe bandwidth while a cold chat model was
uploading weights. On this rig that meant the reply the user was literally waiting on could sit
behind a background load, or land in a placement squeezed beside one because eviction was a
last resort (D14: pass 1 never evicts) rather than a right.

**Decision.** A load carries a **priority tier**: 1 the active chat model, 2 a dispatched agent,
3 -- or unspecified -- background. Unspecified means background, so the minimal request (model +
context size) and every pre-D46 client behave exactly as before. An explicit tier is remembered
per model in memory, so a TTL unload and the JIT reload that follows keep the chat model at the
chat tier; a restart is a clean slate.

1. **Candidacy.** A load may displace only equal-or-worse tiers: the eviction ladders
   (`_evictable`, everywhere) drop candidates the asking tier does not outrank or match, and
   order the rest worst tier first, LRU within one. A background load can therefore never touch
   the chat model -- "priority 3 takes a backseat to anything else" -- while pinned (D41) and
   busy (D36) stay untouchable for everyone.
2. **The fastest placement.** A tier-1/2 load plans *as if every idle worse-tier resident were
   already gone* -- the same footprint credit `reload_of` gets (D30) -- so it takes the
   placement an idle box would have given it instead of squeezing in beside background models.
   Only the residents actually sitting on the chosen cards are displaced; the rest stay loaded.
   Eviction is first-class for these loads regardless of `planner.on_insufficient` (an explicit
   `allow_evict` still wins), and `load_recommended` walks its modes with eviction allowed from
   the first round for the same reason.
3. **The hold.** From the moment a tier-1/2 load is asked for -- its gate wait included -- until
   it settles either way, new inference for worse-tier models and new worse-tier loads are
   refused 503 + `Retry-After` (`priority_hold` in `busy` says who and why): they must drain
   off the cards, not compete with the upload. Traffic for the loading model itself queues as
   always (LM Studio parity), equal-or-better tiers pass, and internal loads (pin reconciler,
   rebalancer, benchmarks, the restore below) hold nothing.
4. **The gate queue is priority-aware.** D29's one-load-at-a-time stands; the lock now wakes
   the best tier first, FIFO within one. A place in line, not an interrupt licence: a load
   already holding the gate is never cancelled.
5. **The restore.** Victims a tier-1/2 load displaced that were *recently active* (a request
   within 300 s -- D42's idleness figure, same reasoning) are reloaded right after it settles,
   best tier first, each with its exact previous settings tuple (the D42 five-field reload) on
   whatever cards the planner now picks -- with `allow_evict=False`, so a restore can never
   displace anything in turn. One attempt each: fits or stays down. Idle victims stay unloaded.
   An explicit unload in the window cancels the restore (the D41 rule: a deliberate unload
   outranks the machinery), and pinned models never enter it -- they are the reconciler's job.

**Surfaces.** `priority` on `POST /api/models/{id}/load` and `/load-recommended`, on the MCP
`load_model` / `load_recommended` tools, and `sfctl models load --priority`; the tier rides
`InstanceInfo.priority`; `busy.priority_hold` on `/health` and `/api/health`.

**Tests.** `tests/unit/test_priority.py` (the lock's ordering and cancellation, candidacy and
tier-then-LRU order, the fast-card displacement and its per-card limit, the no-evict restore
licence, the hold's refusals and its release, the gate jump, active-restored vs idle-stays-down,
a restore that no longer fits, unload-cancels-restore), `tests/unit/test_mcp.py` (the tool
schema carries `priority`; a tier outside 1-3 is a 400 naming the parameter).

### D46, amended the same day: what the review pass corrected

Eight independent review angles over the diff, before it ever ran; none of
these is a new rule, each is the decision above actually enforced.

* **Preemption is idle-only, always.** The preempt set inherited
  ``include_busy`` from ``force``, so a forced tier load could kill a busy
  background stream *for a nicer placement*. D36's licence belongs to the
  eviction ladder alone -- preemption now never lists a busy instance, and
  the victim-stop loop re-checks each victim at stop time (the plan chose it
  idle; a teardown-length await later it may not be).
* **Re-tiering a running model reaches the instance.** ``load(priority=1)``
  on a ready model updated the memo and returned -- and every candidacy
  check reads the *instance*, so the promotion was a silent no-op until the
  next reload. The early-return path now stamps the live instance.
* **The transient-OOM retry keeps every promise.** Its replan -- routinely
  carrying preemption victims for a tier load -- launched without stopping
  them (a spawn into VRAM the plan only imagined free), and its own LRU
  victim skipped the restore book. Both paths now stop and note victims
  exactly like the plan loop.
* **A refused load does not re-tier.** The memo wrote before the admission
  gate, so a 503-refused background load could demote the chat model on the
  way out.
* **The hold spans load_recommended's walk**, not only its final load, and
  a held *streaming* request is refused before the 200 -- a real 503 with
  ``Retry-After`` -- rather than as an in-band SSE error frame.
* **The lease plane honours the tiers.** ``reserve_gpus`` unloaded idle
  residents regardless of tier -- an end-run around "background can never
  displace it". A chat/agent-tier idle resident now refuses a grant the way
  a pinned one does; ``force`` overrides both.
* **The preview answers for the real load.** ``plan_preview``, the slot
  re-check inside ``load_recommended``, and the benchmark's applicability
  check all planned tier-blind and could contradict the load they preview.
  All three now plan at the tier the actual load will use.
* Deliberately unchanged: the in-memory tier memo has no decay (a restart
  or an explicit re-tier is the demotion path, and the TTL sweep still
  reclaims idle residents of every tier), and the gate trades FIFO progress
  for tier order -- a sustained stream of tier-1/2 loads can park a
  background waiter, accepted and documented rather than papered over.

## D47 -- The 2026-08-26 ops review: close the failures that report success

An OpenClaw-side agent reviewed the running rig read-only and filed a grounded
list (client-kept document, 2026-08-26). The thread through its server-side
items is one defect class: **operations that "work" and are quietly wrong** --
a settings write that silently nulls forty fields, a fallback window a session
cannot live in, an eviction whose "why" scrolls away, a benchmark only its
starter can find, a placement at half speed with nothing saying so, and an
open inference port whose abusers cannot be named. Landed together:

1. **`PATCH /api/models/{id}/settings`** (RFC 7386 merge: present keys set,
   ``null`` clears, absent untouched; an unknown key is a 400 naming it, not
   an ignored no-op). PUT stays the full replace and now says so loudly.
   Same D32 gate as PUT; `sfctl models settings --set` writes through PATCH
   now, so only the named fields travel.
2. **`settings.min_ctx`**: refuse a load whose planned window per slot would
   land below it -- for the JIT path especially, where a 61k window that
   "works" per turn shreds a 51k-prompt session through compaction. Applied
   only when the request names no ctx_size (D14: an explicit ask is honoured);
   the refusal names the setting.
3. **`settings.allowed_devices`**: the soft cousin of ``device_override`` --
   a set the planner may choose within, so a model with otherwise-null
   settings cannot sprawl onto cards its owner never meant for it. An
   explicit override outranks it, like it outranks ``excluded_devices``.
4. **`LoadPlan.placement_tier`** (``optimal``/``degraded``) and a plan note
   whenever a split mixes compute generations -- measured ~half generation
   speed on this rig's 5090+3090 splits, previously surfacing as a different
   complaint. A thinking-arch model loading with no ``reasoning_format`` also
   warns at load time, since that failure lands on the client.
5. **`GET /api/evictions`**: a ring of ``{ts, evicted, evicted_by, reason,
   freed_bytes, priority}`` with ``reason`` in {plan, oom-retry, ttl, lease,
   removed}. In-memory on purpose: the question is asked about the running
   server.
6. **`GET /api/benchmark/jobs`** plus a ``benchmark`` block in `/api/status`
   while one runs: the job table stops being job_id-or-nothing.
7. **Request attribution**: every inference request is counted against its
   peer IP or self-declared ``X-SF-Client`` label, rolled up in
   `/api/status.clients` over the trailing hour. Without it, naming one
   heavy client took host-side netstat and hours; the ring is the whole
   defence until ``server.api_key`` is set.
8. **`GET /api/models/{id}/options`**: the MCP ``model_options`` capacity
   table over plain REST -- read-only math a planning agent without MCP
   credentials previously had to estimate.

Also verified against the review rather than changed: the Windows CI red was
the unresolvable ``setup-uv@v10`` ref (fixed separately -- both legs died at
"Set up job", before any product code ran), and the watchdog already enforces
PIN/key with the D44 lockout on its whole mutation surface -- the review
predates that landing; the runbook now records it.

**Deliberately not taken here**: lease priority classes and calendars (D46's
tiers already govern lease grants; a second priority axis wants its own
decision), slot save/restore across reloads, observed-tps catalog
calibration, and everything client-side (OpenClaw catalog entries, fallback
chains, the layout decision, ``server.api_key`` rollout) -- those are the
operator's calls, made against the live rig.

**Tests.** `tests/unit/test_catalog_routes.py` (PATCH round-trip, null-clears,
unknown-field 400; evictions endpoint incl. ``since``; jobs list + status
block; options over GET; the clients rollup), `tests/unit/
test_placement_policy.py` (min_ctx floor/refusal/explicit-ask, allowed_devices
bound and empty-set refusal, mixed-generation grading),
`tests/unit/test_api_hardening.py` (PATCH joins the D32 gate).

## D48 -- A tier a restart cannot forget, and a load profile worth keeping

**Problem.** D46 gave a load a tier and remembered it in memory, on the reasoning that a tier
describes what the clients are doing *right now*. The hole is that the memo dies with the process.
The chat model on this rig is tiered once, by the companion app, at the start of a session; every
gateway restart -- an engine update, an autostart at login, a crash -- dropped that, and the next
just-in-time reload came back at **background**: evictable by the next background load, holding
nothing off, taking whatever placement was left. Nothing reported the demotion, because from the
server's side nothing had failed. Alongside it, five smaller gaps found in the same pass: a
`load_recommended` walk that costs minutes resolved a context/KV/slot profile and then threw it
away; `settings.max_parallel_cap` was advice the estimator took and a load request could exceed;
`planner.prefer_single_gpu` was a whole-box policy with no per-model exception; every tier idled
out at one `models.default_ttl_s`; and a 503 raised by a hold was indistinguishable, by code, from
a 503 meaning "a request is in flight".

**Decision.** A tier is a **persisted setting** with the runtime memo above it, a request may state
its own tier for its own turn, and the profile a recommendation walk resolves can be frozen into
settings on request. Two per-model hints become answers.

1. **One ladder, walked everywhere.** The tier of a load is: the explicit ask on the request, else
   the in-memory memo of this model's last explicit load, else the model's saved
   `settings.priority` (1 / 2 / 3, or null for "no standing opinion"), else background. Both
   `_resolve_tier` and `_effective_priority` walk it, so admission, TTL arithmetic and the load
   path cannot disagree. The memo still outranks the setting -- what the clients are doing this
   minute beats the standing default -- and every internal caller (autoload, the pin reconciler,
   the rebalancer, an admin restart, the GUI buttons) passes no tier and inherits the fallback.
   The cost is one registry lookup -- a lock hop -- on the admission path whenever neither an
   instance nor a memo answers. Caching the setting beside the memo was the alternative and was
   not taken: it is a second copy of a value the settings routes can change under it, which is the
   class of quiet disagreement this entry exists to close.

   This **revises D46's amendment**, which recorded as deliberate that "the in-memory tier memo has
   no decay (a restart or an explicit re-tier is the demotion path, and the TTL sweep still
   reclaims idle residents of every tier)". The memo still has no decay, and a restart still clears
   it. What changes is where a restart *lands*: not on background, but on the saved tier. A restart
   is therefore no longer a demotion path -- an explicit re-tier is, and so is clearing the
   setting. The TTL half stands and is now per tier (5).

2. **A tier is not a launch-time delta (D13).** `priority` never reaches the child's argv, so the
   three places that compare a whole `ModelSettings` against the defaults to decide whether a
   preset-only virtual model may share its base's `llama-server` -- `ModelManager.serving_record`
   and the GUI's `has_launch_overrides` / `shares_base_instance` -- normalise it out of both sides.
   Without that, giving a persona a standing tier would have split it silently onto its own
   instance and cost a second full copy of the model in VRAM, which is precisely the VRAM the
   preset sharing exists to save.

3. **A request may state its own tier.** `priority` is accepted in the JSON body of
   `POST /v1/chat/completions` and `POST /v1/completions` (and their `/api/v0` twins by
   delegation), consumed before forwarding exactly as LM Studio's `ttl` is. Junk is **refused**
   with a 400 naming the parameter rather than ignored the way a junk `ttl` is: a mistyped TTL
   costs a wrong idle timer, a mistyped tier silently demotes a chat turn to background and then
   has it refused during the next load -- the failure this field exists to prevent. The threading
   rule is one sentence: **a request's tier gates its own admission and tiers the just-in-time load
   it triggers; it never re-tiers a running instance and never writes the memo.** A bot naming
   `priority: 1` cannot promote the instance a person's chat is sharing. Security: the load routes
   already accept an unauthenticated `priority: 1` on an open install, so a request-level tier adds
   no privilege -- a tier-1 inference request can open a hold through its JIT load exactly as an
   unauthenticated `load_model` could, and `server.api_key` remains the fence.

4. **The hold answers in its own code.** The D46 hold refusal now carries `code: "priority_hold"`
   beside its class (the `benchmark_busy` precedent). Every other `ModelBusyError` means "wait for
   a request to finish"; this one means "wait for a *load* to finish", and a client that wanted to
   tell them apart had only prose to match on. Class, status, `Retry-After` and
   `details.priority_hold` are unchanged.

5. **An idle timer per tier.** `models.ttl_by_priority` maps a tier to seconds and is consulted
   between a model's own `settings.ttl_s` and `models.default_ttl_s`, so the chat model can stay
   resident for an hour while background work is reaped in minutes without either model carrying a
   per-model override. It ships **empty**, which gives every tier `default_ttl_s` -- byte-identical
   to the pre-D48 answer, because a populated default would have quietly shortened background
   residency on every existing install, and a shipped default does not make a policy decision. The
   suggested `{1: 3600, 2: 1800, 3: 900}` lives in `config.example.yaml`'s annotation instead. The
   tier is resolved from the *instance* when a TTL is stamped, and re-tiering a ready instance now
   restamps it -- which deliberately discards any per-request `ttl` override standing on that
   instance, because a re-tier is a statement about what the model is and outranks one request's
   opinion about how long it should live.

   *Amended 2026-09-23: superseded by D60.* The map no longer ships empty. D60's first rule
   (2026-09-09) made `{1: 900, 2: 900, 3: 600}` with `default_ttl_s: 600` the shipped policy,
   and `config.example.yaml` carries those numbers, not the `{1: 3600, 2: 1800, 3: 900}`
   suggested here. The mechanism -- the tier resolved from the instance, the restamp on a
   re-tier -- is unchanged; read D60 for the numbers and the owner's reasoning.

6. **`load_recommended` can keep what it found.** `kv_min` reaches the MCP tool (REST and the
   manager already had it). `max_slots` caps the slot count for one call: the estimator's answer is
   what a placement *could* sustain, and a caller that knows it has three bots does not want the
   other five slots' KV cache priced into the fit. It is applied inside the walk, before the
   descent loop verifies the count, so the winning plan is really planned at the capped number --
   and deliberately not plumbed into the planner's capacity sizing, where the catalog's concurrency
   figures stay policy-free. `persist` writes the resolved profile -- context per slot, both KV
   cache types, the slot count and the tier -- into the model's saved settings after the load
   succeeds, sourced from the plan that actually launched rather than from what the walk hoped for.
   The placement is deliberately **not** written: a set of cards is a one-shot load argument (D36),
   and the cards that happened to be free this minute are not a property of the model.

   Two hard refusals run *before* the walk, because a refusal the caller could have had at once is
   worse the later it arrives: a preset-only virtual model (the write would land on the base and
   every persona sharing it; the message names the base id to call it on), and a benchmark already
   running on that model (it rewrites these very fields and restores them at the end). *After* a
   load has succeeded, anything that refuses the save is a **skip with a warning**, never a raise:
   a benchmark that started during the multi-minute load, or the settings validation rejecting the
   resolved row when a cap was lowered under a resident. The model is loaded either way, and
   turning a good load into an error over its bookkeeping half is the worse answer -- so a success
   here means the model is loaded and does not by itself prove the profile was saved. The trade
   `persist` makes is stated wherever it is offered: it **freezes** the KV ladder and the slot
   estimator for that model until the fields are nulled again (`PATCH /api/models/{id}/settings`
   with nulls, D47).

   This **revises D47**, which listed among the things it deliberately did not take "slot
   save/restore across reloads". D47 declined the *automatic* half, and that still stands: nothing
   is saved or restored behind the operator's back. `persist` is the explicit half -- a caller that
   asks for the profile to be kept gets it written, once, and can clear it the same way it was set.

   Over REST the flag is D32-gated inside the handler. `POST /load-recommended` stays ungated
   (residency is open, LM Studio parity), but a body field that writes settings is exactly the box
   change `_ADMIN_SETTINGS_SUFFIXES` protects, and `is_admin_mutation` can only see a method and a
   path. `auth.require_admin_action` is the first body-gated admin check: `server.api_key`
   configured (the middleware already authenticated the caller), else a local peer that is not a
   cross-site browser page, else the MCP pairing PIN, else the existing 403
   `remote_admin_requires_credential` -- worded so the caller knows the route stays open and the
   same request without `persist` is accepted. The MCP tool needs no extra gate: a mutating MCP
   POST from off the box already passes the D32 middleware, and stdio is local trust.

7. **A stated cap is a ceiling, refused at both ends.** `settings.max_parallel_cap` was a bound on
   the estimator that an explicit `parallel` walked straight past. Now `ModelManager.load` refuses
   a **request** `parallel` above the cap (400, `param: "parallel"`, details carrying the cap and
   the requested value) and `Registry.save_settings` refuses to store settings whose own `parallel`
   exceeds the cap (`param: "settings"`). D14's promise -- an explicit value is honoured verbatim,
   never silently clamped -- and a cap the operator stated cannot both be satisfied, so the
   conflict is refused loudly rather than resolved quietly in either direction. The cross-check is
   deliberately not a pydantic `model_validator`: `Registry._settings_from` falls back to
   `ModelSettings()` when hydration raises, so a legacy row that violated a cap added later would
   not merely fail to load, it would reset that model's every saved field on every scan.

8. **`prefer_single_gpu` per model.** `settings.prefer_single_gpu` is a tri-state -- `None`
   inherits `planner.prefer_single_gpu` -- read at the planner's single placement site. It governs
   the **primary** placement walk only: the eviction-fallback round still tries single-card
   placements before splits regardless of the flag, because there the alternative is refusing the
   load outright and the cheap option is always worth a try.

**Surfaces.** `settings.priority`, `settings.prefer_single_gpu` and the now-hard
`settings.max_parallel_cap` over `PUT`/`PATCH /api/models/{id}/settings` and in the GUI settings
dialog (*Load priority*, *Prefer a single GPU*, *Max parallel slots*); `models.ttl_by_priority` in
`config.yaml` and as three per-tier rows on the Setup tab; `priority` in the body of
`POST /v1/chat/completions` and `POST /v1/completions`; `kv_min`, `max_slots` and `persist` on
`POST /api/models/{id}/load-recommended` and the `load_recommended` MCP tool, with `--max-slots`
and `--persist` on `sfctl models load-recommended`; `priority` on `GET /api/models` rows, in the
`studioforge` block of `/v1/models` for loaded models, and -- beside `speculative` -- on every MCP
compact instance, which lights up `server_status`, `model_info`, `load_model` and
`load_recommended` at once; the tier as a chip and a word in the detail line on the dashboard's
loaded cards, and a `Prio` column in `sfctl status`; and `code: "priority_hold"` on the hold's 503,
which `sfctl` rewrites into "held off while tier-1 'X' loads".

**A refusal that was written in D46 goes live here.** `reserve_gpus` refuses a grant whose cards
hold an *idle* chat- or agent-tier resident (`LeaseConflictError`, `force=true` overrides it
exactly as it does for a pin) -- D46's rule that the lease plane must not be an end-run around the
tiers. That branch was near-unreachable in practice while tiers died with the process: after any
restart every resident was background. With tiers persisted it fires for real, so the workflows that
lease cards on this rig -- the image gateway taking a card for a render, ClawChat reserving one for a
companion -- should expect it and pass `force=true` deliberately rather than read it as a new
refusal.

**One vocabulary, three hand-kept copies.** The tier set 1/2/3 is now written out by hand in three
places: the `ModelSettings.priority` validator, the `models.ttl_by_priority` config validator and
the GUI's `PRIORITY_LABELS`. None of `types`, `config` or `gui` may import `core.priority` -- that
is the dependency direction in `docs/DEVELOPMENT.md` -- so each carries a pointer comment to
`core/priority.py`, and a unit test pins the GUI's copy against core's. A fourth tier would be four
edits; that is the accepted price of the import rule, recorded so the next person finds all three.

**Deliberately not taken here**: auto-queueing held loads -- the trade documented in
`core/priority.py` stands, and an inference socket must drain rather than park through a
multi-minute load; `min_slots` (`settings.parallel` already states a floor, and a second knob
pointing the other way at the same estimator is two ways to say one thing); persisting the
placement a `load_recommended` walk chose (a placement is a one-shot load argument, D36); lease
priority classes and calendars, which D47 also declined and which still want their own decision;
per-request tiers on `/v1/embeddings`, `/v1/rerank` and `/v1/tokenize` (the same scope `ttl` has --
these are short calls, not the multi-minute loads a hold exists for); and the legacy hole in (7) --
a settings row whose own `parallel` exceeds a cap added later still just-in-time loads, because
only the request argument is checked. No settings write on such a model then succeeds until the
pair is consistent -- the whole resulting row is validated, not just the fields sent, so any
`PATCH` must also lower `parallel` or raise the cap -- and `parallel_bench`'s post-sweep restore
of that model hits the same
refusal if an operator lowers its cap mid-run: the restore is swallowed, the report says
`restored: false` and carries a note, and the model is left at the benchmark's settings.

**Tests.** `tests/unit/test_priority.py` (the resolution ladder -- the saved tier sitting between
the memo and background, a fresh manager loading a saved chat model at the chat tier, a running
instance still outranking the setting, a tier for a model that no longer exists answering
background rather than raising; the request tier's admission, that it never re-tiers a running
instance and leaves no memo behind; the `priority_hold` code and its details block; the D13 sharing
pin, that a tiered persona still shares its base's instance),
`tests/unit/test_gateway_lifecycle.py` (the `ttl_by_priority` matrix, an empty map answering
exactly as it did before for every tier, a tier TTL of 0 keeping that tier resident, a re-tier
restamping the effective TTL, and `_pop_priority` taking the field out of the upstream payload),
`tests/unit/test_load_recommended.py` (`max_slots` capping the chosen count and the 400 below 1,
what `persist` writes, that the placement is not among it, its two hard refusals and its post-load
skips), `tests/unit/test_planner_parallel.py` and `tests/unit/test_registry.py` (both cap refusals,
a request at the cap honoured verbatim, and a legacy row above the cap still hydrating with its
fields intact and still loading), `tests/unit/test_placement_policy.py` (per-model
`prefer_single_gpu` overriding the global in both directions, `None` inheriting it),
`tests/unit/test_mcp.py` (the tool schema and the compact instance's new keys),
`tests/unit/test_catalog_routes.py` and `tests/unit/test_api_hardening.py` (every body knob
reaching the manager, the tier on `/api/models` rows and on `/v1/models` entries for loaded models
only, and the body-gated `persist` 403), `tests/unit/test_request_priority.py` (the tier never
reaching `llama-server` on either OpenAI route, the 400 naming the parameter, and a hold that
refuses a background turn while a chat turn passes), `tests/unit/test_gui_setup_tab.py` and
`tests/unit/test_gui.py` (the custom-widget bookkeeping for the per-tier TTL rows, the GUI's tier
vocabulary pinned against core's, the D13 GUI half, and the settings-form round trip), and
`tests/unit/test_companion.py` (the `Prio` column, the flags omitted when unset, the rewritten hold
message, and a plain busy 503 left untouched by that branch).

### D48, amended the same day: what the review pass corrected

A second review round over the diff, before it ever ran. None of these is a
new rule; each is the decision above actually enforced -- and two of them
move a line the entry itself had drawn in the wrong place.

* **A request tier cannot demote the load it triggers.** `ensure_loaded`
  passed the request's tier straight into the just-in-time load, so a single
  background-tagged turn against the chat model cold-loaded it at tier 3 and
  it stayed there for the whole residency, with no path back -- the silent
  demotion this whole entry exists to close, arriving through the very field
  (3) added to prevent it. The load now runs at
  `min(requested, standing)`, with `standing` re-resolved under the load lock
  so an explicit load that tiered the model while this caller queued is not
  undone. Admission is unchanged: a request is still gated on its *verbatim*
  tier, so a turn may claim less urgency for itself without demoting the
  model everybody else shares. The rule in (3) gains a clause: a request's
  tier gates its own admission and tiers the load it triggers, **only
  upwards**.
* **Both explicit load routes re-tier a resident identically.** D46's
  amendment made `load`'s ready-instance branch stamp the live instance;
  `load_recommended`'s already-resident early return did not, so the same ask
  answered differently depending on which door it arrived through -- and the
  `refresh_ttl` inside `_persist_load_profile` then priced the stale tier.
  Both routes now call one `_retier_resident` helper. That early return also
  honours `max_slots` now: an over-cap resident is reloaded rather than
  handed back, because being handed eight slots is not an answer to "cap this
  call at three".
* **The re-tier's TTL restamp is gated on a configured map.** (5) records the
  restamp as deliberately discarding any per-request `ttl` override standing
  on the instance. That trade is only worth making where a tier can change
  the answer: while `models.ttl_by_priority` is empty -- the shipped default,
  and therefore most installs -- the restamp cannot reprice anything and only
  throws the override away for nothing. It now runs only when the map is
  populated. The populated case is unchanged, and still discards the
  override.
  *Amended 2026-09-23:* since D60 the map ships populated
  (`{1: 900, 2: 900, 3: 600}`), so on a default install the restamp runs;
  "the shipped default" above describes the pre-D60 world. See D60.
* **`persist` writes a tier only when the caller named one.** It wrote the
  *resolved* tier, which meant a call that said nothing about priority could
  capture another client's in-memory memo as this model's permanent setting,
  or materialise the implicit background default as though somebody had
  chosen it -- a standing setting invented out of a runtime accident, which
  is the class of quiet disagreement (1) exists to close. The parameter is
  now the caller's **explicit ask**, and the key is simply absent from the
  update when there is none, so the stored tier carries through untouched.
  The post-load skip in (6) also widened past `BadRequestError` to every
  `StudioForgeError` (the record deleted while the multi-minute walk ran) and
  to whatever the storage layer raises on a bad day: the promise is that a
  good load is never failed by its bookkeeping half, and a narrow `except`
  only kept it for the failures that had been thought of.
* **The cap's legacy hole is narrower than (7) recorded, in both
  directions.** The *request* check now takes `enforce_parallel_cap=False`
  from the three internal callers that replay a shape this server already
  launched -- the priority-eviction restore, the D42 rebalancer, and
  `parallel_bench`'s leave-as-found -- because each reproduces a live
  instance's own `plan.parallel` rather than stating a count, and a cap
  lowered under a resident must not be the reason the box cannot be put back
  the way it was found. So the residual hole recorded in "deliberately not
  taken" widens from "a legacy row still just-in-time loads" to **every path
  that reproduces an existing instance keeps working**; and the `restored:
  false` symptom recorded beside it no longer follows from a cap lowered
  mid-run, since the benchmark's restore is exactly such a replay. What is
  left of that symptom is a restore that fails for the ordinary reasons a
  load fails. In the other direction, `Registry.save_settings`'s cross-check
  now fires only when the submitted row **changes** `parallel` or
  `max_parallel_cap`: refusing every save of a row that already carried the
  conflict bricked unrelated edits -- a ttl, a pin, the GUI A/B helper's
  save-and-restore round trip -- over a conflict this caller neither created
  nor asserted. Touch either number and it is an assertion again, and it is
  refused. Both refusals now carry the two numbers in machine-readable
  `details`.
* **A standing tier nothing would ever read is refused, not stored.** (2)
  normalises `priority` out of the sharing comparison so a tiered persona
  keeps sharing its base's `llama-server` -- which is also precisely why the
  persona's own row is never the one a tier is read from: every tier read
  resolves the serving record. Storing it showed the operator a saved value
  that did nothing. `save_settings` now refuses a non-null `priority` on a
  preset-only virtual model, naming the base id to set it on; a persona
  carrying any launch override of its own keeps the field, because it earns
  its own instance and its own row is then what `_settings_priority` reads
  (the test mirrors `_NON_LAUNCH_SETTINGS`, and says so). The GUI disables
  the select for a sharing persona rather than letting the operator meet the
  refusal, and `plan_preview` now resolves its tier through the serving
  record, so the preview prices the tier the load will actually run at.
* **The product's own chat claims the chat tier.** The GUI Chat tab loaded at
  the default -- background -- so a person typing into StudioForge's own
  window could be held off, or outranked on the cards, by an agent's tier-2
  load. It now loads at tier 1, which is the definition (3) gives that tier.
* Smaller, same pass: `ModelManager.effective_priority` /
  `effective_priority_for` are public, so `GET /api/models` no longer reaches
  into the private ladder; the `ModelSettings.priority` validator rejects
  `1.0` and `True`, which `int`-by-equality had been letting through; and the
  Setup tab's per-tier TTL rows refuse a bad box **by name** instead of
  dropping that tier from the mapping in silence, with the same message
  shown under the rows as you type.

## D49 -- A filter that hid 120 builds, and an install that had already switched

**Problem.** Three failures, found together on 2026-08-28 by asking the live rig a simple question
-- *is there a newer llama.cpp?* -- and disbelieving the answer.

**The blackout.** Every surface said no. `GET /api/engine/releases` returned `[]`, the Server tab's
update line said "Engine b10549" and nothing else, and `studioforge engine --check` printed
"already on the newest release". All three were reading one function, and that function was
wrong: upstream now publishes its ordinary `bNNNN` build releases with GitHub's `prerelease` flag
**set**. Measured against the API that afternoon: of the newest 100 release entries, 71 were
prerelease `bNNNN` builds, and the first entry the filter let through was `b10549` -- the build
already installed on this box. **120 builds (`b10550` through `b10669`) existed and were invisible
to every caller at once**, and the product reported that as being up to date. The filter had not
broken; upstream's metadata had moved under a rule written for a different shape, and nothing
anywhere could say so, because the filter's reasons went to `log.debug` and were dropped.

Two things made it worse rather than merely wrong. The release list was fetched as **one**
over-sized page, so the answer cliffed on the caller's `limit`: with 71 of 100 entries rejected,
`limit=5` fetched 20 entries and returned nothing, `limit=20` fetched 40 and returned nothing, and
`limit=50` fetched 100 and returned 26 -- one repository, three different universes, depending on
who asked. And "no update available" and "every candidate was filtered out" rendered identically,
so the one piece of information a user could have acted on was the one piece never shown.

**The activation-ordering lie.** `install()` ended with `_finalize(..., activate=True)`,
unconditionally. `engine --update` therefore installed-and-activated, *then* smoke-tested, and on
failure printed `keeping b10425 active` -- while `active.json` already named the build that had
just failed its GPU micro-load. The comment above that branch stated the invariant ("never
activated until the smoke test passes") that the code three lines below violated. The same
implicit activate is where pin/active drift came from: nothing but the CLI ever wrote
`engine.pinned_tag`, so `PATCH /api/config` could set the pin, report success, and change nothing,
because `active()` reads `active.json` first. The disagreement was a boot-time log line and
nothing else.

**The locked-out remote operator.** On the shipped default (no `server.api_key`), D32 accepts
box-changing routes only from the machine itself. The GUI knew that and rendered every engine
button enabled anyway, so a browser on another machine got a red toast per click with no way to
learn what would ever make it work. `POST /api/engine/validate-flags` was gated with the rest of
`/api/engine/` by a path prefix, though it changes nothing on the box -- it reads one binary's
`--help` -- so the one thing a remote operator most wants before saving expert flags was the one
thing refused. In the other direction the GUI was *more* permissive than the API: `smoke_engine`
had no `require_local_admin` at all, and it spawns a real GPU micro-load.

**Two prior statements this entry revises.**

The first is the release filter's own rationale, written on 2026-08-18 against a `v0.1.2`
prerelease that carried no assets:

> `prerelease` entries are excluded unless `include_prerelease`, because upstream uses them for
> things that are not build releases

That was a true observation turned into a false rule. The `v0.1.2` case was never about the
prerelease flag: a `vX.Y.Z` tag is rejected by the tag scheme (`^b\d+$`), unconditionally and for
reasons that have nothing to do with release kind -- `pinned_tag`, the `llama-bNNNN-bin-...` asset
parser, `engines/<tag>/`, `active.json` and the source-build `git clone --branch <tag>` all assume
`bNNNN`. The prerelease rejection was the cheap-looking second lock on a door the tag regex
already held shut, and it is the lock that later jammed against the whole building. **Revised: the
flag decides nothing for a tag that matches `ENGINE_TAG_RE`.** Drafts stay rejected always (their
assets genuinely 404), the tag scheme stays unconditional, and asset eligibility -- "does this
release carry an archive this OS, arch and driver can run" -- is what it always should have been:
the real gate.

Beside it, in the same docstring:

> Sorted by build number descending rather than trusting the API's order, and over-fetched
> (`per_page >= 2*limit`) so filtering out prereleases cannot return fewer tags than asked for.

The second half is not a weaker guarantee than it sounds, it is not a guarantee at all: doubling
the page size bounds the *filtering rate* it survives, and 71% was over that bound at every
`limit`. **Revised:** the contract is now "fewer is possible, and what was filtered is recorded" --
paging replaces over-fetching, and `last_release_scan` carries the shortfall's reasons so the
caller can say them out loud.

The second prior statement is D3's update procedure:

> **Update procedure:** bump `engine.pinned_tag` in `config.yaml` (or use the Server tab / `sfctl
> update engine`), which fetches, extracts, smoke-tests, and activates. Rollback = set the tag
> back; the previous directory is still there.

Three things wrong with one sentence. Bumping the pin fetches nothing and activates nothing --
that was true when the pin was read at boot and stopped being true when `active.json` was
introduced as the load-time answer. `sfctl update engine` has never existed (`sfctl update`
manages *StudioForge's own* releases). And the rollback it promises is the part that matters at
3 a.m.: setting the tag back is a no-op, so an operator following this line watched the old build
stay unused and the new one keep serving. **Revised:** the pin is what survives a restart and
`active.json` is what the next load reads; changing one without the other is drift, and the
supported move -- forwards or backwards -- is `POST /api/engine/activate`, `studioforge engine
--activate <tag>`, or the GUI's *activate + reload*, each of which writes **both**.

**Decision.** Sixteen items, landed together because they are one path.

1. **A `bNNNN` tag is a build release whatever GitHub calls it.** `_release_skip_reason` skips the
   prerelease rejection for tags matching `ENGINE_TAG_RE`; drafts are rejected always; the tag
   scheme is unconditional (`include_prerelease=True` widens the release *kind*, never the tag
   scheme). The three reasons are module constants -- `SKIP_DRAFT`, `SKIP_PRERELEASE`,
   `SKIP_TAG_SCHEME` -- so counts group on a stable string rather than on a sentence somebody will
   reword.

2. **The release list is paged.** `list_releases` walks `page=1..RELEASE_MAX_PAGES` (3) at
   `RELEASE_PAGE_SIZE` (100), stopping when `limit` eligible tags are in hand or a short page
   proves it was the last one, deduplicating tags across pages. A run of ineligible entries now
   costs another request rather than the answer.

3. **A filtered-out universe says so.** `EngineManager.last_release_scan` records
   `{examined, kept, skipped, pages, reasons: {reason: count}}`; `check_update` folds it in as
   `filtered` plus a rendered `filter_summary`; and one module function,
   `describe_release_filter(scan)`, is the single renderer -- *"checked 100 releases; 74 filtered
   (71 prerelease non-build tags, 3 non-bNNNN tags)"* -- so the GUI update line, the List-releases
   dialog, `engine --check` and REST cannot word the same number three ways. `check_update`'s
   existing `skipped` list keeps its `[{tag, reason}]` shape and its existing meaning (a per-tag
   *asset* probe failed), because consumers iterate it; the filter counts are the new keys.

4. **Installing and activating are separate decisions.** `install(tag, *, progress=None,
   force=False, activate=False)` -- the implicit activate is gone, and that is a deliberate
   behaviour break. `EngineManager.activate(tag)` validates the tag is installed, writes
   `active.json`, warms the flag cache, and deliberately does **not** pin: the pin lives beside the
   call, in one shared place per surface, so two writers cannot hold two opinions. `ensure_engine`'s
   bootstrap and the source-build path pass `activate=True` (the first engine on a box must
   activate). `engine --update` installs with `activate=False`, smoke-tests, and only on success
   activates, pins and sweeps -- its failure branch now truthfully keeps the current engine and
   says the new build is installed but unused. New `engine --activate <tag>`, and
   `engine --install <tag> --activate-after-install` for the caller's own choice.

5. **`POST /api/engine/activate`.** D32-gated. Rewrites `active.json`, sets and saves
   `engine.pinned_tag` by exactly the path `PATCH /api/config` uses (dotted override → model
   validation → `save()` → the section swapped onto the live config, which every component shares
   by reference), runs the flag sweep, and returns `{tag, previous, offenders, note}`. `previous`
   is the undo. `note` names `POST /api/restart/backend` (Dashboard → *Restart engines*), because
   the single most-reported surprise about switching engines is that loaded children keep the
   binary they were launched with. `GET /api/engine` gains `drift` -- `{pinned, active}` when they
   disagree, `null` otherwise -- and both GUI engine cards render it as a warning badge beside the
   active line.

6. **Saved expert flags are re-checked on every switch.** `revalidate_extra_flags(tag, records)`
   takes any iterable of things with `.id` and `.settings.extra_flags` (this module owns no
   database handle) and returns `[{model_id, errors}]`. Called after a successful activation by the
   route, the GUI and `engine --update`, **before** any force-reload. It never blocks the
   activation: llama-server *ignores* flags it does not recognise, so a stale flag is invisible at
   load time -- which is exactly why the warning has to be loud. This is D2's failure mode
   (`--draft-max` accepted then ignored) arriving through the engine switch instead of through a
   typo.

7. **A reinstall cannot overwrite a binary something is executing.** `EngineManager.tag_in_use` is
   an optional hook the API wires to the supervisor; any re-download over a present tag -- the
   failed-smoke fallthrough *and* `force=True` -- is refused with an `EngineError` naming the
   loaded models, and a hook that raises is treated conservatively as "in use". Extraction now goes
   to a sibling `_<tag>.new` and is swapped in (old directory moved aside, staging renamed into
   place, restored on failure), so a locked file can never leave a half-overwritten live directory.
   The already-present and local-build branches preserve the on-disk variant and the original
   `installed_at` instead of stamping `prebuilt`/now -- the two stamps that had been disarming the
   too-old-driver warning and reshuffling prune's ordering.

8. **The capabilities snapshot stops passing itself off as the running engine.**
   `engine_capabilities.json` is a snapshot taken at one tag; `library_summary` was using it for a
   hard *"unsupported by this engine"* verdict against whatever engine happened to be active.
   It now appends to `unsupported_by_engine` only when the architecture list actually describes the
   active build (a live checkout, or a snapshot whose `source_tag` is the running tag); otherwise
   the model lands in an advisory `unknown_to_architecture_list` bucket beside
   `architecture_list_describes_engine`, `..._source` and `..._detail`, and `studioforge
   capabilities` prints it as a `?` line naming where the list came from rather than a verdict.
   `scripts/refresh_engine_capabilities.py` shallow-clones llama.cpp at a tag, reuses the live
   `extract_from_checkout` (a second parser would drift) and rewrites the snapshot with its
   `source_tag`; `docs/RELEASING.md` carries it as a step.

9. **The panel renders the D32 verdict instead of discovering it on click.** One
   `viewer_may_change_box(ctx)` verdict per engine card: Install, *activate + reload*, *smoke test*
   and the Dashboard's *Restart engines* are disabled for a viewer who cannot act, each carrying
   one tooltip that names both ways in -- a browser on the box, or set `server.api_key` -- plus one
   lock line on the card. *List releases* and *Check for update* stay open: they change nothing.
   `require_local_admin` now runs **before** the busy spinner, and `smoke_engine` gained it,
   closing the drift where the GUI was more permissive than its own REST twin on a GPU micro-load.

10. **A ~600 MB download reports progress.** `install()` maintains
    `EngineManager.install_progress` (`{tag, phase, fraction, done, error, updated_at}`) behind
    whatever callback the caller passed, `GET /api/engine` exposes it for pollers, and the GUI
    paints it into the busy notification from a 0.5 s timer -- polling, not painting from the
    callback, which is the discipline the Downloads tab already uses.

11. **`validate-flags` takes either shape, and is open.** `extra_flags` accepts a string or a list
    of strings (joined with spaces -- the same separator the saved setting is split on); anything
    else is a 400 naming both shapes, and a list with a non-string names the offending index and
    its type. The route joins a small `_OPEN_POST_PATHS` allowlist in `is_admin_mutation`, checked
    *before* the prefix match: the prefix rule is deliberately body-blind and path-only, which is
    right for `/api/engine/install` and wrong for a POST that execs one binary's `--help`. The save
    that makes the flags stick stays gated.

12. **The flags cache is warmed, not discovered.** `engines/<tag>/flags.txt` had exactly one writer,
    reached only from flag validation, so a fresh install reported "no flags" -- reading as a build
    that supports nothing -- until somebody happened to validate a flag string against it. One
    `--help` run of the binary we have just smoke-tested, after a fresh install and inside
    `activate()`. Never fatal; the lazy path stays.

13. **The download path fails legibly.** A disk precheck refuses up front, naming the drive,
    required (asset × 2.5) and free -- and says nothing when the volume cannot be measured, rather
    than blocking on an unknown. `_download` widens its `except` to `OSError` and cleans up the
    `.part`. And a GitHub 403/429 with `x-ratelimit-remaining: 0` becomes an error naming the reset
    time and `GITHUB_TOKEN`/`GH_TOKEN` -- headers `_api_headers` has honoured since it was written
    without ever saying so anywhere a user would look.

14. **The Update launcher will not touch a live rig.** `Update StudioForge.bat` probes
    `http://127.0.0.1:1234/health` with the venv Python and, when a server answers, skips both the
    engine update and the smoke test, pointing at the GUI (Setup or Server → Install, then activate;
    Dashboard → *Restart engines*) and at the REST pair. It probes the **default** port only, and
    says so: a server moved off `1234` is not detected. Its comments describe the
    install-then-smoke-then-activate order, which is the first time they have described the code.

15. **The keep_versions overage is surfaced, not acted on.** Pruning runs only during an install, so
    a box sits with more builds than `engine.keep_versions` and no sign of it. Both engine cards now
    say *"N installed, keep_versions M — older unpinned builds are pruned at the next install."*

16. **A weekly canary asks upstream the same question.**
    `.github/workflows/upstream-canary.yml` (Monday cron + manual dispatch, ubuntu, no GPU) builds a
    real `EngineManager` against a throwaway data directory, asserts `list_releases(limit=10)` is
    non-empty and that the newest tag yields a selectable win/x64 CUDA asset through the real
    `select_asset`, prints the filter summary, and exits 0 with a notice on a rate-limit refusal.
    The next time upstream's metadata moves, this fails on a Monday instead of a user failing to
    get an update for ten days.

**Surfaces.** `POST /api/engine/activate`; `activate` on `POST /api/engine/install`; `drift` and
`install_progress` on `GET /api/engine`; `filtered` and `filter_summary` on `check_update` (and so
on `GET /api/capabilities?check_update=true`); a string-or-list body and no credential requirement
on `POST /api/engine/validate-flags`; `studioforge engine --activate <tag>`,
`--activate-after-install`, and a counted filter line under `--check`/`--list`; the drift badge, the
filter line, the keep_versions note, the install progress text, the disabled-control tooltips and
the lock banner on both engine cards; and the running-server refusal in
`launchers\Update StudioForge.bat`.

**Deliberately not taken here.** *Auto-pruning old engines at startup* -- the overage is real
(four installed against `keep_versions: 3` on this rig) but deleting the rollback engine unprompted
on a live box is destructive, and prune already runs where it belongs, at install time; saying so on
the card is enough (15). *MCP tools for the engine* -- the tool counts are test-enforced against the
servers themselves, REST, the GUI and the CLI all cover the path, and a fourth caller for a
once-a-month operation is not worth a number that has to be reconciled. *Regenerating the `b10425`
capabilities snapshot and bumping the shipped default pin* -- both are the operator's call against
the rig they run, not a decision to slip into a round about update plumbing; the script is provided
and `docs/RELEASING.md` names the step. *A GUI for StudioForge's own self-update* -- a separate
surface with its own rollback machinery (`core/updater.py`), unchanged here.

**Tests.** `tests/unit/test_engine.py` (a prerelease `bNNNN` offered, a draft `bNNNN` not, a
prerelease `vX.Y.Z` not, each asserting which reason constant it recorded; the page walk -- a first
page of 100 ineligible entries still yielding `limit=5` from page 2, five ineligible pages stopping
at the budget, a short page stopping without a wasted request; `describe_release_filter`'s exact
sentence and `check_update` carrying the counts without disturbing `skipped`; install leaving
`active.json` absent and `activate=True` writing it; `activate()` refusing an uninstalled tag,
warming the flags and leaving the pin alone; the reinstall refusals and a failed swap leaving the
installed engine byte-identical; the reused local build keeping its variant and `installed_at`; the
disk precheck and the rate-limit error; the revalidation sweep's offenders and its never-raises
contract; the CLI's install → smoke → activate order, including a failing smoke that leaves
`active.json` and the pin unmoved; and the four engine routes),
`tests/unit/test_api_hardening.py` (activate and smoke-test joining the D32 list, validate-flags
joining the open list, and both accepted body shapes through the middleware from a LAN peer),
`tests/unit/test_engine_features.py` (the capabilities advisory bucket under a stale snapshot, the
hard verdict at the running tag, and the report's `capability_source_tag`),
`tests/unit/test_gui.py` (the filter counts in the empty update line, `engine_filter_note`'s
preference order, the drift badge, the keep_versions note, the offender warning, the progress line,
and `smoke_engine` in the require-local-admin list), and
`tests/unit/test_bat_launchers.py` (the launcher's new block).


---

## D50 -- The build a child is actually running, and the reload that already happened

**Problem (seen live, 2026-08-30).** A log review of the live rig read a 31-second window in which
nothing was wrong and everything was wasted. The GUI's *activate + reload* button had fired
**twice, 118 ms apart** -- one double-click on a button whose work takes half a minute. Each run
force-reloaded every loaded model, so both models were stopped and relaunched twice back to back,
and a 37 GB model was killed **3.6 seconds after it finished becoming ready**. No error was logged,
because nothing failed: the second round faithfully restarted two children that had just been
restarted.

The GUI's double-fire is a GUI bug and is fixed as one (below). The reason the second round was
*able* to be pure churn is three gaps in core, and those are what this entry is mostly about.

**Gap 1: nothing recorded which engine a child was running.** `InstanceInfo.engine_tag` holds the
per-model **pin** -- the tag the load *asked* for -- and `None` means "whatever is active". Almost
every load pins nothing, so almost every instance carried `None`, and every `model_ready` line in
the log said `engine_tag=None`. The question "is this resident already on the build I just
activated?" was therefore unanswerable by any layer: not by the reload loop, not by an operator
reading the log, not by an agent over MCP. Engine drift -- a child serving for hours on a build
that was superseded while it ran -- was invisible in exactly the surfaces built to show it. D49-7's
"is this build in use?" check already knew about this hole and documented it as a supervisor change
it could not make.

*Decision.* The supervisor stamps `InstanceInfo.resolved_engine_tag` at spawn, taken from the
engine manager's own `EngineInfo` -- the same object the binary path comes from -- via a
`resolve_engine_tag` callable injected exactly like `resolve_binary` and `engine_features`, so core
still knows nothing about the engine manager. A supervisor built without one (the GUI's command
preview, tests) falls back to the build directory's name; a resolver that throws yields `None`, and
**every reader treats `None` as "cannot prove this child is current"**, which reloads rather than
skips. `model_ready` now logs the resolved build as `engine_tag=`, and reports the request
separately as `pinned_engine_tag=` only when there genuinely is a pin. The tag is on
`GET /api/models`, on `/api/status`, and in the MCP `_compact_instance` whitelist.
`_tag_in_use_check` reads it too, so refusing a reinstall over a running build is now exact rather
than a guess that went wrong precisely after an activation.

**Gap 2: the reload loop existed three times.** `POST /api/restart/backend` had the canonical
per-model loop; the GUI's *activate + reload* carried its own copy, inside one `try`, which aborted
on the first failure -- one model's OOM left every model after it on the old engine, in silence --
and reloaded children that were already on the build being activated, because of Gap 1. The
Dashboard's *Restart engines* had had the right pattern all along, and said so in its own
docstring: call the API handler in-process, so the GUI and the API cannot drift.

*Decision.* One implementation: `ModelManager.reload_resident(only_stale_engine=, source=)`. The
route is a two-line call into it and keeps `restarted` / `failed` / `count` verbatim (the tray reads
`count` and lists `failed`), adding `skipped` and `active_engine`. Per-model try/except stays the
point of the loop rather than defensive padding: a resident that no longer fits must not stop the
others being moved onto the new engine.

`only_stale_engine=True` is what *activate + reload* passes, and it is what makes **engine
activation idempotent**: a child already on the active build is skipped, with the reason logged, so
running the same request twice restarts nothing the second time. Children still `loading` are
skipped under either flag -- their spawn resolves the active engine on the way through, so they are
already becoming what a reload would make them, and force-reloading a load in flight is how one
click turns into two cold loads of the same weights. A direct Python call to the route handler (the
GUI's pattern) must pass the flag as a **literal keyword** -- an unfilled FastAPI `Body` default
arrives as a truthy `FieldInfo`, so the route treats anything that is not literally `True` as
false; without that, the Dashboard's *Restart engines* would have quietly become
"restart only the stale ones".

**Gap 3: an identical forced reload queued behind one restarted a child seconds old.** The
per-model lock serialises reloads correctly; it just has no opinion about whether the second one
still has work to do.

*Decision.* Every deliberately started child gets a monotonic `InstanceInfo.spawn_seq`. `load()`
reads the resident's number **before** it queues for the per-model lock; if the child holding the
model when it gets in carries a higher one, somebody already did the restart it was about to do,
and the call folds -- logging `forced_reload_coalesced` and returning the live instance. A fold
requires all of: `force=True`, the instance `ready`, a newer `spawn_seq`, **no** explicit
`ctx_size` / `kv_cache_type` / `kv_cache_type_v` / `parallel` / `devices`, and the instance already
on the active engine. The tuning-argument clause excludes the D42 rebalancer and the D46 restore
for free (both pass `devices`), so a fold can never quietly cancel a move; the engine clause exists
because an engine adoption is precisely the reload that must never be swallowed. An explicit
`priority` still re-stamps the ready instance the way the un-forced path does (D46): the reload
folds, the tier does not.

This is deliberately **not** a rate limiter. Two *deliberate* identical restarts cannot be issued
closer together than one child restart takes to finish, so a genuine "reload it again, I mean it"
always arrives after the sequence number it is compared against has stopped moving, and always
runs. A crash relaunch does not bump `spawn_seq`, for the same reason: a reload queued behind a
crash is a human asking for a clean child, and the relaunch was not what they asked for.

**A fourth thing, found while reading the same launch path: `--cache-ram` was per-child.**
`engine.cache_ram_mb: "auto"` resolved to min(25% of system RAM, 32 GiB) and that number was handed
to **every** child. The constant's own comment claimed the cache "can never be the reason the
machine starts swapping" -- true for one resident, and false for the four this rig runs, which
between them promised 128 GiB of a 128 GiB box.

*Decision.* `"auto"` is now a machine-wide **pool**, not a per-child allowance. Each spawn is
granted the pool minus what the other live children hold, floored at `CACHE_RAM_MIN_GRANT_MIB`
(4096) -- because `--cache-ram 0` does not mean "a small cache", it switches the host prompt cache
off, and a starved cache still recovers some evicted prefixes while no cache recovers none. When
the floor forces the total past the pool the spawn logs `cache_ram_pool_oversubscribed` with the
numbers, because past that point the pool is an intention rather than a bound and the operator
staring at a swapping box deserves to be told. An **explicit integer stays per child, verbatim**,
including `0` and `-1`: D14 says an explicit value is honoured, the operator named a number, and
only the automatic setting ever claimed the total was bounded. The grant is recorded on
`InstanceInfo.cache_ram_mib` -- a pool nobody can see the shares of is unauditable -- and computed
once at spawn, then passed into `build_command`, so the number in the argv and the number the API
reports cannot drift apart. A reload re-grants correctly for free: the outgoing child is stopped,
and out of the instance table, before its replacement spawns.

**What this costs.** The first resident onto an empty pool still takes all of it, so the *second*
model on a busy box gets the floor rather than a fair half. That is the deliberate cheap version:
the alternative is re-granting live children, which means restarting them. The floor plus the
warning make the failure legible instead of silent, which is the property the old code lacked.

**The GUI half.** Seven changes, each carrying its full rationale in its docstring:

1. `gui.tabs.single_flight(key, what)` -- one long action at a time, process-wide, guarded at the
   *action* rather than the button (most handlers are lambdas with no button in scope, and a
   disabled button is one WebSocket message away from being enabled again). A second click toasts
   `st.already_running_note` instead of being swallowed: a long action that answers a click with
   nothing is how the double-click happened in the first place. Applied to `activate_engine`,
   `install_engine`, `smoke_engine`, `_restart_engines`, `_restart_model` and `_unload_one` (keyed
   per model -- restarting one model must not block another's button), and the unload-all and
   restart-server confirms. Process-wide, not per-client: the thing being protected is the rig, and
   two browsers pointed at the same box are the same accident as one browser double-clicking.
   First line of defence, not the only one -- Gap 3's fold is correct even for two clicks that
   never met a GUI; this one is instant and says so.
2. `activate_engine` stops hand-rolling the reload: after the D32 gate and the single-flight claim
   it calls `engine_activate` in-process as before, then
   `restart_backend(api_request(ctx), only_stale_engine=True)` -- the `_restart_engines` pattern,
   for its stated reason.
3. A partial adoption is legible: `st.engine_adopt_note(tag, payload)` names what moved, what was
   already current, and -- with ids -- what failed; a run with failures toasts `warning`, not
   `positive`. `st.restart_backend_note` gains the same skip reporting, so "nothing to restart --
   no models are loaded" is reserved for the case it actually describes rather than also covering
   an everything-was-already-current run.
4. Lifecycle before activity: `st.instance_chip` renders `Loading...` (warning) and `Failed`
   (negative) from the instance's own state before falling through to the activity pair -- a child
   mid-spawn has no slots to be busy or idle in, and wore `Idle · actual ctx — · 0 busy / 0 idle ·
   build —` for its whole 30-second load, indistinguishable from a hung idle child.
   `st.loaded_count_text` breaks the header's count apart the same way: `1 loaded · 1 loading`.
5. Per-child engine drift: `st.instance_engine_drift(resolved, active)` badges a running child
   whose `resolved_engine_tag` disagrees with the active build -- the per-child half of D49's
   pin-vs-active badge, and the question *activate + reload* exists to close. Silent unless both
   tags are known: an unprovable child is not a drifting child, and a permanent warning on every
   row is how a warning stops being read.
6. A repaint of a dead panel is not an error: `gui.tabs.element_alive` reads NiceGUI 3.16's
   `Element.is_deleted` (and the client's), answering "gone" for anything it cannot verify, and the
   repaint closures held across awaits -- the Dashboard's loaded-models `refresh`, the engine
   panel's, the capabilities `load`/`after_install`, the Logs tab's -- bail out silently. This is
   the `ERROR nicegui -- The parent element this slot belongs to has been deleted` line from the
   log: the page it belonged to no longer existed, and a fresh panel with its own timer was already
   drawing the same thing.
7. One clock in the log views: `st.log_stamp_utc` stamps plain-stdlib records in structlog's own
   `iso` shape, so `13:20:33 ERROR nicegui` no longer sits nine hours apart from the
   `2026-08-30T04:20:33Z` structlog line describing the same instant. `format_timestamp` is
   untouched -- TTLs and "2 hours ago" are legitimately local; a log is the one surface where two
   clocks cannot coexist.

**Tests.** `tests/unit/test_reload_resident.py` (the response shape; stale-engine skipping and the
idempotent second activation; `loading` children skipped; per-model failure isolation; an unknown
active engine reloading everything; route backward-compat for the tray plus `only_stale_engine`,
including the `FieldInfo` direct-call shape; and the coalescing matrix driven through a real
double-click race -- fold, no fold on explicit `ctx_size`/`devices`/`parallel`, no fold on engine
mismatch, priority still re-stamped, two sequential deliberate reloads both running),
`tests/unit/test_supervisor.py` (the resolved tag stamped for pinned and unpinned loads;
`spawn_seq` machine-wide across restarts; `model_ready` naming the build; the cache-ram grant
recorded, re-granted on reload, and shared rather than repeated by a second resident),
`tests/unit/test_supervisor_features.py` (pool arithmetic without a supervisor; grants summing to
the pool; the floor and its `cache_ram_pool_oversubscribed` warning; explicit `int`/`0`/`-1`
untouched; `-1` never counted as a negative share; the argv carrying the recorded grant; the
engine-tag resolver, its directory-name fallback and its failure path), and
`tests/unit/test_gui.py` (single_flight claiming, blocking, per-model keys and release-on-raise;
`engine_adopt_note` and `restart_backend_note` across restarted/skipped/failed mixes;
`instance_chip` and `loaded_count_text`; `instance_engine_drift` including the unknown-tag
silences; `log_stamp_utc`'s shape and `log_line_text`'s passthrough; and source guards pinning
`activate_engine` to the delegated reload).

---

## D51 -- The planner reads its own observations at plan time

**Problem.** The planner has recorded predicted-vs-actual VRAM on every load since D18
(`Planner.observe` -> the `load_observations` table), and **nothing read those rows back at plan
time**. The single feedback loop was one global `compute_overhead_fraction`, calibrated once at
startup and clamped to 0.03-0.15. One global scalar cannot be two signs at once, and the live rig
had both open simultaneously on 2026-08-30: Dark-Scarlett-27B measured 37258 MB against a formula
35742 (ratio 1.042, an UNDER-estimate), while Gemma-4-E4B measured 8202 MB against a predicted
13377 (ratio 0.613, a 5 GB phantom) -- and the planner predicted 13377 for it again **twelve
seconds after** that observation landed. E4B-style architectures (per-layer embeddings, KV sharing)
are simply not what the generic GGUF-geometry formula describes, and raising the global fraction to
cover Dark-Scarlett makes the Gemma phantom worse. The cost is not cosmetic: a 5 GB phantom on a
24 GB 3090 refuses a co-residency that fits, or pushes the model onto a mixed-generation split this
project's own measurements put at roughly half speed.

**Decision.** At plan time, when a clean successful observation of the same configuration of the
same model exists, trust the measured footprint plus a safety margin, clamped to a band around the
formula:

    corrected_total = clamp(observed_actual x OBS_SAFETY,
                            formula_total x OBS_BAND_MIN,
                            formula_total x OBS_BAND_MAX)

`OBS_SAFETY = 1.10` -- the measured child plus 10%: tensor-split proportions are recomputed from
live free VRAM on every load, so "the same placement" is never bit-identical, and the error
direction must stay *refuse*, never *OOM*. `OBS_BAND_MIN = 0.60` -- a poisoned or fluke row can
never talk the estimate below 60% of the formula (the live Gemma case lands at 0.674, inside it).
`OBS_BAND_MAX = 1.30` -- past 30% over, the formula is missing a term and quietly padding every
plan would hide the bug instead of fixing it. As with `OVERHEAD_FRACTION_MIN`/`MAX`, the clamp is
the point, not a detail: a feedback loop with no bound is a way to make the planner slowly wrong
with nobody noticing. Worked, from the log: Dark-Scarlett 35742 -> 40984 (x1.147, MORE
conservative, its real risk direction); Gemma-4-E4B 13377 -> 9022 (x0.674, ~4.3 GB of phantom
released). `planner.observed_correction: false` makes the whole feature inert.

**The matching key** is `model_id`, `ctx_size` (as `LoadPlan` stores it), `parallel`,
`kv_cache_type`, `kv_cache_type_v`, and the device **COUNT**, not the device list: each card costs
a CUDA context, so the count is a real term, but D42's rebalancer moves a model between same-count
device sets and the tensor split is recomputed every load, so matching the exact list would make
the feature almost never fire. Newest matching row wins -- the newest measurement is the one taken
against the engine build and driver in use now. Only `ok` rows carrying `note='per_pid_v2'`
(`OBSERVATION_NOTE_PER_PID_DEVICE`) are eligible: the rest of the table is contaminated history
(whole-device sums at a median ratio of 2.97; Windows per-pid totals counted once per card, D40),
and a single such row spent as an estimate would triple a model's apparent size. Two independent
guards -- the note check makes a dirty row *unable* to be spent, and `OBS_BAND_MAX` bounds the
damage if a future contamination shape sneaks past it.

**Where it lands.** `Planner._safe_estimate` -- the one funnel every candidate estimate flows
through (the fit check in `_try_devices`, the slot walk in `max_slots_by_vram`, the forced
placement in `_plan_on_devices`, the numbers a `LoadRejected` reports). Correcting anywhere
downstream would leave those disagreeing: a plan sized against a measurement but refused against a
formula. Because `VramEstimate.total_bytes` is a derived sum, the correction is spread uniformly
across the terms (`scaled_estimate`): the Gemma correction is -4.3 GB and `compute_bytes` -- the
term that exists to absorb unmodelled overhead -- physically cannot hold it, and a total corrected
without its KV term would make `_reject`'s `total - kv` describe a placement that does not exist.
The chosen plan carries a note ("estimate corrected x0.67 from the last load of this exact
configuration ...") into the `load planned` line and the API response; per rung it is DEBUG only.
The lookup is injected (`observation_lookup`, wired to `Database.matching_observation` in
`build_state`) beside the D18 sink; it is memoized per `plan_load` call (keyed with `model_id`, so
two racing plans can never cross-attribute a measurement), latches OFF for the rest of the pass on
the first exception after one warning -- a database that cannot answer must cost accuracy, never a
refused load -- and is simply absent for `fits_on` and the catalog's throwaway planners, which stay
formula-only.

**Schema.** `migrations/007_observation_kv_v.sql` adds `load_observations.kv_cache_type_v`, and
`observe()` now stores it. Calibration never needed the V type (it averages ratios across every
model); reading ONE row back as an estimate does, because K and V are set independently and a
quantized V cache is roughly half the V bytes. Pre-007 rows keep NULL, and NULL is read as "this
row cannot say", not "it matched": such a row is accepted only for a lookup whose V equals its K
(the symmetric default) and skipped for any asymmetric cache it might not describe.

**Known limits, deliberately accepted.** *Draft and adapter composition is not in the key*: a row
does not record whether the measured child carried a speculative draft or LoRA adapters, so a model
whose speculative config changes is transiently mis-corrected -- bounded by the band, and
self-healing on the next load, whose row (newest-wins) describes the new composition.
*Calibration double-counting*: `observe()` stores the corrected `predicted_bytes`/`weights_bytes`
for corrected plans, so D18's `suggest_overhead_fraction` mostly stops reacting to errors D51 has
already absorbed (a correctly-corrected load has a negative shortfall and is skipped); the case to
watch is a hard-clamped-down model that then genuinely overruns, whose shortfall reads larger than
it is -- the existing 0.03-0.15 clamp bounds it, now doing double duty.

**Tests.** `tests/unit/test_planner_observed.py` (34: the clamp band at both edges and the 10%
margin; per-device shares scaled with the total; the flag, the missing lookup, the missing row and
the mismatched ctx/parallel/kv/device-count each a no-op; dirty rows unable to match; the NULL-V
rule both ways; a raising lookup latching off after one warning while the plan proceeds; the memo
answering once per pass; `fits_on` staying formula-only; migration 007 applying and `observe()`
storing the V type; and the db/planner note constants agreeing).


---

## D52 -- The local-model gate: "is what is loaded good enough, and what do I call it?"

**Problem.** The operator almost always has *something* loaded, and most loaded models can do most
jobs. But every agent client -- an OpenClaw skill, a ClawChat bot -- reaches the same fork before
every task and has no cheap way to resolve it: send this work to the local `/v1` API, spend forty
seconds loading something bigger, or pay a cloud provider. Answering it from the existing surfaces
means fetching `GET /api/models` or `/v1/models`, parsing model ids for sizes, guessing which of
three resident models is the big one, and knowing that `Q4_K_M` is a quantization and `27B` is not.
Every client that tried re-implemented that badly, and the failure mode is silent: a bot that
decides a 4B is "probably fine" produces worse output with no error anywhere.

**Decision.** One read-only question, asked two ways -- `GET /api/model-gate` and the MCP tool
`check_loaded_model` -- answering a bar (minimum parameters and/or a set of capability tags)
against *current residency only*. It never loads anything; it reports what is loaded and whether it
clears the bar.

**The answer carries the model id.** This is the part that makes it a routing primitive rather than
a trivia question. A caller told "yes, something qualifies" still has to fetch the model list and
guess which resident model was meant, so the response returns `model` (goes straight into the next
`/v1/chat/completions`), `params_b`, `modalities` and the winner's `capabilities`. A yes you cannot
act on is useless. `answer` is a literal `"yes"`/`"no"` string beside the boolean `ok` because weak
clients pattern-match text.

**Unknown never passes.** The gate's promise is "at least this big" / "this capability is present".
A model we cannot *size* cannot make the first promise and a tag we cannot *verify* cannot make the
second, so both fail closed -- an unsized model fails a `min_params` bar exactly as a 4B does. The
asymmetry is deliberate: a false negative costs one unnecessary load, a false positive sends vision
work to a text-only model and returns garbage. `why_not` keeps the two legible and separate
("params 4.0B < 20.0B" versus "cannot verify 'uncensored'"), because they are different operational
problems -- the first says load something bigger, the second says the library does not describe
this model.

**Sizing is layered, and says which layer answered.** `params_source` is `"metadata"` (an exact
`general.parameter_count`, which `gguf.py` already parses into `GgufMeta.param_count`, or a count a
running child reported), `"name"` (size tokens in the model id), or `"estimated"` (file bytes over
the quantization's bits-per-weight). A caller that cares about the difference can see it. The name
parser matters more than it sounds: model ids on this rig are dense with digits that are *not*
sizes -- `Q4_K_M`, `Q8_0`, `b10689`, `BF16`, `f16`, `hb16`, `v2.0` -- so it matches whole tokens
with boundary lookarounds rather than splitting the id, handles MoE (`122B` + `A10B` -> total 122,
active 10), `8x7B` -> 56, and Gemma's effective-size `E4B` -> 4. It deliberately does **not** split
on `.`: `SmolLM2-1.7B` would become `1` and `7B` and report a 1.7B model as clearing a 5B bar.
Bare numbers in `min_params` are **billions** -- nobody says "a 7,000,000,000-parameter model" --
and `"500m"` is 0.5, because a caller who thinks in millions should not have to convert.

**Tags are one open set, not an enum.** `vision`/`audio`/`tools`/`thinking`/`uncensored` are named
booleans on both surfaces that land in the same `tags` set the free-form `tags=` list feeds, and
any tag outside the curated table falls through to a generic matcher (the literal tag as a whole
name token, or in the GGUF's `general.tags`). `tags=vietnamese` or `tags=medical` therefore gets a
truthful answer with **zero code change**, which is what stops this feature needing a release per
tag. Verdicts are tri-state per candidate: `vision`/`tools`/`thinking` come from
`ModelCapabilities`, which was derived from the file at scan time and so is a real `"no"` when
false; `audio`/`video` have no local field at all and are `"unknown"` unless a running child lists
them; curated and generic tags resolve to `"yes"` or `"unknown"` and **never** `"no"`, because a
model id without "uncensored" in it does not thereby prove the model is censored -- most names
simply do not describe their alignment. (HF repo tags would answer some of these exactly, but the
downloader does not retain them; the GGUF `general.tags` array many conversions embed is the local
stand-in, read lazily -- header-only, cached by `(path, mtime)`, off the event loop, and only when
a requested tag actually needs a file.)

**Selection.** Candidates are `ready` instances minus embedding-kind records (an embedding model is
loaded, healthy, and completely unable to serve a chat request -- counting it would produce a yes
that breaks the caller's very next call; asking for `tags=embedding` is refused with a pointer at
`/v1/embeddings`). Largest total wins, unsized sorts last, ties break to the most recent
`last_activity_at`: both are equally good answers, so the tie goes to the one whose weights and
prompt cache are warm. MoE models report `active_params_b` beside the total; the bar gates on the
**total**.

**Reuse rather than a second implementation.** Parameter counts go through
`core/throughput.py` -- its measured `BITS_PER_WEIGHT` table, the longest-prefix `bits_per_weight()`
match for vendor suffixes, and the MoE dense-trunk `active_params()` model, so the gate and the
catalog can never report different active sizes for one model. (Its unknown-quant default is 5.0
bits, "between Q4 and Q5, which is where most of a real library lives"; the gate does not override
it for a ~3% difference on a number whose whole layer is labelled `estimated`.) Modalities go
through one `modalities_from()` that `gui.state.modalities_text` now renders too, so the Dashboard
and the gate cannot drift on whether a running child accepts images.

**Not behind the D32 admin gate, by construction.** `auth.is_admin_mutation` returns False for any
verb outside `{POST, PUT, PATCH, DELETE}`, so a GET is open without an entry in any list. That is
correct here: routing decisions are exactly what LAN clients are supposed to make, and the endpoint
reveals nothing `GET /api/models` does not. The path is `/api/model-gate` and **not**
`/api/models/gate` -- the per-model routes use a greedy `{model_id:path}` converter, and a literal
sibling under that prefix is a standing invitation to a shadowing bug the day a model id starts
with `gate/`.

**A gate must never be the thing that breaks.** `introspect` talks HTTP to a child that may be
mid-restart; any exception is treated as "the child did not answer" and the evaluation falls back to
the scanned record, because failing a *routing* decision over a *reporting* problem is the wrong
trade. The lazy `general.tags` header read swallows every error into an empty tag set for the same
reason.

**The MCP half.** `check_loaded_model` has parameter parity with the route (`min_params`, the five
booleans, `tags` accepting **both** a list and a comma string -- an MCP client sends
`["coding","roleplay"]`, an sfctl-style caller sends `"coding,roleplay"`, and a caller that gets it
half right sends `["coding,roleplay"]`; all three are the same intent, so the tool joins and lets
`parse_tags` split rather than 400ing on a spelling). The response is `gate_answer`'s dict
verbatim: re-projecting it in the MCP layer would be a second place for the contract to drift. The
five booleans are spelled out rather than derived from `SUGAR_TAGS` because the MCP JSON schema is
what a weak model reads -- a named `vision: boolean` is discoverable, a `tags` array is not. A bad
`min_params`/`tags` raises `BadRequestError`, which `_guard` renders as the module's standard
error shape. The docstring follows the D41 weak-model pattern -- literal example calls, then a
numbered recipe naming the *next* call for each branch -- and the INSTRUCTIONS block gains one
QUICK RECIPES line plus a "BEFORE YOU CHOOSE OR LOAD ANYTHING" paragraph placed ahead of the
pin/lease/load material, because the gate's entire value is being asked before the expensive
decision. Existing pinned substrings were added to, never reworded.

**Tool count 19 -> 20 (30 with the watchdog), in nine places** -- the `/api/openclaw-setup`
`next_steps` text, four README mentions, `docs/OPENCLAW.md`, `docs/OPENCLAW-SETUP.md`,
`docs/DEVELOPMENT.md`, the companion README and `sfctl mcp` docstring, and the `test_docs.py`
assertions that exist to catch exactly this rot. Left alone on purpose: the companion proxy's
`MANAGEMENT_FALLBACK_TOOLS`, which is advertised only while the main server is unreachable -- and a
gate call against a dead server can answer nothing useful, so the omission is correct rather than a
missed count. `docs/OPENCLAW.md`'s agent loop gains the gate as **step 1** (steps 2-8 renumbered,
the D41 precedent) with the yes/no branch table and the tag-vocabulary table; the README gains the
feature bullet; the Dashboard/Models/Setup screenshots were re-captured against the live v1.26-08-30
GUI (the first two had been stale since D48 and predated every D50 chip and badge), with the same
selective redaction the originals used.

**Left as future work.** `general.size_label` -- the "27B"/"8x7B" string many conversions embed --
is not retained on `GgufMeta`. Capturing it would mean bumping `META_FORMAT_VERSION` and rescanning
the whole library, which is not worth it while the name parser covers every model on this rig.
There is also no audio indicator anywhere in `ModelCapabilities` or the GGUF metadata this project
parses, which is why an audio bar is answerable only from a live child.

**Tests.** `tests/unit/test_model_gate.py` (95: the `min_params` parse matrix including the
boolean, negative, junk and whitespace rejects; the size-token matrix with quant/engine-token
immunity -- `Q8_0`, `Q4_K_M`, `b10689`, `BF16`, `hb16`, `v2.0` -- plus `1.7B`, `E4B`, `A10B` MoE,
`8x7B`; the estimate fallback and its unknown-quant labelling; unknown size failing a bar; the
tri-state verdict matrix per canonical tag with the unknown-fails wording; uncensored via name
token and via `general.tags`; the generic matcher on arbitrary tags, whole-token only; the lazy
gguf-tags reader cached by `(path, mtime)` and swallowing read errors; embedding exclusion and the
`tags=embedding` refusal; largest-wins selection with the recency tie-break; introspection raising
-> record fallback; the exact response key sets on yes and on no; route 200/400 and its open-GET
status), `tests/unit/test_mcp.py` (the tool listed; REST-parity schema; yes carries the id; no
names the gap; empty server; vision picks the vision model over the bigger text model; both `tags`
spellings and the sugar booleans landing in one requirement; junk `min_params` -> the standard
error shape; the INSTRUCTIONS pin), and `tests/unit/test_docs.py` (the 20/30 counts asserted
against the real servers and the setup text).

**Amended the same day, after an independent adversarial review.** Six findings, all taken:
(1) the companion stdio proxy (`sfctl mcp` -- the path OpenClaw actually connects by) builds its
own instructions string and never forwards the management server's, so the gate was taught on a
surface the target agent never reads; the proxy now opens with the same BEFORE-YOU-CHOOSE-OR-LOAD
recipe, pinned by `test_proxy_instructions_teach_the_gate_before_a_load`. (2) The documented bare
number (`min_params=20`) was rejected at the MCP schema layer as a raw protocol error -- the
`str`-only annotation meant pydantic refused it before `_guard` could answer in the friendly
shape; the signature is now `str | int | float | None`, because the schema is the contract.
(3) A live child's modalities can now VETO a stale vision capability: the record says what the
file can do, the child says what this process was launched able to do, and a projector deleted
after the scan (or a multimodal launched without `--mmproj`) is record-yes/live-no -- precisely
the false positive the module exists to prevent. When the child answered, its answer decides
vision in both directions; a silent child leaves the scan as the best available answer.
(4) `min_params=0` -- the natural programmatic spelling of "no bar" -- was a literal bar that
refused unsized models with "cannot prove >= 0.0B"; zero now means no bar. (5) `general.tags` is
model-card tag soup, and a real creative-writing merge in this library carries `coding`, `math`
and `stem` in its card tags -- so `coding` can no longer be proven by a card tag, only by a name
token ("-Coder-"); identity tags (uncensored, roleplay -- now including "roleplaying") keep the
file path, because tagging a card "uncensored" is the author describing the finetune itself.
A card tag is a claim; a name token is an identity. (6) `supervisor.list()` was the one unguarded
call in the evaluation, and only on the REST surface would its failure have been a 500; it now
degrades to a refusal ("the loaded-model table could not be read; retry shortly") like every other
failure path. One stale count the sweep missed (`docs/OPENCLAW-SETUP.md`'s "confirm it lists the
29 tools" verification step) was corrected to 30, and the header-read docstring's "few
milliseconds" was corrected to the measured 35-90 ms cold. Sugar-tag parity between the MCP
schema and `SUGAR_TAGS` is now pinned on both surfaces.

---

## D53 -- A lease refusal is a promise, not a shortfall

**Problem.** Four reports from the client side, all the same shape: the server knows something and
does not say it in a form a program can use.

1. While a CrucibleForge lease held all four cards, `POST /v1/chat/completions` answered
   `HTTP 507: "Cannot load '<model>' entirely in VRAM: needs 0.00 GiB, 0.00 GiB usable. the
   requested placement names CUDA [0, 1], which is leased to someone else..."`. The prose is right;
   the numbers are a lie of arithmetic -- nothing was ever estimated, because the cards were never
   on offer -- and they read as a sizing bug in the one message whose job is saying whose fault it
   is not. Worse, there was **no machine-readable discriminator**: the story drafter
   substring-matched the word `"leased"`, which breaks the moment the wording improves.
2. `GET /api/leases` returned `idle_s` and `expires_at`; `GET /api/status` did not.
   `GpuLease.idle_s` and `.expires_at` are `@property`, so `ServerStatus.model_dump()` silently
   dropped them -- and `sfctl status` renders its Idle and "Expires in" columns from `/api/status`,
   so both were permanently `-`. Consumers could not tell a live lease from a stale record.
3. CrucibleForge leases as `crucibleforge` for a run and **`crucibleforge-judge`** for the judge
   phase, so a consumer doing exact holder matching saw *no lease at all* for the entire judging
   window. That was a real outage class on the client side.
4. A prompt larger than the loaded slot was forwarded to llama-server, which 400s; `_forward`
   wrapped that into `HTTP 502 upstream_error` -- a server-fault status for a request-shaped
   problem, with the actual limit buried in engine prose. A failover client could not tell "this
   model cannot hold this prompt" (route elsewhere, or shorten) from "the engine fell over" (retry,
   alert), and only one of those is worth a retry.

**Decision. Keep every status code; add the facts.**

**`gpu_leased`, at 507.** `LoadRejected` gains `reason_code: str | None` and `leases: list[dict]`.
`_vram_error` passes `code=rejected.reason_code or None` into `InsufficientVramError` -- the D48
`priority_hold` mechanism, where a per-raise code overrides the class default and `None` leaves it
alone -- and puts `lease`, `leases` and `retry_after_s` in the details. The status stays **507** on
purpose: the image gateway and the drafter already branch on it, and changing a status to carry
information a body can carry breaks working clients for nothing. `api/app.py` now sets
`Retry-After` for *any* status whose details know the wait, which subsumes the old 429-only branch
and gives the leased 507 a header every HTTP client already understands. A genuine shortfall has no
`retry_after_s` and still gets no header -- "come back later" is bad advice when nothing is going
to change.

**The zeros are gone, conditioned on the numbers and not on the code.** `LoadRejected.message()`
omits the "needs X GiB, Y usable" clause when both byte counts are zero, which fixes the
forced-clash refusal *and* the `allowed_devices`-wiped one with the same change. The
`"Cannot load ... entirely in VRAM:"` prefix and the word "leased" inside `reason` are untouched,
because existing substring matchers must keep working through the transition. The third
lease-shaped refusal -- leases removed every usable card -- *did* run a real estimate, so it still
reports `0.00 GiB usable`; that is honest rather than a bug, because there genuinely is none.

**`gpu_leased` only when the lease is the whole cause.** `_note_leases` stamps the code and attaches
the lease records only when the leases took **every** card this load could have used: the
`device_override` set when the model has one (it outranks `allowed_devices` and
`planner.excluded_devices` alike, and a clash with a lease was already refused before planning),
else the live cards narrowed by the model's `allowed_devices` if it has one and by
`planner.excluded_devices` if it does not. A lease standing on some other card while a model genuinely does not fit is context, not
cause: calling that `gpu_leased` would send a client away to wait for a release that will not change
the answer. The prose still names the lease in the suggestions either way. When no lease is involved
and `allowed_devices` matches nothing usable, the code is `allowed_devices_unavailable`; a lease
outranks it, because it is the specific and waitable cause.

**Streaming gets the refusal before the 200.** A streaming request loads *inside* the SSE body, so a
lease refusal arrived as an error frame in an HTTP 200 -- invisible to exactly the client a lease
refusal is written for. `manager.lease_check()` runs beside the D46 `admission_check`, deliberately
conservative: it refuses only where the answer is certain regardless of what the planner would have
done -- the model is **not already resident**, and either its `device_override` is wholly inside the
blocked set, or every card the probe reports is. A model already serving is never refused; a lease
taking the last card says nothing about a model already sitting on it, and refusing its traffic
would turn a display improvement into an outage. Everything less certain falls through to the
in-stream backstop, which now carries `code` and `details` in the frame, so `gpu_leased` and its
lease records survive that path too.

**`retry_after_s` is a re-ask interval, not a countdown.** `lease_view` reports
`min(expires_at - now, 300)`, capped: the honest full answer is `expires_at`, but a client that
sleeps two hours on one number is a client that never notices an early release. A lease held until
released (`idle_ttl_s = None`) has no clock at all, so the error falls back to a documented
`LEASE_OPEN_ENDED_RETRY_S = 60` -- "no advice" reads as "never retry", which is worse than a short
interval.

**One lease projection, everywhere.** `lease_view` gains `state` (`active` | `idle` after 300 s
quiet | `expiring` within 300 s of the sweep, expiry outranking idleness), `holder_family`, `kind`
and `retry_after_s`; `GET /api/status` now goes through it instead of dumping the model. The parity
is pinned by set-equality of the two endpoints' keys rather than by a field list, so the next
derived field cannot drift apart the same way. `holder_family` is everything before the first `-`,
lowercased: one rule, no registry, and both CrucibleForge phases answer `crucibleforge`.

**Amended 2026-09-04 (round 2): the `state` bands are relative to the lease's own TTL.** The two
thresholds above were absolute, and the live vacate test showed what that does to a short lease: a
fresh `idle_ttl_s: 300` lease reported `expiring` from its first second, and an image tenant's 600 s
render lease would read `expiring` for half its life -- the one word a waiting client reads, turned
into noise. Now `idle` begins at `min(300 s, idle_ttl_s / 2)` of quiet and `expiring` covers the
last `min(300 s, idle_ttl_s / 4)` (`lease_idle_after_s`, `lease_expiring_within_s`;
`LEASE_IDLE_FRACTION = 0.5`, `LEASE_EXPIRING_FRACTION = 0.25`). A 300 s lease is therefore `active`
for 150 s, `idle` to 225 s and `expiring` for the last 75 s; a 600 s one 300 / 450 / 600; anything
an hour or longer keeps the D53 numbers to the second, and a TTL-less lease still goes `idle` at
300 s and is never `expiring`. Precedence is unchanged (`vacating` > `expiring` > `idle` >
`active`, D56). `retry_after_s` is untouched. `holder_family` now also splits on `:` (D56 item 7).
Pinned in `tests/unit/test_leases.py::test_lease_state_bands_are_relative_to_a_short_ttl`.

**`holder_family` and `kind` are exposure, not policy, and the docstrings say so loudly.**
`LeaseBook.blocked_for` keys on `model_ids` and never on the holder, and nothing in the book or the
manager matches on either new field. `kind` (`benchmark` | `render` | `agent` | `other`) is derived
from `holder_family` in one function, so the REST view, the MCP view and a 507's lease records
cannot drift into three answers. It exists because "stand down entirely" (a benchmark owns four
cards for an hour) and "wait ninety seconds" (someone is rendering one picture) are opposite answers
that a holder string could not tell apart.

**`context_exceeded`: map, do not precheck.** A 400 from the engine that is the "prompt larger
than the slot" refusal becomes a StudioForge `BadRequestError` with `code="context_exceeded"`,
carrying `model_id`, `ctx_per_slot`, `loaded_context_length` and the engine's own words, on both
the streaming and the non-streaming path (the engine answers a streaming request's first error as
a plain non-stream 400 -- b10689 server-context.cpp:4354 -- so the stream branch sees the same
status). The discriminator is the engine's own: b10689 types both refusals
`exceed_context_size_error` (server-common.cpp `format_error_response`, HTTP 400) and adds
`n_prompt_tokens` / `n_ctx` to the body (server-task.cpp `server_task_result_error::to_json`).
When the type is present no prose is consulted; for engines that predate it, the exact phrases of
the same check are matched (`exceeds the available context`, `larger than the max context`,
`context size has been exceeded`, `context size`, `context window`, `n_ctx`) -- **not** a bare
`exceed`, which would also catch a sampler-parameter 400 and send a client off to shorten a prompt
that was never the problem. A *true* precheck needs a tokenize round-trip on every request; the
mapping is free and equally actionable. **`prompt_tokens` is present only when the engine measured
it** (`n_prompt_tokens`, relayed as-is, with the engine's `n_ctx` as `engine_n_ctx`) and absent
rather than guessed otherwise -- this server does not report a number nobody measured. A real
precheck behind `gateway.precheck_context` remains available as a follow-up if the round-trip is
ever judged worth it. A 500 that mentions context is still `upstream_error`: that is the engine
failing, not the prompt being long (the "too large to process, increase the physical batch size"
refusal is typed `ERROR_TYPE_SERVER` and stays a 500).

**sfctl says when it does not match the server.** `with_client` -- the one place every
server-touching command opens a client -- costs one unauthenticated `/health` GET and warns on
stderr, **once per process**, when the two versions differ. Not fatal, and suppressed under
`--json` (stdout is a parsing contract there, and a caller asking for machine output asked for
quiet). Version comparison is a hand-rolled tuple parse (`1.26-08-31` and its PEP 440 twin
`1.26.8.31` both read `(1, 26, 8, 31)`, the same reading `core/updater.py::_version_key` does
server-side); `packaging` was **not** added, because the format is minted by this repo and the
companion's stated virtue is installing anywhere on a thin dependency list. Junk on either side is
silence: a version check must never be why a working command looks broken. It warns on *any*
inequality, not only a major one -- the 2026-08-26 doc's own item recurred at a three-day skew.

**What was NOT taken, and why.**

* **No status-code change.** `gpu_leased` is a 507, not a 409 or a 503. Every existing client
  branches on 507 for "no room", and a new status would break them in order to say something the
  body now says better.
* **No `priority` or `kind` field stored on `GpuLease`, and no preemption.** The A6 2.1 ask was
  lease priority classes; what shipped is the *descriptive* half only, derived rather than stored.
  Shipping an enforceable-looking `priority` that silently preempts nothing is the D47-class
  "reports success" hazard, and a real preemption ladder (a release protocol, `preempted_by`
  bookkeeping, an appeal path for the holder) is a far larger change than the reporting gap the
  clients actually complained about. The book stays strictly first-come-first-served (D43).
* **No `server.require_key_for_inference`.** It would be a fourth axis on top of
  `api_key` x `mcp.pin` x D32-locality, and a half-key that protects inference but leaves
  `/api/status` open is exactly the partial guarantee D47 exists to stop shipping. D32's own
  rationale is that residency and inference stay open for LM Studio parity. The operator's choice is
  binary and already implemented; what was missing was the *documentation* of the split, now in
  `OPENCLAW-SETUP.md` and `LIMITATIONS.md`, naming `GET /api/status.clients` as the attribution
  surface until a key is set.
* **No change to `LeaseBook.blocked_for` matching.** See above: `holder_family` is for clients.
* **Deferred: quiet windows (2.2) and warm-swap / prompt-cache preservation (2.5).** The first is a
  new persisted registry plus grant-time checking; the second is `--slot-save-path` plumbing plus a
  disk budget. Both are well over 150 lines of genuinely new mechanism, and neither is what the
  reports asked for. `kind` gives clients most of 2.2's practical value in the meantime.
* **A6 2.7 (watchdog PIN) needed no code.** `watchdog/server.py` already enforces bearer key **or**
  `X-MCP-Pin`/`X-StudioForge-Pin`, constant-time, with `?pin=` refused (D44) and the shared lockout;
  it was re-verified against the code and recorded in `docs/RUNBOOK.md` so the "was not re-tested"
  note stops being true.

**Tests.** `tests/unit/test_leases.py` (`holder_family` collapsing the judge suffix; `kind` derived,
with `blocked_for` explicitly unchanged by it; the three `state` bands on an injected clock,
including a TTL-less lease that can go idle but never expiring; `retry_after_s` capped, and `None`
without a TTL; all three lease-shaped refusals answering `gpu_leased` with the lease id and no
invented zeros; `allowed_devices_unavailable` when no lease is why; **the false positive that
matters** -- an unrelated lease on a card this load never wanted leaves `reason_code` `None`;
`lease_check` refusing only the certain cases and never a resident model),
`tests/unit/test_busy_loads.py` (`_vram_error` yielding `gpu_leased` at 507 with
`lease`/`leases`/`retry_after_s`, the open-ended fallback, and an ordinary refusal still
`insufficient_vram`), `tests/unit/test_load_recommended.py` (the second, hand-built 507 carrying the
same code), `tests/unit/test_catalog_routes.py` (`/api/status` and `/api/leases` key set-equality),
`tests/unit/test_request_priority.py` (a streaming lease refusal as a real 507 with `Retry-After`
and the lease detail; a resident model never blocked by the precheck),
`tests/unit/test_gateway_lifecycle.py` (llama.cpp's wording becoming a 400 `context_exceeded` with
`ctx_per_slot` and no invented `prompt_tokens`; the typed b10689 refusal recognised on its `type`
alone with the engine-measured count relayed; a 400 that merely says "exceeds" left alone while the
older untyped wordings still map; an unrelated 400 and a 500 staying `upstream_error`; the
streaming twin; and, back in `test_leases.py`, a forced placement that does not fit on its own card
never blamed on leases standing elsewhere), and `tests/unit/test_companion.py` (both version spellings comparing equal; a
stale sfctl warning once without changing the exit code; a matched pair silent; `--json` quiet and
still parsing; an unusable `/health` changing nothing).

## D54 -- What the child was really launched with, and whether its prompt cache is working

**Problem (SPEC A1/A2, 2026-09-04).** A client read the per-model settings of the 27B story model
-- `cache_reuse: null, cont_batching: null, kv_unified: null` -- as "prefix caching is off", measured
seven concurrent chapter requests at 68,511 `usage.prompt_tokens` against 11,529 for one request,
and asked for the cache to be "enabled", with the verify criterion "prompt tokens toward ~20-25k".
Then it asked whether a flat aggregate at `parallel: 3` was expected, "likely a consequence of
`cont_batching: null`".

Both readings were wrong, and nothing on the server could show that they were. `null` means
*inherit*; the child was launched with `--cache-reuse 256 --cache-ram 32603
--slot-prompt-similarity 0.3 --no-kv-unified`, continuous batching is llama.cpp's default, and
per-request `cache_prompt` defaults to true. But the real argv lived only on the private
`_Instance.argv` and in the child's log file; `InstanceInfo` carried `cache_ram_mib` (D50) and
`speculative` (D38) and nothing else about caching; `/props` does not report the cache flags; the
GUI's command-line panel is a *preview* built without engine features. A reader who wanted to know
what a resident child was really doing had `settings`, and `settings` says `null`.

And `usage.prompt_tokens` cannot show a cache hit: it is `task->n_tokens()`, the *size* of the
prompt. The A1 verify criterion could never be met by any setting.

**Evidence, b10689 sources** (tag `57291f264`, matching `engines/b10689/engine.json`):

- `usage.prompt_tokens` = `slot.task->n_tokens()` (server-context.cpp:2106 -> server-task.cpp:368).
  The work done is `timings.prompt_n`; the work saved is `timings.cache_n` (server-common.cpp:67-73),
  attached to every non-streamed response (server-task.cpp:408) and to the **final streamed chunk**
  (:517) with no request flag. `usage.prompt_tokens_details.cached_tokens` (server-task.cpp:370)
  reaches a stream only with `stream_options.include_usage` (:502; default false, server-task.h:52).
  The gateway forwards all of it untouched: non-stream `_forward` returns `response.json()`
  verbatim apart from `_merge_reasoning`, and `_stream_upstream` yields `aiter_raw()` chunks
  byte-for-byte.
- `/metrics` exports `llamacpp:prompt_tokens_total` ("processed, **excluding cached tokens**") and
  `llamacpp:prompt_tokens_cached_total` ("reused from the cache") (server-task.cpp:1524-1533). The
  collector scraped the first for tok/s deltas and never read the second.
- **No cross-slot prefix sharing.** `get_available_slot` (server-context.cpp:1536-1650) routes a
  request to the idle non-empty slot with the best longest-common-prefix ratio above
  `slot_prompt_similarity` (:1573-1579), else LRU; empty slots are skipped by the similarity pass
  (:1568). Reuse in `update_slots` is `n_past = LCP(slot.prompt.tokens, input)` (:3192) -- the
  slot's *own* previous prompt. At `--parallel 3`, seven simultaneous requests put three on empty
  slots (full prefill each) and defer four (`llamacpp:requests_deferred`), which then land on warm
  slots. Total prefill is ~`3·P + 4·0.14·P ≈ 3.6·P`, not `P + 6·0.14·P ≈ 1.9·P`. Warming first does
  not change it: one warm slot serves one first-wave request. The host cache
  (`server_prompt_cache::load`, server-task.cpp:1793-1868) can seed a *different* slot, but the
  entry is consumed on load (:1861-1862) -- one extra reuse per saved copy, not sharing.
- **Hybrid checkpoint quantisation.** For a model whose memory cannot be partially removed
  (`llama_memory_hybrid`, this `qwen35` 27B), reuse rolls back to the newest checkpoint with
  `pos_min < divergence` (server-context.cpp:3323-3349), truncating `n_past` to it; with none it
  forces full re-processing ("likely due to SWA or hybrid/recurrent memory", :3351-3356).
  Checkpoints (max `--ctx-checkpoints 32`) are created at the first batch, at user-message starts
  >= `--checkpoint-min-step` (8192) tokens apart (:3521-3531), at the start of the **last** user
  message, and 4 + n_ubatch and 4 tokens before the end (:3535-3549). The per-request difference
  must therefore *begin a user message*; a `{chapter}` placeholder inside the shared message loses
  the prefix.
- `--cache-reuse` is second-order for this workload: the chunk pass (:3220-3256) recovers >= 256
  identical tokens *after* the divergence; the shared prefix is recovered by the plain LCP path,
  which needs no flag. `llama_memory_hybrid::get_can_shift` returns the attention cache's answer
  (llama-memory-hybrid.cpp:133-135), so the pass runs on this model.
- Engine defaults, `common/common.h`: `cont_batching` **true** (:568), `kv_unified` false ("enabled
  if slots auto", :573), `n_cache_reuse` 0 (:626), `cache_prompt` true (:627), `cache_idle_slots`
  true and requires cache-ram (:628; the server clears it at server-context.cpp:1420-1423 when
  `cache_ram_mib == 0`), `n_ctx_checkpoints` 32 (:629), `checkpoint_min_step` 8192 (:631),
  `cache_ram_mib` 8192 (:632), `slot_prompt_similarity` 0.10 (:694).
- **One real bug.** `_optional_args` emitted `--cont-batching` only for `settings.cont_batching is
  True` and had no path to `--no-cont-batching`, so `cont_batching: false` -- the "off" position of
  the GUI's tri-state toggle -- changed nothing. b10689 and b10425 both offer `-nocb,
  --no-cont-batching` (help.txt:461). Same class as the `--defrag-thold` finding in D17.
- **A2.** `/parallel-observations` and `/benchmarks` are empty for this model and
  `recommended_parallel_basis` is null, so "expected" cannot be claimed. D17's bandwidth model
  (weights 22.7 GB read once per step, KV per busy slot ~64 KiB/token f16 on 16 of 65 layers)
  puts the knee far above 3 slots, so a flat aggregate is anomalous. The GGUF carries
  `nextn_predict_layers: 1`, `spec_type: auto` resolves to `draft-mtp` up to `SPEC_AUTO_MAX_SLOTS`
  = 4 (D38), and MTP's +34 % single-stream win (D38 §2) is the same bandwidth slack batching
  would harvest. That is a hypothesis with a test, not a finding.

**Decision.** Additive, nullable, no renames.

1. `types.EffectiveLaunch` and `InstanceInfo.effective` -- `cache_prompt`, `cache_reuse`,
   `cache_ram_mib`, `cache_idle_slots`, `cont_batching`, `kv_unified`, `slot_prompt_similarity`,
   `parallel`, `ctx_per_slot`, `ctx_total`, `batch_size`, `ubatch_size` (clamped to the batch as
   the engine does), `ctx_checkpoints`, `checkpoint_min_step`, `spec_type`, `flash_attn`, a
   `sources` map (`argv` | `engine_default`), `inert` (saved settings the child could not see) and
   a one-line `summary`. Computed by the pure `supervisor.effective_launch(argv, features, plan,
   settings)` from the **final argv** -- last occurrence wins, every llama.cpp alias accepted
   (`-nocb`, `-sps`, `-cram`, `-kvu`...), so `extra_flags` are in the answer -- with the engine's
   parsed defaults filled in (`EngineFeatures` gains `cont_batching_default`,
   `cache_prompt_default`, `cache_idle_slots`, `checkpoint_min_step_default`,
   `slot_prompt_similarity_default`, read from the help in the `_default_int` style; a
   pre-D54 `features.json` falls back to the common.h constants, never to False -- and
   `cache_idle_slots`, absent as a key in every cached file on the rig, is read from the flag list
   the old file *did* write, because `--cache-idle-slots` being advertised is the fact). An unknown
   engine fills the common.h constants and marks them `engine_default` -- D38's "advertises
   nothing" fallback applied to reporting. Stamped in `_spawn` right after `inst.argv = argv`,
   beside `InstanceInfo.launch_args` = `redact_argv(argv)`: every absolute path reduced to its
   basename and the value after `--api-key` / `--api-key-file` / `--ssl-key-file` /
   `--hf-token` (`-hft`, the Hugging Face credential llama-server takes on the command line;
   any of which `extra_flags` could carry) replaced. `build_command` stays the single source of
   the argv. Surfaces: `/api/status loaded[]` and `/introspect.instance` (InstanceInfo dumps), the
   `GET /api/models` row (`effective`, null when not loaded -- the closest thing to the requested
   per-model GET; no new route for one field), the `GET /v1/models` `studioforge` block (D41;
   the compact subset, on loaded rows only, so an OpenAI client sees it on the row it already
   fetches), and MCP `_compact_instance` (`compact()`: the
   cache/batching/KV subset plus `summary` and `inert`), which lights `server_status`,
   `model_info`, `load_model` and `load_recommended` in one edit.
2. `prompt_cache` per instance on `/api/status loaded[]` and MCP `server_status`:
   `{processed_total, cached_total, hit_ratio, since: "child_start", sampled_at}` from the
   existing `/metrics` sweep -- `throughput.CACHE_COUNTERS` are stored beside the gauges in
   `_throughput_gauges`, `throughput.prompt_cache_block` renders them. **`null` when the engine
   has no `prompt_tokens_cached_total`** (pre-b10689) or before the first sweep, never a fake
   zero: a block of zeros reads as "the cache never hits", the exact misreading this ends. The
   sample also records the instance's `started_at`, and the block is `null` when that does not
   match the instance being described: the sweep drops the gauges when it sees a model not
   ready, but a crash relaunch faster than one sweep never shows it one, and `since:
   "child_start"` must mean *this* child. Zero hot-path cost.
3. `cont_batching: false` emits `--no-cont-batching` when the engine advertises it; otherwise the
   load logs `setting_inert` (model, setting, flag, `engine_known`) -- the D47 load-time-warning
   precedent -- and `effective.inert` lists `cont_batching` while `effective.cont_batching` shows
   what the child actually does (on).
4. Docs: `OPENCLAW-LONG-CONTEXT.md` §4 (what is on, why `usage.prompt_tokens` never moves and the
   truthful signals, the two hard limits with the 3.6·P arithmetic, the user-message-boundary
   rule, the recipe, how to measure, and the honest A2 answer with the `spec_type: none`
   hypothesis and its `benchmark_parallel` test); `ENGINE-FEATURES.md` gains a prompt-prefix-reuse
   section and two corrections (the `cache_ram_mib` grant is on the instance, not a bare
   `GET /api/models` row; a hit is `timings.cache_n` rising, not "a much smaller `prompt_n`");
   `OPENCLAW.md` links §4. `scripts/measure_prefix_cache.py`: stand-alone (httpx only), serial vs
   N-way concurrent, `--diverge user-boundary|mid-message`, per-request `cache_n`/`prompt_n` and
   per-phase `achieved_batch` from the child's decode counter; refuses under a lease, beside
   active requests or a running benchmark (`--yes` overrides only that), never loads a model,
   refuses `--concurrency` above the instance's slots.

**SPEC A1's reply, in facts.** Prefix caching has been on since D17/D38. The verify criterion is
Σ `timings.cache_n` (or `prompt_tokens_cached_total`) rising to ≈ `(R − parallel)·0.86·P` with
Σ `usage.prompt_tokens` staying at 68,511. The remaining client-side lever is the user-message
boundary rule for hybrid models. No setting beats `parallel × prefix`.

**Not taken.**

- *Per-request SSE parsing* for `last_cache_n` / rolling hit counts on `mark_request_end`.
  Non-stream is free (`data.get("timings")` after `response.json()`), but a stream costs a third
  substring scan per `aiter_raw` chunk plus a 4 KiB carry-over and one `json.loads` of the final
  event, on the hottest path in the server, and yields nothing on a mid-stream disconnect. The
  child's own counters answer "is the cache working" for free; per-request attribution becomes
  worth it only when the question is "which *client* is missing its cache" (`clients_snapshot`
  already keys on `X-SF-Client`). Designed, deferred, recorded here so it is not re-derived.
- *Flipping any default* (`cache_reuse`, `checkpoint_min_step`, `parallel`, `spec_type`,
  `SPEC_AUTO_MAX_SLOTS`). Every candidate in the A1/A2 brief either does nothing for this workload
  (higher `cache_reuse`, `kv_unified`) or is a hypothesis without a measurement (`spec_type: none`
  at >= 2 slots, a lower `checkpoint_min_step` for mid-message divergence). Measure first --
  `benchmark_parallel` auto vs none, `measure_prefix_cache.py --diverge mid-message` -- then
  decide per model; a quality-first server does not trade a measured +34 % on a guess.
- *`kv_unified: true` for this model.* Changes pool shape, not caching, and buys a mid-generation
  500 for two concurrent long requests (D38 §4).
- *A `GET /api/models/{id}` route.* One field does not justify a route; `effective` rides the
  existing row.
- *Per-request attribution of a stale `prompt_cache`.* The block carries the start stamp the
  sample was taken under and is `null` when it does not match the instance's own -- a crash
  relaunch faster than one sweep must not serve the dead child's lifetime totals as the new
  one's -- but it does not try to say *which* requests missed; see the SSE-parsing entry above.

**Tests.** `test_supervisor_features.py` (engine defaults when nothing is passed; reuse 256 from a
null setting; last occurrence and aliases via `extra_flags`; cont_batching default/`-nocb`;
`--no-cont-batching` emitted where advertised, `setting_inert` + `inert` where not;
`cache_idle_slots` off at `--cache-ram 0` / None on an engine without the flag / common.h on an
unknown one; ubatch clamp; spec_type/flash_attn from argv; api-key and path redaction incl. the
`=` spelling), `test_supervisor.py` (stamped at spawn, basenames only, survives `model_dump`),
`test_engine_features.py` (the five new defaults parsed from the verbatim b10425 help; a pre-D54
`features.json` keeps the engine defaults), `test_throughput.py` (cached counter parsed;
`prompt_cache_block` ratio; null without the counter, undefined ratio at zero),
`test_catalog_routes.py` (`prompt_cache` on status from the collector, null without the counter
and before the first sweep; `effective` on status and the models row, null when cold),
`test_mcp.py` (compact `effective` on the instance row; `prompt_cache` on `server_status`),
`test_docs.py` (the three docs name the real signals and surfaces), and the new
`test_measure_prefix_cache.py` (arguments, every refusal branch and the `--yes` boundary,
deterministic non-repeating prose, both divergence shapes, row extraction, the 3.6·P phase
arithmetic with `achieved_batch`, the report). The b10425 help excerpt gained the verbatim
`--cont-batching`, `--cache-prompt`, `--cache-idle-slots`, `--checkpoint-min-step` and
`--slot-prompt-similarity` entries from `engines/b10425/help.txt`.

## D55 -- The open install is open for inference, not for the operator's desk

**Problem.** The 2026-09-04 hardening audit read both services the way a peer on the tailnet sees
them. On an open install (`server.api_key` unset -- the shipped default) the D32
line was drawn in the wrong place seven times over, ranked by reach:

1. The control panel's origin gate keyed on `scope["type"] == "websocket"`. NiceGUI's socket.io
   control channel *opens* over HTTP long-polling at `/_nicegui_ws/` and upgrades afterwards, so a
   page on any website the operator visited could drive the panel over polling and never upgrade.
   Reproduced live: `GET /_nicegui_ws/socket.io/?transport=polling` with `Origin:
   https://evil.example` answered 200, `access-control-allow-origin: https://evil.example` and a
   session cookie -- NiceGUI's own `cors_allowed_origins='*'` echoing the attacker back. And `GET /`
   carried no `X-Frame-Options`, so an iframe of `http://127.0.0.1:8080/` rendered a panel whose
   viewer IP was loopback: every admin control, the PIN reveal included, one clickjacked click away.
2. A lease (D43) was enforced by the planner only. Nothing could be *placed* on a leased card, but
   `POST /api/models/unload-all` from anyone who could reach the port took the benchmark's models
   out from under a standing lease -- the most plausible mechanism behind the 2026-08-26 "something
   starved the benchmark for four hours".
3. The child's launch line was written unredacted to the child log and to the ring buffer, and
   both are served by `GET /api/logs*` with no credential. `redact_argv`'s own docstring promised
   the full line stayed "in the child's log file, which is not served over HTTP". It was.
4. `POST /api/virtual-models` was open while `DELETE` of the same row was gated: a persistent,
   restart-surviving `system_prompt` over any base model, plantable by anyone, selectable by name
   from `/v1/models`.
5. The watchdog's gate was `if expected_key or expected_pin:`. Clear the PIN on an install with no
   key -- the Setup tab offers exactly that -- and `nuke_all_models`, `kill_model`, `set_config`,
   `restart_server` and `POST /restart` were anonymous on `0.0.0.0:1235`. The main API never opens
   that far; the recovery sidecar must not be the one surface that does.
6. The panel's Logs tab had no gate at all, the un-credentialed `:1235/health` returned
   `config_path` (absolute: the username and the whole data-dir layout) plus every child's pid and
   port, and `GET /api/vram/holders` published every co-tenant's `parent_cmdline` verbatim -- a
   `docker run -e TOKEN=...` parent would have gone out with it.
7. Smaller, same family: an unhandled 500 returned `str(exc)` (paths, SQL, httpx URLs); the panel's
   session-signing key was `sha256("studioforge-gui::" + data_dir)` and the data dir is what
   `:1235/health` publishes; `_open_path` opened Explorer on the rig for a remote viewer; and
   `kill_model("Qwen")` killed every Qwen despite a docstring that said "when it is unambiguous".

**Decision. Residency stays open (D32: LM Studio parity is the product); everything that
*describes* or *changes* the operator's box takes the D32 test; a lease guards its own models.**

1. **The control channel is gated by path, not transport.** `GuiAuthGate` runs the origin check
   for any WebSocket *and* any HTTP scope under `/_nicegui_ws/`. A foreign Origin gets a plain 403
   `cross_site_control_channel` with **no** `Access-Control-Allow-Origin` -- the refusal must not be
   readable by the page that made it, or the answer is a probe. Every GUI response carries
   `X-Frame-Options: DENY` and `Content-Security-Policy: frame-ancestors 'none'`, wrapped around
   `send` so NiceGUI's own responses get them too. Deliberately *only* `frame-ancestors`: a
   `script-src` policy against NiceGUI's inline bootstrap and Quasar bundles would take the
   operator's recovery surface down at exactly the moment it is needed, and is a browser-verified
   change, not a header-set one. `storage_secret` is 32 random bytes persisted once to
   `<data_dir>/gui_secret` (owner-only where the platform has it); a write failure falls back to a
   per-process secret, which costs sessions a restart and nothing else.
2. **A lease guards its models.** `ModelManager.leases_holding(model_ids)` reports the standing
   leases an unload would take apart: the lease that *names* the model, and any lease whose cards
   it is resident on (a squatter the grant did not catch). `unload` and `unload_all` refuse with
   409 `lease_conflict` in the D53 shape -- every lease in the way, how it ends, the three ways
   past it -- unless `force=True`; `unload_all` refuses wholesale, because a partial "free all the
   VRAM" is a worse answer than a refusal that names the lease. Housekeeping (`deliberate=False`:
   the TTL sweep, a benchmark's own teardown, the D46 restore) is never guarded -- it only ever puts
   back what it took -- and the grant's own eviction runs through the supervisor, not `unload`, so
   D43 and D56 are untouched. On the routes `may_unload_lease_held` waives the guard for **an
   admin**, `is_admin_caller`: D32 as a boolean (key configured, a loopback peer that is not a
   cross-site page, or the PIN), recording nothing in the credential lockout because these callers
   are being measured, not attempting a credential -- and for **the holder, with proof**.
   *Amended 2026-09-04 (round 2).* The first cut accepted `X-SF-Client` matched on `holder_family`
   on its own, calling it "a label, not a credential: it stops the accident". The round-2 review
   read that as what it was -- the hole the guard exists to close, re-opened by a header any LAN
   peer can send -- so the label now needs one of two proofs, per lease in the way: the request
   comes from the **peer address the lease was registered from** (`GpuLease.holder_peer`, stamped
   by `POST /api/leases` from `request.client.host`, excluded from every dump and view; a source
   address is not forgeable over a TCP connection the way a header is), or it carries the lease's
   own **`vacate_token`** in `X-SF-Vacate-Token` (a secret only the holder and this server know,
   compared constant-time). CrucibleForge -- which takes its lease from another box with the PIN
   and unloads its subject from that same box -- passes on the first proof with the label it already
   sends; a third host that merely spells `crucibleforge` gets the 409. A lease taken over MCP has
   no peer and no token; its holder is the operator by the PIN gate, an admin under the first rule.
   The family rule (`crucibleforge-judge` is `crucibleforge`) still decides *which* leases the
   label may speak for; it no longer decides *whether* the speaker is the holder. Behind a reverse
   proxy the peer is the proxy -- the documented limit of every peer check here -- and
   `server.api_key` is the answer, as before.
   `POST /api/models/{id}/restart` (a forced reload that drops every in-flight request)
   takes the same rule; the panel passes `force=viewer_may_change_box(ctx)`; the PIN-gated MCP
   `unload_model` passes `force=True` because reaching it at all cleared the gate. A model no lease
   holds unloads from the LAN exactly as before.
3. **The argv is redacted at every point it is written.** The child-log header, the `model_spawn`
   ring-buffer line and `ModelLoadError.details.argv` all go through `redact_argv`, which existed
   for `launch_args` and is now the only form. Basenames keep a failed launch diagnosable; a key an
   operator put in `extra_flags` is covered where the value-registration scrubber never was.
4. **Reads shape their answer by who is asking, rather than closing.** `GET /api/logs` and
   `/api/logs/models/{id}` stay open -- "why did my load fail" is a question any client on an open
   install may ask -- but for a non-admin every absolute path is reduced to its basename
   (`_redact_paths`: Windows drive/UNC paths and root-anchored POSIX paths only, so `/api/...` route
   names inside log prose survive) and the reply says `redacted: true`. `GET /api/vram/holders`
   drops `parent_cmdline` and `detail` and basenames `exe`, `parent_name` and `engines_dir` for a
   non-admin, keeping the numbers, pids and classification the question is about. The panel's Logs
   tab is `require_local_admin` on `render()` *and* on `_refresh_once()` -- a disabled widget is one
   websocket frame from enabled, and that function is the one that reads the files. `_open_path`
   refuses a remote viewer in place (its contract is "never raises").
5. **`POST /api/virtual-models` joins `_ADMIN_MUTATION_PREFIXES`.** Creating one is the box change;
   the GUI creates them in-process, which has no peer and is local.
6. **The watchdog fails closed.** With neither credential configured, a non-loopback peer gets 403
   `remote_admin_requires_credential` on everything but `GET /health`; `_peer_is_loopback` mirrors
   `api.auth.is_local_request` (no peer = in-process = trusted; a hostname that is not an IP literal
   is not local) so the two surfaces cannot disagree about "this machine". `/health` stays open for
   liveness, but a remote poller with no credential sees `_PUBLIC_HEALTH_KEYS` only -- `ok`,
   `status`, `summary`, `children_total`, `children_unhealthy`, `watchdog_uptime_s`,
   `restart_in_progress`, all derived, none descriptive -- plus `redacted: true`; `_credential_ok`
   reads the key or PIN without touching the lockout. `kill_model` with more than one substring
   match answers `ambiguous_model` naming them and kills nothing.
7. **A 500 names a reference.** `internal_error` with "Quote ref=<8 hex>" and `studioforge.ref`;
   the full exception text goes to the log under the same `ref`, one grep away. The `openai` client
   reads `type` and `code` only, so nothing downstream changes.

**Not done here, on purpose -- operator decisions.** Setting real credentials on both services
(every client changes with them, so the switch-over needs an order that avoids an outage);
loopback-only binds (neither service multi-binds; needs a tunnel or a proxy); host firewall
rules; gating `/api/benchmark*` (breaks CrucibleForge until the credential lands); per-peer slot
caps on `/v1` (changes the LM Studio parity); defaulting `watchdog.host`/`gui.host` to `127.0.0.1`
(removes remote admin); whether `unload-all` should exist on an open install; `redact()`'s
first-4/last-2 mask (fix before setting a key); `register_secret(mcp.pin)`; length caps on lease
`reason`/`holder`; an MCP session idle timeout.

**Surfaces.** `gui.app.GuiAuthGate` (path-keyed origin check, `_FRAME_HEADERS`, 403
`cross_site_control_channel`), `<data_dir>/gui_secret`; `ModelManager.leases_holding`,
`require_lease_clear`, `unload(force=)`, `unload_all(force=)`; `api.auth.is_admin_caller`,
`_ADMIN_MUTATION_PREFIXES += "/api/virtual-models"`; `mgmt_routes.may_unload_lease_held`,
`_redact_paths`, `_public_holders`, `redacted` on `GET /api/logs`, `/api/logs/models/{id}` and
`/api/vram/holders`; the lease rule on `POST /api/models/{id}/restart`; the redacted child-log
header, `model_spawn` line and `ModelLoadError.details.argv`; `internal_error` + `studioforge.ref`;
watchdog `_peer_is_loopback`, `_credential_ok`, `_public_health`, `ambiguous_model`; the panel's
Logs tab and `_open_path` gates, `unload(force=viewer_may_change_box)` on the three unload buttons.

**Tests.** `tests/unit/test_hardening_d55.py`: the polling refusal carries no ACAO and same-origin,
Origin-less and ordinary-page requests pass; the frame headers on every response, never doubled;
the random persisted secret; unload refused / forced / housekeeping, the squatter, unload-all
wholesale, the grant's own eviction and the D56 release path unaffected, the routes for a stranger,
the holder (family rule) and an admin, an unleased model unchanged; the child-log header and spawn
line, the failed-launch details; `_redact_paths`, both log routes and `/vram/holders` for a LAN
reader versus an admin; the 500 reference; the watchdog fail-closed for LAN / loopback /
in-process, the public `/health` with and without the PIN, `_public_health`, the ambiguous kill;
the Logs tab's refusal and its refresh guard, `_open_path`; the MCP unload waiving the guard.
`test_api_hardening.py` (`POST /api/virtual-models` is an admin mutation), `test_virtual_presets.py`
(a loopback peer), `test_gui.py` (`_same_origin_scope`; `logs.py::render` joins the guarded list).

## D56 -- Vacate: a better class may ask a tenant to leave, never make it

**Problem.** Two tenants share the four cards with a benchmark client, and the lease book is
strictly first-come-first-served (D43). On 2026-09-04 that produced the shape the interaction
research named Hole A/C: a CrucibleForge run wanting `[0,1,2,3]` met an image tenant's standing render
lease on `[2]` and had exactly two answers -- `409 lease_conflict` with no `Retry-After`, or
`force`, which does not touch a standing lease at all (D43 item 3). The best case was "wait for
the render tenant to idle out (600 s + sweep), provided no render arrives in between", and a
trickle of renders holds the card indefinitely. Nothing could *ask* the tenant to leave, and
StudioForge cannot free the tenant's VRAM itself: ComfyUI's process is `foreign` and D23 promises
foreign holders are never killed from here. Only the image tenant can tell ComfyUI to `/free`, and only
it knows whether a render is mid-flight.

Two smaller defects rode along: the `409 lease_conflict` carried `retry_after_s` only inside its
per-lease rows, so the API layer's header rule (D53: "any status whose details know the wait")
never fired; and `holder_family` split on `-` alone, so this server's own `benchmark:parallel`
lease read as kind `other` -- inverting the "stand down" advice a client derives from `kind`
(SF-2/CF-1 in the OpenClaw review).

**Decision. The book still never takes a lease away. It gains one verb: ask.**

1. **A lease carries the D46 class of its claim.** `GpuLease.priority` (1 chat, 2 dispatched
   agent, 3 background) -- the same three tiers a load carries, so "a lease outranks a lease
   only as a load outranks a load". Omitted means 3, and a lease that never said behaves to the
   byte as before: the conflict branch is entered with nothing askable and falls straight
   through to today's 409. D53 declined a stored `priority` because it would have been
   descriptive only; here it *is* the preemption class, so storing it is honest (D47).
2. **A holder may register where to be asked.** `vacate_url` (http(s), no credentials, never
   this server's own listener -- the same self-target refusal an image tenant's job callbacks make,
   with `127.1`-style literals, `localhost`, IPv4-mapped IPv6 and names that resolve to loopback
   all caught) and `vacate_token`, a bearer the *holder* minted. The token is excluded at the
   model (`Field(exclude=True, repr=False)`), popped from every view, keyed into the D6 redaction
   processor as `vacate_token`/`x-sf-vacate-token`, and validated to printable ASCII so h11 can
   never quote it back into an exception text. The URL travels as `vacate_registered: bool` to
   everyone and as itself only to a caller `may_reveal_pin` already trusts (this machine, or a
   credentialed one) and to the registrant's own `POST /api/leases` / `reserve_gpus` reply.
3. **The grant asks, once, and does not wait.** In `manager.acquire_lease`, when every lease in
   the way is a strictly worse class *and* registered a URL, the server stamps each lease
   `vacating` (`vacate_requested_at`, `vacate_requested_by`, `vacate_deadline = now +
   leases.vacate_timeout_s`), spawns one POST per lease -- `{lease_id, devices, requester,
   requester_priority, deadline_s, deadline_at}` with `X-SF-Vacate-Token` and `X-SF-Lease-Id`,
   10 s timeout, no redirects, `trust_env=False`, a process-cached SSL context built off the
   loop (the image tenant's callbacks lesson: a fresh `SSLContext` per client is 250 ms of blocking
   work) -- and answers **`409 lease_vacating`** with `retry_after_s` (15) and a `Retry-After`
   header. The requester re-asks; inside the window nothing is re-sent (dedupe per lease, from
   any better-class asker); when the holder `DELETE`s its lease (or the sweep expires it) the
   next identical request is granted and evicts idle residents exactly as today (D36/D43).
   Nothing between the scan and the stamps awaits, so two askers cannot both send.
4. **The window lapses honestly.** Past `vacate_deadline` with no release the lease stays and the
   answer is today's `409 lease_conflict`, now with `details.vacate = {state: "timed_out",
   leases, reask_at}` so "never asked" and "asked, and refused" are distinguishable. The holder
   is not nagged: it may be asked again only after a quiet period equal to the window it ignored
   (one POST per two windows while someone keeps asking), which also covers a holder that
   restarted mid-window and re-adopted its lease. A touch does not cancel a vacate; release or
   expiry does.
   *Amended 2026-09-04 (round 2): a holder that never heard the ask does not get a window.* The
   first cut ran the full window whatever became of the POST, so an asker facing a dead holder
   (connection refused, a timeout, a redirect, a 404 from a build without the route) was told
   `lease_vacating` -- "re-ask in 15 s" -- for 180 s of a release that could not come. Now the
   result of the one POST is recorded on the lease (`vacate_delivery`: `pending` -> `delivered` on
   any 2xx, else `failed`; `vacate_delivery_status`: the HTTP code or the exception's class name,
   never its text) and a failure **collapses the window on the spot**: `vacate_deadline` is pulled
   in to now, the lease stops reading `vacating`, and the asker's next re-ask is today's `409
   lease_conflict` with `details.vacate = {state: "undeliverable", leases, undeliverable: [ids],
   reask_at}` -- so "asked and ignored" (`timed_out`) and "asked and never heard"
   (`undeliverable`) are different words, and the asker can go elsewhere or wait for the holder's
   own `expires_at` at once. The quiet period after a failed delivery is one window from the
   failure (`vacate_reask_at`, now stamped explicitly by the book rather than derived from the
   deadline, so a collapsed deadline cannot shrink it): a dead holder costs one failed connect per
   window while someone keeps asking, and one that was merely restarting is asked again on the
   same clock a lapse would have given it. A release or sweep while the POST is in flight marks
   nothing -- the lease is gone and the protocol worked. A `lease_vacating` answered *while* the
   POST is still in flight is still honest: nothing is known yet, and the 15 s re-ask is exactly
   the interval at which the answer can change.
5. **What never changes.** `force` still evicts pinned/tiered *residents* only and never overrides
   a standing lease, vacating or not. A holder without a URL -- a CrucibleForge run, this
   server's own benchmarks -- is never asked, so a running benchmark cannot be pre-empted by
   anyone. **A JIT model load never vacates anything**: the planner still sees leased cards as
   absent and places elsewhere or refuses `gpu_leased` (D53); only a lease *acquire* may ask.
   A mixed clash (one askable lease, one not) asks nobody -- an ask that cannot yield the cards
   is noise.
6. **The tiers, once more, on the lease plane.** The resident rule in the grant now measures an
   idle resident against the *claim's* class: a class-2 lease may displace an idle tier-2
   resident and refuses an idle tier-1 one (exactly D46's "equal-or-worse"); the default class 3
   keeps the pre-D56 rule (`< PRIORITY_BACKGROUND`) to the byte. This server's own benchmark
   leases carry `benchmark.lease_priority` (default 2): a benchmark is dispatched work, so it may
   ask a background render tenant to vacate and may displace an idle agent-tier resident, but it
   never touches the chat model's claim and never another benchmark's (equal class is a plain
   conflict; benchmarks are serialised anyway). Set it to 3 to make benchmarks ask nobody.
7. **The two rides.** `409 lease_conflict` gains a top-level `retry_after_s` (the shortest of the
   clashing rows' advice, open-ended rows counting `LEASE_OPEN_ENDED_RETRY_S`) and so a
   `Retry-After` header for free. `holder_family` splits on the first of `-` or `:`, so
   `benchmark:parallel` -> `benchmark` -> kind `benchmark`. `POST /api/leases` takes `holder`
   from `X-SF-Client` when the body has none (else `"api"`, unchanged); `reserve_gpus` gains a
   `holder` argument and keeps `"mcp"` as the documented default.

**Surfaces.** `GpuLease.{priority, vacate_url, vacate_token, vacate_requested_at,
vacate_requested_by, vacate_deadline, vacate_reask_at, vacate_delivery, vacate_delivery_status}`
(the last three from the round-2 amendment; `holder_peer` is D55's); `lease_view` adds `priority`,
`vacate_registered`, `vacate_deadline`, `vacate_requested_at`, `vacate_requested_by`,
`vacate_reask_at`, `vacate_delivery`, `vacate_delivery_status`, and `state: "vacating"` (which
outranks `expiring`); `LeaseBook.mark_vacate_delivery`; `details.vacate.state` is one of
`vacating` / `timed_out` / `undeliverable`; `GET /api/leases` reveals `vacate_url` to
`is_admin_caller` (loopback, the PIN, a key -- round 2 unified it with D55's test) and never to
anyone else on any projection; `POST /api/leases` and MCP `reserve_gpus` accept `priority`, `vacate_url`,
`vacate_token`, `holder`; `release_gpus`/`server_status` docstrings; `sfctl leases list` gains
Prio and State columns; config `leases.{vacate_timeout_s: 180, vacate_retry_after_s: 15,
vacate_callback_timeout_s: 10}` and `benchmark.lease_priority: 2`; `docs/BENCHMARKING.md`
"Vacating tenants" with the runbook for a tenant that cannot vacate (an adopted ComfyUI can only
`/free`).

**Tests.** `tests/unit/test_lease_vacate.py` (the default is byte-identical; the token is absent
from `model_dump`, `model_dump_json`, both views, `repr`/`str`, `ServerStatus`, every REST/MCP
reply and a structlog capture sweep; URL shape and self-target refusals including exotic
literals and a resolving name; one POST + `lease_vacating` + `Retry-After: 15`; dedupe across
askers; release and sweep-expiry grant the next ask; the lapse degrades to `lease_conflict`
with `timed_out`, the quiet period, then one more ask; equal/worse class, URL-less holder and a
mixed clash send nothing; `force` overrides no standing lease; a dead holder costs the window
and one warning line; the D46 resident rule at class 2 vs 3; the outbound request's body,
headers, no-redirect and class-name-only errors under `httpx.MockTransport`; REST `Retry-After`
on both 409s and the remote/loopback URL visibility; MCP schema and defaults; the placement
benchmark leasing at class 2; `benchmark:parallel` family/kind). `tests/unit/test_leases.py`
untouched and green.

**Not done here, on purpose.** The holder side -- the image tenant's own vacate route, its drain
and `/free`, a `vacating` status -- is that tenant's change (research Q2 §2.2). A blocking
`wait: true` on the acquire was declined (D29: never park a request behind another tenant's
teardown; the client already re-asks). Foreign VRAM on a granted card is still not reported by
the grant (research Q3 #15).

**Round-2 tests (2026-09-04).** `test_lease_vacate.py`: a delivered ask is recorded and keeps its
window; a failed one (`ConnectError`, `404`, `302`, `ReadTimeout`) collapses it, the next re-ask is
`lease_conflict` / `undeliverable` with `reask_at` one window out, one POST per quiet window, then
one more ask; a release while the POST is in flight marks nothing; a JIT load at every tier meets
`gpu_leased` with the lease's vacate clocks untouched and `_vacate_or_conflict` has one caller;
`holder_peer` stored and never dumped; the URL withheld from a remote reader on every projection,
revealed to loopback and to the PIN, the token nowhere. `test_hardening_d55.py`: the label-only
spoof from a LAN peer is a 409; the registering peer with the label, a third host with the lease's
token, and the PIN each pass; the peer never leaks. `test_leases.py`: the relative state bands.
`test_docs.py`: `lease_vacating` is checked against the code that raises it, and the three
`vacate.state` words on the rig page are checked against the source. `test_companion.py`: the
instructions fetch outlives a black-holing host by its own bound only, and the forwarded text is
capped (D57). The live flow is scripted in `scripts/verify_rig_improvements_live.py
--probe-vacate`.

## D57 -- The proxy forwards the server's own guidance, bounded

**Problem.** OpenClaw registers `sfctl mcp`, a stdio proxy that merges the management server's
tools with the watchdog's. The proxy built its own ~2.6k-character `instructions` string and
forwarded none of the server's ~12k one, so every recipe, the loading ladder, the lease etiquette
and the D48/D53/D56 refusal codes in `management.INSTRUCTIONS` were invisible on the exact path
OpenClaw connects by (OpenClaw review SF-1). The fix landed with the D55/D56 round without a
decision number; it is one, twice over: forwarding costs ~3k tokens of context per session, and a
fetch that runs *before* the agent has a tool list is on the handshake's critical path.

**Decision.** `Upstream.instructions()` reads `Client.instructions` after `initialize` and
`McpProxy.instructions(upstream)` **appends** it behind `UPSTREAM_DIVIDER` ("--- Advice from the
StudioForge server itself ---") rather than merging or rewriting: the server's text ships with the
server, and silently editing it in the proxy is how the two drift. Three bounds make it safe to
put on the handshake:

1. **Time.** The fetch is capped at `INSTRUCTIONS_FETCH_TIMEOUT_S = 5` by the proxy's own
   `anyio.move_on_after`, not by the transport's 30 s connect timeout -- a refused connection fails
   fast, a host that black-holes packets does not, and this runs before the agent can do anything
   else. A silent or down server loses its paragraphs and nothing more; the failure is remembered
   for `TOOL_FAILURE_TTL_S` so the next handshake does not pay the bound again.
2. **Size.** `bound_upstream_instructions` cuts the forwarded text at
   `UPSTREAM_INSTRUCTIONS_MAX_CHARS = 24,000` -- twice the measured 12,099 of today's INSTRUCTIONS,
   so the real text always fits and a server answering with a megabyte (a bug, or not our server)
   cannot turn the handshake into a context bomb. The cut lands on a line boundary and ends with
   `UPSTREAM_TRUNCATED_MARK`, so the agent knows it read a prefix. A test fails the day the real
   INSTRUCTIONS outgrow the cap, so raising it is a deliberate act.
3. **Never load-bearing.** Any exception, an empty string or whitespace yields the proxy's own text
   exactly as before; `build_server()` without an argument is the pre-D57 proxy to the byte.

**Not done.** Caching the server's text across sessions (a restart with new INSTRUCTIONS would
serve stale advice); dropping the proxy's own paragraphs in favour of the server's (the merged
namespace, the `recovery_` prefix and "the watchdog still answers" exist only in the proxy's).

**Tests.** `tests/unit/test_companion.py`: `test_proxy_forwards_the_servers_own_instructions`,
`test_upstream_instructions_are_fetched_and_a_down_server_is_silent`,
`test_the_instructions_fetch_is_bounded_when_the_server_black_holes`,
`test_the_forwarded_instructions_are_bounded_in_size`.

## D58 -- `loaded`: the largest resident model that can serve this route's kind

**Problem.** `local-model`/`default`/`auto`/`current` all resolve to `models.default_model` -- a
config value, fixed until someone edits `config.yaml` and restarts, or calls the setter. That is
the right answer for "I don't care, give me the house model," but it is the wrong answer for "give
me whatever is already warm," which is a different question an agent asks constantly: a chat bot
mid-conversation, or a client that just wants to avoid a cold load, cannot know what happens to be
resident right now without fetching `/v1/models` and guessing which entry is the big one -- the
same problem D52 solved for "is what's loaded good enough," asked here as "what's loaded, give me
it." `loaded` answers that second question directly: it resolves against live supervisor state,
not config, so the same request can name a different model an hour later with no edit to anything.

**Decision.** `loaded` = the largest model currently resident and ready that can serve this route's
kind of request. Deterministic: the same request gets the same model for as long as residency does
not change.

1. **Selection is route-kind-aware.** Candidates are `ready` instances with a plan and a registry
   record whose `kind` (or, for embeddings, `capabilities.embedding`) matches what the route wants:
   chat for `/v1/chat/completions`, `/v1/completions` and `/v1/tokenize` (tokenize is chat *for
   consistency, not capability* -- a client tokenizes to budget for the model it is about to chat
   with, so `loaded` there must name the same model `loaded` would on `/v1/chat/completions`),
   embedding for `/v1/embeddings`, rerank for `/v1/rerank`. This replaces a version that excluded
   only embedders and left everything else -- chat and rerank alike -- eligible for every route.
   Two concrete bugs that shipped as a result: `loaded` on `/v1/embeddings` could resolve to a chat
   model and then die at the embeddings route's own `not_an_embedding_model` guard
   (`openai_routes.py`) -- dead on that route by construction, not by bad luck. And a
   rerank-kind resident (`ModelKind = Literal["chat", "embedding", "rerank"]` in `types.py`) was
   never excluded from a chat request at all, so `loaded` on `/v1/chat/completions` could just as
   easily hand a caller a reranker. Kind-matching per route closes both: `_largest_ready_instance`
   takes `want` as a required keyword-only argument (no default, so a route that forgets to pass it
   raises `TypeError` at call time -- a missing keyword-only argument, not an import error -- rather
   than silently accepting whatever is resident) and every call site names its kind explicitly.
2. **The free-slot criterion is removed.** The previous version skipped any resident already at
   `active_requests >= plan.parallel`. Its own justification does not hold up: there is no
   `active_requests < plan.parallel` inequality anywhere in `openai_routes.py` to be consistent
   with, and D46 -- the module that actually gates traffic by tier -- holds its key on tiers, not
   slot counts (`manager.py`'s `_refuse_if_held`), and its own docstring says traffic for a loading
   model *queues* rather than being refused. Worse, the reading is stale by construction:
   `active_requests` is incremented by `state.supervisor.mark_request_start` in `_forward`
   and, for a streaming response, only once `StreamingResponse` first iterates the generator
   that calls it (`_stream_upstream`) -- both *after*
   `loaded` has already resolved, so the count a concurrent burst of `loaded` callers sees is
   whatever it was before any of them started, not what it becomes once they land. And it silently
   downgraded quality: a busy 27B next to a free 8B would hand the caller the 8B with no signal at
   all, defeating the alias's entire purpose, and doing so more aggressively than naming the 27B
   explicitly would have -- an explicit name just queues behind the D46 hold. Dropping the check
   makes `loaded` deterministic: residency decides the answer, not a request that happened to land
   a moment earlier.
3. **The failure splits into two shapes, honestly.** An earlier version of this section argued the
   failure is never transient. A follow-up audit found that premise false in one window, and this is
   the corrected account. With the free-slot criterion gone, what remains when
   `_largest_ready_instance` comes up empty is not one failure but two, depending on whether a load
   of the wanted kind is in flight:
   - **Nothing of the wanted kind is resident, and nothing of that kind is loading either.** Nothing
     about this changes until an operator or a client loads a model, so it is not transient, and it
     stays a 404: `NoLoadedModelError`, `invalid_request_error` / `no_loaded_model`, `param="model"`,
     deliberately carrying no `retry_after_s`. `docs/OPENCLAW-RIG.md`'s error table enumerates the
     codes that mean "wait and retry unchanged" as a **closed list**, and a 503 outside it would tell
     an agent to retry forever something that will never resolve itself -- so this case must not be a
     503. The message names both the kind and the remedy: "'loaded' means 'the largest model already
     resident that can serve this request', but no `<kind>` model is currently loaded and ready. Load
     one, or name a model explicitly."
   - **Nothing of the wanted kind is ready, but one is `loading`.** `InstanceState` in `types.py`
     includes `"loading"`, and a JIT load of the wanted kind can take minutes --
     `_stream_with_jit_load`'s own keep-alive comments exist because a cold load is that slow. For
     that window "nothing is loaded" genuinely is transient: it becomes true or false on its own
     within minutes, and "load one, or name a model explicitly" is the wrong thing to tell a caller
     about a model somebody is already loading. `_resolve_loaded_alias` now checks
     `_loading_instance_for` before giving up, and raises `ModelBusyError` instead of the 404 when it
     finds a `loading` instance whose record matches `want`: 503, code `model_busy`,
     `details={"loading": <model_id>, "retry_after_s": BUSY_RETRY_AFTER_S}`. Every 503 this server
     raises gets a `Retry-After` header stamped on it by the global `StudioForgeError` handler in
     `api/app.py`, so this case gets the header the 404 case must not.

   `model_busy` is reused here rather than a new code invented for the occasion, and that choice is
   deliberate: `docs/OPENCLAW-RIG.md`'s retry-safe closed list already contains `model_busy`, and
   `manager.py` already raises it elsewhere for an in-flight load, so this fix adds no new code to the
   OpenClaw error contract at all -- an agent that already knows to retry `model_busy` handles this
   window correctly with no update on its side. Inventing a new code would have meant either widening
   that closed list (a contract change for every consumer, not just this one) or leaving the new case
   unlisted and therefore, by the list's own rule, not safe to retry blindly.

**Left honest, not fixed here.**
- `/v1/rerank` needs `extra_flags: --reranking` set by the operator today. There is no
  `ModelCapabilities.rerank` in `types.py`, and the supervisor appends no rerank flag when it
  launches a child (its argv builder appends `--embedding` for embedders and nothing equivalent
  for rerankers), so `loaded` on `/v1/rerank` picks the right *kind* of resident but
  llama-server may still answer 501 unless that flag was set at load time.
- A preset-only virtual model is served by its base record, so `loaded` can return the base id with
  the preset silently not applied -- the same fact every other alias already lives with, just now
  reachable from a name nobody typed.
- A resident inside an open D56 vacate window is still `ready` and still a candidate; `loaded` may
  hand it out moments before it is unloaded, degrading to the normal upstream-error path rather than
  a special one.
- `default_model: loaded` combined with `preload_default_model: true` is unsupported: boot would try
  to load the literal string `loaded`, which is not a model id.
- `loaded` is deliberately **not** listed in `GET /v1/models` -- it is request-side only (it never
  touches the registry's alias table), because a synthetic catalogue entry breaks any client that
  enumerates `/v1/models` and loads each one in turn.

**Provenance.** The alias arrived as two patches prepared on a second development machine,
claimed to have been "built and tested" there against `6a7c89c`. A
follow-up audit found that claim provably wrong: the patches' own pre-image blob for
`openai_routes.py` is `bfef2d7`, and that blob is the one actually present at `4393cb2` -- the
v1.26-08-31 line -- not at `6a7c89c`, whose `openai_routes.py` blob is `459de77`. So the patches were
*generated* against the v1.26-08-31 line, and only *claimed* to have been tested at `6a7c89c`. This
rig was, separately and correctly, four commits ahead at `aa642da` by the time they landed. Adopted,
with the selection, failure-mode and free-slot fixes above.

**Tests.** `tests/unit/test_model_alias_loaded.py` covers per-kind selection on all five routes
(chat/completions/tokenize share a chat pick; embeddings and rerank pick their own kind and never
each other's or chat's), largest-wins with the context-total tie-break, that a busy resident is
still selected (no free-slot skip), the 404 `no_loaded_model` shape with no `Retry-After` header
when nothing of the wanted kind is resident OR loading, case-insensitivity, and that `GET /v1/models`
never carries a synthetic `loaded` entry -- plus, for the `model_busy` fix above: the 503 shape with
its `Retry-After` header and `details.loading` when nothing is ready but the wanted kind is loading,
that a `loading` instance of a *different* kind never rescues the request (still the 404), and that a
ready candidate always wins over a loading one, at both the helper level and over HTTP.

## D59 -- `devices` places, `allowed_devices` chooses

**Problem.** ComfyUI renders on a fixed card on this rig. When no lease stands on that card, the
planner and the D42 rebalancer both treat it as free and place models onto it -- correctly, by
their own rules, and the renders starve. From the log, on the day this was written:

```
rebalanced model devices=[3, 2] reason='shares GPU[0] with another resident; [2, 3] is free of it'
```

The lease (D43) is the primary fix and is now enabled. But the tenant wants to keep its *own*
loads -- a prompt enhancer, a vision captioner, an analysis model -- off that card too, including
in the windows where no lease can be held: the card is ambiguous between two identical GPUs, or the
tenant does not own it and must not take it away from everybody to protect one load.

The only lever the load API gave it was `devices`, and `devices` is the wrong primitive. It is a
**forced placement** -- use exactly these cards, all of them; more than one becomes a split -- and
it is applied as a `device_override` on a copy of the record (`core/manager.py`, D36), which is the
one thing that outranks `planner.excluded_devices`, `allowed_devices` and the eviction ladder's
politeness alike. A tenant that knows only which card to *stay off* had to state which cards to
*use*, which takes the placement decision away from the component that makes it best and hands back
a two-card split nobody asked for. The "choose among" semantic already existed -- the planner's
`settings.allowed_devices`, added with the 2026-08-26 placement policies -- but only as a persisted
per-model setting: an operator edit, standing until someone undoes it, which is not what a client
means by "not on that card, for this one load".

**Decision.** A one-shot, per-request `allowed_devices: list[int] | None` on
`POST /api/models/{id}/load` and `POST /api/models/{id}/load-recommended` (and on the `load_model`
and `load_recommended` MCP tools), applied exactly where the one-shot `devices` is applied and never
persisted.

1. **It bounds, it does not place.** `devices` says *use exactly these*; `allowed_devices` says
   *choose among these* and leaves the ranking, the split, the KV ladder, the compute-cap rule and
   the arithmetic to the planner, which still refuses honestly when nothing in the set fits. Naming
   three cards yields a placement on one of them, not a three-way split -- that difference is the
   whole of this entry. The two are mutually exclusive: a request carrying both is a 400, because
   the forced placement would win and the allow-list would have decided nothing, and a caller who
   believes a card is protected when it is not is exactly the failure being fixed.
2. **On `load`, it lands on a throwaway copy of the record**, as `settings.allowed_devices`, the
   same way `devices` lands as `device_override` (`manager.py`, `ModelManager.load`). Nothing
   downstream needed teaching: the planner's existing soft-restriction path (`planner.py`,
   `plan_load`) narrows the GPU view, plans inside it, notes the restriction on the plan, and
   produces the same `allowed_devices_unavailable` / `gpu_leased` refusals it already produced
   (D53). The registry is never touched, so the next load without the field is the model's own
   business again.
3. **On `load-recommended`, it lands on the card list the hardware modes are built from**, not on
   the modes afterwards (`_modes_for_recommendation`, joining `planner.excluded_devices` in the
   `excluded` set `placements.hardware_modes` takes). That placement is WP22's lesson, not a
   preference: every mode is planned through a `forced_onto` copy carrying a `device_override`, and
   an override is precisely what beats an allow-list, so a card left in the mode list is a card the
   load can still land on. Narrowing the source list instead means the walk is offered the real
   modes over the permitted cards -- `[1, 2, 3]` on this rig gives the 3090 pair and the three-card
   set, not "the 5090 pair minus one" -- `prefer_mode` names one of those, and a mode outside the
   set is unreachable rather than merely unpreferred (naming one is a 400 that says the list was
   narrowed and by what).
4. **Precedence: it narrows, it never widens.** A per-request argument that could open a card some
   standing decision had closed would make every such decision advisory to anyone who can reach the
   port. So, in order:
   - a persisted `settings.device_override` still outranks every allow-list, and a request that
     excludes a card the override names is a **400 naming both** rather than a silent win for
     either side. Honouring the request overrules the operator; honouring the override quietly
     places the load on exactly the card the request asked it to avoid -- which is this entry's own
     bug, arriving through the feature written to prevent it. An override that lies *inside* the
     requested set is no contradiction at all and simply wins;
   - the request's set is **intersected** with the model's persisted `settings.allowed_devices`. A
     disjoint pair is a 400 with both lists, for the same reason;
   - `planner.excluded_devices` still applies afterwards, because a one-shot bound is not a
     `device_override` and never acquires its exclusion-beating power. An operator card reserved
     for other software stays reserved -- and that software is usually the very thing this
     parameter exists to protect;
   - standing GPU leases (D43) still remove cards, and a set left empty by one is the ordinary
     waitable 507 with the lease named (`gpu_leased`, D53), not a 400: it is a fact about right
     now, not about the request.
5. **Validation is at the door, not several frames deeper.** Non-list, non-int member, negative
   index and an index this box does not have are each a 400 naming `allowed_devices` -- the same
   rule `devices` gets, for the same reason: a planner refusal several frames later reads like a
   VRAM problem. An empty list is a **400, not a silent no-op**, and that is the single most
   important line here: a caller computing "every card except ComfyUI's" on a one-card box gets
   `[]`, and reading that as "no constraint" places the load on precisely the card it was avoiding.
   *Nowhere* must not be read as *anywhere*. Repeats, unlike in `devices`, are collapsed rather than
   refused -- this is a set, and a repeated member of a set is unambiguous where a repeated index in
   a tensor split is not.
6. **Two shortcuts had to be told about it**, and both were paths that skip the planner entirely:
   D50's forced-reload coalescing (`_reload_already_done`) now counts `allowed_devices` among the
   explicit tuning arguments that make a load a different shape, because the resident it would fold
   onto may be sitting on the card the request asked to keep off; and `load_recommended`'s
   already-loaded-at-that-context early return now also requires the resident to be standing on
   cards this call may use, or the fastest path through the function would have been the one that
   ignored the restriction.
7. **The planner stopped calling it "the model's setting."** Two sources now arrive at the same
   field, and the plan note and the refusal used to say "the model's allowed_devices setting" about
   both -- sending the reader of a one-shot refusal to edit a registry row that says nothing. They
   say `allowed_devices` now, and the suggestion names both possible sources.

**Left honest, not fixed here.**
- `load_recommended` still ignores a *persisted* `settings.allowed_devices` when the request sends
  none: each mode is planned as a `device_override`, which outranks it. That hole predates this
  change, and closing it would have broken the promise that a request without the new field behaves
  byte-identically -- a model with a saved allow-list would suddenly walk a different mode list.
  The one-shot path is correct (it is intersected with the saved set), the plain path is unchanged
  and still wrong; it wants its own entry and its own regression test.
- The same is true of a persisted `settings.device_override` on that route: `placements.forced_onto`
  overwrites it per mode, so the pin is not honoured there either. A one-shot `allowed_devices` that
  contradicts such an override is still refused, so the refusal is stricter than the placement it
  guards.
- `ModelSettings` validates `device_override` and `draft_device_override` entries as `>= 0` but not
  `allowed_devices`, so a stored negative index still round-trips. Only the request path is checked
  here -- adding the field to that validator would make an existing stored row fail to load, which
  is not a change to make in the same commit as a new parameter.
- `sfctl` exposes neither `devices` nor `allowed_devices` on its load command, so this is REST and
  MCP only. The GUI has no control for it either, and should not: it edits settings, and this is
  deliberately not one.
- The bound lasts exactly one load. A model that is TTL-unloaded and JIT-reloaded comes back
  wherever the planner puts it, which is correct for a one-shot and is also why a tenant that wants
  a *standing* restriction still needs the persisted setting or a lease.

**Tests.** `tests/unit/test_allowed_devices_one_shot.py`:
`test_omitting_allowed_devices_places_exactly_where_it_placed_before` (the no-op guarantee, plan
notes compared field for field against a cold load on an identical box),
`test_a_one_shot_narrows_the_set_and_the_planner_still_chooses_within_it`,
`test_a_one_shot_is_a_choice_not_a_split_across_everything_named` (three named, one used -- the
`devices` distinction in one assertion), `test_the_one_shot_is_never_written_to_the_registry`,
`test_the_next_load_without_it_is_unbounded_again`,
`test_a_one_shot_cannot_widen_a_persisted_allowed_devices`,
`test_a_one_shot_disjoint_from_the_persisted_set_is_a_400_not_a_guess`,
`test_a_device_override_still_outranks_and_a_contradiction_is_refused`,
`test_a_one_shot_does_not_unlock_an_excluded_card`,
`test_a_one_shot_naming_only_leased_cards_is_an_honest_507`,
`test_a_set_where_nothing_fits_refuses_with_the_reason_not_a_crash` (the shortfall is still
`insufficient_vram`, and its arithmetic is over two GPUs rather than the box's four -- the proof
that the bound reached the estimator), `test_an_empty_allowed_devices_is_refused_rather_than_ignored`,
`test_allowed_devices_rejects_a_shape_no_load_could_use`,
`test_a_repeated_index_is_collapsed_because_a_set_is_a_set`,
`test_devices_and_allowed_devices_together_are_refused`,
`test_load_recommended_walks_only_the_modes_over_the_permitted_cards`,
`test_load_recommended_persists_the_profile_without_the_bound`,
`test_load_recommended_will_not_hand_back_a_resident_outside_the_bound`,
`test_load_recommended_refuses_when_the_bound_leaves_no_card`,
`test_load_recommended_names_the_narrowed_modes_when_prefer_mode_is_unknown`,
`test_load_recommended_without_the_bound_is_unchanged`,
`test_the_restriction_note_does_not_blame_a_setting_the_caller_never_wrote`. Plus the HTTP wiring,
where a rename goes unnoticed, in `tests/unit/test_catalog_routes.py`:
`test_both_load_routes_forward_allowed_devices_to_the_manager` and
`test_the_load_routes_refuse_a_bad_allowed_devices_in_the_openai_shape`.


## D60 -- The 2026-09-09 review round: the arbiter's clocks, the planner's generations, and a GPU-only policy that is actually enforced



**Status.** Landed in two commits on 2026-09-10: the planner, dry-run, TTL-policy, swallow
fixes and `bench/` in the first; the GPU-only hardening, unload reporting and timing items
(Lane D2) in the second, with the whole `tests/unit` suite green (3429 passed), ruff and mypy
clean. The live server was still running the pre-round code at commit time; the restart is
the deploy step. A live registry read found no model row with saved `extra_flags`, so the
stricter save/launch refusal (item 6 of the lane's request file) refuses nothing that exists
today.

**Context.** A cross-repo regression review (StudioForge, the image gateway, ClawChat V12→V13) ran on
2026-09-09 against a build spec whose Phases 3 and 5 asked for a "computed VRAM planner" and "one
VRAM arbiter". Both already existed here (D14–D19, D36–D43, D46–D48, D51–D56); what the review found
were gaps between what the decisions promised and what the code enforced, plus two owner-stated
policies. This entry records what changed and why. The audit that drove it (Part A)
and the survey that ruled out a backend change are internal working documents, not published.

**The owner's two rules, now shipped defaults.**

1. *A load that names no priority is the lowest tier and idles out 10 minutes after its last
   request.* `models.default_ttl_s` is now 600 and `models.ttl_by_priority` ships
   `{1: 900, 2: 900, 3: 600}` -- the chat model and an agent's model after 15 minutes, background
   (and every untiered load, which D46 makes background) after 10. Idle is measured from the last
   inference request against the instance, never from the load. Before this the map shipped empty
   and every tier fell through to a 30-minute default; D48's reason for shipping it empty ("shipped
   defaults do not make policy decisions") gave way to a policy decision made by the owner. An
   operator who wants the old behaviour sets the map to `{}`.
2. *Improvements found along the way are kept regardless of the 10% bar; the bar gates only a
   backend change.* The survey found no backend change with a sourced ≥10% basis (llama.cpp stays;
   ExLlamaV3 is closer but lacks DRY and has an open two-GPU Blackwell defect; TRT-LLM/vLLM/SGLang
   do not install on Windows). The one on-rig ≥10% candidate, `-ub 2048` at low slot counts (D38
   §5: +18.6% prefill on a 1.5B), is a hypothesis for the new `bench/` harness, not a change.

**Same-generation placements before mixed ones.** `_candidate_order` sorts cards by compute
capability and then free VRAM, so on this rig a 5090+3090 pair sorted ahead of the 3090 pair on
both keys and the two-card walk tried the mixed pair first -- a layer split that runs at the 3090's
pace plus a sync hop per token, measured here at roughly half a same-generation pair (D38, D51's
note). `planner.mixed_generation_split` now orders the walk: `fallback` (default) tries every
same-generation combination of a width before any mixed one and stamps a mixed placement with a
note; `never` drops mixed combinations and says so on the refusal; `any` is the old order. A
`device_override` is never second-guessed. `_wider_split_for_parallel` never widens across
generations at all: concurrency bought with the mixed-split tax on every token is not the cheap
concurrency it exists to find. A 123B model that needs all four cards still loads under
`fallback`, with the note.

**The bound travels on the plan.** D59's one-shot `allowed_devices` lived on a throwaway record
copy, so the D42 rebalancer -- previewing from the registry's own row a minute later -- could move
the model onto exactly the card the caller asked it to avoid (the `rebalanced model devices=[3, 2]`
line D59 quotes). `LoadPlan.allowed_devices` now carries the bound the placement was chosen within
and `_rebalance_opportunity` previews on a copy that carries it.

**A refusal names the term.** `LoadRejected.message()` now says "short by X GiB; the largest term is
the KV cache at Y GiB" -- a caller can act on the term (context knob vs. smaller quant) and cannot
act on two totals. `largest_term()` is the accessor.

**Prediction error over 5% is a warning, and the last observation is readable.** `Planner.observe`
already logged predicted-vs-actual at INFO and warned on a per-device overrun over 15% (D40). It
now also warns when the total misses by more than `PREDICTION_ERROR_WARN_PCT` (5%) with the
estimate's breakdown, and keeps the last observation per model (`Planner.last_observation`), which
`introspect` and the MCP `model_info` surface as `vram_prediction`. D51 keeps correcting the next
plan from the measurement; the warning exists because a persistent miss is a term the formula does
not model, which is a bug to fix rather than history to absorb.

**The dry run is a tool.** `GET /api/models/{id}/plan` (the GUI's live fit check) now accepts
`kv_cache_type_v`, `devices`, `allowed_devices` and `priority`, validates them exactly as the load
route does, plans through the same record copies, and reports `dry_run`, `priority`,
`allowed_devices`, `shortfall_bytes`, `largest_term`, `mixed_generation` and the last observation.
The MCP `plan_load` tool is that route; the management server has 21 tools.

**Two swallowed failures, closed.** `_vacate_url_is_ours` cached `[]` for the life of the process
after one transient failure of the address walk, silently disabling D56's same-host check for every
later lease; it now warns and retries on the next lease. `_ttl_loop` wrapped five steps in one
`try`, so a throw in the TTL sweep skipped lease expiry, the pin reconciler, the rebalancer and the
throughput sample for that iteration -- a persistently failing sweep kept every lease standing
forever behind one repeating warning whose `str(exc)` was empty for half the exception types. Each
step now has its own guard and a traceback.

**The GPU-only policy is enforced twice, and the child's environment is its own.** (Lane D2; see
the hardening section below for the exact surfaces.) The refusal list that named CPU-offload flags
(`CPU_OFFLOAD_FLAGS`) had no caller; the list that ran (`MANAGED_FLAGS`) named none of them, and
`validate_extra_flags` was an existence check against the engine's help -- so on b10689 `--device
none`, `--cpu-moe`, `--n-cpu-moe`, `--n-cpu-ffn`, `-ot`, `--no-kv-offload` and `--load-mode`
validated clean and were appended last, where llama.cpp's last-wins rule let them beat our own
flags; the child also inherited every `LLAMA_ARG_*` variable. One family-keyed deny-list is now
consulted at save time and again over the final argv at build time; the child gets a sanitised
environment; D54's `effective` launch report parses the policy flags and carries
`policy_violations` / `gpu_only`; `--mlock`/`--no-mmap` map onto `--load-mode` where the engine has
it.

**Unload failures are not success.** `Supervisor.stop_all` discarded every `ModelUnloadError` from
its `gather(..., return_exceptions=True)`, so `POST /api/models/unload-all` answered 200 with a
cheerful count for children still holding VRAM. The failures now surface.

**Timing.** An unload waits up to `UNLOAD_SETTLE_S` for a slow-but-correct driver teardown before
it is declared failed; a `VRAM_SETTLE_S` pause precedes the post-unload measurement, the OOM-retry
re-plan and the lease handover (the watchdog already had one); a child that answers non-200 within
`gateway.load_timeout_s` of its start is `loading` to the watchdog, not `degraded`; the benchmark
re-asks a `409 lease_vacating` on its interval instead of failing the mode; the vacate ACK budget
(`leases.vacate_callback_timeout_s`) defaults to 30 s; the tray's HTTP budgets fit a real reload.

**The benchmark harness.** `bench/` (README, `run_bench.py`, `compare.py`, `bench_stats.py`, tests)
drives the live REST API only -- StudioForge owns the GPUs, so the harness asks it to load the
reference model (`Dark-Scarlett-27B-v2.0 Q5_K_M` at 262144 on the 5090 pair) and measures prefill
and decode from llama-server's own `timings`, TTFT and peak VRAM per device from `/api/gpus`,
median and p95 over ≥5 runs after a discarded warm-up, and refuses to call a run valid when a
foreign compute holder sits on the pool. `--smoke` measured the resident instance end to end on
2026-09-09 (`bench/results/62f6997cf710-smoke.json`); the full 256k baseline is an owner-run job
because it occupies the chat model for half an hour.

**Left honest.** The full baseline has not been run, so no throughput claim is made anywhere in this
round. `Planner._gpus_without`, `_thinking_ctx`, `evictable_ids`, `run_stdio` and the other
callerless definitions the audit listed stay (tracked outside this repository); removing dead code is
out of this round's scope. D10 still has no unit test. `plan_load` plans at the requested tier
without the D48 "only upwards" rule a real load applies to a resident, because a preview has no
resident to re-tier.

**Tests.** `tests/unit/test_planner_generations.py`, `test_planner_prediction_error.py`,
`test_plan_route.py`, the `plan_load` tests in `test_mcp.py`,
`test_the_shipped_tier_ttls_are_fifteen_fifteen_and_ten_minutes` and
`test_rebalance_previews_inside_the_loads_allowed_devices_bound` in `test_gateway_lifecycle.py`,
plus the hardening lane's `test_gpu_only_policy.py` / `test_unload_reporting.py` and the updated
supervisor, engine, watchdog, tray and benchmark suites.

## D61 -- Leases survive a restart, a request may not out-live its tier, and `gpu_only` is a field

**Status.** Landed in three commits on 2026-09-10 (findings 1, 2 and 4 of the 2026-09-09 review
round): the lease mirror and restore, the request-TTL cap, and the computed field, with the whole
`tests/unit` suite green (3472 passed), ruff and mypy clean. The live server was still running
the pre-D61 code at commit time; the restart is the deploy step, and migration 008 runs on that
first start. Nothing here changes a wire shape except by addition: every lease projection gains
`restored_at`, every full `effective` dump gains `gpu_only`.

**Context.** Three things went wrong on the morning of 2026-09-10, all downstream of one restart.
At 03:32 a `POST /api/restart/server` emptied the in-memory lease book -- D43 kept it in memory on
purpose, on the theory that a lease describes a live situation and a restart is a clean slate --
and with it the lease the image tenant held on CUDA 2, the card ComfyUI renders on. At 03:45 a tier-3
`load_recommended` from a third tenant (`transforge`) placed a 30B model on CUDA [2, 3], exactly
where the lease would have refused it. At 04:55 ClawChat V13's background work sent `ttl: 3600`
with no `priority`; its JIT load landed a 27B on the same pair, and because a request's `ttl` could
lengthen the idle timer without limit, the instance kept an hour of idle timer where the D60 policy
prices tier 3 at 600 s. Every re-ask by the image gateway since answered `503 busy`, because a lease
never interrupts a stream (D36): the holder that had done everything right was locked out of its
own card by a restart it did not ask for, for as long as a background tenant's number said. The
review's fourth finding was smaller and older: `EffectiveLaunch.gpu_only` was a bare `@property`,
so `compact()` (MCP, `/v1/models`) named it while `model_dump()` -- what `GET /api/status`,
`GET /api/models` and `introspect` return for `effective` -- dropped it, against what
ENGINE-FEATURES.md documents.

**Decision.**

1. *The book is mirrored to the registry and restored at start.* Migration 008 adds `gpu_leases`
   (`id` primary key, `devices_json`, `holder`, `model_ids_json`, `reason`, `created_at`,
   `last_activity_at`, `idle_ttl_s`, `priority`, `vacate_url`, `vacate_token`, `holder_peer`,
   `updated_at`); `Database.save_lease` upserts on `id` and never moves `created_at`,
   `delete_lease` and `clear_leases` drop rows, `list_leases` answers oldest first and skips a row
   whose JSON will not parse with its id logged, so one torn row cannot cost the restore every
   other lease on the box. `LeaseBook` takes a `LeaseStore` (`put`/`delete`/`load`;
   `DatabaseLeaseStore` is the one over the registry, and `lease_store_for(db)` duck-types it so a
   stub database in a test keeps an unmirrored book that is the pre-D61 book to the byte) and
   writes through: acquire, release and every vacate mark at once; touches on a coalescing clock
   -- a touch is mirrored only when `TOUCH_PERSIST_INTERVAL_S` (5 s) has passed since the row was
   last written, so a keep-alive every second is one write per five and a clock that did not move
   is no write at all, and a restore can see a `last_activity_at` at most 5 s older than the
   holder's last touch. A store failure warns once per `op:ExceptionName` until the next success
   and never refuses or loses a lease: the in-memory book stays authoritative, and the row is
   retried by the next touch. The vacate token and the holder peer ARE stored, though D55/D56
   exclude them from every API dump: the token is what lets this server POST a vacate request to
   the holder after a restart, the peer is the proof of holdership the open unload routes check,
   and the registry file (`registry.sqlite3`) is local to the box -- it sits in the data dir
   beside the model settings and the download queue, so a token there is no more exposed than the
   process memory it lived in before. The vacate window (`vacate_requested_at` through
   `vacate_delivery_status`) and `restored_at` are deliberately not stored: a restart ends any ask
   in flight.

   `LeaseBook.restore()` reads the rows oldest first and, per row: one already standing in the
   book is left alone (a second restore is a no-op); one idle past its `idle_ttl_s` is dropped and
   its row deleted -- the sweep would have released it had the server stayed up, and the TTL still
   bounds a holder that died while the server was down; one held by this server's own benchmark
   (`OWN_HOLDER_FAMILIES = {"benchmark"}`; `crucibleforge` is a separate process and is not in it)
   is dropped, because its holder did not survive the process; one whose cards a lease granted
   since start already holds is dropped with the holders named -- the boot runs in the background
   after the bind (D33), so a lease granted in the seconds before the restore is the running
   server's and wins over the row. Everything else comes back with its clocks, its
   `vacate_url`/`vacate_token` and `holder_peer`, the vacate window cleared (a better class asking
   again re-runs D56 from scratch) and `restored_at` stamped -- now on every lease view, `null`
   for a lease the running server granted. The coalescing clock starts from the restore, so the
   first keep-alive is not an immediate rewrite of a row that just came back. A store that cannot
   be read is a warning and an empty book, never a boot failure.

   `ModelManager` binds a `DatabaseLeaseStore` over its database onto the shared book at
   construction (the app builds the book before the manager so the planner can share it; the
   manager is the one holding the database), and `start()` calls `_restore_leases()` before the
   TTL sweeper and the pinned autoload, so nothing that expires a lease or must honour one runs
   ahead of it. The manager adds the one check only it can make: a restored lease naming a CUDA
   device this box does not have (`_known_devices()`) is released with a warning, because the
   planner could never honour it and a holder re-asking would be told the same; a probe that
   cannot answer keeps every restored lease. The restore never raises -- a failure is a traceback
   and the pre-D61 empty book. `stop()` leaves the rows in place, which is the whole point.

2. *A request may shorten its model's idle timer, never out-live its tier.*
   `ModelManager.request_ttl_cap(model_id)` prices the tier the instance is serving at through
   `ttl_for` and answers that as the ceiling -- or `None`, no cap, when `models.ttl_by_priority`
   is empty (the pre-D60 world, where the request's number was the only opinion), when the map
   does not price the tier, when the model carries its own `settings.ttl_s` (the owner's opinion,
   which outranks the tier's in `ttl_for` too), when it is pinned (pinning is a box change; a
   request may neither pin nor unpin, D41), or when the tier is priced `0` -- never-idle-unload is
   not a ceiling, and the instance is stamped `0` and protected on the write side anyway.
   `_apply_ttl_override` in the OpenAI routes caps the request's `ttl` at it and logs the cap at
   DEBUG with model, tier, asked and applied; a request may still shorten below it, asking exactly
   the cap is not a cap, and a state without a manager keeps the uncapped path. So the 04:55 turn
   would have got 600 s, and a caller that needs the longer timer names the `priority` that is
   priced for it: the tier system answers, not the request's number.

3. *`EffectiveLaunch.gpu_only` is a pydantic `@computed_field`.* Derived from `policy_violations`
   on every dump and never read as input -- a dump fed back to the constructor round-trips, the key
   ignored as any extra is. `compact()` is unchanged to the key. `GET /api/status`,
   `GET /api/models` and `introspect` now carry what ENGINE-FEATURES.md said they did.

**Consequences.**

- A restart is no longer a clean slate for leases, and the failure mode inverts: the risk is now a
  stale lease surviving a restart rather than a live one being forgotten. The idle TTL is the bound
  on that -- a holder that died while the server was down is released when its `idle_ttl_s` runs
  out, exactly as if the server had stayed up, and an open-ended lease (`idle_ttl_s: null`)
  survives until released, as it always did while the server ran. A holder keeps touching and keeps
  its `lease_id` across a StudioForge restart; the id is the same. `restored_at` says which leases
  the running server did not grant itself.
- The vacate token lives in `registry.sqlite3`. Anyone who can read the data dir could POST a
  vacate to a holder; anyone who can read the data dir can already read `config.yaml` and the model
  settings, so this is no new trust boundary -- but the file is not something to copy off the box.
- One small write per lease per sweep, not per request: the sweep's touches reach the registry on
  the book's coalescing clock, and the registry is SQLite in WAL mode, so a lease with a resident
  model costs at most one upsert per 5 s.
- A background request cannot buy an hour of GPU with a number any more. A client that used `ttl`
  to keep a model warm past its tier gets the tier's price and must name a `priority`; SETUP.md and
  OPENCLAW.md say so. An operator who wants the old behaviour clears `models.ttl_by_priority` to
  `{}`.
- Every full `effective` dump gains a `gpu_only` key; `compact()` readers see nothing new.

**Left honest.** The mirror cannot tell a live holder from a dead one; only the clocks can, and that
is unchanged from a running server -- a holder that died while the server was down holds its card
until its TTL, an open-ended one until someone releases it. `request_ttl_cap` prices the tier the
instance is *serving* at (D48's only-upwards rule has already applied), so a request that names a
better `priority` raises the cap with the tier; it does not re-tier the instance itself, which stays
`_resolve_priority`'s job. Nothing persists the vacate window: a restart in the middle of a D56 ask
forgets the ask, and the next better-class ask starts the protocol over. The deploy restart is the
last one that forgets: the running pre-D61 process holds its book in memory only, and migration 008
creates the table on the new process's first start, so whatever stands at that restart is lost one
final time and its holders re-ask then -- the protection starts with the first lease granted after
it.

**Tests.** `tests/unit/test_lease_persistence.py` (migration 008 and the accessors; every field
including token and peer written on acquire; release and the sweep's expiry delete the row; vacate
marks written through; touches coalesced on the 5 s clock and a failed write retried by the next
touch; a fresh book from the same store restores byte for byte; restore idempotent; expired rows,
this server's own benchmark leases and rows a newer lease conflicts with dropped; restore without a
store is the pre-D61 book; a store that raises never breaks the book and is heard again after it
recovers; `lease_store_for` duck-typed; the manager binds a store over a real database and leaves
stubs alone; unknown devices dropped at start and a probe that cannot answer keeps every restored
lease; the restore never raises; `start()` restores and the sweep releases an idle restored lease;
`stop()` leaves the rows and the next start restores them), `tests/unit/test_request_ttl_cap.py` (a
background request cannot out-live its tier; a request may shorten below the cap; asking exactly the
cap is not a cap; every shipped tier is its own ceiling; a model's own `ttl_s`, a pin, an empty map,
an unpriced tier and a tier priced `0` are uncapped; an unknown or unloaded model and a state without
a manager are the uncapped path), `tests/unit/test_effective_launch_gpu_only_field.py` (the dump
carries the field in both modes, derived on every dump, never read as input, `compact()` unchanged to
the key, nested through `InstanceInfo` the way `introspect` and `/api/status` reach it) and the
`/api/status` + `/api/models` row test in `test_catalog_routes.py`.

## D62 -- The engine's stable channel, and a child that cannot be remapped

**Status.** Landed on 2026-09-10 in two code commits on `lane/s2`, on top of D60's pair and the
bench lint commit: `a96811e` (the child's environment and the policy table) and `0de91e6` (the
stable channel), with `tests/unit` green (3453 passed, 28 skipped), ruff and mypy clean; this entry
and the OPENCLAW / RUNBOOK notes follow in a third. The live server still runs b10689 under the
pre-D62 code. b10809 -- the build the stable channel names today -- is already installed and
smoke-tested under `engines/` beside it and is not active; moving to it is one `engine --update`
(or the panel's Install and activate) away and is the operator's call, not this entry's.

**Context.** Two findings of the 2026-09-09 review round (D60) that belong to the engine manager,
and the one recommendation of the internal backend survey (its rec. 4) that is not a backend
change.

1. *Review finding 5.* `child_environment` passed every `CUDA_*` variable through "by design". But
   the planner addresses cards as `--device CUDAn` ordinals of the **full** enumeration
   (`core/gpu.py`, nvidia-smi order), so a parent carrying `CUDA_VISIBLE_DEVICES=2,3` would put a
   child's `CUDA0` on the third physical card while the plan, the VRAM accounting and every log line
   said the first -- and D60's `launch_policy_violations` had nothing to report, because the argv
   was exactly what StudioForge composed. `CUDA_DEVICE_ORDER` moves the same ordinals the other way.
2. *Review finding 9.* D60's policy table listed `--lazy-mode` as a b10689 spelling. It is not.
   Checked against the cached `--help` of both installed builds on 2026-09-10: b10689 declares
   `--tensor-read-lazy MODE` (env `LLAMA_ARG_TENSOR_READ_LAZY`); b10809 declares
   `-lzm, --lazy-mode MODE` (env `LLAMA_ARG_LAZY_MODE`), the same description word for word, and no
   longer lists the old name. Nothing else in the policy surface differs between the two builds, so
   `--lazy-mode` does exist on b10809 -- as the *only* spelling -- and did not exist on b10689.
3. *Survey rec. 4.* The updater had one channel: the newest `bNNNN` build with an asset this box
   can install, which since D49 means whatever merged in the last few hours. Upstream publishes two
   kinds of release (fetched 2026-09-09): a `bNNNN` build for nearly every merge, every one flagged
   prerelease (D49-1 exempts the tag scheme), and every few weeks a `vX.Y.Z` *version* release --
   not prerelease -- whose only asset is `nightly-tag.txt`, a one-line pointer to the build it
   blesses: `v0.4.0/nightly-tag.txt` -> `b10809`, `v0.3.0/nightly-tag.txt` -> `b10621`, served from
   `https://github.com/ggml-org/llama.cpp/releases/download/<vtag>/nightly-tag.txt`. D49 filters
   those version tags out of the build list because they ship no engine, which is right, and left
   the one signal upstream gives about which build it stands behind unread.

**Decision.**

1. `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` join the names `child_environment` strips (beside
   `LLAMA_ARG_*`, `LLAMA_LOG_*`, `LLAMA_API_KEY` and `MTMD_BACKEND_DEVICE`); the spawn and the
   smoke test log them under `child_env_stripped` as before. Every other `CUDA_*`, `GGML_*` and
   `PATH` still pass through. A variable that renumbers the cards cannot mean anything correct
   against `--device CUDAn` ordinals; `planner.excluded_devices` is the supported way to keep a
   card off the planner.
2. `warn_remapping_environment()` runs from `EngineManager.__init__` -- the first thing on every
   path that can spawn a child, the server's `build_state` and the engine CLI alike -- and logs
   `child_env_remap_ignored` once per process per name, with the value, when StudioForge's own
   environment carries either. An operator who set one expected it to do something, and the place
   to say what it did instead is boot, not the fortieth launch.
3. `POLICY_FAMILIES` carries every spelling either build declares: `-lzm` joins the
   `--tensor-read-lazy` / `--lazy-mode` family, so the refusal never depends on which engine is
   active, and ENGINE-FEATURES.md names which build declares which spelling instead of claiming
   "every b10689 spelling".
4. `EngineManager.stable_release()` (async) reads the channel: GitHub's `releases/latest` -- defined
   as the newest non-prerelease, non-draft release, which is the version release precisely because
   every build carries the flag; one request, no paging -- must be a `vX.Y.Z` tag carrying
   `nightly-tag.txt`, and the pointer must be a `bNNNN` tag under 4 KiB. It answers
   `{version, tag, published_at}` or `None`, with `last_stable_error` naming the step that failed,
   and never raises: `GET /api/engine` reads it. Cached on the manager for `STABLE_RELEASE_TTL_S`
   (15 minutes; version releases are weeks apart) and a failure for `STABLE_RELEASE_RETRY_S` (60 s),
   under a 15 s lookup timeout; one WARNING per distinct reason (`engine.stable.unavailable`), the
   repeat at DEBUG. A build tag at `releases/latest` -- upstream stops flagging builds prerelease --
   is a failure with a reason, not a channel that quietly turned into `latest`, which is the one
   thing the operator opted out of.
5. `engine.update_channel: Literal["stable", "latest"] = "stable"`, validated by the config model,
   on the Setup tab's engine card next to **Check for update**, in `config.example.yaml` and
   `docs/SETUP.md`. Stable by default because the build upstream blessed is what an unattended box
   should move to on its own; `latest` is the pre-D62 behaviour, one line away.
6. `check_update()` is additive. `current`, `latest`, `latest_variant`, `update_available`,
   `recent`, `skipped`, `filtered` and `filter_summary` keep their pre-D62 meaning on both channels;
   `update_channel`, `stable`, `stable_variant`, `stable_error`, `recommended_tag`,
   `recommended_variant` and `update_recommended` ride beside them. The stable tag is probed for an
   installable asset the way `latest` is (`_installable_variant`: one GitHub call per tag, reused
   when the newest-build loop already covered it; the source fallback only when the release itself
   exists, because a source build clones by tag; otherwise a `skipped` entry naming the driver), and
   `update_recommended` compares build numbers, so the recommendation is never a downgrade and never
   a no-op (D49-2). On `stable`, an unreadable channel recommends nothing.
7. Every surface reads the channel. `GET /api/engine` adds `update_channel`, `stable`,
   `stable_error` and `stable_installed` through the cache (`null` from a manager without the
   method, so the Dashboard's timer cannot 500); `/api/capabilities?check_update=true` carries the
   whole verdict; `studioforge engine --check` prints `stable channel:` and
   `engine.update_channel: <channel> -> recommended:` under the `active:` / `newest installable:`
   line, `--update` installs, smoke-tests and activates the recommendation in D49-4's order, and
   `capabilities --check-update` prints `stable` and `channel` rows; the panel's update row reads
   channel-first (`engine_update_line`) and its Install button installs `engine_install_target`.
   `describe_stable_channel` is the one renderer of the stable phrase, for the reason
   `describe_release_filter` exists (D49-3): three surfaces wording one fact three ways is how they
   come to disagree about it.

**Consequences.** On this rig the check now answers "stable channel: b10809 (v0.4.0, cuda-13.3)"
and recommends b10809 over whatever merged overnight; the newest build is still named on the same
line, with "set engine.update_channel to 'latest' to be offered it" when it is newer, and an
operator on `latest` sees the stable build beside the offer -- the channel changes the button's
target, never what is shown. A pre-D62 caller reads exactly what it used to, with one nuance:
`update_available` on the stable channel still means "a newer build exists", which is no longer
"you should install it"; anything that acts on the flag should act on `update_recommended`
(`sfctl`'s `engine-check` reads `GET /api/engine` and does not print the stable build yet -- a
`packages/` change, not made here). The status route costs GitHub at most two reads per quarter
hour and an update check one extra asset probe when the stable build is not the newest one, inside
the unauthenticated 60/hour budget the RUNBOOK describes. An operator who hid a card from
StudioForge with `CUDA_VISIBLE_DEVICES` now gets one WARNING at boot and must use
`planner.excluded_devices`; the behaviour change is deliberate and announced. Left honest: the
channel is read from `releases/latest`, which leans on upstream continuing to flag every build
release prerelease -- if that stops, the channel fails closed with a reason (pinned by a test) and
the fix is to page for the newest `vX.Y.Z` release, for which the regex and the pointer parse
already exist; the cache is process-local like every other cache on the manager; and the NiceGUI
rows are covered only through their pure renderers.

**Tests.** `tests/unit/test_engine_stable_channel.py` (21 tests: the pointer followed and the
version tags still filtered from the build list; a 404, a network failure, a build tag at
`releases/latest`, a non-build pointer and a missing asset each `None` with a reason and one
warning; the cache, the refresh and the shorter retry; both channels' verdicts with every pre-D62
key untouched; the never-a-downgrade rule; the no-asset and missing-release fallbacks; the probe
count; `GET /api/engine` through the cache and from a stub; the config key; the renderer, the panel
line, the Install target and `engine --check`), the D62 additions to `test_gpu_only_policy.py`
(`-lzm` in the table, both CUDA names stripped from the spawn and the smoke test, the
once-per-process boot warning), and a mock client on the two `engine_status` tests in
`test_engine.py` so the route never reaches GitHub from a test.

## D63 -- The planner's error is the formula's error, and the overhead fraction can come down



**Status.** Landed on 2026-09-10 (lane S4, two commits on `lane/s4`): the planner and its tests in
the first, this entry and `docs/LIMITATIONS.md` in the second; `tests/unit` green (3464 passed),
ruff and mypy clean. The live server was running the pre-D63 code at commit time; the restart is
the deploy step. Nothing in the registry is rewritten: every row written before the restart is a
"legacy" row to the new calibrator, and the first row that carries the formula is the first load
after it.

**Context.** Two feedback loops read `load_observations`, and D51 quietly made them read the same
column two ways. D51 plans a repeat load of a configuration from its last measurement times
`OBS_SAFETY` (1.10), so the child lands about 9% under that plan on every repeat -- by
construction. `Planner.observe` scored `actual_bytes` against `plan.estimate.total_bytes`, which
for such a plan IS the corrected total, so D60's ">5% prediction error" WARNING fired on every
repeat load at -9.1%: when the defect was found on 2026-09-10 the twelve newest `per_pid_v2` rows
in the live registry all had actual/predicted = 0.909 to four digits (Dark-Scarlett-27B 54,597 ->
49,634 MB; Hy-MT2-30B 20,473 -> 18,612; Qwen2.5-VL-7B 5,788 -> 5,262), and at commit time 169 of
the 200 rows in the calibration window sit at exactly 1/1.10. The stored `predicted_bytes` was that
corrected total, so history could not separate the formula's error from the band either: a row 9%
under is the band working, a row 9% under is the formula over-estimating, and nothing in the row
said which. The two first-ever loads in the window were the only rows that showed the formula's
real error (SmolVLM-256M 0.839, Qwen3-VL-Embedding-2B 0.897).

The other loop was one-directional. `suggest_overhead_fraction` counted positive shortfalls only
and returned `current` otherwise, and `calibrated_overhead_fraction` returned `None` when the
suggestion was what was configured -- so `compute_overhead_fraction`, shipped at 0.06 and pegged to
its 0.15 ceiling by the pre-D40 double-counted rows, could never come down at boot. D18 promised a
factor that self-tunes; what shipped was a ratchet.

**Decision.** The planner's error is formula-vs-actual, every observation says which estimate it
was measured against, and the calibrator can lower the fraction on the rows that can say so.

1. **`observe` knows the formula.** `_safe_estimate` remembers every correction it spends
   (`AppliedCorrection`: the `ObservedCorrection`, the formula estimate, and the corrected estimate
   it produced), keyed by the configuration it was spent on, bounded at 4,096 entries, newest kept.
   `observe` looks the plan's configuration up and then verifies the remembered corrected estimate
   term by term against the plan's own, so a plan whose numbers came from anywhere else -- one
   adopted from the registry after a restart, one planned under another row -- can never borrow a
   formula that is not its own; only the slot count may differ, because the auto-parallel sizer
   can hand back an estimate corrected at the requested count under the count it chose. A plan
   that carries D51's note but no remembered correction is observed as *corrected, formula
   unknown*, never as uncorrected.
2. **Two numbers, and the warning is the formula's.** `error_pct` is formula-vs-actual and is what
   the bar applies to; `margin_pct` is actual-vs-planned and exists only for a corrected plan. An
   uncorrected plan more than `PREDICTION_ERROR_WARN_PCT` off is the D60 warning, unchanged. A
   corrected plan is never warned for a margin inside the band; it is warned only when the child
   holds MORE than even the corrected total by the bar ("measured footprint exceeds the corrected
   estimate"), because that is the direction the band exists to cover. The `load observation` INFO
   line and `last_observation()` (hence `introspect` / `model_info` `vram_prediction`) carry
   `predicted_bytes` (the formula's, or `null` when unknown), `planned_bytes`, both percentages,
   `corrected: true/false`, `correction_factor` and the `overhead_fraction` in force.
3. **The row says which estimate it holds, and D51 still finds it.** `note` is the caller's
   provenance marker, untouched: `db.matching_observation` keys on the literal `per_pid_v2`, so a
   new marker there would have hidden every new row from D51 until `db.py` learned it. Instead
   `predicted_bytes` / `weights_bytes` are the FORMULA's own again (what the columns meant under
   D18), and the `per_gpu_planned` JSON -- made JSON by D40 precisely so a row could grow without a
   migration -- gains a `formula` block beside the per-card shares: `total_bytes`, `weights_bytes`,
   `compute_bytes`, `planned_bytes` (what the plan reserved), `overhead_fraction` (the fraction the
   formula was computed with), `corrected`, `factor`. `formula_terms(row)` reads it; a row without
   it is a legacy row whose `predicted_bytes` may be a corrected total, and it cannot say. When the
   formula is unknown the row is written exactly as a legacy one. No schema change; `manager.py`
   and `db.py` untouched.
4. **A need per row, absolute.** Each formula row is read for the fraction that would have made
   the formula meet the measurement: `overhead_fraction + (actual - total) / weights`. It is
   independent of whatever the fraction has since become, so the same rows answer the same on every
   boot. A legacy row is read only when it was short -- `current + shortfall / weights`, D18's rule
   -- because a legacy row that came in under its total may be showing the band.
5. **Up as before; down with a margin, in steps.** Up: three rows short (legacy or formula), raised
   to the worst of them, rounded up to 0.5%, clamped -- unchanged, and unstepped, because that is
   the direction that prevents an OOM. Down: at least `CALIBRATION_MIN_ROWS` (5) formula rows, no
   legacy shortfall in the window, and the tightest formula row's need plus
   `CALIBRATION_LOWER_MARGIN` (2% of weights, about the run-to-run wobble of one placement) still
   below `current` -- then that sum, rounded UP to 0.5%, clamped to `[0.03, 0.15]`, and at most
   `CALIBRATION_MAX_STEP_DOWN` (0.03) below `current` per calibration. Calibration never persists
   (D18) and `config.yaml` is the anchor, so a process runs at most 0.03 below the file; the durable
   move is the operator's. `calibrate()` logs previous, tuned, direction, rows and formula rows.

**Consequences.** On the reference rig the next boot changes nothing: the 200-row window holds no
formula row yet, and ten legacy rows whose child held more than the plan (a Darker-Scarlett
three-card placement at 1.23, a 1.5B at 1.11) keep the raise branch at the ceiling, which is what
is configured. Those rows leave the window after ~190 more loads (about four days at the current
47 a day). After that the fraction comes down only when the tightest formula row in the window is
over-estimating by more than the margin -- and on this rig it will not be: the one uncorrected
Dark-Scarlett-27B load in the window (262k, q8_0 KV, the two 5090s; 35,742 MB predicted, 37,260
held) shows the formula UNDER-estimating by 4.25% of the total, 1,518 MB, 7.0% of its weights, so
its need is 0.22, above the ceiling, and every corrected repeat of it will now record the same
formula miss. One global fraction cannot be two signs at once (D51's own point): the fraction stays
at 0.15 while a 27B like that is in the window, D51 keeps correcting it per configuration, and the
honest reading of the two over-estimated first loads (SmolVLM-256M at -16% on 99 MB of weights;
Qwen3-VL-Embedding-2B at -8 to -10%, 2.9-3.9 GB, on 2 GB of weights at 262k) is that they miss on
terms the fraction does not scale -- the floor and the KV/mmproj side -- so no fraction expresses
them. The calibrator now reports the formula's miss honestly rather than absorbing it; the missing
term is a bug in the formula, as D60 said.

What changes immediately is the log: no more -9.1% warnings on repeat loads, one INFO line per load
with both errors, and a corrected plan that overruns is finally a warning of its own. Rows written
before the restart stay legacy rows for as long as they are in the window; nothing is migrated,
nothing is re-read.

**Left honest.** A correction spent by one process and observed by another (a plan adopted after a
restart) is stored as a legacy row: the formula could travel on `LoadPlan`, but that widens an API
model for a case D51 already handles on the next load. The need of a row whose compute term sat on
`compute_overhead_floor_mb` is not linear in the fraction; the worst-case rule means such rows only
ever lower by the step cap and never past what a larger load in the window still needed.
`tests/unit/test_model_alias_loaded.py` fails `ruff format --check` at the base commit; it is not
this lane's file and was left alone.

**Tests.** `tests/unit/test_planner_calibration.py` (new: reading the block, both directions, the
step, the clamp, the margin, the boundary rounding, the absolute need, the logged move, and the
reference rig's window), the D63 cases in `tests/unit/test_planner_prediction_error.py` (the band is
not a warning, an overrun of the corrected total is, 7% off an uncorrected plan is, the stored row's
formula and note, the unaccounted correction, the altered plan, auto-parallel, the bounded map) and
the real-database round trip in `tests/unit/test_planner_observed.py`.

## D64 -- The 2026-09-12 change-request round: a walk that reads the lease book, a dry run that is the same decision, and the failures that were silent

**Status.** Landed on 2026-09-13 as one commit per item on `main`, `tests/unit` green, ruff and
mypy clean. The live server runs the pre-D64 code until it is restarted; the restart is the
deploy step and nothing migrates. Every wire change is additive.

**Context.** A change request raised by the ClawChat V14 audit (read-only recon against the live
rig) plus one live incident the same evening (CR-9). The items and what became of them are below,
one sub-section each; CR-8 was reviewed and rejected (no change).

### CR-9 -- `load_recommended` plans against the leases, instead of refusing its own choice

**Incident, 2026-09-12 22:29-22:36.** CUDA 1 -- one of the two RTX 5090s -- was leased to
the image tenant for ComfyUI (idle, 620 MiB, 0% utilisation). ClawChat's
`POST /api/models/{id}/load-recommended` (`{ctx_size: 131072, priority: 1, max_slots: 1}`, no
devices, no saved `device_override`) logged `loading at the requested context mode=dual_5090
devices=[0, 1]`, then `load rejected: device leased to another holder devices=[1]`, then a 507
`gpu_leased` telling the caller to "load without the device override and let the planner place it
elsewhere". The client retried every 60 s and got the identical placement and refusal eight times,
for seven minutes of chat outage, while the 3090 pair was free -- and in the same minute a JIT load
of the embedding model planned around the same lease (`devices [0, 2]`, `placement_tier:
degraded`, a note naming the lease). It cleared only when the other tenant was vacated by hand.

**Root cause.** `ModelManager.load_recommended` walked the modes through a throwaway
`Planner(self.config, probe, log_plans=False)` built **without the lease book** (`leases=None`, the
catalog's "no leases exist" convention). Each mode is planned as a `forced_onto` copy carrying a
`device_override`, and `plan_load` does refuse an override onto a leased card -- but only through
`self.leases`, which that planner did not have. So every mode looked lease-free, `dual_5090` won,
and the real `self.load(devices=[0, 1])` -- planned by the app's planner, which does read the book
-- refused it. Deterministic inputs, deterministic refusal, no fallback. The CR's reading of
`planner.py:1338-1341` was right; the book simply was not on the planner the walk used.

**Decision.**

1. *The walk's planner reads the same lease book the real load's planner reads.* A mode that
   needs a card leased to someone else is refused inside the walk (`gpu_leased`, recorded on the
   attempt as `leased_devices`) and the next fitting mode wins. D53 is untouched: nothing may load
   onto a leased card, and a lease is never overridden or vacated by a load (D56 item 5).
2. *A placement taken around a lease says so.* When modes before the winner were passed over for a
   lease, the plan's `notes` gain "load-recommended passed over dual_5090 (CUDA [0, 1]) because
   CUDA [1] is leased to someone else, and took dual_3090 ..." plus the planner's own lease line
   (holder, reason, lease id, idle TTL, `DELETE /api/leases/{id}`), on the instance the real call
   returns and on the dry run alike. `placement_tier` and the mixed-generation note come from the
   planner as before.
3. *The override advice is for callers who sent an override.* `plan_load` gains
   `override_chosen_by_server`; the walk sets it, so a mode's refusal reads "the placement on CUDA
   [0, 1] needs CUDA [1], which is leased ..." with no advice to drop an override. A caller's
   `devices` or a saved `device_override` still gets the old reason and the advice. The words
   "leased" and "a lease is not a default to override" stay in both for substring matchers (D53).
   The per-mode refusal logs at DEBUG (the walk logs its decision; D16).
4. *When no mode fits, the refusal names the lease -- and is `gpu_leased` only when the lease is the
   cause.* Each mode the lease took away is re-planned once, on the refusal path only, by a planner
   with no lease book (`fits_once_lease_released`). The 507 is `gpu_leased` with `lease`, `leases`
   and the lease's `retry_after_s` when every mode needs a leased card or a leased mode would have
   fitted without the lease; otherwise it stays `insufficient_vram` with no retry advice and the
   lease named as context in the suggestions (D53's "a lease beside a genuine shortfall is not a
   reason to wait"). The byte figures come from the first mode that was actually estimated, so a
   lease refusal never lends the 507 its zeros; `shortfall_bytes`, `largest_term` and
   `max_ctx_that_fits` are added to the details (the names `/plan` uses).
5. *A lease granted between the walk and the load walks again.* The walk now sees leases, so a
   commit-time `gpu_leased` means a lease arrived in the moments between; the call re-walks once
   (the planner refuses before any eviction, so nothing is lost) and a second collision is refused
   as "the placement this call's mode walk chose ... was leased to someone else before the load
   could begin, twice", without the override advice.

**Left honest.** `hardware_modes` still names `single_5090` as CUDA 0; with CUDA 0 leased the
single-card mode is refused rather than substituted by CUDA 1 -- the three other modes remain and
`/plan` / JIT still place freely. The walk never proposes a mixed pair that is not a mode (the JIT
path's `[0, 2]`); a caller that wants the planner's free choice around a lease uses `/load` with
`allowed_devices`. The other internal callers that pass a server-chosen `devices` to `load()` (the
D42 rebalancer, the D46 restore, the benchmarks) still get the caller wording on a lease race; their
refusals are log lines, not client-facing.

**Tests.** `tests/unit/test_load_recommended_leases.py`: the incident's shape (CUDA 1 of two
same-generation cards leased) takes the 3090 pair first time and never CUDA 1, while the same call
without the lease still takes the 5090 pair; the notes name the passed-over mode, the holder, the
lease id, its TTL and the DELETE route, and a lease no earlier mode needed adds no such note; a
refusal where only the leased pair reaches the window is `gpu_leased` with the lease, a retry and
"would fit ... once that lease ends", with "device override" nowhere in the message, suggestions or
per-mode reasons; a refusal where nothing would fit either way is `insufficient_vram`, no retry,
the lease still named; all cards leased is `gpu_leased` with no invented shortfall; the planner
keeps the override advice for a caller-forced placement and drops it for a server-chosen one; a
lease granted between walk and load re-walks to the next mode, and a second collision is refused as
the walk's choice. Six of the ten fail with the lease book removed from the walk.

### CR-1 -- `GET /api/models/{id}/plan-recommended`: the dry run is the same decision

**Problem.** `GET /api/models/{id}/plan` previews `/load` -- one planner call down the D14 ladder --
and takes none of the auto-fit inputs. There was no way to ask what `load-recommended` would do
without doing it, which for a 40 GB model is a 40-90 s commitment and an eviction. A delegating
client (ClawChat V14 uses `load-recommended` as its only load call) could only guess from a
different algorithm or commit.

**Decision.** A new route, `GET /api/models/{id}/plan-recommended`, with `load-recommended`'s inputs
as query parameters (`ctx_size` required, `prefer_mode`, `kv_min`, `max_slots`, `allowed_devices`
repeated per index, `priority`). A separate route rather than `?recommended=true` on `/plan`: the
two preview different calls with different inputs and different shapes, and a flag that switches a
route's whole contract is the kind of overload the rest of the API avoids (`/load` and
`/load-recommended` are separate routes for the same reason).

1. *One decision function.* `ModelManager._decide_recommended` holds the whole walk -- metadata and
   trained-window checks, the mode list, the resident short-cuts, the credited probe, the lease-aware
   planner, both eviction rounds, the refusal -- and has no side effects. `load_recommended` acts on
   its result (hold, load, re-walk on a lease race, persist); `plan_recommended` renders it. The
   argument validation (`_validate_recommended_args`) and the resolution (`_recommended_prep`) are
   shared too, so a bad request is the same 400 on both. CR-9 is exactly what happens when two paths
   answer one question two ways; this route cannot drift from the call it previews because it is not
   a model of it.
2. *No side effects.* No load, eviction, lease, D46 priority hold, tier memo or settings write. The
   `priority_hold` 503 is therefore not previewed: it is a transient admission wait, not a placement
   decision, and taking a hold to preview it would hold traffic off for a question.
3. *Always 200.* A fit carries the placement, `evict_model_ids`, `notes` (the lease routed around
   included), `lease_skipped_modes`, `placement_tier`, `per_gpu_bytes` and `estimate_bytes` (bytes,
   CR-5); `already_loaded` marks the resident short-cut. A refusal carries `status_code` and `error`
   -- the envelope the real call would answer with, byte for byte -- plus `code`, `retry_after_s`,
   `shortfall_bytes`, `largest_term` and `max_ctx_that_fits` lifted to the top. `modes` lists every
   mode either way.
4. *Same auth as `/plan`.* A GET, ungated (D32/D55: reads are open).

**Left honest.** The estimate is the walk's formula estimate; the real load re-plans onto the chosen
devices and may apply a D51 observed correction, so the placement, context, KV types, slots and
evictions agree and the last megabyte may not. The world can change between a dry run and the call
(a lease, a load); the dry run answers for the moment it was asked, like `/plan`. No MCP tool was
added: the management server's tool count is pinned by tests and documented, and the REST route is
what the request asked for.

**Tests.** `tests/unit/test_plan_recommended.py`: the dry run names the placement the real call then
takes -- on an idle box, with an idle neighbour on the headline pair, and around CR-9's leased card
(with the lease in its notes); the leased refusal and a plain shortfall come back with the real
call's status, code, message, per-mode reasons, lease id, `shortfall_bytes`, `largest_term` and
`max_ctx_that_fits`; the resident short-cut and a serving resident's 503 agree; five bad inputs are
the same 400 on both; a tier-1 dry run that would displace an idle neighbour leaves the supervisor,
holds, tier memo, registry and lease book untouched; the route answers 200 and loads nothing,
forwards all six inputs, refuses a bad one in the OpenAI shape, and appears in `openapi.json` with
every parameter.

### CR-4 -- the mid-stream JIT failure frame is the HTTP envelope

**Finding.** The request read `jit load failed mid-stream` (162 lines, 08-17 to 09-11) as "the
stream closes with no error". Not reproducible in HEAD or at any point in that window:
`_stream_with_jit_load` has emitted `data: {"error": {...}}` and `data: [DONE]` after a failed load
since the initial import, and D53 added the details. What was wrong was the shape: `type` was
hard-coded `server_error`, `param` was missing, `retry_after_s` existed only inside the vendor
`studioforge` block, and the defensive branch for an unexpected exception put the exception's text in
the frame (the D55 leak class). A client that looks only at `choices` sees a stream that stops, which
matches the report.

**Decision.** `_sse_error_frame(exc)` renders `exc.to_payload()` -- the envelope the same error has
as an HTTP response -- as the terminal frame, with `code` defaulted to `model_load_failed`, and lifts
`retry_after_s` beside `code` when the details know the wait (a stream has no `Retry-After` header;
the value stays inside `studioforge` too). The unexpected-exception branch logs the traceback under a
reference and sends `model_load_failed` with `studioforge.ref`, never the text. The `jit load failed
mid-stream` warning now carries the code. Documented in `docs/OPENCLAW.md` with the frame. OpenAI's
own streams use the same `data: {"error": ...}` form, so an OpenAI-compatible client needs no
special case. Other in-stream error frames (upstream failures after the child started streaming)
are unchanged.

**Tests.** `tests/unit/test_jit_stream_error_frame.py`: after a keep-alive, a leased load ends with a
frame equal to the error's HTTP envelope plus `retry_after_s`, then `[DONE]`; a failure with no wait
has no `retry_after_s`; an uncoded error gets `model_load_failed`; an unexpected exception ends in a
frame with a reference and without its text; over HTTP it is a 200 `text/event-stream` ending in the
frame and `[DONE]`.

### CR-3 -- a refusal is logged at the level its code means (partial)

**Finding.** `api/app.py`'s `StudioForgeError` handler chose the level by status alone: below 500
INFO `request rejected`, 500 and above ERROR `request failed`. So `lease_conflict` (409) -- the end of
the D56 vacate protocol, where the client is told to stop polling and escalate -- was INFO (1,745
lines from 09-04 to 09-12, invisible to every WARNING/ERROR filter), while every 503 busy signal and
the waitable 507 `gpu_leased` were ERROR, and `insufficient_vram` (507) was ERROR too. The request
assumed the retry family was already INFO; for the 503s it was not.

**Decision.** Two explicit sets, not a heuristic, in `api/app.py`:
`WARNING_REJECTION_CODES = {lease_conflict, insufficient_vram}` -> WARNING `request rejected`, and
`RETRY_REJECTION_CODES = {priority_hold, model_busy, benchmark_busy, model_benchmarking,
lease_vacating, gpu_leased}` -> INFO `request rejected` -- exactly the StudioForge codes
`docs/OPENCLAW-RIG.md` lists as "wait and retry unchanged".
Any other code keeps the status rule, so a real fault (`model_load_failed`, `upstream_error`, an
internal error) is still ERROR `request failed`. The two classified lines add `status`. A new code
lands in neither set and behaves as before until someone decides; a test pins both sets so that
decision is deliberate.

**Deferred.** The rolling per-code refusal counter on `/api/status` (the image tenant's `refusals` block)
was not built.

**Tests.** `tests/unit/test_rejection_log_levels.py`: `lease_conflict` and `insufficient_vram` are
WARNING; each of the six retry codes is INFO whatever its status; a 502 fault is still ERROR and a
400 still INFO; the sets are disjoint and pinned; the real handler logs a 409 `lease_conflict` as one
WARNING line with its status.

### CR-2 -- clients feature-gate on `/api/capabilities`, not on the version (partial)

**Finding.** `GET /api/version` reported `1.26-09-04-3` on a server running HEAD with D61-D63, and a
client could only tell by matching route text in `openapi.json`. The version string names the last
release on purpose -- the four strings move together at a release (RELEASING.md) -- so it was not
bumped.

**Decision.** `GET /api/capabilities` gains one additive top-level block, `implemented`:
`latest_decision`, `decisions` (`"D1"` .. `"D64"` -- every DECISIONS.md entry this build includes),
`features` (named, client-visible behaviours: `load_priority_tiers`, `model_gate`,
`gpu_leased_code`, `context_exceeded_code`, `lease_vacate`, `loaded_alias`, `allowed_devices`,
`plan_dry_run`, `mixed_generation_split`, `lease_persistence`, `request_ttl_cap`,
`engine_stable_channel`, `load_recommended_lease_aware`, `plan_recommended`, `sse_error_frame`,
`capabilities_implemented`, and `estimate_bytes` once CR-5 landed) and `feature_decisions` (which decision
brought each). The constants are `LATEST_DECISION` and `SERVER_FEATURES` in
`core/capabilities.py`. Every existing key is unchanged. Identifiers are additive: never renamed or
removed while the behaviour exists.

**Maintenance.** A decision list that is hand-maintained drifts; this one is checked.
`tests/unit/test_capabilities_implemented.py` reads the `## D<n>` headings of DECISIONS.md and fails
until `LATEST_DECISION` agrees -- a regex over a file in the same repository, robust enough to be a
test. CONTRIBUTING.md's DECISIONS section says to bump it in the same commit and to add a named
feature when a change gives clients something to branch on; README's version note points clients at
the block. Named features cannot be checked mechanically and rely on that rule.

**Tests.** `tests/unit/test_capabilities_implemented.py`: the decision list equals the file's
headings; every named feature is a lowercase identifier pointing at an included decision; this
round's features are named; the route carries `implemented` with every pre-existing key intact.

### CR-5 -- `estimate_mb` is MiB, and `estimate_bytes` rides beside it (non-breaking)

**Finding.** `GET /api/models/{id}/plan` (and the MCP `plan_load` tool, and every load 507) returns
`estimate_mb` = `VramEstimate.breakdown_mb()`: each term divided by `MB`, which is `1024 * 1024` --
so **MiB**, as floats -- under the terms' own `*_bytes` key names (`"weights_bytes": 8192.0` is
8 GiB). Everything else in the API that ends in `_bytes` is bytes. `sfctl models plan` already
renders it as MiB.

**Decision.** Nothing about `estimate_mb` changes: clients (the GUI's fit check, `sfctl`) read it.
`estimate_bytes` -- the same breakdown in integer bytes, plus `total` -- is added beside it on both
branches of `/plan`, on the ordinary load 507 (`_vram_error`) and on the load-recommended 507;
`plan-recommended` reports bytes only. The unit is stated in `plan_preview`'s docstring, the route
docstring (the OpenAPI description), the MCP tool docstring and `docs/OPENCLAW.md`, and
`estimate_bytes` is a named feature in `/api/capabilities`.

**Tests.** `tests/unit/test_plan_route.py`: on a fit and a refusal the two breakdowns have the same
keys and every `estimate_mb` value is its `estimate_bytes` twin over 1024 * 1024; a load 507 carries
both.

### CR-6 -- `cache_ram_pool_oversubscribed` once per holder set (partial)

**Finding.** 700 WARNINGs from 08-30 to 09-12, `held_mib=pool_mib=32603, residents=1`. Intended:
D50 (not D38/D54, where the request looked) made `engine.cache_ram_mb: "auto"` a machine-wide pool
granted first-come, and says in so many words that "the first resident onto an empty pool still
takes all of it, so the second model on a busy box gets the floor" -- the cheap version, because
re-granting a live child means restarting it. The warning fired on every spawn while that held,
which on this rig is every load that is not the resident chat model (roughly the D63 figure of
~47 loads a day), so the one line worth reading was buried under its own repeats.

**Decision.** The allocation policy is unchanged. The warning is de-duplicated on its state: the
supervisor remembers the `(pool, {holder: MiB})` it last warned about; the same set again logs the
event at DEBUG with `repeat=True`, a different set (a second holder, a new grant, a different pool)
is a new WARNING, and a grant that fits the pool clears the memory so the next over-commit warns
again. The line gains `holders` (`model_id=MiB`), so the one WARNING says who holds the pool.
`docs/ENGINE-FEATURES.md` says so.

**Deferred: a per-resident share.** Judged of limited value today and not built. The second resident
on this rig is usually an embedding model or a short-lived tier-3 load, which gains little from a
host prompt cache; the case that would benefit is two long-lived chat-class models (parallel 1,
hybrid attention, where reuse rolls back only to the newest checkpoint), and a fair share there
means either restarting the first child to shrink its grant or reserving part of the pool up front
and starving the common single-resident case. Worth revisiting if two chat models become a normal
configuration; the `holders` field now makes that visible.

**Tests.** `tests/unit/test_supervisor_features.py`: one resident holding the pool and five spawns
give one WARNING naming the holder and four DEBUG repeats, with every grant still the floor; a new
holder set warns again, a recovered pool says nothing, and an over-commit after recovery warns again.
The existing floor/warning test is unchanged and green.

### CR-7 -- every child that ends on its own logs `model_exited`, exactly once

**Finding.** Four llama-server crash dumps in the window, the 09-08 07:00 one matching
`exit_code=3221226505` (`0xC0000409`, STATUS_STACK_BUFFER_OVERRUN), and two with no `model_exited`
line. `model_exited` was written in one place: the `_watch` loop, which only exists for a child that
became ready. Every path traced:

| How a child ends | Before | Now |
| --- | --- | --- |
| crashes while serving (watcher) | `model_exited` | unchanged, plus `pid`, `phase: running` |
| crashes while loading (`_await_ready` sees a return code) | only the load failure, raised to the caller | `model_exited`, `phase: startup` |
| torn down by `start()` for never becoming healthy, a port squatter, a cancelled load | nothing | `model_exited` with `cause` |
| a crash-relaunch that crashes while loading | logged on the next loop pass | logged at once, never twice |
| a crash-relaunch that hangs and is killed | logged as an ordinary exit | `phase: restart`, `cause` |
| the OS `wait()` task raises | the watcher died silently; a later crash was silence | watched by pid every `EXIT_POLL_S` (2 s); `exit_code_unavailable: true` |
| the watcher itself raises (a bug, a relaunch `_spawn` raising something other than `ModelLoadError`) | the task died with its exception unretrieved; state stuck | `model_watch_failed` with traceback; if the child is gone, `model_exited` with `cause` and state `failed`; a live child is left alone rather than orphaned into a second launch |
| deliberate `stop` / `kill` | `model_stopped` / `model_killed` | unchanged -- not an exit in this sense |
| the server process itself dies (hard kill, power) and the job object takes the children | nothing | still nothing: there is no process left to write the line, and D23's job object is the guarantee there |

**Decision.** One helper, `Supervisor._log_child_exit`, called by each path above; it remembers the
pid it logged (`_Instance.exit_logged_pid`), so the first path to notice an exit reports it and no
other can repeat it. The line carries `pid`, `phase` (`startup` / `running` / `restart`),
`restarts`, the exit code -- `describe_exit_code` adds `exit_code_hex` and a name
(`STATUS_STACK_BUFFER_OVERRUN`, `STATUS_ACCESS_VIOLATION`, ...) for a Windows NTSTATUS, `signal` for
a negative POSIX code, and `exit_code_unavailable: true` when the code is not known -- and `cause`
when this server ended it. The restart policy, the teardown and the states are otherwise unchanged.

**Left honest.** Which path the two silent crashes took cannot be proven from here; a crash while
loading (the child dies before `/health` answers, and the only trace was the refused load) is the
likeliest, and it is now logged. A crash dump can also come from a llama-server this supervisor did
not start -- the engine smoke test, `bench/`, the contract suite -- and those never had a
`model_exited` line to miss.

**Tests.** `tests/unit/test_supervisor_exit_logging.py`, with the fake llama-server as a real child:
a crash while serving (one line, its pid, code 9, `running`); death while loading (one line, code 3,
`startup`, no cause); a health-timeout teardown (one line with the cause); three crashes to the
restart limit (three lines, three pids); a hung relaunch (`running` then `restart` with its cause); a
failed OS wait (one line, `exit_code_unavailable`, `model_wait_failed`); a failing watcher (one line,
`supervision failed`, state `failed`); a deliberate stop (no line); `3221226505` named
`STATUS_STACK_BUFFER_OVERRUN`, `-15` named `SIGTERM`, `None` unavailable. `test_supervisor.py` is
unchanged and green.

### CR-8 -- two documentation nits, reviewed and rejected (no change)

`client_quota` is not a StudioForge code: it belonged to the image tenant's own API and is no longer
documented in this repository (it was once pinned by `test_docs.py`), not an inherited
StudioForge one. `tag_in_use` is an internal hook (`EngineManager.tag_in_use`, D49 item 7) that
guards an engine reinstall; it is not documented as an API error code anywhere. Neither page is
changed.

## D65 -- On demand is the default and a pin has nothing to do with it; a saved override that touches one leased card is a certain refusal

**Status.** Landed on 2026-09-13, one commit on `main`, `tests/unit` green, ruff and mypy clean.
The live server runs the pre-D65 code until it is restarted; the restart is the deploy step and
nothing migrates. The wire change is a status code moving earlier (a 507 before the stream instead
of an error frame inside a 200), never a new refusal: the planner already refused every one of
these loads.

**Incident, 2026-09-13 15:11-19:52.** The OpenClaw agent's chat model
(a 27B) carried a saved `device_override` of `[0, 1]`. At 15:02 the image tenant
leased CUDA 0 for ComfyUI and re-leased it on idle all afternoon. From then on every load of the
model met `forced & blocked` in `Planner.plan_load` and was refused `507 gpu_leased` -- about every
ten minutes from 15:11 to 19:41 (a periodic caller; the log does not record the route, and an
OpenClaw-side re-issue job that sends `devices: [0, 1]` fits the cadence), and at 19:45 five streaming
`/v1/chat/completions` turns in six seconds (`jit load failed mid-stream`). OpenClaw fell back to its
secondary provider for those turns, and its own post-mortem concluded that the model "was not
pinned, so there was no auto-load path". That conclusion was false: the same afternoon a sibling
model JIT-loaded from `/v1/chat/completions` at 19:25, and the 27B itself JIT-loaded at 19:51 once
the override was cleared. Nothing in StudioForge requires a pin for on-demand loading.

**Two defects on our side.**

1. `ModelManager.lease_check` -- the pre-SSE twin of the planner's lease refusal (D53) -- judged a
   `device_override` with the rule for a set the planner may choose among: refuse only when the
   override sits wholly inside the blocked set. An override is "all of these cards", and the planner
   refuses when it touches any blocked card. `[0, 1]` against a lease on `[0]` therefore passed the
   check, the stream committed its `200`, and the refusal arrived as a terminal error frame; a client
   branching on the status code saw an unexplained failure rather than a `507` with `Retry-After`.
2. The teaching surfaces never said the plain thing. INSTRUCTIONS' QUICK RECIPES listed
   "load a model" and "keep a model loaded forever -> pin_model" but no "use a model", and the one
   sentence about JIT loading sat under INFERENCE IS NOT HERE, twenty paragraphs below the pin
   section. The catalog's `settings_pinned` / `if_unpinned` (saved launch settings) reuse the word too.
   Nothing warned that a saved override turns a lease on one card into a refusal of every
   on-demand load.

**Decision.**

- `lease_check` refuses when a saved override intersects the blocked set, naming the leased
  cards, the override, and the remedy (clear it, or save `allowed_devices`). The no-override rule
  (every known card blocked) is unchanged, and so is "a model already serving is never refused".
  `GET /api/capabilities` names it `stream_lease_refusal_on_override`.
- INSTRUCTIONS gain two recipe lines ("use a model ON DEMAND", "would it load right now? ->
  plan_load") and an ON DEMAND IS THE DEFAULT section ahead of the pin section: unpinned models
  load themselves, reloads use saved settings, how to save them (`persist=true`, `sfctl models
  settings --set`), never a saved `device_override` on an on-demand model, check with `plan_load`,
  and what `settings_pinned` / `if_unpinned` actually mean. `pin_model`'s docstring and the
  companion proxy's fallback text say the same in one line each.
- `docs/OPENCLAW.md` gains *On-demand models: the default* (lifecycle, TTL resolution order, the
  recipe, the override trap, how a failed on-demand load looks to a client);
  `docs/OPENCLAW-RIG.md`'s short version gains the same paragraph, its `gpu_leased` row names the
  override as the usual cause of a refusal nobody asked for, and its restart paragraph no longer
  says leases are a clean slate (stale since D61). `docs/OPENCLAW-SETUP.md` gains a troubleshooting
  row for "falls back to the secondary provider whenever the model is not loaded".

**Not taken.** Letting an on-demand load ignore a saved override when a card is leased: an override
is the operator's explicit placement (D36), and silently placing the model elsewhere would break
that promise for the loads that rely on it. A warning when an override is saved on an unpinned
model was considered and deferred -- the refusal text and `plan_load` already name the cause, and
`allowed_devices` is the setting that should be saved instead. Renaming the catalog's
`settings_pinned` / `if_unpinned` would be a wire change; the INSTRUCTIONS line disambiguates it.

**Tests.** `tests/unit/test_leases.py`: an override of `[0, 1]` with a lease on `[0]` refuses with
`gpu_leased` naming the holder and CUDA `[0]`; an override of `[1, 2]` beside the same lease is
silent; the D53 cases are unchanged. `tests/unit/test_mcp.py` pins the recipe line, the section
heading, the override warning, `allowed_devices` and the `plan_load` recipe in INSTRUCTIONS.

## D66 -- A model the engine cannot load is refused before anything happens, from the build's own library

**Status.** Built on branch `lane/arch-preflight` (on `efd06bb`), `tests/unit` green, ruff and mypy
clean. Not merged or deployed; the orchestrator folds this record into `DECISIONS.md` and bumps
`LATEST_DECISION`. Nothing migrates: the verdict is read from the installed engine directories, so
builds installed before D66 need no reinstall.

**Incident, 2026-09-16 .. 09-22.** `InfinimindCreations/K2-Horizon-MoVA-36B-A4B-uncensored-GGUF`
(Q6_K, 30.8 GB, downloaded 09-18) has `general.architecture = 'k2-horizon'` and
`tokenizer.ggml.pre = 'k2-horizon'`. No llama.cpp release includes that architecture -- upstream
master (b11102) does not; only a fork branch does -- and the owner decided against downloading or
building a fork and against touching the engine. CrucibleForge asked for it three times (09-20
11:22, 09-20 14:00, 09-22 12:05), each time the same sequence: a GPU lease on CUDA [0, 1] for a
benchmark (a lease grant unloads the idle residents on its cards), `load-recommended` walking the
hardware modes, a plan (`estimate_mb=40473`), a composed launch (`--spec-type ngram-mod`, a
reasoning-format warning), a spawn, and 0.3 s later `llama_model_load: error loading model: unknown
model architecture: 'k2-horizon'`. The client got `502 model_load_failed` -- a code that reads as a
fault to report, not a fact to act on -- and nothing remembered the answer. The catalog went on
offering the model (`recommended.fits_now: true`, four placements), `/api/models` said only
`stopped` after each death (the supervisor drops a child that failed to start), and
`/api/capabilities` listed it as merely *unknown to the architecture list* because that list was a
b10425 snapshot. An earlier `longcat-flash-sparse` model (09-16, three spawns) died the same way.
No resident happened to be evicted for those six spawns -- the 5090 pair had just been vacated -- but
nothing prevented it: with the chat model resident on [0, 1], the benchmark lease would have unloaded
it for a load that could not succeed. (The `re-planned after eviction ... K2-Horizon` lines of 09-20
evening and 09-22 morning are the catalog's preview planners, not loads.)

**Decision.**

1. **The build's own library is the source of truth.** `llama.dll` (Linux `libllama.so`, possibly
   versioned; macOS `libllama.dylib`) beside the engine's `llama-server` holds llama.cpp's
   architecture table as one NUL-terminated ASCII literal per name. `core/engine.py` reads it once
   per (resolved path, mtime, size) -- warmed off the event loop at boot, re-read after a
   reinstall -- into an `ArchitectureTable`: every maximal run of identifier characters that ends at
   a NUL, kept as sorted reversed tails plus the exact runs instead of the bytes (b11037: ~3,600 runs,
   under 0.5 MiB, ~0.1 s to build, once). The server binary itself (a 9 KB stub on Windows),
   `llama-server-impl.dll` and `llama-common.dll` are never read as the table.
2. **The check is one-sided.** A name is known when `name + NUL` occurs anywhere in the library.
   *Absent* is certain -- llama.cpp resolves `general.architecture` against exactly these literals --
   and is the only answer that refuses. *Present* means "assume supported": a stray string that ends
   in the name, or a pre-tokenizer of the same name, is a false *yes* that costs the spawn it would
   have cost anyway (and the runtime memo below remembers it). A name found only as the **tail of a
   longer literal** still counts (`evidence: "suffix"`), because linkers tail-merge string literals:
   on the live, MSVC-built b11037 `llama.dll` the literal `qwen2` exists *only* as the end of
   `rwkv6qwen2` (`\0qwen2\0` occurs zero times). Requiring a clean preceding byte -- as an
   independent review suggested -- would have refused both qwen2 models in the library, and failed
   the `qwen2` canary so that the whole table read as unrecognised.
3. **Fail open, always.** No library, an unreadable one (an I/O error is not cached), an empty one,
   an architecture that is not architecture-shaped (`unknown`, uppercase, over 64 characters), a pin
   naming a build that is not installed, a supervisor stand-in without the accessor: each is
   `None` -- "cannot tell" -- and never refuses. A library that does not contain all three canaries
   (`llama`, `gemma`, `qwen2`) is not a table this reader understands and is `None` too.
4. **One typed refusal, before any side effect.** `UnsupportedArchitectureError`: `400
   unsupported_architecture`, `type: invalid_request_error`, `param: "model"`, `error.studioforge`
   `{model_id, architecture, engine_tag, source: "binary"|"runtime", first_failed_at, remedy,
   engine_tag_pinned}` (plus `rejected {kind, name}` for a runtime verdict and the active build's
   answer when the model pins a build). 400 like `context_exceeded` -- change the request, never
   retry it unchanged; not 502 (a fault), 503/507 (a wait) or 409 (retried by the OpenAI SDKs). It
   joins `WARNING_REJECTION_CODES`. The message is written for both an operator and an agent: *"'<id>'
   uses the model architecture 'k2-horizon', which llama.cpp build b11037 does not include, so it
   cannot be loaded. No StudioForge setting changes that; it needs a llama.cpp build that supports
   'k2-horizon'."* When a saved `engine_tag` pin is the cause and the active build includes the
   architecture, it says to clear the pin instead.
5. **Every side-effecting entry calls one helper first** (`ModelManager._refuse_unsupported`), for
   the build that would serve the model -- its `settings.engine_tag` pin, else the active engine,
   resolved through the same `resolve_binary` a spawn uses: `load` (before the hold, the tier memo
   and the lock; a ready resident handed back untouched is exempt, a forced reload is not and keeps
   the running child serving), `ensure_loaded` (before `_refuse_if_held`), `_recommended_prep`
   (`load_recommended` and the `plan_recommended` dry run refuse identically), `lease_check` (the
   pre-SSE refusal), `acquire_lease` (per `model_ids`, before the conflict scan and any eviction),
   `_load_locked` (before `_loading` and the priority hold) and `_load_gated` (a backstop behind the
   gate, before the lease profile and the planner). `plan_preview` (and MCP `plan_load`) renders the
   same refusal as `fits: false`, `reason_code: "unsupported_architecture"`. Streaming chat checks
   before the `200`; the benchmark routes and both benchmark runners check before their first lease.
6. **The background passes skip, and say so once.** The D41 pin reconciler, the D42 rebalancer and
   the boot autoload skip such a model with one WARNING per (model, build, name) -- the reconciler's
   60-900 s backoff would otherwise have spawned a doomed child for a pinned model all day.
7. **A runtime memo for what the library cannot answer.** When a child dies at startup with
   `unknown model architecture: '<x>'` or `unknown pre-tokenizer type: '<x>'` in its log tail -- only
   those two markers, never `CONFIG_ERROR_MARKERS`' "does not exist" / "no such file" -- the failure
   becomes the typed 400 (`source: "runtime"`, the stderr tail attached) and is remembered against
   (model path, mtime, resolved build tag) -- when the rejection is the model's own: a different
   architecture name, or a pre-tokenizer while a draft model rode along, may be the draft's, so that
   request is refused but nothing is remembered (detaching a draft changes no file). Later loads of a
   remembered file on that build are refused before they hold, plan, lease, evict or spawn. It
   lapses when the file changes, when the build's library
   is reinstalled (its signature moves) or when the library is rescanned, and is cleared on an engine
   install or activation (`EngineManager.on_engine_change`, wired in `build_state`) or a restart. A
   pre-tokenizer probe of the library was considered and rejected on live data: six library models
   declare `tokenizer.ggml.pre = 'default'`, which llama.cpp accepts, yet `default\0` occurs nowhere
   in any installed build's `llama.dll` (a short constant compare is compiled inline), so the probe
   would have refused six working models.
8. **The explicit tier is remembered only after a load succeeds** (review item 19). `load()` used to
   write `_model_priority` before the lock, so a load the planner, the hold or the engine then
   refused still re-tiered the model. Decay on unload remains the owner's policy call.
9. **Every surface says the same thing.** `arch_supported: true | false | null` (+ `arch_note` when
   false) on `GET /api/models`, the `/v1/models` `studioforge` block, catalog rows (`list_models`,
   `model_options`) and MCP `model_info`; for a certain no also `engine_supported: false` and
   `unsupported_reason`. A catalog row that cannot load is not planned: `fits_now: false` with
   `fits_now_basis`, no options, no placements, `recommended: null` -- the compact view drops a
   `true` so loadable rows cost nothing. `last_load_failure {at, code, message, engine_tag}` shows the
   last launch that died until one succeeds (the message's first line, absolute paths reduced to
   basenames per D55 -- the listing is open). `ModelManager.unsupported_reason(record)` is the Chat
   tab's short answer. The GUI Models tab shows an "Unsupported arch" badge (theme `negative`) with
   the reason, and Load explains instead of loading; the settings dialog and its fit verdict say so.
   `/api/capabilities` judges each model from its build's library (`library.unsupported_by_engine`
   rows with `source: "binary"`, `architecture_verdict_source`), and when the report's build's
   library is readable its engine block says `capability_source: "binary"`,
   `capability_describes_engine: true`, `architecture_library: "llama.dll"`, with the architecture
   list reduced to the names that build contains; the bundled snapshot now supplies only that list's
   candidates and the ftype/ggml-type names (`docs/RELEASING.md` amended).

**Not taken.** A fork build or any engine change (the owner's decision). Requiring a non-identifier
byte before the name for a refusal (item 2: tail merging refuses working models, `qwen2` on the live
build). Probing pre-tokenizers from the library (item 7). Reading the server binary when no library
exists. Persisting the memo across restarts: the library probe answers again at the next load, and a
memo that outlived its cause would be a new way to refuse a working model. Refusing a lease that
names no model. A new MCP tool (the count is pinned). A capability feature key: adding one to
`SERVER_FEATURES` needs `LATEST_DECISION = 66`, which is the fold's job -- suggested key
`unsupported_architecture_code` (and `arch_supported_field` if a second is wanted).

**Consequences.** Wire changes, all additive except one: a load that used to die as `502
model_load_failed` for these two markers is now `400 unsupported_architecture` -- earlier, and
usually without any spawn at all. New fields as listed; catalog rows for unloadable models lose
their options, placements and `recommended`; `/api/capabilities` reports `capability_source:
"binary"` on a rig whose library is readable, and its architecture list shrinks to names the build
contains. The `list_models` payload budget in `tests/unit/test_mcp.py` is re-anchored by the one
`catalog_hint` sentence (~150 characters, fixed per call). One-sidedness means a model the library
cannot judge still costs one spawn before the memo refuses it; a false *yes* costs exactly what every
load cost before D66.

**Live check (read-only).** The committed table against the live `b11037` `llama.dll`, for all 34
records in the library: 33 supported -- 31 with exact evidence, 2 with suffix evidence (the two
`qwen2` models, per item 2) -- and exactly one refused: K2-Horizon, `'k2-horizon'`. The same result on
all eight installed builds, b10425 through b11037. The independently reviewed exotic names are all found
exactly (`qwen35`, `qwen35moe`, `gemma4`, `kimi-linear`, `laguna`, `muse-glimmer`, `hy_v3`,
`deepseek4`, `nemotron_h_moe`); `k2-horizon` and `longcat-flash-sparse` are absent.

**Tests.** `tests/unit/test_arch_probe.py` (42): the table (absent/exact/suffix, the live build's
`qwen2`-inside-`rwkv6qwen2` bytes, a longer literal does not make its prefix known,
non-architecture names, canaries), the library search per platform
name and `lib/`, the per-signature cache and its re-read, an I/O error not cached, the engine manager
and supervisor answers, `on_engine_change`, the two startup markers and the failures that are not
them, the memo's keying and lapses, path redaction, the verdict's words, remedy, details and 400
shape. `tests/unit/test_arch_preflight.py` (35): every entry above refuses before any hold, plan,
lease, eviction or spawn (a lease for K2 evicts nobody; the same lease for a loadable model does); a
ready resident is handed back but not force-reloaded; "cannot tell" loads; a pinned build names the
fix; the tier memo only after success; the reconciler, rebalancer and autoload skip with one
WARNING; the runtime memo and its lapses; a rejection that may be a draft's and a missing file are
not memoised; the listed failure carries no absolute path; the Models tab rendered for real shows
the badge and the Load refusal; through the real app with a fake engine
on disk, streaming and plain chat, completions, load, load-recommended, plan-recommended, leases and
both benchmark routes are 400s (streaming before any SSE byte), logged at WARNING, and `/api/models`,
`/v1/models`, the catalog, `/api/capabilities`, MCP `model_info` / `plan_load` / `load_model` carry
the verdict. `tests/unit/test_docs.py` and `tests/unit/test_mcp.py` pin the new code in the rig
page's failure table and in INSTRUCTIONS; `tests/unit/test_rejection_log_levels.py` expects it in
`WARNING_REJECTION_CODES`.

## D67 -- The quant picker says which files keep their MTP heads, from each file's own header

**Status.** Built on `lane/downloads-mtp` (four commits on top of `efd06bb`), `tests/unit` green,
ruff and mypy clean. Additive on every wire surface: three new fields per quant entry, one per
repo, one column in `sfctl models repo`. Nothing existing changes shape or meaning. Not yet seen
live; the live check is the merge's job.

**Context.** HuggingFace's "hardware compatibility" panel groups a GGUF repo's files by bit-width
and badges each one that keeps its multi-token-prediction heads -- and the same quant label can
appear twice, `Q4_K_M 18.5 GB MTP` beside `Q4_K_M 18 GB`, with the badge the only thing telling
them apart. That badge matters here: a GGUF with `<arch>.nextn_predict_layers >= 1` is launched
with `--spec-type draft-mtp` (ENGINE-FEATURES.md), a measured +34% single-stream on a 27B at no
extra VRAM, and the supervisor already does that for anything in the library. The Download tab
could not show it. It reads one header per repo -- the smallest quant, for the context matrix --
and that header cannot speak for its siblings when a publisher ships the same quant with and
without the heads. HF's API exposes nothing per file (`?expand[]=gguf` is repo-level architecture,
context length and chat template; `/tree` is sizes and scan status), so the answer has to come
from each file's header, and a full header is 2-15 MB of tokenizer strings that cannot be seeked
over. Twenty-two of those per opened repo was the reason it had not been done.

The name is not evidence either way. LIMITATIONS.md already records a `...-MTP-GGUF` repo whose
files carry no such key; and unsloth's `Qwen3.8-27B-GGUF` quants carry `nextn_predict_layers=1`
under names that never say MTP, while the `llmfan46/...-Native-MTP-Preserved-NVFP4-GGUF` repo
says it in the repo name and in no file name. (Both checked live, read-only, 2026-09-22.)

**Decision.**

- **A per-file probe that stops at the tokenizer.** `gguf._read_stream` takes a
  `stop_before(key, kv_so_far)` predicate and `GgufFile` gains `kv_complete`. Every `<arch>.*`
  key precedes the first `tokenizer.*` key in what llama.cpp's converters and `llama-quantize`
  write -- `general.architecture` is key 0, the `<arch>.*` block follows the `general.*` block,
  the keys `llama-quantize` and `llama-gguf-split` append at the *end* are `general.file_type` and
  `split.*`, not architecture keys -- and on the live 27B the `nextn_predict_layers` key sits
  inside the first 1.5 KB with a 248k-entry token array right after it. So `hf_meta.remote_mtp`
  is one 256 KiB range request per file (8 MiB hard cap), cached in memory and on disk for a day
  under its own `kind: "mtp"` entry, and free when the full header is already cached (the
  context-fit read of the smallest quant) or the exact file is registered locally
  (`registry_file_meta`, stricter than the geometry's `registry_sibling_meta` because MTP is per
  file). `mtp_from_kv` refuses to guess when the walk stopped before the architecture block (a
  writer that put the tokenizer first): that is *unknown*, not *no heads*, and is not cached.
- **Bounded, per-quant, progressive.** `repo_mtp_status` walks a repo at most four probes at a
  time (`MTP_PROBE_CONCURRENCY`), degrades each quant on its own (an unreadable header falls back
  to the name hint with the reason kept in `detail`; a probe that raises is *unknown* for that row
  and nothing else), and calls `on_result` as each answer lands so the GUI paints rows one by one.
- **The data model.** `MtpStatus(mtp: true|false|null, source: "header"|"name"|null, layers,
  detail)`. Only `"header"` is a verdict. `"name"` is `hf_search.looks_like_mtp_name`, token-based
  like `looks_like_auxiliary_gguf`, applied by one rule in `GgufRepoInfo.logical_models`: when any
  loadable file in the repo names MTP, only those files are hinted (the unmarked siblings are the
  stripped variants); otherwise the repo name speaks for all. `MTP/` draft modules are auxiliary
  and never a hint. `LogicalDownload.mtp_hint` and `GgufRepoInfo.mtp_hint` carry it.
- **Wire.** Every quant entry on `GET /api/hf/repo/{id}` and `GET /api/hf/search` carries `mtp`,
  `mtp_source`, `mtp_layers`; the repo payload carries `mtp_likely`. `with_context` (always on for
  `/hf/repo`, opt-in and capped for search) is what triggers the probes, run *after* the geometry
  read so the smallest quant's probe is a cache hit; without it the fields carry the name hint.
  MCP `repo_details` keeps `mtp`/`mtp_source` and `mtp_layers` when there is a count, and its
  description tells an agent to prefer a header-confirmed MTP quant over the same quant without
  it; `search_models` rows gain `mtp_likely` and still read no header. `sfctl models repo` gains
  an `MTP` column (`yes (1)` / `no` / `likely` / `-`).
- **The picker.** Quants sit on bit-width shelves (`2-bit` ... `16-bit`, `other` last; nominal
  bits from the label's leading precision token, `quant_bits`), smallest file first inside a
  shelf, under a quiet divider with the count, below a `Rig: 2× RTX 5090 (32 GiB) + 2× RTX 3090
  (24 GiB)` line. Each row keeps everything it had -- size, weights-only verdict, the planner's
  context line and fit badge, the disk warning, Download -- and adds an MTP badge: `likely MTP`
  (outline, `info`) from the name at first paint, then `MTP` (filled), `no MTP heads` (grey; the
  name promised, the header did not deliver) or nothing as each probe lands, painted concurrently
  with the context read and never blocking. Colours are theme tokens through the existing badge
  rules; no hard-coded colour. A label that appears twice in a repo shows its file name inline
  (the llmfan46 repo's two files both parse to `NVFP4`), every label's hover lists the files that
  would be downloaded, and a subfolder file (unsloth's `BF16/...`) gets a disabled Download with
  the reason instead of a click that `safe_filename` refuses. The dialog body scrolls.
- **Search.** Rows get the same chip from the name, or filled from a registered quant of the repo
  whose header carries the heads (a dictionary walk, no network). An `MTP only` checkbox fetches a
  wider single page (60, one request either way) and filters it locally, saying how many of the
  fetched rows it kept -- HF cannot search on this and a silent "3 results" would read as "only
  three exist".

**Not taken.** Reading every file's header on the search page (twenty rows is twenty requests per
keystroke; `mtp_likely` and the registry are what a row can afford). Deriving MTP from the
architecture name at search time (`qwen35` *can* carry the heads; a stripped quant is the same
architecture). Flattening subfolder files to their basename at download time (`safe_filename`'s
collision argument stands; the row now says why instead). Building the context-fit geometry from
the same partial read: the full read also captures `n_vocab`, the chat template and the file
type, and its cache must stay consistent with the local parser. A header-order assumption
elevated to a hard rule: the probe reports *unknown* rather than *false* when it cannot prove the
key absent.

**Tests.** `tests/unit/test_download_mtp.py` (63): the name rule (token not substring; repo name
vs file names; draft modules; the owner handle ignored); the early-stop walk (`kv_complete`,
nothing past the stop, the full parser unchanged); `mtp_from_kv` settling and refusing;
`remote_mtp` confirming from one 64 KiB chunk of a 550 KB header, denying a named-MTP file,
inconclusive on tokenizer-first, memory and disk caches, free after a full read, gated and
truncated errors, the token in a header not the URL; the registry shortcut on the exact file;
shard 1 probed; the name fallback with its reason; concurrency `<= 2` under a cap of 2 with a
raising probe and a raising callback; `GET /api/hf/repo` settling a mixed repo per file with the
smallest quant fetched once; the search route carrying only the hint and reading nothing; the 403
fallback; MCP compact and search-row fields; `quant_bits`/shelves/note/tooltip/rig line; every
badge state; the GUI pass painting three rows three ways from real headers; a real NiceGUI render
of shelves, badges, the duplicate-label file name and the disabled subfolder button; the search
filter present; the search chip filled only for a registered quant with heads.
`tests/unit/test_mcp.py`'s search-row key set gains `mtp_likely`; `tests/unit/test_gui.py`'s fake
option carries the new attributes.

## D68 -- The Chat tab is an ops bench: "(Loaded model)" by default, and every reply carries its numbers

**Context.** On this rig the Chat tab is used operationally, not conversationally:
open it, check that the loaded model answers, and see how fast it is. Or pick a model
that was just downloaded, load it and test it. The old tab was built for chatting. It
had a "Use the loaded model" switch that was off by default, a picker that defaulted
to the first model in the library, a single live tok/s label (one streamed chunk
counted as one token, measured from the click, so the load and prefill were folded
into the "rate"), and no way to see how the target was launched. The switch followed
the most recently *used* model, so another client's traffic could move it.

**Decision.**

1. **The picker's first entry is "(Loaded model)", and it is the default.** It is not a
   model id. It is re-resolved on every poll and every send (`state.chat_pick`):
   - the most recently **loaded** ready chat model (`InstanceInfo.started_at` is stamped
     when a child becomes ready). Loaded, not used, so traffic from other clients
     cannot move it;
   - with nothing ready, a chat model that is loading right now (Send waits for it);
   - with nothing loaded at all, the **newest download** (the catalog's
     `downloaded_at` rule, `mtime or added_at`). Virtual models are skipped, and so are
     models the server says it cannot load (the D66 hook `manager.unsupported_reason`,
     used only when present), so Send or Load is a one-click "does the model I just
     downloaded work?".

   The entry's label always says what it resolves to ("(Loaded model) — <id>",
   "… (loading…)", "… — nothing loaded · newest: <id>"). The rest of the list is loaded
   models first, then loading ones, then the library newest download first. Each entry
   is marked "· loaded", "· loading", "· failed" or "· cannot load". An explicit pick is
   honoured while the model exists. A pick that has left the library falls back to the
   "(Loaded model)" rules.

2. **A target card** above the conversation shows the target's state badge
   (Loaded / Loading… / Not loaded / Failed) and why it is the target.
   - Loaded: GPUs with card names, context × slots, KV types, speculative mode (MTP
     heads / draft model / n-gram), engine build, when and by whom it was loaded, tier,
     idle-unload TTL, request count, last decode rate.
   - Not loaded: size (+ vision projector), quant, arch, parameters, trained context,
     when it was downloaded.
   - Always: features (vision, thinking, tools, MTP heads).

   **Load** (not loaded) and **Unload** (loaded) buttons sit beside the picker. Load is
   `ensure_loaded(model_id, priority=1)`, the same call Send makes. Unload mirrors the
   Dashboard (D55 lease rules, single-flight per model).

3. **Every reply carries its numbers** (`state.chat_run_metrics`, `chat_metric_tiles`,
   `chat_metric_footer`):
   - **Load**: wall time from Send until ready, only when the send had to load.
   - **TTFT**: from the request reaching the child until the first streamed token
     (thinking counts). Excludes the load; includes prefill.
   - **Prefill** and **Decode**: from llama-server's own `timings` block (`prompt_n`,
     `prompt_ms`, `prompt_per_second`, `cache_n`, `predicted_*`, `draft_n`,
     `draft_n_accepted`). The block arrives on the final stream chunk when the request
     sets `stream_options.include_usage`, which the tab now always does. This was
     measured on b11037: the final chunk carries `usage` and `timings` with empty
     `choices`. A fully cached prompt shows "cached", not a meaningless rate.
   - **Overall**: completion tokens over the whole request (prefill included, load
     excluded), plus "incl. load" after a cold start.
   - **Total**: click to last token.
   - Footer: tokens in and out, speculative acceptance, and how the reply ended
     ("hit max_tokens", "stopped by you").

   If the engine's timings never arrive (Stop, older build), decode is estimated from
   the stream and labelled "estimated".

4. **Quick tests**: Hello (smoke/TTFT), Count to 100 (decode), Long answer (sustained
   decode), Prefill ~4k (a deterministic ~4,000-token prompt; run it twice to see the
   prompt cache). Plus a **Stop** button, thinking folded into a "Thinking" expansion
   (inline `<think>` or `reasoning_content`), a "Send the conversation so far" switch
   (off = each prompt measured on its own), max_tokens default 2048 (thinking models
   ran out of room at 512), request settings folded away.

5. Fixed in passing: the stream went to `supervisor.base_url(record.id)`, which is wrong
   for a virtual model (its child belongs to the base). It now uses `instance.model_id`
   for the port and for request accounting. A failed turn is dropped from the history,
   so the next message does not carry an unanswered one.

**Consequences.** The tab still talks to the model's own llama-server after
`manager.ensure_loaded`, so a good result is still evidence that a client will work. It
bypasses the gateway's `/v1` layer (virtual presets, `status.clients` attribution), as it
always did. `ChatTarget`/`chat_target` and the switch are gone (their only user was this
tab). The metrics are per reply and not persisted. The Benchmark tab stays the place for
repeatable numbers.

**Tests.** `tests/unit/test_gui_chat.py` (46): resolution rules (most recently loaded
beats most recently used; newest download; skips virtual and unloadable; loading;
embedding never a target; explicit pick; vanished pick; virtual follows its base;
failed), picker order and labels, card facts for loaded and not-loaded models, GPU
summary, metrics from the measured b11037 timings, cold start, client fallback, fully
cached prompt, speculative acceptance and Stop in the footer, junk timings, formatting,
the thinking split, quick-test prompts, the SSE parser, `include_usage` in the payload,
the optional unloadable hook, and a rendered page naming the loaded model. The static
guards in `test_gui.py` (explicit-zero samplers, chat tier 1) still pass unchanged.

### D68, amended 2026-09-29: blank samplers, the model's own recommendation, and the context window

**Context.** The Chat tab always sent `temperature 0.7, top_p 0.95`. A request field
beats everything below it, and 21 of the 36 GGUF files in the library carry the publisher's own
samplers in `general.sampling.*` (Qwen3.x: temp 1.0, top_k 20; Qwen3.5-122B: temp 0.6;
Gemma 4: top_k 64), which llama-server applies to a request that omits the field. So
the tab tested every model at a temperature nobody recommended. The redesigned tab also
invites long conversations, and a conversation that outgrows the slot came back as a raw
`HTTP 400` JSON body.

**Decision.**

1. A blank sampler is not sent. Precedence for an omitted field, lowest first:
   llama.cpp's default, the GGUF's `general.sampling.*`, the model's saved launch flag
   (`--temp` ...), and (gateway only) a persona preset. `recommended_sampling(record,
   base)` layers the same way and is shown as each blank field's placeholder. The GGUF
   values are read at scan time into `meta.extra["sampling"]`
   (`gguf.sampling_defaults`; `META_FORMAT_VERSION` 4 -> 5, so every model re-reads its
   header once on the next scan).
2. The tab offers `temperature, top_p, top_k, min_p, repeat_penalty, max_tokens` (starts
   at 4096; blank or 0 = no cap), `seed` and `stop` (`CHAT_SAMPLER_FIELDS`,
   `build_sampler_payload`), plus a Thinking switch sent as
   `chat_template_kwargs.enable_thinking`, offered only when the chat template reads it.
3. The context one conversation may hold is the instance's per-slot context (the whole
   pool under `--kv-unified`), `chat_context_limit(instance)`. Each reply can show
   `chat_context_usage(metrics, limit)`. The engine's refusal is recognised exactly as the
   gateway's D53 mapping recognises it and rendered as advice
   (`context_overflow`, `chat_error_text`): the conversation's size, the window, and
   "Clear, delete older messages, or reload with a larger context".

**Consequences.** A persona's preset is still not applied by the tab unless it calls
`VirtualPreset.apply_to_payload`, since the tab bypasses the gateway. Nothing about the
load path changes: a GUI chat still loads through `ensure_loaded(priority=1)` at the
planner's largest-fitting context (`models.target_ctx`, clamped to the trained window).

**Tests.** `tests/unit/test_gui_chat_request.py`, and the `general.sampling` cases in
`tests/unit/test_gguf.py`.

## D69 -- Ops hygiene from the 2026-09-22 review: log lines that say what happened, log files that stop growing, a restart that does not wait for nothing

**Status.** Pending, lane `lane/ops-hygiene` (based on `b73de7e`). One commit per item, numbered as
in the 2026-09-22 review's prioritized list. The suites each item touches were green at its commit,
and the full `tests/unit` was run once at the end. ruff, `ruff format --check` and mypy (the gated
packages) are clean.

**Context.** The 2026-09-22 review read the live logs from 2026-09-13 on. Most of the warning volume
was not a fault. It was the same per-state fact repeated on every load, preview planners logging at
INFO as if they were loads, a miss the D51 safety band already absorbs, and exception text that
came out empty. The real faults it found were NiceGUI tracebacks, a 30 s restart drain with nothing
in flight, and three log files with no rotation. The sections below give the evidence, the change
and the tests for each item.

### §7 — Upstream failures name their exception

**Evidence.** `str()` of several httpx exceptions is empty. `openai_routes._stream_upstream` logged
`stream failed error=` six times on 2026-09-20 20:48:17, the only record of six cut streams.
`_forward` raised `llama-server for '…' failed: . Recent llama-server output: …`, four ERROR lines
on 09-16/17.

**Change.** `openai_routes._exc_text(exc)` returns `ClassName: message`, or the class name alone when
the message is empty. It is the shape `supervisor._watch` has used since D60. Both sites use it: the
`stream failed` warning, the mid-stream SSE error frame and the non-streamed `UpstreamError`.
`_consume_load_exception` was left alone: its exceptions are StudioForge errors with messages.

**Tests.** `tests/unit/test_upstream_error_text.py`: the helper, a stream cut by `ReadError('')`
(warning field, frame text, `[DONE]` still sent, request slot released), and a non-streamed
`RemoteProtocolError('')`.

### §8 — Preview planners log at DEBUG

**Evidence.** `_log_plan` and the terminal refusal honour `Planner._log_plans`, but two lines did not.
`re-planned after eviction` was logged at INFO from every catalog, placements and fit preview.
On 2026-09-20 that was 560 of 1585 log lines (154 of 670 on 09-22), each one naming an eviction of
the embedding or judge model "for" K2 that never happened. The review's first reading took them for
real K2 evictions. `load rejected: device leased to another holder` had the same gap: a preview
planning a model whose saved `device_override` names a leased card logged it at INFO. Almost all of
its 340 live lines came from real refused loads (332 sit beside a request refusal); those still log
at INFO, and only the preview copies go.

**Change.** Both now use `log.info if self._log_plans else log.debug`, the same rule as `load
planned`. A real load (`log_plans=True`) logs exactly as before. The server-chosen candidate case of
the lease line stays at DEBUG, as it was.

**Tests.** `tests/unit/test_preview_planner_logging.py`: both lines at DEBUG with `log_plans=False` and
at INFO with `log_plans=True` (both fail against the old code).

### §14 — `auto` is sized as f16, silently; an unknown KV type warns once

**Evidence.** 54 `unknown kv cache type, assuming f16` warnings since 09-13, all with
`kv_cache_type=auto`, in bursts of 3-5 within 20 ms. `models.default_kv_cache_type: auto` is a
request for the quality ladder, which `Planner._kv_options` fans out. The download-fit preview
(`downloader.py`, the "does this remote file fit" sizing) passes the config default straight into
`kv_alloc_bytes`, and so into `kv_bytes_per_element`.

**Change.** `kv_bytes_per_element("auto")` returns the f16 width without logging. f16 is the
ladder's first and most expensive rung, so the answer can only err toward refusing. A genuinely
unknown type still gets f16 and a WARNING, once per type per process; repeats go to DEBUG. The
once-per-process rule is a small shared helper, `studioforge.logging.first_time(*key)`: a bounded
process-wide set (4,096 keys, then it starts over) with `reset_first_time()` for tests. §16 uses it
too.

**Tests.** `tests/unit/test_kv_type_auto.py`: `auto` equals f16 with no log line, both directly and
through `kv_alloc_bytes`. An unknown type warns once and then logs at DEBUG, and a second unknown type
warns on its own. `first_time` returns True once per key and resets at its cap.

### §16 — Per-state facts are said once

**Evidence.** Between 09-13 and 09-22, `registry.alias_collision` logged 92 times: three lines per
rescan for the same Dark-Scarlett IQ4_XS/Q5_K_M pair, one per shared short alias.
`thinking model loads with no reasoning_format` logged 136 times, once per load of every thinking
model, although it describes a per-model setting.

**Change.** `Registry._rebuild_aliases` collects the collisions per `(kept, dropped)` pair and logs one
WARNING per pair, with `aliases=[...]` (sorted) in place of the old single `alias=` field. It warns
only when that `(kept, dropped, aliases)` state is new to the process. A rescan that finds the same
collision logs it at DEBUG, and a collision that goes away and comes back is warned again. The
thinking-format warning in the manager's load path is a WARNING the first time per model per process
(`first_time("reasoning_format", model_id)`, §14) and DEBUG after. The manager edit is the call site
and the import only.

**Tests.** `tests/unit/test_registry.py::test_an_alias_collision_is_warned_once_per_state` (one line
per pair, DEBUG on rescans, re-warned after the collision comes back) and the existing collision test
reading `aliases`. `tests/unit/test_thinking_format_nag.py` covers three loads of one model, then a
second model: WARNING for each model once, DEBUG for the repeats, nothing for a model with a
`reasoning_format`. Both fail against the old code.

### §6 — The D63 dead zone: an over-estimate D51 cannot correct is not warned about

**Evidence.** `observed_correction` returns `None` when the factor is within 0.005 of 1, and the
factor is `ratio × OBS_SAFETY` (1.10). So for every over-estimate between 8.6 % and 9.5 % (ratio
0.9045 to 0.9136) D51 makes no correction. The plan stays on the formula, `observe` treats it as
uncorrected and applies the 5 % bar, and the load is warned. Every repeat does the same. The registry
has two Hy-MT2 rows 13 s apart, same configuration, both ratio 0.911 and both `corrected=False`.
There were 52 `vram prediction error exceeds the bar` warnings since 09-13: 28 were Hy-MT2 at −8.9 %,
and the rest were Precog-123B −9.2 %, Dark-Scarlett Q5_K_M −9.1 %, Orion-26B −9.4 %, Qwen3-VL-Emb-8B
−9.9 % and Hy-MT2 −9.1/−11.4 %.

**Choice.** The bar is asymmetric, not "skip the warning when D51 would make no correction". An
over-estimate costs headroom, never an OOM. Up to `1 − 1/OBS_SAFETY` (9.1 %) of headroom is what D51
reserves on purpose on every corrected plan, so a formula that far over already sits where a measured
plan would put the load. It is not a defect worth a WARNING, on the first load or on any later one.
Skipping only the uncorrectable band would still warn at −7 % on first loads and then correct the
plan *upward*. An under-estimate is the OOM direction and keeps the 5 % bar, so it stays loud.

**Change.** `PREDICTION_OVER_ESTIMATE_WARN_PCT = 10.0` sits beside `PREDICTION_ERROR_WARN_PCT = 5.0`
in `core/planner.py`, and the literal `0.005` became `OBS_NOOP_TOLERANCE`. `observe()` holds a
negative error (the child holds less than the formula said) to the 10 % bar and a positive one to
5 %. The warning's `bar_pct` and `last_observation()`'s `bar_pct` name the bar that applied, and
`last_observation()` also carries `over_bar_pct` (an additive field; `model_info.vram_prediction` passes
it through). The corrected-plan warning ("measured footprint exceeds the corrected estimate") is
unchanged: it is the under-estimate direction. Nothing about the correction itself changed.

**Tests.** `tests/unit/test_planner_prediction_error.py`:
- the over-estimate bar is pinned at or past the far edge of the uncorrectable band, computed from
  `OBS_SAFETY` and `OBS_NOOP_TOLERANCE` and walked ratio by ratio;
- the four live ratios (0.911, 0.908, 0.906, 0.901) are not warnings;
- a −20 % miss still is, with `bar_pct` 10;
- the old "7 % off either way warns" case is now split: +7 % warns at bar 5, −7 % does not.

### §11 — Unknown KV geometry is never planned as a free cache

**Evidence.** `kv_layers()` returns `[]` when a GGUF lacks a head dimension or every head count.
`kv_alloc_bytes` then returned 0, `Planner.estimate()` added the 0, and `size_slots` answered one slot
`"unknown"`. The model was planned from its weights alone and "fit" wherever they did. No library
model hits this today. A new architecture, or a conversion that dropped keys, would.

**Change** (`core/planner.py`).
- `fallback_kv_layers(meta)` covers the partial case, where a layer count and a width are known but
  `kv_layers` cannot answer. It charges every layer as full multi-head attention with no GQA: K and V
  each `max(n_embd, heads × head_dim)` wide. `kv_alloc_bytes` prices that at `FALLBACK_KV_CACHE_TYPE`
  (`f16`) whatever type was asked for, because a guessed geometry does not earn a quantized discount.
  `effective_kv_bytes_per_token`, the slot sizer and `max_ctx_for_budget_geometry` all fold over the
  same number.
- `kv_geometry_unknown(meta)` covers the case where nothing is known: no layer count, or no width at
  all. `Planner._plan_load` then returns `kv_geometry_rejection(record)` before any rung is tried.
  That refusal is a `LoadRejected` whose reason starts with `KV geometry unknown:` and names the
  missing GGUF keys. It carries the weights as its estimate and gives one suggestion: re-download or
  re-convert, then rescan. `fits_on` returns `None` for the same models, so the pre-download context
  matrix and the catalog agree with the load. A record with no metadata at all (`meta is None`) takes
  the same refusal. `load_recommended` already refused those.
- The refusal keeps the class code: `reason_code` is unset, so the wire code is `insufficient_vram`
  (a 507, WARNING in the log, "do not retry unchanged"). A dedicated code would be a new public
  contract row in OPENCLAW.md, which the D66 lane is editing, for a case no library model reaches.
  The reason text is what names it. The KV sizing rule for every model `kv_layers` *can* describe is
  unchanged.

**Tests.** `tests/unit/test_kv_geometry_fallback.py`:
- the fallback's arithmetic, and f16 even when q4_0 is asked;
- a known geometry never takes the fallback;
- a fallback model plans with a non-zero KV term, and `fits_on` agrees;
- a nothing-known model is refused naming `block_count`, `embedding_length` and
  `attention.key_length`, with no `0.00 GiB` in the message and `fits_on` returning `None`;
- a metadata-less record is refused the same way. The existing
  `test_rejection_without_metadata_still_reports_a_size` still passes.

### §13 — The parser keeps laguna's window and the MLA keys (capture only)

**Evidence.** laguna (`Laguna-S-2.1`) declares `attention.sliding_window = 512` with no
`sliding_window_pattern`. It also has a per-layer `attention.head_count` array and
`leading_dense_block_count = 1`. The parser required the pattern before it kept the window, collapsed
the head array to its maximum, and dropped the rest. MLA models (DeepSeek2/3, Kimi, GLM-DSA) declare
`attention.kv_lora_rank` and related keys, and none of them was kept. None of this data would be
there when someone checks the sizing rule against upstream.

**Change** (`core/gguf.py`, inside `meta_from_gguf` and the version constant only). `GgufMeta.extra`
gains these keys:
- `sliding_window`, whenever the key exists, pattern or not;
- `head_count_values`, `head_count_len` and, when the array arrived truncated, `head_count_truncated`,
  for a per-layer `attention.head_count`;
- `leading_dense_block_count`;
- `kv_lora_rank`, `q_lora_rank`, `key_length_mla`, `value_length_mla`, and `rope_dimension_count`
  when `kv_lora_rank` is present.

Nothing reads them. The planner's iSWA keys (`swa_window`, `swa_pattern`) still require the pattern,
so every KV number is unchanged, byte for byte: the tests compare each shape's allocation with and
without the new keys. Upstream's semantics for laguna are unverified, so this change does not alter
the sizing rule.

`META_FORMAT_VERSION` 2 → 3, so every registered model re-parses its header on the first scan after
the deploy (the boot scan runs in the background, D33). The remote-header cache in `hf_meta`
re-fetches on the next browse for the same reason.

A read-only parse of the real `Laguna-S-2.1…Q3_K_S.gguf` with this parser gives `sliding_window 512`,
`leading_dense_block_count 1` and `head_count_values` of length 48 in a 48, 72, 72, 72 repeat (one
48-head layer in four). That is the data the later check needs. The planner still charges 48 uniform
full layers: 24,576 MiB at 131,072 f16.

**Tests.** `tests/unit/test_gguf_capture.py`:
- the version bump;
- a laguna-shaped header keeps the window, the head values and the dense prefix, gains no
  `swa_*` keys, and sizes exactly as without the new keys;
- a DeepSeek2-shaped MLA header keeps all five MLA keys, with unchanged sizing;
- an iSWA header keeps both `swa_window` and the raw `sliding_window`, with unchanged sizing;
- a plain llama with `rope.dimension_count` gains none of the new keys.

### §17 — Dashboard actions draw on the page, not on the card the refresh deleted

**Evidence.** NiceGUI runs a click handler inside the slot of the button that fired it, and
`ui.notify` finds its client through that slot. The Loaded models panel rebuilds every card on its
refresh timer. By the time `_unload_one` had awaited `manager.unload`, the card was gone: `ui.notify`
raised `The parent element this slot belongs to has been deleted`, and NiceGUI's own exception handler
raised it again (35 lines each on 09-13 17:27, 09-15 22:16, 09-16 16:39, 09-22 23:10 and 23:19).

**Change** (`gui/tabs/dashboard.py` only). A small `_Page` helper captures `ui.context.client` at
handler entry, while the button's slot still exists. `with page:` enters the page's own content slot
for the whole action, so the busy spinner and the toast are drawn at page level and outlive a card
rebuild. After the await, `page.notify` / `page.error` draw only if the client is still alive; a closed
browser gets a log line (`gui action failed … page=closed`), not NiceGUI's "Client has been deleted but
is still being used". With no page context (a direct call), nothing is bound and behaviour is as before.
If entering the page context itself fails, the action runs anyway, drawing where it always did: the
drawing context can never block an unload.

Every awaiting handler with that shape uses it: `_unload_one`, `_restart_model`, `_toggle_pin` and
`_reclaim_orphans` (whose Reclaim button sits in a row the holders timer rebuilds), the Unload-all and
Restart-server dialogs' `confirm`, and `_restart_engines`. The restart dialog also paints its banner
only while `element_alive(banner)`. `gui/tabs/chat.py` is untouched, as the brief asked, and the D50
single-flight and D32 guards are unchanged.

**Tests.** `tests/unit/test_dashboard_page_context.py` stands in for NiceGUI's slot lookup (the client
is reachable through the card's slot only while the card exists).
- Unload, restart and pin each toast at page level after their card was deleted mid-await.
- A failure after the card is gone is still a red toast.
- A page whose browser went away gets no toast, and its refresh still runs.
- A page that cannot be entered still unloads.
- A static guard checks that every awaiting handler captures the page and none toasts through the
  slot.

The first six fail against the old code. The existing static guards in `test_gui.py` (single-flight keys,
`require_local_admin`) pass unchanged.

### §15 — Log files rotate, safely on a shared file; the watchdog stops logging every probe

**Evidence.** `logging.py` installed a plain `FileHandler`. `watchdog.log` was 61 MB, about 10.7k lines
a day, nearly all httpx INFO `HTTP Request: GET …/health 200 OK` lines: the watchdog's own logging
setup never quieted httpx, although the server's did. `studioforge.log` was 16.9 MB and
`tray-server.log` 13.5 MB.

**Who writes which file** (checked in code and in the live log):
- `studioforge.log` is written by the server (a `FileHandler`, configured twice: `_load`, then
  `create_app`) and by **the tray**. Every CLI command, the tray included, called `_load` →
  `configure_logging(log_dir=…)`, so the tray held the file open for weeks: its `server exited for a
  requested restart; respawning` lines are in `studioforge.log`. The file is also written by any
  one-shot CLI command while it runs, by the stdio MCP server (`run_stdio`), and by two servers at
  once for a moment during a restart handover.
- `watchdog.log` is written by the watchdog only.
- `tray-server.log` is opened by the tray at each spawn and inherited by the server child as its
  stdout/stderr. The child writes the file, and nothing can rotate a handle another process writes
  through.

**The hazard.** On Windows a file another process has open cannot be renamed, because Python opens
files without `FILE_SHARE_DELETE`. The stdlib `RotatingFileHandler` shifts `.1 → .2 …` *before* it
renames the live file. On a shared file, every failed attempt therefore pushes each backup one step
further out, deletes the oldest, and drops the triggering record with a traceback on stderr, and every
later record repeats it. Swapping the handler in on its own would have destroyed data on this rig.

**Change.**
- `studioforge/logfiles.py` (new, standard library only, so the watchdog may import it):
  - `SafeRotatingFileHandler` is for the one owner of a file. It renames the live file first, to a new
    timestamped name (`studioforge.20260923-210507.log`, `_N` for a second rotation in the same
    second, `.log` kept so it still opens as a log). That rename is the only step that can fail. If
    it does, nothing else is touched: the handler keeps appending, writes one `log rotation deferred`
    line into the file per episode, and retries every 5 min. After a successful rename it prunes the
    oldest copies beyond `backup_count` (a copy it cannot delete stays for next time) and writes `log
    rotated; the previous file is …` at the top of the new file. On POSIX, if another process rotated
    the file under the open handle, the handler follows it rather than rotating the fresh file.
  - `AppendFileHandler` is for a guest process: open, append one record, close. It never holds the
    file and never rotates.
  - `rotate_if_large` is for a file nobody holds at that moment.
- **Ownership.** `configure_logging(..., owner=True|False, max_bytes, backup_count)`. `studioforge
  serve` (`_load(…, owns_log=True)`) and `create_app` own `studioforge.log`. Every other CLI command,
  above all the tray, is a guest, and so is `run_stdio`. The flag is not sticky, so a test suite's
  earlier CLI call cannot change what a later `create_app` does. A replaced handler is closed, not just
  detached, so the server's second `configure_logging` does not pin the file either. Two servers during
  a handover both hold the file for a moment; the rename is then deferred, and nothing is lost.
- **The watchdog** (`watchdog/__main__.py`) owns and rotates `watchdog.log`, and sets `httpx` /
  `httpcore` to WARNING. Its poll already logs every health transition, and a failed probe raises into
  `health poll failed`. `tail_logs` (`watchdog/server.py:tail_file`) puts the tail of the newest
  rotated copy in front when the live file is short. `studioforge.logfiles` joins the watchdog's
  import allowlist beside `config` and `credential_guard`, and a test keeps it a stdlib-only leaf.
- **The tray** rotates `tray-server.log` in `_open_server_log`, when it is about to start a server:
  the previous child has exited and nobody holds the file. If a rename fails (an old child is still
  alive), the file just grows until the next start. The file's growth is bounded by one server
  lifetime. It duplicates the server's own records (stderr), and removing that duplication was left
  alone as a behaviour change nobody asked for.
- **Config.** `logging.file_max_mb: 20` (0 = never rotate) and `logging.file_backups: 5` (1–100) are
  in `RESTART_REQUIRED_KEYS`, `config.example.yaml`, and the Setup tab's generated Advanced section.
  `docs/RUNBOOK.md` "Where the logs are" says all of the above.

**Tests.** `tests/unit/test_log_rotation.py`:
- rotation at the limit with nothing lost between the newest backup and the live file, pruning, and the
  pointer line;
- a refused rename loses no record, touches no backup and notes it once;
- a retry after `retry_s`, and one note per episode across many refused retries;
- **a real Windows sharing violation**: a second handle held open without share-delete;
- `max_bytes 0`, the POSIX "rotated under us" case, and prune touching only this log's own backups;
- a guest never pinning the file, `rotate_if_large`, and the tray rotating its console before a spawn;
- `configure_logging` owner/guest (not sticky, replaced handler closed), and only `serve` owning (source
  check plus a real `_load`);
- the watchdog's handler and quieted httpx, `tail_file` reaching into the newest copy, the config keys,
  and backup naming order past `_9`.

`test_watchdog.py` gains the stdlib-only leaf check and the allowlist entry. `test_lifecycle_hardening`
checks for a `FileHandler` by `isinstance` rather than by class name.

**Deploy note.** The old tray process holds `studioforge.log` open until it is restarted on this code.
Until then the server's rotation is deferred: one note, retried every 5 min, nothing lost. The
watchdog outlives server restarts by design (D21), so its rotation and the silenced probe lines start
only when the watchdog process itself restarts. The first rotation of the 61 MB `watchdog.log` then
happens at its first line.

### §18 — A restart with nothing in flight does not wait 30 s

**Evidence.** On 2026-09-22 09:26:49 `restart requested` was followed by `StreamableHTTP session
manager shutting down` 0.9 s later. `Cancel 0 running task(s), timeout graceful shutdown exceeded`
came 30.7 s after the request, and the process exited then. Both uvicorn servers used
`timeout_graceful_shutdown = drain_timeout_s` (30 s). Every restart in the log was measured
(request → MCP session manager down → exit):
- **09-04 12:45, 16:53 and 17:27**: the MCP session manager went down only at ~30.7 s, so the *API*
  server waited out its drain. uvicorn shuts the lifespan, and with it the MCP sessions, only after
  the drain. The likeliest holder is a client's standing MCP SSE stream (the log cannot name the
  connection).
- **09-10 03:31 and 09-22 09:26**: the MCP side was down in under 3 s and the exit still came at ~30 s,
  so it was the *GUI* server waiting on browser connections.
- The other 25 restarts that log these markers took 1–9 s. Six August restarts predate the markers.

Every restart route (the tray exit, the self-respawn) first runs `manager.stop()`, which drains the
inference requests and stops every child. So by the time uvicorn's drain starts, nothing it waits for
is doing work.

**Change** (`__main__.py`). Both servers are a `uvicorn.Server` subclass whose `shutdown()` decides
the drain at that moment, before handing over to uvicorn. uvicorn reads
`config.timeout_graceful_shutdown` inside `shutdown()`, so this covers every way in: the restart
routes' `should_exit`, Ctrl+C, SIGTERM.
- **API server.** The full `server.drain_timeout_s` (read live, since it can be changed at runtime)
  applies while any child has `active_requests > 0`, or when that cannot be read, because a guess
  must never cut a stream. Otherwise the drain is `IDLE_DRAIN_S` = 2 s.
- **GUI server.** Always the short drain: its connections are browser tabs, and GUI actions run as
  tasks on the shared manager, not as requests on this server.

One INFO line records the decision (`draining connections before exit server=… inference_in_flight=…
drain_s=…`). If anything in the decision fails, uvicorn keeps the configured drain, so the
optimisation can never break a shutdown. Nothing else in the restart path changed: the manager's own
drain, the exit codes, the handover and the watchdog adoption are untouched.

**Why not close the MCP sessions explicitly.** Terminating them before the drain would need the MCP
SDK's private `StreamableHTTPSessionManager._server_instances` inside the one code path where a
failure leaves the rig down. The short drain bounds the wait at 2 s whatever holds the connection (an
SSE stream, a long-poll, an idle keep-alive) and needs no private API. MCP clients reconnect exactly
as they did after the old 30 s wait: their session id is unknown to the new process, so they
re-initialise (the 11 `Rejected request with unknown or expired session ID` lines at 09:27:59).

**Tests.** `tests/unit/test_restart_drain.py`:
- the in-flight count, where unknown means busy;
- the decision per case: idle 2, streaming 30, unknown 30;
- the full drain is read live, and an operator's 0 is honoured;
- a decision that raises keeps the configured drain;
- `_serve` builds both servers with their rules;
- **a real uvicorn server** on an ephemeral loopback port holding an endless streaming response: an
  idle shutdown returns in under 1.5 s against a 3 s configured drain, and a shutdown with inference in
  flight still waits the full 3 s.

**Verify live.** After the next restart, the log should show `draining connections before exit` with
`drain_s=2` for both servers, and exit within a few seconds of `restart requested` even with a browser
tab and an MCP client connected.

### Deploying and checking it

- **Restart the server.** That covers §6, §7, §8, §11, §13 (every model re-parses its header on the
  boot scan), §14, §16, §17 and §18. On the next restart, §18 shows as `draining connections before
  exit … drain_s=2`.
- **Restart the tray.** Quit it and start it again, because the running tray holds `studioforge.log`
  open with the old code. Until then the server cannot rotate the file. Once the file passes 20 MiB,
  its only sign is one `log rotation deferred` line.
- **Restart the watchdog process** (a tray Stop/Start does it). It survives server restarts (D21),
  and until it restarts it keeps the 10 s httpx lines and the unrotated 61 MB `watchdog.log`. After it
  restarts, the old file becomes `watchdog.<stamp>.log` at the first line written.
- **Watch these log lines disappear:** repeated `registry.alias_collision` on rescans,
  `thinking model loads with no reasoning_format` after the first load of each model, `unknown kv cache
  type` with `auto`, INFO `re-planned after eviction` from previews, `vram prediction error exceeds the
  bar` for over-estimates up to 10 % (Hy-MT2, Precog-123B, Orion-26B, Dark-Scarlett Q5_K_M), and
  NiceGUI's `parent element … deleted` after a Dashboard unload.

## D70 -- Identity and attribution: who loaded it, whose requests are running, who took it down, and which build is answering

**Context.** The 2026-09-22 read-only review of the live rig found four questions the system
could not answer about itself. `/health` said `1.26-09-04-3` from a checkout ~50 commits past that
tag. On 2026-09-20 20:48:17 an explicit unload cut six live streams and no log line said who had
called: the unload paths were the only stop paths that logged nothing. `loaded_by` was the route
literal every caller passed, `active_requests` a bare count, so "who loaded that model" and "whose
streams are those" were unanswerable — the S6 and X2 items the change-request triage had already
approved. And on 2026-09-15 12:24 a D42 rebalance stopped a resident, the relaunch died at startup,
and the log said "the model keeps its placement" over a model that was down.

Pending record, not a DECISIONS.md heading: `LATEST_DECISION` is untouched. When promoted, drop the
`"## D70" not in text` assertion in `tests/unit/test_docs_d70.py` and consider adding
`implemented.features` entries (`build_identity`, `in_flight_requests`, `loaded_by_client`,
`unload_attribution_log`) mapped to D70.

**Decision.**

1. **Version `1.26-09-23` and a `build` field (item 9).** The six pinned places move to
   `1.26-09-23` (PEP 440 `1.26.9.23`); `tests/unit/test_version.py` now also pins the README
   status line and the OPENCLAW-SETUP `/health` sample. `build` sits beside `version` on `/health`,
   `/api/health`, `/api/version`, `/api/status`, the MCP `server_status` tool, the
   "studioforge starting" log line and the `sfctl status` Server table: the short commit SHA,
   `-dirty` when tracked files carry uncommitted changes, `unknown` from a wheel, without git on
   PATH, or when git does not answer within 3 s. `src/studioforge/build.py` resolves it once per
   process (`functools.cache`), eagerly in `create_app`, so no request path runs a subprocess; a
   `.git` entry must sit at the package root before git is asked, so a wheel in a venv inside some
   other repository never reports that repository's commit. No tag is cut here.

2. **In-flight request records (item 20, S6).** `InstanceInfo.in_flight` lists the requests
   behind `active_requests`, oldest first, as `{id, started_at, client}`.
   `Supervisor.mark_request_start(model_id, *, client=None)` returns the request id;
   `mark_request_end(model_id, *, tokens_per_second=None, request_id=None)` removes exactly that
   record. The window is bounded (`IN_FLIGHT_RECORDS_MAX = 64`; past it a request is counted but
   not described) and never longer than the count, which every caller decrements in a `finally` —
   so a record leaves on success, error and cancel alike. A caller without an id (the pre-D70
   signature: the benchmarks, the smoke test) trims from the oldest end. Exposed on `/api/status`
   rows, the MCP compact instance row (`in_flight`) and `sfctl status`.

3. **`X-SF-Client` on loads (item 21, X2-SF).** The routes compose the label — else the peer
   address, else nothing — into the load's `source`: `jit:/v1/chat/completions (clawchat)`,
   `api:/api/models/{id}/load (crucibleforge)`. `loaded_by` keeps the route literal in front, so a
   reader matching on the prefix is unaffected, and the supervisor splits the label back into the
   new `loaded_by_client` field for readers that want it without parsing. Chosen over a new manager
   argument because it changes no load-path signature — the D66 lane is in those. The convention
   lives in `src/studioforge/core/attribution.py` (`client_label`, `client_of`,
   `attributed_source`, `split_source`). MCP and GUI loads carry no label (`loaded_by_client:
   null`); the GUI chat tab marks its requests `gui:chat`.

4. **`sfctl status` columns (item 21).** `Client` and `Started` sit after `Active`: the distinct
   labels in flight and the age of the oldest request; an idle row says `loaded by <label>`; a
   pre-D70 server gets dashes. `--json` is the server payload, so the two new fields simply arrive.
   The Server table gains a `build` row when the server sends one.

5. **Every explicit unload is logged (item 5a).** `manager.unload(..., source=, client=, peer=)`
   and `unload_all` log one line per deliberate unload: `explicit unload` at INFO, `explicit unload
   cuts live requests` at WARNING when `active_requests > 0` (the path does not drain), with
   `source` (`rest`, `mcp`, `gui`, `gui:chat`; `in-process` when the caller did not say), `client`,
   `peer`, `force`, `active_requests`, `in_flight_clients` and `loaded_by`. The REST routes pass
   `rest` plus the request's label and peer; the MCP tool passes `mcp` (the PIN gate is its
   identity). Behaviour is unchanged on purpose: refusing a busy unload (item 5b) waits for the
   owner. Left to the orchestrator: the Dashboard's `_unload_one` is in the function the
   ops-hygiene lane is fixing; one line there (`source="gui"`) completes the set.

6. **Rebalance self-heal (item 10).** `_rebalance` captures the resident before the move. When the
   load fails and the model is gone, `_restore_after_failed_rebalance` relaunches the PREVIOUS plan
   on the PREVIOUS devices with `allow_evict=False`, at the tier it had, as
   `source="rebalance-restore"`. When that fails too the model is down, and the log (ERROR
   "... the model is DOWN until its next load") and the eviction book (`reason: rebalance-failed`,
   `evicted_by: rebalance`, on `/api/evictions`) say so. When the model is still resident — a
   refusal before the stop — the old message stands, because there it is true. The cooldown stays
   stamped, so a failing move cannot loop. Kept inside the rebalance path; `_start_with_retry`'s
   docstring still describes the pre-D70 consequence and can be trimmed when that function is next
   touched.

7. **S7 docs (item 22).** D48's two stale TTL passages carry an in-place "Amended 2026-09-23"
   pointer to D60 (no new heading). OPENCLAW-RIG.md §9 gains one combined table: the three tiers
   with their shipped idle TTLs, the request-level `ttl` rule, and the codes that are retry-after
   versus terminal — `unsupported_architecture` (400, the model's architecture is not in the
   active llama.cpp build) listed as terminal. `tests/unit/test_docs_d70.py` pins the TTL numbers
   to `Config` and the split to the table.

**Wire changes, all additive.** `/health`, `/api/health`, `/api/version`, `/api/status` and
`server_status` gain `build: str`. `/api/status` rows, `/api/models/{id}/load*` responses and the
MCP compact instance gain `loaded_by_client: str | null` and `in_flight: [{id, started_at,
client}]`. `loaded_by` may now carry a ` (label)` suffix. `/api/evictions` may carry
`reason: "rebalance-failed"`. Nothing was renamed or removed.

**Merge notes.** `manager.py`: only `unload`/`unload_all`/`_log_explicit_unload` and
`_rebalance`/`_restore_after_failed_rebalance` changed. `supervisor.py`: the `start()` stamp, the
`model_spawn` line, `mark_request_*` and one constant. `openai_routes.py`: the `client=` thread
through `_forward`/`_stream_upstream`/`_stream_with_jit_load` and the five `ensure_loaded` calls.
`mgmt_routes.py`: imports, `/health`, `/status`, `/version`, both load routes' `source`, the two
unload routes, `_peer_host`, the evictions docstring. `management.py`: imports, `_compact_instance`,
`server_status`, `unload_model`. `errors.py`, `planner.py`, `capabilities.py`, `catalog.py`,
`dashboard.py` and `models.py` (beyond one `source="gui"` line) were not touched.

## D71 -- A MoE's compute term is sized from the weights that run, with a per-device floor and mask

**Status.** Landed on 2026-09-24 at the owner's request ("Fix the moe computation, no other
changes"). This was item 12 of the 2026-09-22 review, where the formula change was held for
sign-off. Dense models are unchanged byte for byte. `META_FORMAT_VERSION` 3 -> 4, so every model
re-reads its header once at the next boot scan (33 models took 1.8 s on the D69 bump).

**Context.** `Planner.estimate` charged every model's compute/graph buffers as
`max(floor, compute_overhead_fraction x weights)`. The fraction is a proxy for model *width*. For
a mixture-of-experts it is a fraction of bytes that never run together: 86-95 % of a MoE's
weights are routed experts, and only `n_expert_used / n_expert` of them run for any token.
Measured against every per-pid load observation that carries its formula (D63), the old term
over-charged every MoE in the library:

| model | experts | formula compute | measured residual |
|---|---|---|---|
| Qwen3.5-122B-A10B Q5_K_M | 94.6 % of 81 GiB, 8/256 | 12,438 MiB | 877 MiB (16k x 4, 4 cards) |
| Hy-MT2-30B-A3B Q4_K_S | 93.9 % of 16 GiB, 8/128 | 2,453 MiB | -63 .. 708 MiB |
| Orion-26B-A4B Q5_K_M | 90.4 % of 17.8 GiB, 8/128 | 2,735 MiB | 467 .. 975 MiB |
| Laguna-S-2.1 Q3_K_S | 85.8 % of 53 GiB, 10/256 | 8,139 MiB | negative (over elsewhere too) |

The "measured residual" is `actual - (formula total - formula compute)`, from
`load_observations`. It absorbs the CUDA-context and KV errors as well, which is why it can go
negative. Child logs at `-lv 3` do not print llama.cpp's compute buffer sizes, so this is the
only ground truth the rig has. Observations are taken right after a load, so they are
load-time allocations.

**Decision.**

1. **The parser counts the routed experts.** `gguf.expert_tensor_bytes` sums every tensor whose
   name carries `_exps.` (`ffn_{gate,up,down,gate_up}_exps`, and their biases). A shared expert
   (`*_shexp`) runs on every token, so it counts as trunk. `read_meta` stores the sum as
   `extra["expert_tensor_bytes"]`. A split model's count is summed over every shard and is
   dropped entirely if a shard is missing, because half a count would make the trunk look bigger
   than it is. The remote (HuggingFace) reader parses without the tensor table, so remote
   headers carry no count.
2. **The basis.** `planner.compute_basis_bytes(meta, weights)` is
   `(weights - experts) + experts x n_expert_used // n_expert` for a MoE with a sane count, and
   the whole `weights` otherwise: dense, no count, a count larger than the weights, a non-integer
   count, or every expert running.
3. **The MoE compute term** (only when the basis is below the weights):
   `max(floor x n_devices, fraction x basis) + kq_mask_bytes(cells, ubatch) x n_devices`, plus
   the unchanged `ubatch_scratch_bytes`.
   - The floor applies per device because every card in a split has its own compute buffer.
   - The KQ mask is the f16 `[n_kv, n_ubatch]` tensor each device reserves. `cells` is the
     per-slot context, or every slot's when `kv_unified` is set. It grows with context (256 MiB
     per card at 262k), which the old whole-weights fraction always had room for and a basis
     one tenth the size does not.
4. **Dense models keep `max(floor, fraction x weights)` exactly.** They get no per-device floor
   and no mask term. The fraction's calibration (D18/D51/D63) is a dense calibration and stays
   one.

**Result against the same observations** (formula total vs measured; + is an over-estimate):

| model / load | before | after |
|---|---|---|
| Hy-MT2, ten configurations, 1-3 cards | +8.5 .. +14.4 % | +0.8 .. +2.8 % |
| Orion-26B-A4B, 1 and 2 cards | +8.5 .. +10.4 % | -0.5 .. +0.3 % |
| 122B-A10B 16k x 4, 4 cards | +13.3 % | +0.9 % |
| 122B-A10B 131k f16, 4 cards | +11.2 % | -0.3 % |
| Laguna-S-2.1 8k, 4 cards | +15.0 % | +3.7 % |
| gemma-4-26B-A4B 262k q8_0, 1 card | +5.3 % | -1.4 % |
| 122B-A10B 262k q8_0/q4_0, 4 cards | +6.3 % | -4.3 % |
| gemma-4-26B-A4B 262k q8_0, 2 cards | -7.7 % | -10.8 % |

The seven dense configurations re-estimated alongside came out byte-identical once the
many-slots micro-batch (D40) was applied as the child ran it.

**Known limits, left honest.**
- **Two long-context loads now sit below their measurement**, both inside the per-card 10 %
  headroom (`planner.headroom_fraction`), and both are configurations D51 already corrects from
  their own observation (`observed x 1.10`).
  - The gemma-4-26B two-card shortfall (-2.9 GB) is not compute. The old formula missed it by
    1.8 GB too, and the same model on one card at the same context lands within 1.4 %. Adding
    the second 3090 costs about 3.2 GB for reasons outside this term.
  - The 122B's 262k q8_0/q4_0 residual grows with context faster than the mask: about 24 KiB
    per token across the four cards between 131k and 262k. That points at the hybrid
    (qwen35moe) KV/state or the flash-attention path for mixed K/V types.
  - Both are for a KV/CUDA-context follow-up, not for a compute proxy.
- **Where the rest of the residual goes.** Much of what remains of a multi-card residual is the
  CUDA context. `planner.cuda_context_mb` is 300 per card, and a second RTX 5090 measured
  roughly +400 MiB of residual (Hy-MT2). The per-device floor covers it for a MoE. For dense
  models the whole-weights fraction always did.
- **Untouched on purpose.** `active_weight_bytes` (the throughput/knee estimate), the D63
  calibrator (a MoE row is still read against its whole weights, which only damps its pull on a
  fraction already at the 0.15 ceiling), the CUDA context charge, and remote/Downloads fit lines
  (no count in a remote header, so they keep the conservative whole-weights charge).

**Tests.** `tests/unit/test_planner_moe_compute.py`:
- **Parser:** routed experts counted and shared ones not, dense has no key, split models summed,
  a missing shard dropped, a remote parse has no count, `META_FORMAT_VERSION == 4`.
- **Basis:** trunk plus routed share, dense and no-count fallbacks, nonsense counts.
- **Mask:** its arithmetic.
- **Estimate:** the live 122B (12,438 -> ~1,664 MiB), the per-device floor, the mask following
  the context, unified KV, dense byte-identical at every device count and context, and an
  uncounted MoE byte-identical to before.

`test_gguf_capture.py` now pins `>= 3`: D69 needed the bump, D71 moved it on.

## D72 -- Two slots over one KV pool, and context checkpoints that are settings

**Status.** Landed on 2026-09-30 for a companion-chat client that wants a chat slot and a utility
slot on one model. It reaches the running server with the next serve restart. A caller that sends
neither new field gets the plan it got before, byte for byte. The one default that moves is the
checkpoint count of sliding-window and hybrid models (item 9).

**Context.** The client's chat model (Gemma-4 31B, interleaved sliding-window attention) ran one
slot, and consecutive turns re-read the whole prompt: "0/6150 prompt tokens reused", about 4 s to
the first token at 6k tokens. Two causes were stacked:

- **One slot.** Every other request the client sends to the same model -- titles, memory,
  summaries, compaction -- ran in the chat's slot and replaced its cached prompt.
- **A cache that cannot roll back.** A sliding-window layer has already dropped the cells behind
  its window, and a recurrent layer keeps one state per sequence. Such a model can only resume a
  changed prompt from a *context checkpoint*, a copy of that state taken while a prompt was
  processed. With none at or before the point of divergence, the engine re-reads from token 0.

Two partitioned slots at the chat's 200k window would double its KV cache. `--kv-unified` does
not: it makes one pool of `--ctx-size` cells that every slot may use whole (llama-context.cpp:
`n_ctx_seq = n_ctx` when unified). D38 measured the same pool at the same VRAM, and measured how an
over-committed pool fails: a 500 "Context size has been exceeded" mid-generation. What the b11037
source says about the rest:

- **What a second slot of a pool costs.** Full-attention layers hold `n_ctx` cells whatever the
  slot count. A unified sliding-window cache is `GGML_PAD(min(n_ctx, n_swa x n_seq_max + n_ubatch),
  256)` cells in one stream (llama-kv-cache-iswa.cpp). So the second slot adds `n_swa` cells per
  window layer: 1,024 cells x 50 layers x 16 KV heads x (256 + 256) at f16 is 800 MiB for the
  Gemma-4 31B. Recurrent state is per sequence. A MoE's attention mask spans the pool.
- **Idle slots.** With a unified cache, `--cache-idle-slots` (on by default) copies every idle
  slot into the host cache whenever another slot starts a task, then CLEARS it, even when the copy
  failed (`[TAG_IDLE_SLOT_CLEAR]`). A long chat can be larger than the child's share of the host
  cache, so every utility request could throw the chat's prompt away. When the copy does succeed,
  the chat's next turn waits for the prompt to be restored.
- **Checkpoints.** The engine makes them only for a memory that cannot roll back: `n_swa > 0`
  without `--swa-full`, or a recurrent state. It makes one at the first user-message start, at
  each later one at least `--checkpoint-min-step` (8192) past the last, always at the last user
  message, and at N-(4+n_ubatch) and N-4. Each one is the slot's window in HOST RAM, about 800
  MiB at f16 for the 31B, and the default 32 per slot is ~25 GiB. A chat's next turn diverges at
  the previous user message, which always has a checkpoint. So a denser spacing buys nothing and
  costs RAM; the count is what needs a bound.
- **`--cache-reuse`** shifts cached tokens, so it needs a cache that can shift, and the engine
  turns it off for iSWA ("cache_reuse is not supported by this context"). `effective` still said
  `reuse 256`.
- **`id_slot`** is read from the request body on `/v1/chat/completions` and `/v1/completions`,
  and the proxy forwards every body field except `ttl` and `priority`.

**Decision.**

1. **`min_slots` and `kv_unified` on load-recommended and its dry run.** They are REST body /
   query fields, arguments of the MCP `load_recommended` tool, and `sfctl models load-recommended
   --min-slots N --kv-unified`. Omitted means "no opinion", never `false`.
   - `kv_unified: true` makes `ctx_size` ONE pool. The plan carries `kv_unified`, its `ctx_total`
     is `ctx_size`, and the child runs `--ctx-size ctx_size --parallel N --kv-unified`.
   - `min_slots` is a floor on the slot count the walk picks. Each mode's first planner call is
     made AT the floor, so the KV rung and the fit are the floor's. The count is `max(min_slots,
     recommended)` capped by `max_slots`, and the descent stops at the floor.
   - A mode that cannot hold the floor is a `507`. It carries `max_ctx_that_fits` (for that many
     slots, in that shape) and `max_parallel_that_fits` (the most slots any mode holds at the
     window). `min_slots` above `max_slots`, above the model's `max_parallel_cap`, or not a whole
     number >= 1 is a `400`.
   - Without `kv_unified`, `min_slots` means partitioned slots of `ctx_size` each, as before.
2. **Pricing.** `Planner.estimate(kv_unified=True)` charges `kv_alloc_bytes(ctx_total=ctx_size,
   parallel=N)`, which is the formula above: one pool of full-attention cells, every slot's window
   cells, recurrent state per slot. The MoE mask spans the pool (D38's 997 -> 1005 MiB at
   `--ctx-size 16384 --parallel 2`). The slot sizer, the refusal's `max_ctx_that_fits` and the
   catalog's `slots_for_plan` all price a pool as a pool. The analytic `max_parallel_for`
   quotient is partitioned arithmetic, so it is not used as a bound for a pool.
3. **The shortcut.** A resident is "already exactly that" only at or above `min_slots`, and only
   in the pool shape the caller named, if it named one. A caller that names none takes either.
4. **`--no-cache-idle-slots`** goes on every unified launch with more than one slot, when the
   engine advertises the flag; this includes the older per-model `kv_unified` switch. `extra_flags`
   can still turn the snapshot back on, and `effective` then says "idle slots cleared".
5. **Every replay keeps the pool:** `reload_settings` (the D42 rebalancer), the D46 restore entry,
   the transient-OOM re-plan, D50's fold (which never folds a forced reload that asks for a
   pool), and the D37 slot sweep's restore of the resident it displaced. The sweep also never
   reuses a resident pool as its own partitioned slots, whose numbers it records.
6. **Not persisted.** `persist` with `kv_unified: true` is a `400`. The saved settings keep
   `ctx_size` per slot, so the next plain load would build a pool as many times larger as there
   are slots. A resident pool handed back to a caller that named no shape is not written either.
   The older per-model `kv_unified` switch keeps its meaning: ctx per slot, pool = ctx x slots.
7. **D51 keeps the shapes apart.** A pool's observation row carries `kv_unified: true` in
   `per_gpu_planned` (the key is absent on every other row), `matching_observation` compares it,
   and the correction keys include it. A pool of `ctx` at two slots weighs about what one slot of
   `ctx` does, half a partitioned pair.
8. **Reported.** `/v1/models` has `studioforge.kv_unified` beside `parallel` and `ctx_per_slot`.
   plan-recommended adds `ctx_per_slot`, `ctx_total`, `kv_unified`, `min_slots` and
   `max_parallel_that_fits`. Under `--kv-unified`, `effective.ctx_per_slot == ctx_total` (it was
   the pool divided by the slots, which no slot is limited to), and the summary reads "unified KV
   (idle slots kept)". The Chat tab reads "131,072 shared by 2 slots".
9. **Checkpoints are settings.** `ModelSettings.ctx_checkpoints` and `.checkpoint_min_step`: null
   means automatic, `0` means none / no minimum. The automatic values are
   `models.auto_ctx_checkpoints: 8` and `models.auto_checkpoint_min_step: null` (the engine's
   8192), for models whose `attention_kind` is `iswa` or `hybrid` -- the only ones the engine
   checkpoints. A per-model value wins, and `extra_flags` still win last. A flag the engine does
   not advertise is not passed (D38), and a saved value it cannot take is named in
   `effective.inert`. `effective.checkpoint_sources` says where each value came from: `model`,
   `auto`, `extra_flags` or `engine_default`. Checkpoints live in host RAM, so the planner prices
   no VRAM for them.
10. **`--cache-reuse` is no longer passed by default to an iSWA model.** An explicit per-model value
    is still passed, and `effective` reports it inert with `cache_reuse: 0`. Hybrid models can
    shift and keep the default.
11. **`settings.slots_debug`** starts the child with `LLAMA_SERVER_SLOTS_DEBUG=1` and
    `LLAMA_SERVER_SLOTS_N_DIFF=32`. The engine then logs the tokens on both sides of every prompt
    divergence, which names what broke the prefix instead of leaving it to be guessed. It is off
    by default and per model, because it writes conversation text into the child's log.
    `effective.slots_debug` and the summary say so while it is on.
12. **Clients gate on** `"shared_kv_pool"` and `"context_checkpoint_settings"` in
    `/api/capabilities` `implemented.features`. An older server ignores unknown body fields and
    answers `200` with its usual slots, so a client reads `parallel` and `kv_unified` back rather
    than waiting for a `400`.

**Known limits, left honest.**
- **A pool is shared.** Each slot may use the whole window, and all of them together may not
  exceed it. If they do, the request that runs out of room fails mid-generation (D38). The shape
  is for one main conversation plus short side requests, and the chat's prompt plus the largest
  side request must fit in the pool.
- **Partitioned iSWA slots are still under-priced.** llama.cpp gives each partitioned stream
  `GGML_PAD(n_swa + n_ubatch, 256)` window cells, and the planner charges `n_swa x N + n_ubatch`
  for all of them together. For the 31B at two slots that is 512 cells (~400 MiB at f16) short.
  It is left as is here because this change keeps every existing plan byte-identical, and D51's
  observed correction catches it after a first load.
- **Checkpoint RAM is not modelled.** At worst it is two slots x 8 x ~800 MiB, ~12.5 GiB of host
  RAM for the 31B at f16.
- **Only load-recommended builds a pool**, because the saved settings cannot express one. An
  on-demand (JIT) load, `POST /api/models/{id}/restart` and the reload of residents after an
  engine activation all load from the saved settings, as they do for every load-recommended
  shape. The client's next load-recommended reloads the pool.
- **`id_slot` aimed at a busy slot is queued by the engine, not refused**, and since upstream PR
  24755 the host-cache save/load may run on that slot first. A client should keep one request in
  flight per slot.

**Tests.**
- `tests/unit/test_slots_unified_pool.py`: pricing against the llama.cpp formula and D38's mask
  figure, the walk and its refusal, dry-run parity, the shortcut, the 400s, the launch and
  `effective`, every replay path, D51 separation, and REST / MCP / `/v1/models`.
- `test_context_checkpoints.py`: the automatic default by attention kind, per-model and
  `extra_flags` precedence, D38 gating and inert naming, `--cache-reuse` on iSWA, and the debug
  environment.
- `test_proxy_id_slot.py`: `id_slot` 0 and 1 reach the child, plain and streamed, chat and
  completions.
- A pool case in `test_gui_chat.py`, and the sweep's restore and reuse in
  `test_parallel_bench.py`.

## D73 -- Host-resident tensors are not charged to a GPU

**Status.** Landed on 2026-10-03 so a 177B Qwen3.8-Flash-Next quant (`qwen4exp`) could be planned
on a three-card split. `META_FORMAT_VERSION` 5 -> 6, so every model re-reads
its header once at the next scan.

**Context.** `Planner.estimate` charged every tensor in the file to the GPUs, as weights and (for
a MoE, through the trunk) as compute basis. llama.cpp does not place every tensor on a GPU: the
per-layer token-embedding table `per_layer_token_embd` is `LLM_TENSOR_LAYER_INPUT` /
`GGML_OP_GET_ROWS` in `llama-arch.cpp`, so `load_tensors` gives it the CPU buffer as it does
`token_embd`, and only the rows a batch gathers cross to a device (`qwen4exp` also creates it
`TENSOR_READ_LAZY`). In Qwen3.8-Flash-Next it is an n-gram table of 320M x 160 rows: 26.8 GiB
(IQ4_NL) to 35.8 GiB (Q5_1) of a 83-125 GiB file. Its i1-Q4_K_S (104.08 GiB) was planned at
~113 GiB (weights 104.1 + compute 6.8, its 15 % fraction taken of a trunk the table inflated) and
"won't fit" on three cards, when the GPUs hold ~71 GiB. The same table is the "5 GB phantom" D51
measured on Gemma-4-E4B (8,202 MB actual vs 13,377 predicted).

**Decision.**

1. `gguf.HOST_RESIDENT_TENSOR_NAMES` = `{"per_layer_token_embd.weight"}`; `read_meta` records the
   sum as `extra["host_tensor_bytes"]`. A split model sums every shard and drops the count if a
   shard is missing; the remote reader (no tensor table) records none.
2. `planner.device_weight_bytes(meta, weights)` = weights minus that count, and `estimate` uses it
   for the weights term and the compute basis. No count, a non-integer, or a count not below the
   weights charges the whole file, as before.
3. `token_embd` stays charged on purpose: a tied model duplicates it onto the output device, and at
   under 1 GiB the over-charge is the safe direction.
4. The repo picker's throwaway record drops `host_tensor_bytes` whenever it re-pins `tensor_bytes`
   to another quant: the sibling's table is the sibling's quant of it, so the picker can only
   over-charge.

**Consequences.** D51's observed correction is a clamp of the measured bytes to a band around the
formula, so a smaller formula cannot talk a repeat load below what was measured. Host RAM is not
modelled (as with D72's checkpoints): the table lives in the page cache via mmap. The throughput
estimate (`throughput.active_params`) still counts the table as trunk, so its t/s estimate for a
PLE model runs low; display only.

**Tests.** `tests/unit/test_planner_host_tensors.py`: the parser's count (single file, split,
missing shard, header-only read), `device_weight_bytes` and its nonsense inputs, the estimate's
weights and compute both dropping on the real Q4_K_S numbers, and the picker dropping a sibling's
count.

**Amended on 2026-12-16** after an audit of every path where a model's size feeds a decision,
prompted by the Qwen4-35B-A3B family (`qwen4exp`, a 20.27 GiB Q8_0 `per_layer_token_embd` in a
~60 GB file; the rig's planner already charged it 35.6 GiB of GPU weights).

5. *The set is checked against llama.cpp b13269 and stays one name.* `load_tensors`
   (`src/llama-model.cpp`) sets `dev_input` to the CPU unconditionally, and
   `llama_model_loader::create_tensor` (`src/llama-model-loader.cpp`) gives every
   `LLM_TENSOR_LAYER_INPUT` tensor that buffer list unless it is `token_embd` created
   `TENSOR_DUPLICATED` as a tied output. The input-layer GET_ROWS tensors in `LLM_TENSOR_INFOS`
   (`src/llama-arch.cpp`) are `token_embd`, `position_embd`, `token_types`, `value_embd` (limite),
   `mask_embd` (dspark) and `per_layer_token_embd`; every large table upstream (gemma3n, gemma4
   E-series, qwen4exp, and hy_v4_flash's Engram hash table, `src/models/*.cpp`) uses the last name.
   The others are one row per token or a few rows, charged on purpose as `token_embd` is.
6. *A draft's table is not charged either.* `estimate` sized a draft's weights from its whole file;
   it now uses `device_weight_bytes` as for the target.
7. *The parallel sweep's slot rule reads the GPU weights.* `ParallelBenchmarker._finish` passed
   the file size to `recommended_parallel` where the catalog passes the plan's weights, so the two
   could name different knees for one model.
8. *A table under a new name is warned about, not planned silently.* When a parse finds a non-zero
   `<arch>.embedding_length_per_layer_input`, `<arch>.ple.*` or `<arch>.engram.*` key and no tensor
   in the set, `read_meta` logs `gguf.lookup_table_unmatched` with the keys and the largest
   non-block tensors as candidates. Not for a header-only read, a missing shard or an MTP head; the
   registry caches the parse, so a model warns at its first scan. The plan still charges the whole
   file (the safe side) until the name is added here.

Audited and left as they were: the fit check and its 507 (the estimate), tensor-split ratios
and the output-layer shift (the estimate's total), auto slots and context and the KV budget,
eviction (instances' own plans), `_sum_shard_bytes` (counts every shard, drops the count when one
is missing), D51's correction (the current formula's weights, D76), the calibration's stored
formula rows (only the largest need moves the fraction, and a pre-D73 row's inflated total only
lowers its need), `--n-cpu-moe` (the planner models no offload, so nothing is subtracted twice).
The pre-download fit verdict and the repo picker still charge the whole file: the remote header
is read without its tensor table, and the table's quant cannot be inferred from the metadata.
The throughput estimate's trunk and `models list`'s `size_bytes` are display.

Tests (amendment): `tests/unit/test_planner_host_tensors.py`: a draft's table, the sweep's
weights, and the guard (a renamed table warned with its candidates, the per-layer width key, the
known name, a zero width, no key, a header-only read, a split model with the table in the other
shard and with that shard missing).

## D74 -- An MTP draft head can be attached by file

**Status.** Landed on 2026-10-04 to run multi-token-prediction drafting for a 177B
Qwen3.8-Flash-Next quant made without its heads, on engine b11370 (upstream #29761 added
`draft-mtp` for `qwen4exp`).

**Context.** Publishers ship a model's MTP block as its own GGUF for quants that dropped it
(unsloth `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`: block 48's `nextn.*` and layer tensors,
`token_embd`, `output`, header `block_count` 49, `nextn_predict_layers` 1, no trunk). llama.cpp
loads one as `--spec-draft-model` under `--spec-type draft-mtp` (`qwen4exp.cpp` `mtp_only`), and
its MTP context caches the nextn layer alone (`llama-model.cpp`, layer filter
`il >= n_layer()`). StudioForge could not use one: a draft had to be a registry model, the scanner
keeps `mtp-*`/`MTP/` files out of the library on purpose (they cannot serve), `auto` chose
`draft-mtp` only for in-model heads and `draft-simple` for any attached draft (which would hand an
MTP head to the engine as an ordinary draft and fail the load), and the planner priced a draft's
KV as `block_count` full layers -- 49 x ~410 MB = ~20 GB at 200k f16 for ~0.4 GB of real cache.

**Decision.**

1. `ModelSettings.mtp_draft_file` (a path, like `chat_template_file`), exclusive with
   `draft_model_id`. `gguf.validate_mtp_draft_file` runs at save time, and only when the save
   changes it: a readable GGUF with `nextn_predict_layers >= 1`, MTP-only, the model's
   architecture, and its embedding width and vocabulary when both are known. Each failure is a
   400 naming `mtp_draft_file`.
2. The parser flags such a file `extra["mtp_only"]` when its tensor table holds MTP block(s) and
   no trunk index (`gguf.is_mtp_only_tensors`; a header-only read never claims it).
3. `ModelManager._draft_for` turns the file into an unlisted draft record
   (`id = "mtp-draft:<file name>"`), memoised on (path, size, mtime). A head that went missing or
   stopped being a head loads the model without it, as a missing `draft_model_id` does.
4. `resolve_spec_type(..., mtp_draft=True)`: `auto` picks `draft-mtp` when the engine offers it,
   else drafts from the text (never `draft-simple`); an unknown engine gets `none`; an explicit
   draft-model type other than `draft-mtp` is refused. `_spec_args` emits the head as
   `--spec-draft-model` only under `draft-mtp`.
5. The planner charges an MTP-only draft's KV for its nextn layer(s) only. Its weights are
   charged whole (`token_embd` included, though the engine keeps it in host memory: the safe
   direction, ~0.6 GiB).

6. **The library scan skips MTP-only heads** (amended the same day). `looks_like_auxiliary_gguf`
   only ever filtered the Download tab; a head placed in the library (where this decision tells
   people to keep it) was indexed as a model that crashes on load. The registry now drops any
   file whose parsed header is `mtp_only`; `META_FORMAT_VERSION` 6 -> 7 so cached rows re-parse.

**Measured on the rig (2026-10-04, ggml-org `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, b11370, 4 GPUs,
the abliterated 177B i1-Q4_K_S).** unsloth's heads crash b11370 (`GGML_ASSERT(buffer)`, upstream
#29811: their MTP layer lacks the QSA compress ratio / `recurrent_layers`); ggml-org's load.
Best setting `spec_draft_n_max` 2 + `--spec-draft-sampling probabilistic` (extra_flags):
decode vs no drafting 75 vs 57 tok/s at 2k context, 73 vs 62 at 8.6k, 63.5 vs 61 at 24k, 50 vs
56 at 50k, 26 vs 48 at 122k (acceptance 0.56-0.72). `spec_draft_p_min` 0.5 collapsed decode to
15 tok/s. Verification batches leave the single-token attention path, so MTP is a short-context
win only; the owner's 200k profile runs without it.

**Consequences.** The draft's compute buffer is not modelled, as for every draft; D51 absorbs it
after the first load (draft composition is not in the observation key, a known D51 limit).
The head's own KV type follows the engine default (f16), not the model's.

**Tests.** `tests/unit/test_mtp_draft_file.py`: the parser flag, the tensor rule, every save-time
refusal and the round trip, exclusivity, a deleted head not bricking later saves, spec resolution
on engines with and without `draft-mtp` and an unknown one, the argv, the one-layer KV price
against the real 49-block header, and the manager's record (memoised, missing, not-a-head).

## D75 -- One auto-unload timer for every model whose duration nobody stated

**Status.** Landed on 2026-10-04 at the owner's request: "unless otherwise specified, models need
to unload automatically at 10 min. Add an optional setting for this, default off, but turn on on
my system. If any duration is specified it will override this."

**Context.** The D48 ladder prices a model's idle timer as: pin -> `settings.ttl_s` ->
`models.ttl_by_priority[tier]` -> `models.default_ttl_s`, and D61 caps a request's `ttl` at its
tier's price. With the shipped tier map a chat- or agent-tier model idles for 15 minutes, and the
tier a model ends up at depends on which client loaded it last -- so "how long does this stay
loaded" had no single answer an owner running the cards all day could state.

**Decision.**

1. `models.auto_unload_idle_s: PositiveInt | None = None`. Unset (the shipped default) changes
   nothing. Set, `ModelManager.ttl_for` returns it for any model with no pin and no
   `settings.ttl_s`, ahead of `ttl_by_priority` and `default_ttl_s` (both are defaults too). 0 is
   refused: it would mean "never", the opposite of the setting; leave it unset or pin the model.
2. A stated duration wins. Per model (`settings.ttl_s`, a pin) as before, and per request: while
   the setting is on, `request_ttl_cap` returns no ceiling, so a request's `ttl` is honoured as
   stated in both directions, and a re-tier no longer restamps the timer (the tier does not price
   it) and so no longer discards a request's stated duration.
3. Surfaces: Setup tab row beside the idle timers (in `COVERED_KEYS`), `CONFIG_FIELD_HELP`,
   `config.example.yaml`, capability `auto_unload_idle`.

**Consequences.** On the owner's rig (set to 600) chat- and agent-tier models now idle out after
10 minutes instead of 15. A client that sends `ttl` keeps whatever it asked for: the D61 ceiling
(written after a background turn's `ttl: 3600` kept a tier-3 model an hour) does not apply while
the setting is on -- that is the owner's stated rule, and the per-request duration is the
client's explicit statement.

**Tests.** `tests/unit/test_auto_unload_idle.py`: off leaves every tier's price, on gives every
tier the one timer and outranks `default_ttl_s`, per-model `ttl_s` and pins override it, a
request's `ttl` overrides it both ways with no cap, a re-tier keeps it, 0 is refused.

## D76 -- load-recommended honours the saved placement; D51's margin skips the weights; a refusal walks down to a window that fits

**Status.** Written on 2026-10-04 from a code review of why the 177B chat model
(`mradermacher/Qwen3.8-Flash-Next-Uncensored-i1-GGUF` i1-Q4_K_S, ~71.3 GiB of GPU weights after
D73) could not be kept on CUDA 0, 1 and 2 -- leaving CUDA 3 for ComfyUI -- on the path ClawChat
loads it through, and why a load that had just run on those three cards could never be planned
again. ClawChat asks `POST /api/models/{id}/load-recommended` with `ctx_size` (per slot,
exactly), `min_slots` 2, `max_slots` 2, `kv_unified` true.

**Context.** Three faults, one incident.

1. *load-recommended replaced the saved placement.* Every hardware mode is planned as a
   `device_override` copy of the record (`placements.forced_onto`), so a saved override was
   replaced per mode, and the mode list (`dual_5090`, `dual_3090`, `all_gpus`, `single_5090`)
   has no three-card set. A saved `settings.allowed_devices` was never consulted by the walk:
   only a request's `allowed_devices` and `planner.excluded_devices` narrowed the cards. `/load`
   and every on-demand load honour both (D36/D59); the one path ClawChat uses could put the
   model on CUDA 3.
2. *D51 put its margin on the weights.* `observed_correction` charged a repeat
   `observed * OBS_SAFETY`, on top of the 10% per-card headroom (`usable_bytes`). The weights are
   the file's own tensor bytes (less D73's host table) and cannot grow between loads, yet they
   carried 7.1 GiB of the 177B's 7.9 GiB "margin". Any load measured above `1 / OBS_SAFETY`
   (~91%) of usable capacity could never be planned again.
3. *A refusal after a correction named no window.* `_reject` derived `max_ctx_that_fits` as
   `budget = available - (total - kv)` at the refused window, from the corrected estimate; with
   10% on the weights the fixed cost alone exceeded the cards, so the answer was `None`.
   ClawChat's one re-ask at "the largest window that fits" could not fire and the turn fell
   through to a JIT load of the saved profile.

Numbers on the reference rig (3 cards, parallel 2, `kv_unified`, f16 KV): planner formula
~76.1 GiB at 98k and ~77.0 GiB at 131k; measured ~ formula x 1.032; usable capacity at the 10%
headroom 77.65 GiB, raw free 86.42 GiB. At 122k the child measured 79.2 GiB; D51 planned the
repeat at 79.2 x 1.10 = 87.1 GiB (its weights term alone 78.4 GiB), refused with no window named.

**Decision.**

1. **The saved placement is the walk's.** `_recommended_prep` reads the model's saved
   `device_override` and `allowed_devices`; `load_recommended`, `plan_recommended` and the MCP
   `load_recommended` share it (one `_decide_recommended`, D64).
   * A saved `device_override` makes that exact device set, in its saved order, the only mode
     offered (`placements.saved_override_mode`): its key is the matching hardware mode's
     (`[2, 3]` stays `dual_3090`), else `device_override`. It outranks `excluded_devices` and an
     allow-list exactly as on `/load` (D19/D59); leases still refuse it inside the walk, and
     because the override is the owner's own the lease advice is "clear it"
     (`override_chosen_by_server=False`). A `prefer_mode` naming any other mode is a 400 naming
     the override.
   * A saved `allowed_devices` bounds every mode, intersected with a request's bound. It is
     applied where D59 applies a request's -- the mode builder never sees the other cards -- so
     the modes are real modes over the permitted cards: no mode comes out empty, none twice, and
     `all_gpus` over `[0, 1, 2]` is the three-card set.
   * A request `allowed_devices` that excludes a card the saved override names stays the
     `/load` 400 (`_effective_allowed_devices`); a request bound disjoint from the saved one is
     the D59 400. Leases and `excluded_devices` behave as before.
   * The "already loaded" shortcut accepts a resident only on the saved override's cards (else
     within the bound); a resident standing off them is relocated, not handed back.
   * The response says so: a line in the plan's `notes` (and the dry run's), and on a refusal
     the same line in `suggestions`, `details.device_override` / `details.settings_allowed_devices`,
     and a message naming "the placement its saved device_override names". The dry run echoes
     `device_override`, and `allowed_devices` is now the bound actually walked.
2. **D51's margin is spent above the weights.**
   `corrected = clamp(weights + (observed - weights) * OBS_SAFETY, formula * 0.60, formula * 1.30)`,
   with `weights` the CURRENT formula's `estimate.weights_bytes` -- never the row's: rows written
   before D73 carry the host-resident table (32.8 GiB on the 177B) in `weights_bytes`. When the
   measurement is below the weights (the Gemma-4-E4B shape: the formula's weights are the term
   it disproves) the rule is the old whole-total one. `corrected_estimate` keeps the weights term
   exact and spreads the correction over the other terms in proportion; `scaled_estimate`'s
   uniform spreading is kept for the whole-total case. `ObservedCorrection.weights_bytes` says
   which rule ran, and the note says "the 10% margin covers the X MB above the W MB of weights,
   which are exact". The 177B at 122k: 71.3 + (79.2 - 71.3) x 1.1 = 80.0 GiB, not 87.1.
3. **A refusal walks the ladder down.** `Planner._largest_ctx_that_fits` replaces the
   subtraction: it walks `_CTX_LADDER` from the rung below the refused window and returns the
   first rung whose `_safe_estimate` -- corrected where a measurement of that exact configuration
   exists, the formula elsewhere -- fits the placement's usable bytes. Only rungs below the
   refused window: a measurement pins one window, and the formula may fit a LARGER rung, which a
   refusal must not hand back (ClawChat re-asks only below its own window). A rung whose formula
   is beyond what the band's floor could bring inside is skipped without a lookup, and the walk
   stops at the first fit, so the observation table is asked about one or two windows.
4. `LATEST_DECISION` 76; capabilities `load_recommended_saved_placement` and
   `max_ctx_that_fits_walk`.

**Consequences.**

* On the reference rig, a model whose owner pins it with a saved `device_override` stays on those
  cards whichever client loads it; ComfyUI's card is no longer reachable through load-recommended.
* D76 makes a repeat plannable whenever `measured <= weights + (usable - weights) / 1.1`: on the
  three cards, measured <= 77.07 GiB (formula <= ~74.7 GiB, about a 46k pool for this model). The
  whole-total rule admitted no repeat at all (77.65 / 1.1 = 70.6 GiB, below the weights alone).
  The 98k-131k windows the owner uses still measure above that (79.2-80.3 GiB charged against
  77.65 usable), so after one load of such a window a repeat of it is refused and the refusal
  names the largest smaller rung that plans -- typically one never measured, whose formula fits.
  That is the 10% headroom binding, not D51: the child fits the 86.42 GiB raw free with ~7 GiB to
  spare. Keeping 98k+ repeatable on three cards needs a smaller `planner.headroom_fraction` (about
  0.08 for 98k, 0.07 for 122k on this rig), which is the owner's call and is not changed here.
* The load-recommended walk still plans on a planner without the observation lookup (D64's
  documented "the placement agrees, the last megabyte may not"): the walk can choose a placement
  the real load then refuses on its D51 correction. With a saved override there is one mode, so
  the refusal (now carrying a `max_ctx_that_fits`) is the answer; with several modes the walk does
  not move on to the next mode. Not changed here.
* A corrected plan's margin (D63) is now `(OBS_SAFETY - 1) x (measured - weights)` -- about -2% on
  a weights-heavy repeat -- instead of a flat -9.1%; the whole-total case keeps -9.1%. The D69
  over-estimate bar still covers the uncorrectable band at every weight share.
* `max_ctx_that_fits` is never at or above the requested window any more; a refusal not about
  context (slots, a split's per-card share) can name a smaller rung that fits by total.
* `/profiles`, the catalog's per-mode rows and the parallel benchmark still use the plain hardware
  modes; only the load-recommended walk honours the saved placement.

**Tests.** `tests/unit/test_load_recommended_saved_placement.py`: the control (no saved placement,
headline pair), the saved override as the only placement in the real call and the dry run, its
saved order, a matching hardware mode's name, the `prefer_mode` 400, the `/load` 400 for a request
bound excluding an override card, a covering bound taking the override, the refusal naming it, a
resident off it relocated (and one on it handed back), a lease on an override card, an override
naming an excluded card agreeing with `/load`; a saved `allowed_devices` narrowing every mode
(`all_gpus` = three cards), intersected with a request bound, disjoint = 400, a one-card bound
leaving one mode, `excluded_devices` still narrowing it, a resident outside it relocated.
`tests/unit/test_mcp.py`: the MCP tool's two 400s. `tests/unit/test_planner_d76.py`: the
incident's arithmetic (80.0 vs 87.1 GiB), the whole-total fallback below the weights, the clamp,
the no-op tolerance, `corrected_estimate` keeping the weights; on a 64 GiB model pinned to three
cards: a repeat measured at 97.8% of usable plans again with exact weights and a viable split, a
pre-D73 row's weights figure never read (real database), a refusal naming a window that then
plans, a measured lower rung skipped, never a window at or above the refused one, the table
asked only about the refused window and the first fitting rung, `None` when nothing fits.
`test_planner_observed.py` / `test_planner_prediction_error.py`: the `measured x OBS_SAFETY`
pins now state they are the below-the-weights rule, beside weights-exact versions (plan, note,
margin band), and the uncorrectable-band walk runs at weight shares 0-95%.

## D77 -- The VRAM Tenant Protocol (vt.1) and the tenant registry

**Problem.** By D61 StudioForge was already the arbiter of the GPUs: leases (D43), the vacate ask
(D56), persistence across its own restarts (D61), one failure-code table for two services
(OPENCLAW-RIG.md). But every program that leased a card here was anonymous beyond a holder string,
and every one of them had re-derived the same client from the route docstrings: an image tenant's
lease module (adopt at boot, fail open, never force, a vacate route with a per-process token),
SpeechForge's `lease.py` (S3: class 2, never force; S16: on an unreachable StudioForge load only
onto a clearly free card), CrucibleForge's harness. Three implementations of one unwritten
contract, three places for it to drift, and an operator who could see *that* CUDA 3 was leased by
`speechforge` but not whether SpeechForge was up, what version it was, or where to look. The owner's
request on 2026-10-11 named the gap: a generic interface that lets DisPatch, an image-generation tenant and
StudioForge "operate independently but work in conjunction and juggle based on priority".

**Decision.** The contract is written down, versioned and named -- `docs/TENANTS.md`, the **VRAM
Tenant Protocol `vt.1`** -- and the server gains the one piece it lacked, a registry of who the
tenants are.

1. **The protocol is the existing lease plane, named.** Concepts (tenant, module, holder family,
   the three classes as `PRIORITY_CHAT` / `PRIORITY_AGENT` / `PRIORITY_BACKGROUND` -- a voice
   session is class 2, SpeechForge S3's reasoning adopted verbatim), the lifecycle (acquire, touch,
   release, expiry, restore), vacate (the callback body and headers, the drain budget
   `leases.vacate_timeout_s`, the cooldown, `lease_vacating` vs `lease_conflict` with
   `timed_out` / `undeliverable`), what StudioForge promises (no JIT placement onto a leased card; a
   busy resident is never interrupted; idle residents are weighed against the claim's class; a lease
   is never taken away), what a tenant must do (release its own stale leases at boot, never `force`,
   keep its footprint on its leased cards, honour a vacate within the budget, register, fail open
   only onto a clearly free card -- S16 is the reference), the exact HTTP contract with every code,
   and the one rule that is new in print: **StudioForge never starts or stops a tenant** (D79).
   Nothing in the lease semantics changed to write it; D43/D53/D56/D61 are cited, not amended.
2. **A registry** (`core/tenants.py`, `TenantRegistry`). Two sources merged by `name`: the
   operator's `tenants.registry` in config (`{name, family, kind, health_url, status_url,
   warm_url, default_priority, notes}`) and runtime self-registration, `POST /api/tenants/register`
   (`{name, family, kind, version, protocol, health_url, status_url, warm_url, vacate_url,
   default_priority, capabilities, notes}`). A declared row keeps the operator's identity (`kind`,
   `family`, `notes`, `default_priority`); the program may fill in its version, capabilities and
   where it can be reached, never promote itself to a module. `DELETE /api/tenants/{name}` removes a
   self-registered row and marks a declared one unregistered. Each row carries the tenant's slice
   of the lease book -- every lease whose `holder_family` is the tenant's `family` -- so "who is on
   CUDA 3 and are they up" is one read. `GET /api/tenants`, `/api/tenants/{name}`, and `tenants[]`
   on `/api/status`.
3. **Live health.** Every `health_url` is polled on `tenants.health_interval_s` (30 s) with
   `tenants.health_timeout_s` (2 s), concurrently, on the primary instance only: any 2xx is
   `healthy`, an answer that is not 2xx (a redirect included -- never followed) is `unhealthy`, no
   answer is `unreachable` with the exception's class name (never its text, D6), no URL is
   `unpolled`. A bounded `summary` lifts `status`/`state`/`ok`/`ready`/`version`/`loaded`/
   `can_serve`/`device` from a JSON body and nothing else. Transitions are logged once; a steady
   state is not. `last_seen` is the later of the last registration and the last healthy probe.
4. **The host rule (SSRF).** Every URL the registry stores is one this process will later call, so
   `netguard.py` closes the set of hosts: loopback in every spelling (`127.1`, `0x7f000001`,
   IPv4-mapped IPv6 -- the same list D56 taught the vacate check), the tailnet range
   `100.64.0.0/10`, and `tenants.allowed_hosts` (literals, or names compared verbatim). **DNS names
   other than `localhost` are never resolved** -- a name that resolves elsewhere later is the
   classic rebinding hole -- and `169.254.169.254` is refused like any other address. The rule
   applies to the config file at load (a `config.yaml` may not turn the server into a fetcher any
   more than a remote caller may) and to every registration (`400 tenant_url_refused`, naming the
   field). Probes and relays run with `trust_env=False`, no redirects, and `X-SF-Client:
   studioforge-tenants`.
5. **`kind: module` and the warm relay.** A module is an optional add-on the GUI shows and may
   *ask* to warm: `POST /api/tenants/{name}/warm` relays one `POST {requested_by, protocol}` to the
   module's own `warm_url` (30 s) and returns its status and summary; `400 tenant_not_warmable`
   for a plain tenant or a module without a URL, `502 tenant_unreachable` when it does not answer
   2xx. That is the whole of the control StudioForge has over a module (D79). `warm_url` on a
   `kind: tenant` row is refused in both the config and the registration.
6. **Auth and exposure.** `/api/tenants` joins `_ADMIN_MUTATION_PREFIXES`: registering,
   deregistering and warming take the same D32 gate as taking a lease (this machine, the PIN, a
   key); reads stay open. URLs travel only to `is_admin_caller`; a LAN reader sees `*_registered`
   booleans and `health_target` (`host:port`), exactly as `lease_view` treats `vacate_url`. The
   registering `peer` is stored like `holder_peer` (D55) and shown to nobody. The registry is
   in-memory: a restart loses self-registrations, which is why the protocol says "register at
   every boot" and why the operator's declarations live in config -- the row that must survive a
   restart is the operator's, and the program's half is a liveness fact that should be re-stated.
7. **Surfaces.** The Dashboard's **Tenants** card (name, kind, health chip, registered badge,
   version, class, cards and lease count, health clock, last seen; a **Warm** button on modules
   behind the same confirm dialog and `require_local_admin` as every other box-changing button);
   `sfctl tenants list`, `sfctl tenants warm <name>`, a Tenants table in `sfctl status`; the MCP
   read-only tools `gpu_tenants` and `gpu_leases` (23 management tools now; both mirror the REST
   rows with URLs withheld, as `server_status` withholds a vacate URL); `GET /api/capabilities`
   features `tenant_registry`, `tenant_protocol_vt1`; `config.example.yaml` carries SpeechForge
   (a module on `127.0.0.1:1236`) and an image-generation tenant commented out, loopback only.
8. **The SDK**: `packages/studioforge-tenant/` -- pure Python 3.12, `httpx` only, never imports
   `studioforge`. `TenantClient(url, holder, priority, vacate_url=, vacate_token=, api_key=)`
   with `acquire(devices="auto" | [n], *, min_free_gib, prefer, avoid, idle_ttl_s)` answering a
   value -- `Granted` / `Refused(code, retry_after_s, considered)` / `Unreachable` /
   `Unsupported` -- never an exception; `touch`, `release`, `ours`, `release_stale`, `touch_loop`
   (touches only on activity, ends when the lease is gone), `register` / `deregister`,
   `features` (D64 gating); and `vacate_asgi_route(token_matcher, on_vacate)` -- POST only,
   loopback only, constant-time token compare, a 64 KiB body cap, `202 {accepted, lease_id}`, a
   handler failure reported without its text. Its README says how SpeechForge and an image-generation tenant
   would adopt it; neither repository is changed by this decision.

**Tests.** `tests/unit/test_tenants.py` (the host rule table including every loopback spelling,
the tailnet bounds, the metadata address, verbatim-only names; the config section and its refusals;
registration, merge, deregistration, field-by-field validation; polling over `httpx.MockTransport`
with all four states, the summary bound, the never-followed redirect, the interval loop and a clean
stop; the warm relay and its two refusals; the REST gate from a LAN peer vs loopback, URLs withheld
from a LAN reader, `/api/status` carrying the rows, a state without a registry still answering;
the example config's two commented tenants). `tests/unit/test_mcp.py` (the two tools, their
read-only schemas, the vacate URL and token absent). `tests/unit/test_tenant_sdk.py` (the wire body
of every call, each server answer as its outcome value, stale release by family and never another
family's lease, the touch loop's cadence and its end, registration without the token, the ASGI
route's checks in order). `tests/unit/test_gui.py` pins `_warm_tenant_dialog` to
`require_local_admin`; `test_docs.py` counts 23 and 33.

## D78 -- `devices: "auto"`: the card chosen the way the grant judges one

**Problem.** A tenant that wants "a card" had to pick one itself and discover the answer by
refusal: SpeechForge walks `gpu.devices` in order and re-asks on a 503 or 409; an image tenant retries
up to three alternative cards after a 503. Each walk re-implements, badly, the judgement
`acquire_lease` already makes per card -- is a resident busy, is one pinned, is one a better class,
is the card leased -- and none of them can see free VRAM after the evictions the grant would make.
The result is several round trips per claim, each one evicting nothing and learning one fact.

**Decision.** `POST /api/leases` takes `devices: "auto"` (or no `devices` at all), with optional
`min_free_gib`, `prefer: [..]`, `avoid: [..]` and `exclusive: true`; the MCP `reserve_gpus` and
explicit devices are unchanged.

1. **One decision, the grant's own.** `choose_auto_devices` (`core/leases.py`) judges every card
   the probe reports with the rules `acquire_lease` applies after the fact: a card in `avoid` is
   out; a card any standing lease holds is out; a card with a busy or loading resident is out
   (D36); a pinned idle resident rules a card out unless `force`; an idle resident of a strictly
   better class than the claim rules it out unless `force` (D46 as D56 item 6 applies it -- an
   equal class is displaceable, exactly as on named cards); `min_free_gib` is measured against the
   probe's free bytes **plus the planner's own per-card estimate of each evictable idle resident**,
   because that is what the card will have once the grant has run. What remains is ranked: fewest
   evictions first (an empty card over one whose idle resident would have to reload later), then
   the caller's `prefer` order, then most projected free VRAM, then the lowest index. One card is
   chosen -- a lease is exclusive and a tenant that wants two asks twice or names them.
2. **Automatic placement never asks anyone to vacate.** D56 is for a claim on *named* cards; an
   ask for a card the asker did not need is noise, and a vacate's drain costs the holder real
   work. If the only cards left are leased by a worse class with a vacate URL, the answer is the
   book's `409 lease_conflict` saying so, and the tenant may name the card to invoke D56.
3. **The refusal is the code a tenant already reads, chosen by what stood in the way.**
   `503 model_busy` with `retry_after_s` when a busy resident did (waiting may help);
   `409 lease_conflict` -- the book's own phrasing, `Retry-After` and all -- when leases did;
   `409 lease_conflict` with `param: force` when only pins or better classes did;
   `507 insufficient_vram` when `min_free_gib` did; a 400 when `avoid` named every card; and
   `400 placement_unavailable` when the probe itself did not answer (name the devices). Every one
   carries `error.studioforge.considered`: one row per card with its `verdict` (`chosen`,
   `candidate`, `avoided`, `leased`, `busy`, `pinned`, `better_tier_resident`, `too_little_free`),
   `free_gib`, `reclaimable_gib`, `projected_free_gib`, `residents`, `evictions`, `detail` -- so a
   tenant can show its user why there was no card instead of "409".
4. **The grant is the same grant.** `acquire_lease_auto` computes the placement once and calls
   `acquire_lease` on the chosen card; a resident that became busy in between meets the grant's
   usual 503. The reply carries the chosen `devices` and a `placement` block with the same
   `considered` rows. `min_free_gib`/`prefer`/`avoid` beside explicit devices are a 400: they
   steer a choice, and there is none.
5. **`exclusive` is the marked seam.** A lease is a whole card; `exclusive: false` is
   `400 unsupported` naming the extension point (TENANTS.md §10). The partial-card share lease --
   "N GiB on card 3" -- was considered by SpeechForge's design (S3) and declined there because a
   speech model and an LLM on one card compete for compute as well as memory and the jitter has
   not been measured. When it is built, the request gains `reserve_gib`, the planner learns a
   per-card reservation, and nothing in a tenant changes but one field.
6. `LATEST_DECISION` 79 (with D79); capability `lease_auto_placement`.

**Tests.** `tests/unit/test_lease_auto_placement.py`: table-driven over fake GPU states and
resident tiers -- the empty-rig pick by free VRAM, an empty card over a fuller card with an idle
resident (and the reclaimable estimate in the row), `prefer` within an eviction class and never
over an empty card, `avoid`, leased/busy/pinned/better-tier verdicts with and without `force`, the
claim's class against idle residents at 1/2/3, `min_free_gib` after evictions, an owner resident
counting for nothing; the manager's grant on the chosen card evicting only there, each refusal's
code and `considered`, no vacate clock touched, the steering validations and the explicit-devices
400, the sick-probe 400; the route's `auto` and omitted forms with `placement`, the share-lease
400, the bad-word 400, a refusal with `considered` and `Retry-After`. `test_leases.py` and
`test_lease_vacate.py` untouched and green: explicit devices are byte-identical.

## D79 -- StudioForge never starts or stops a tenant

**Problem.** Once a server lists other programs with their health and offers a Warm button, the
next request is obvious: "start SpeechForge from the StudioForge tray", "restart the image gateway when it
goes unhealthy", "install the speech module from the Setup tab". Each of those turns StudioForge
into a supervisor of processes it did not write, with their launchers, virtualenvs, update paths,
crash loops and data directories -- the exact coupling the owner's request ruled out ("at the end
each of these should operate independently"), and the exact failure that took the image gateway down for
three hours on 2026-09-02 when an agent ran another program's launchers from the wrong place.

**Decision.** StudioForge **shows and asks; it never launches, stops, restarts, installs or updates
a tenant.** Concretely:

1. The registry stores where to *look* (`health_url`, `status_url`) and where to *ask*
   (`warm_url`, `vacate_url`). It stores no command line, no working directory, no launcher path,
   and the config model has no field for one.
2. A `module`'s only control is the warm relay -- one POST to the module's own endpoint, which the
   module may answer with "no". A module that is not running is `unreachable`, and the Tenants
   card, `sfctl tenants list` and the runbook all say the same thing: start it yourself.
3. A tenant's health is reported, never acted on: no restart on `unhealthy`, no kill on
   `unreachable`, no reclaim of a tenant's VRAM (D23 already promises foreign holders are never
   killed from here). The only thing StudioForge ever does about a tenant's state is release its
   leases when they idle out (D43) -- and that is the lease's clock, not a judgement about the
   process.
4. The symmetric rule holds for the tenants: the protocol gives them no route to start, stop or
   restart StudioForge, and the SDK has no such call. Each program keeps its own repo, port,
   launcher and update path; `vt.1` is only how they share the cards.
5. **Why the rule is written down rather than assumed.** It is the kind of boundary that erodes
   one reasonable feature at a time. A future "start module" button is a decision to supersede
   this one, to be argued in a D-entry of its own, not a PR that adds a `command` field.

**Surfaces.** `docs/TENANTS.md` (the rule in §0, §5 and §9), the Tenants card's note and warm
dialog text, `sfctl tenants list --help`, the runbook's tenant section, the MCP `gpu_tenants`
docstring, `TenantEntry`'s docstring. No code implements a launch, and `test_tenants.py` asserts
that the config model carries no command, launcher, argv or working-directory field -- the shape a
"start it for me" feature would need -- so adding one fails a test before it can be wired.

## D80 -- The tenant half of the protocol is `inference` scope, bound to the creating key

**Problem.** 2.0.0 classified every `/api/leases` and `/api/tenants` mutation `admin`
(`api/auth.py`, the D32 prefix list reused as the scope table). SpeechForge and an image tenant hold
`inference` keys, so taking a lease returned `403 permission_denied` on the first live rig that ran
2.0.0 with keys enabled. Handing every tenant an `admin` key would have fixed the symptom by making
each program able to rewrite the config, install engines and mint keys.

**Decision.** The calls a tenant makes *about itself* are `inference`: take, renew (`touch`) and
release a lease (a release is also the vacate acknowledgement), register and deregister. They are
listed in one place, `auth._TENANT_PROTOCOL_ROUTES`, and `required_scope` consults it before the
admin prefix list. Everything else under the prefixes stays `admin`, including the warm relay (the
server dials a URL a tenant registered) and any unclassified mutation. The D32 open-install gate
(`is_admin_mutation`) is untouched: with no credentials these routes still need this machine or the
PIN.

Because `inference` keys are now many principals sharing one route, **ownership is checked in the
handler**: a lease is stamped with `key:<id>` of the key that took it (`GpuLease.holder_key`, column
`gpu_leases.holder_key`, migration 010, never shown in any dump), a tenant row with the registering
key (in memory, like the registration). `auth.require_owner` lets an `admin` caller or the owning key
through and answers any other key `403 permission_denied` without naming the owner. A row with no
key owner (admin key, owner session, local caller, pre-2.0.1 lease) is administered by `admin`
callers only -- the safe default, at the cost that a lease inherited across the upgrade must be
released by an admin or left to idle out.

**Not done.** Binding by holder *name* instead of by key was rejected: the name is a string the
caller chooses. The MCP `reserve_gpus` / `release_gpus` tools keep their own policy
(`mcp_policy.py`); tenants use REST.

**Surfaces.** `docs/SECURITY.md` (scopes), `docs/TENANTS.md` §7, `CHANGELOG.md` 2.0.1,
`tests/unit/test_lease_scope_inference.py`.

**Amended in review (2.0.1).** Four gaps closed before release. (1) The MCP `release_gpus` tool is
`inference` scope and released any lease: it now runs the same owner check (`auth.owner_check`,
the caller's principal handed to the tool through `mcp_policy.current_principal`). (2) The D55
unload waiver accepted "same peer + `X-SF-Client` label"; on this rig every tenant is a loopback
peer, so one tenant's key could take another's lease-held models down. For a lease a live key owns
the proof is now that key or the lease's own vacate token (`mgmt_routes.lease_holder_may_act`). (3)
A lease `vacate_url` is a URL the server POSTs to -- the reason `/warm` stays admin -- so a non-admin
caller's must pass the tenant URL rule (loopback, tailnet, `tenants.allowed_hosts`). (4) "Admin
only" for a lease with no key owner left every tenant's pre-upgrade lease squatting its card: the
SDK's `release_stale` got `403`, and the next grant collided with the tenant's own ghost until the
idle TTL (or forever with `idle_ttl_s: null`). Such a lease -- and one whose key was since revoked,
and a registration whose key was revoked -- now also yields to the holder's D55 proof, the same
proof that already let that holder unload its models.

## D81 -- Locked out is recoverable from the filesystem; the CLI acts on the install that runs

**Problem.** On 2026-10-19 the owner could not get back into the control panel, and the tools that
should have fixed it did not. Two defects, both found on the rig the same day.

1. `studioforge users passwd` (and `keys`, `doctor`, `migrate`) resolve the data directory the way
   a server would -- `--config`, `SF_CONFIG`, `SF_DATA_DIR`, else `<checkout>/data`, else the platform
   directory. The service never uses that fall-through: the tray is started by the Startup launcher
   with an explicit `--config`, so its data lives wherever `autostart enable` / `local-env.bat` said.
   A plain `studioforge users passwd` from a terminal therefore changed a password in an empty,
   unrelated database, reported success, and the owner stayed locked out. There was also no way to
   delete an account, and no way back in at all for someone who had the files but no working login
   (the CLI needs the right data dir to be told, which is the thing nobody remembers).
2. The Serving tab was reported to have saved `server.cors_allow_credentials: true` next to
   `server.cors_origins: ['*']`. `Config` refuses that pair when it loads, so the file was valid
   YAML that `serve` would have refused to start on at the next boot (the live file was fixed by
   hand). On current main a single update carrying both keys is already refused by
   `apply_overrides` -- but with pydantic's raw dump as the message -- and the write itself
   (`Config.save()`) trusted whatever the in-memory model held: pydantic does not re-validate on
   attribute assignment, and the running config is deliberately not swapped for restart-required
   keys, so memory and disk can disagree. Nothing at the write stopped a file `serve` could not load.

**Decision.**

1. **The CLI finds the installed data directory** (`install_locator.locate`). With no `--config`,
   `SF_CONFIG` or `SF_DATA_DIR`: the directory of a *running* instance (a live pid in
   `.instance.lock`) wins; else the first existing candidate read from the installed Startup
   launcher (`StudioForge.vbs`: its `--config`, else its working directory), the systemd user unit
   then the system unit (`SF_DATA_DIR=` or `--config`), the checkout's `local-env.bat`; else the old
   default. Read-only: it parses a launcher and a lock file. It lives in `cli_commands._config`, the
   CLI's one loader, and in `config` -- **not** in `default_data_dir()`, so the server, the tray, the
   tests and every library caller keep exactly the resolution they had. `SF_NO_INSTALL_DISCOVERY=1`
   turns it off (the unit suite sets it for every test). Every command that manages credentials or
   touches the database directly (`users`, `keys`, `doctor`, `migrate`, `support-bundle`,
   `config check`) prints one line, on stderr so `--json` stays parseable, naming the data directory,
   the database and where the decision came from: `studioforge: acting on <dir> (from <source>);
   database <path>`. **A launcher is adopted only if it is ours**: its interpreter (the shim's
   `pythonw`, the unit's `ExecStart`) must live in the Python environment the command runs from, and
   the data directory must be owned by the current user; a foreign install is reported (directory,
   source, the `sudo -u <owner> env SF_DATA_DIR=...` form) and the command stops, asking for
   `--config`. Discovery runs only for the account-managing commands and `config`; `server`,
   `setup` and the model commands resolve the directory exactly as before.
2. **Account verbs, one noun.** `users list | add <name> | passwd <name> | delete <name>`; `add` is
   `create` under its other name. The password comes from `--password-stdin`, `--password-env VAR`
   or a hidden prompt, never from an argument. `delete` asks (or `--yes`), removes the row and the
   password hash (the panel session bound to that password dies with it; API keys are untouched,
   `keys revoke` them), refuses, without `--force`, a deletion that
   would leave no ENABLED account and no active admin key (`last_account`), and promotes the oldest
   enabled account to owner when the owner is removed. An account having existed is remembered
   (`<data>/.had-owner`, `AccountStore.had_owner_cached`, consulted by `auth_enforced` like
   `had_keys_cached`), so force-deleting the last account cannot reopen a running network-bound
   server. Keys already had `keys list | create | revoke`.
3. **`<data>/RESET_LOGIN`** (`login_reset`). A file in the data directory, read once by `serve`
   after the port check and before the bind rule: empty = a generated password for the owner;
   `name` = a generated password for that account; `name:password` = that password (the split is at
   the first colon). The account is created if missing and re-enabled if disabled. A generated
   password goes to `RESET_LOGIN.password`, owner-only, and never to a log or the console; the one
   log line names the account and the file. **The sentinel is deleted before anything changes**, and
   if it cannot be deleted nothing is applied, so it cannot replay however the start goes; a
   rejected reset (under ten characters) still consumes the file. It cannot be triggered over the
   network because nothing on a request path references it -- only `__main__.serve` imports the
   module, nothing watches the file while the server runs, and the tests pin both. Whoever can
   create a file in the data directory can already read the database and `cli.key`, so the sentinel
   widens nothing. An environment-variable form was rejected: a compose file keeps the variable, and
   "read once" would then mean "every start".
4. **`Config.save()` validates the whole model before it writes a byte** and raises `invalid_config`
   with the validator's own sentence (`server.cors_allow_credentials=true requires explicit
   server.cors_origins ...`) instead of pydantic's dump; `apply_overrides`, `load_config` and the
   panel's toast use the same wording. `load_config`'s error now ends with the command that explains
   it. **`studioforge config check`** validates `config.yaml` exactly as `serve` will, lists every
   bad key, names `config.yaml.bak` when there is one and exits 1; `studioforge config` and
   `config --path` are unchanged.

**Not done.** No `DELETE /api/users` route and no delete button in the panel: removing a login
is an operator action with the files in hand, and an HTTP route would be one more way to lock the
owner out. `keys` gained no `token` verb (the legacy `server.api_key` is deprecated and mirrored as
the admin key `legacy`; `keys revoke legacy` ends it). The related drift -- a restart-required key
saved to disk is not swapped into the running config, so the *next* unrelated save from memory
writes the old value back -- is real and untouched here; `save()` makes it write a loadable file,
not the file the owner meant.

**Surfaces.** README "Accounts and lockout recovery", `docs/deploy/docker.md`, `docs/SECURITY.md`,
`docs/RUNBOOK.md`, `docs/CLI.md` (generated), `CHANGELOG.md` 2.1.0, `tests/unit/test_users_cli.py`,
`test_login_reset.py`, `test_install_locator.py`, `test_config_check.py`.

## D82 -- A harmony model's markup never comes back as its own history, and a template problem is something an agent can fix

**Problem.** On 2026-11-06 a benchmark run against `unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-Q8_0`
(engine b11718) aborted the model: every multi-turn role-play case answered HTTP 500 `The model
produced output that does not match the expected peg-native format`, three in a row, and the tool
cases hit a second 500, `Function is not a bool value` at `{%- if param_spec['items'] -%}`. The
client had already tried `reasoning_format: "none"` per request, which changed nothing.

Both were reproduced on 2026-11-07 against a scratch `llama-server` of the same build:

1. **The 500 is self-inflicted, by D12's default.** llama.cpp's gpt-oss handler parses a reply with
   a strict PEG grammar (`<|start|>assistant` + optional analysis/commentary blocks + a final
   block) and THROWS when the text does not fit; nothing degrades to plain content. Under
   `--reasoning-format none` the handler returns `message.content` = the analysis block *with its
   tags* (`<|channel|>analysis<|message|>...<|end|>`) followed by the answer with its
   `<|start|>assistant<|channel|>final<|message|>` header dropped. A multi-turn client sends that
   back as the assistant turn; the template wraps it in a final-channel message and the engine
   tokenizes the markup as real control tokens, so the prompt's history shows answers that follow
   `<|end|>` with no header. The model copies the shape: by turn 3-4 it writes its reply straight
   after `<|start|>assistant`, and the parser throws. 7-turn session, temperature 0, seed 42: 500 at
   turn 4 under `none`; 7/7 under `deepseek` or `auto`. That is also why the client's
   `reasoning_format: "none"` did nothing: it was already the server's setting.
2. **The template crash is a request shape.** gpt-oss's template indexes `param_spec['items']` for
   an array parameter. When a tool sends `{"type": "array"}` with no `items`, a Jinja subscript on a
   missing key falls back to the attribute -- the dict's built-in `items` method -- and
   `{% if <function> %}` is an error in the engine's Jinja (Python Jinja returns a truthy bound
   method and fails one line later). The render dies before any token. OpenAI's API refuses such a
   schema outright.

**Decision.**

1. **Harmony models extract their analysis by default** (`core/harmony.py`). A model is harmony
   when its embedded template has `<|start|>`, `<|channel|>` and `<|message|>`, or its architecture
   is `gpt-oss`. With no per-model `reasoning_format`, and the global default `none`, the launch
   passes `--reasoning-format deepseek`; the model's own setting still wins, either way. The
   supervisor and the load-time log share one function, `effective_reasoning_format`, which also
   says why (`setting` / `harmony` / `default`). D12's reason for `none` -- an empty `content` when
   the budget is spent thinking -- does not hold here: a reply cut off mid-analysis comes back with
   the analysis text in `content` and `finish_reason: length` (measured), so a client still sees
   text.
2. **Harmony markup in assistant history is cut back to the answer** before the request reaches
   the engine (`repair_history`, called from `prepare_chat`, so `/v1/chat/completions`,
   `/v1/messages` and `/v1/responses` all get it). Text under no header -- including text after an
   `<|end|>` with no new header, the exact shape above -- is the answer; `analysis` bodies are
   dropped (harmony drops a finished turn's thought anyway) unless the message carries `tool_calls`
   and no reasoning of its own, where the thought moves to `reasoning_content`; a recipient-less
   `commentary` preamble stays in the answer (llama.cpp returns it as content too); a body addressed
   to a recipient (a tool call) is dropped. This repairs histories already stored by clients and
   covers a client that asks for `reasoning_format: none` per request. Only assistant turns, only
   harmony models.
3. **An array tool parameter with no `items` is sent on with `items: {}`** -- the same schema, "any
   item" -- for every model (`guard_tool_schemas`): a deep copy, nested schemas included
   (properties, anyOf/oneOf/allOf, items, additionalProperties, $defs...), the caller's object
   never mutated, nothing copied when nothing needs it.
4. **Two MCP tools make a template problem diagnosable and fixable by an agent.**
   `get_model_template` (read) returns the template a launch would use (`override` / `gguf` /
   `engine_default`), its sha256, whether it is harmony, the reasoning format (setting, effective,
   why) and `diagnostics`, static checks for failures seen on this rig: `harmony_reasoning_none`,
   `items_subscript`, `no_template`, `override_unreadable`. `set_model_template` (admin) writes a
   template override into `<data_dir>/templates/<model>-<sha8>.jinja` (content-addressed, never
   overwritten in place; size cap 256 KiB; must read `messages`; Python Jinja parse when available)
   and points `chat_template_file` at it, and/or sets `reasoning_format` (`default` clears it), or
   `reset=true` drops the override. Saved settings, so they apply from the next load; a running
   child is never touched. Refused for a preset-only virtual model (set it on the base) and while
   the model is being benchmarked. The names avoid "chat" because the control plane must not look
   like it offers inference (`test_no_inference_tool_exists`).
5. **An agent can ask for a newer engine, and StudioForge installs it** (owner, 2026-11-07: "a
   request to update the engine (MCP request, StudioForge updates)"). `check_updates` (read) puts
   the engine verdict (`recommended_tag`, `update_recommended`, `latest`, the channel, installed
   builds, loaded models still on another build) beside the app's own release check.
   `update_engine` (admin, destructive, `confirm=true` required) installs the channel's recommended
   build -- or a named `bNNNN` -- from the official ggml-org releases, smoke-tests it with a real
   micro-load, and only with `activate=true` and a passing test makes it the engine for new loads,
   pinned, with every saved `extra_flags` re-checked (the same path as `POST /api/engine/activate`).
   **Prebuilt assets only**: a build that would have to be compiled from source is refused over
   MCP. Loaded models are never touched; the previous build stays installed for an undo. The app's
   own self-update stays REST/CLI only: it restarts the server the MCP call is running in, and a
   source checkout (this rig) updates by git.
6. **gpt-oss is planned as the engine runs it: every other layer windowed.** The GGUF carries
   `attention.sliding_window` (128) and no pattern; llama.cpp sets the pattern in code
   (`src/models/openai-moe.cpp`, `load_swa_pattern(ml, 2)`: even layers windowed). The reader only
   built `swa_pattern` from a pattern array, so the planner charged all 24 layers full context --
   15,360 MiB of KV at 8 x 40,960 where the load used ~7,700, a -27% prediction error on every
   gpt-oss load (-33% at 8 x 73,728) -- and, not seeing iSWA, passed `--cache-reuse`, which the
   engine then disabled ("cache_reuse is not supported by this context"). `gguf.ARCH_SWA_PATTERNS`
   now mirrors upstream's hard-coded patterns, one verified row per architecture (gpt-oss only); a
   pattern array or scalar in the file still wins, as upstream. META_FORMAT_VERSION 7 -> 8 re-reads
   every header once. Laguna's window-without-pattern stays unsized (D69 §13): its upstream
   behaviour is still unverified.

**Not done.** No retry of a reply the parser rejects: the gateway does not know whether a retry is
safe for the client, and the cause above was the history, not chance. gpt-oss-20b also, rarely,
writes `<|channel|>final <|constrain|>...` (seen once in a coding case), which the same grammar
rejects; that one is upstream's. `GgufMeta.supports_thinking` still does not count harmony templates
(it would move gpt-oss onto the D14 thinking floor, a planning change this fix does not need). No
REST route for template text: REST keeps the raw `chat_template_file` setting, which must name a
path already on the box.

**Surfaces.** `core/harmony.py`, `core/chat_template.py`, `core/gguf.py` (`ARCH_SWA_PATTERNS`),
`core/supervisor.py` (launch flag), `core/manager.py` (load log), `api/openai_routes.py`
(`_repair_for_template`), `mcp/management.py` (`get_model_template`, `set_model_template`,
`check_updates`, `update_engine`; 27 management tools), `mcp_policy.py`, `capability_registry.py`,
the companion's fallback tool list, capabilities `harmony_reasoning_default`,
`harmony_history_repair`, `tool_array_items_guard`, `model_template_tools`, `engine_update_tools`,
`gpt_oss_swa_sizing`; `tests/unit/test_harmony.py`, `test_chat_template.py`,
`test_gguf_capture.py`, `test_mcp.py`.

## D83 -- Tensor split is measured for large models: hybrids may use it, and prefill pays for it

**Problem.** D38 made `--split-mode tensor` opt-in and refused it for hybrid (recurrent) models,
from one measurement: a 1.5B on two 3090s ran slower under tensor mode than under the layer split.
It said a 31B "may well win" and left that unmeasured. On 2026-11-12 the rig's NVIDIA driver went
to 621.14 (CUDA 13.5), which makes llama.cpp's `cuda-13.5` Windows builds usable, and the owner
asked whether anything got faster. It measured the two benchmark judges on the 5090 pair (CUDA 0,1)
with `llama-bench` / `llama-batched-bench` / `llama-perplexity`, each run under a lease:

| Qwen3.8-27B Q8_0 (hybrid), f16 KV | layer | tensor |
| --- | --- | --- |
| decode, 1 stream | 50.8 tok/s | 77.8 tok/s (1.53x) |
| decode, 8 parallel streams (aggregate) | 321 tok/s | 481 tok/s (1.50x) |
| prefill, 2k prompt | 6477 tok/s | 4343 tok/s (0.67x) |

| gemma-4-31B Q8_0 (iSWA) | layer, q8_0 KV (as served) | tensor, f16 KV |
| --- | --- | --- |
| decode, 1 stream | 44.2 tok/s | 70.0 tok/s (1.58x) |
| decode, 1 stream at 16k depth | 40.5 tok/s | 66.2 tok/s (1.63x) |
| decode, 8 parallel streams (aggregate) | 267 tok/s | 400 tok/s (1.50x) |
| prefill, 2k prompt | 5969 tok/s | 4726 tok/s (0.79x) |

- The driver and the newer build did nothing on their own: b12318 (`cuda-13.5`) against b12110
  (`cuda-13.4`, live), same cards, decode within 0.3% and prefill 1-4.5% slower; the Qwen judge
  decoded 51.3 tok/s single-stream in serving before the driver change, and `llama-bench` measures
  50.8 after. The tensor-mode gain is the same on both builds, so it was available and unused.
- Correctness. Qwen3.8 tensor against layer: KL divergence 0.0006, same top token 99.0%,
  perplexity within 0.2%. So the hybrid refusal is out of date on b12110. gemma-4-31B, evaluated the
  same way: tensor with f16 KV within 0.24% of the layer split's perplexity, tensor with q8_0 KV
  19% worse. So the unquantized-KV gate stays, now as a measured quality guard.
- MoE: b12110 runs gemma-4-26B-A4B in tensor mode, but slower (decode 293 -> 238 tok/s, prefill
  15.9k -> 9.5k). The MoE refusal stays, with that reason.
- FP8 KV (`f8_e4m3`, new in b12274) is not a speed win here: on b12318, gemma-4-31B's 8-stream
  decode drops from 267 to 172 tok/s with it against q8_0. Not added to `KvCacheType`.

**Decision.**

1. A hybrid model may use tensor mode when the active engine's tag is `b12110` or newer
   (`supervisor.TENSOR_SPLIT_HYBRID_MIN_BUILD`, `engine_build_number`). The check moved from the
   model-only `tensor_split_model_blockers` (which the benchmark uses to choose which modes to offer)
   to a new engine-aware `tensor_split_hybrid_blocker`, called by `tensor_split_blockers`. So the
   benchmark now offers `-tensor` modes for hybrids, and the launch decides per engine. On an older
   build, or one whose tag is not `bNNNN`, the refusal stays and names the build to update to.
2. The throughput estimate charges tensor-mode prefill `TENSOR_PROMPT_FACTOR = 0.73` of the layer
   arithmetic, the median of six measurements between 0.62 and 0.92 (2k prompt, 16k depth and eight
   parallel 1k prompts, both models, unquantized KV). Decode was already right: the max-of-devices
   rule plus `T_TENSOR_SYNC_S` predicts 1.47x and 1.52x against the measured 1.53x and 1.52x (same
   KV type in both runs).
   `ESTIMATOR_VERSION` is not bumped: the layer estimate is unchanged byte for byte, and bumping
   would throw away every calibration row. `basis.tensor_prompt_factor` shows the factor used.
3. Nothing switches by itself. `layer` stays the default and `auto` still means "tensor when every
   gate passes". Tensor mode trades prefill for decode, so it pays for generation-heavy work (judges,
   long reasoning, chat whose prompt is mostly cached) and costs on cold long prompts. It is a
   per-model `split_mode` setting, and a model that is to use it needs `kv_cache_type` f16 (twice
   the KV bytes of q8_0).

**Live check.** Through the live 2.3.0 server (which already allows tensor mode for a non-hybrid
model with f16 KV), a temporary virtual copy of gemma-4-31B with `split_mode: tensor`, f16 KV,
49152 tokens x 4 slots on [0,1] loaded in 13 s and decoded 64.9 tok/s (greedy, 300 tokens). The
planner predicted 55,335 MiB and the load used 54,492 MiB (-1.5%). **Per card it did not match:**
CUDA0 used 29,950 MiB against 27,470 planned (+2.5 GiB) and CUDA1 24,542 against 27,865 (-3.3 GiB).
Tensor mode puts more on the first device than the `--tensor-split` proportions say. The 7%
headroom absorbed it here.

**Not done.** The planner still prices tensor-mode VRAM per card exactly like the layer split.
One load is not enough to model the skew; until it is modelled, a tensor plan that fills CUDA0 to
within ~2.5 GiB could fail to load there. D51's observed correction keys on the total, not the
split mode or the card, so it neither catches the skew nor stays out of layer-mode plans of the
same model and card count. The 3090 pair was not measured
(CUDA 3 was leased); D38's 1.5B is still the only 3090 data point. Capability `tensor_split_hybrid`
lets a client tell a D83 server from an older one, which refuses the same request.

**Surfaces.** `core/supervisor.py` (`TENSOR_SPLIT_HYBRID_MIN_BUILD`, `engine_build_number`,
`tensor_split_hybrid_blocker`, MoE reason text, KV-gate note), `core/throughput.py`
(`TENSOR_PROMPT_FACTOR`, `basis.tensor_prompt_factor`), `core/benchmark.py` (hybrids offered
tensor modes), `core/capabilities.py` (`tensor_split_hybrid`, the `tensor_split` note),
`core/manager.py` and `mcp/management.py` docstrings, docs `ENGINE-FEATURES.md`, `LIMITATIONS.md`,
`BENCHMARKING.md`, `OPENCLAW.md`; `tests/unit/test_supervisor_features.py`, `test_throughput.py`,
`test_benchmark.py`.

## D84 -- The lease kind table ships generic families, and an operator names their own

**Problem.** The descriptive lease `kind` (D53) tells a client what to do about a lease that holds
the cards it wanted: `benchmark` means stand down, `render` and `agent` mean wait and re-ask. It is
looked up by the holder's family in a built-in table, and that table named specific programs from
the reference rig. A public build should not carry the names of one operator's private programs.
And an operator with programs of their own had no way to describe them: an unknown family reads as
`other`, which the MCP guidance does not tell a client how to handle.

**Decision.**

1. The built-in `LEASE_KINDS` keeps only generic families: `benchmark`, `crucibleforge`
   (benchmark); `imagegen`, `comfyui` (render); `openclaw`, `agent` (agent). Anything else is
   `other`, as before.
2. New config key `leases.holder_kinds` (family -> `benchmark` | `render` | `agent` | `other`,
   default empty) is merged over the built-in table and may also re-describe a built-in family. Keys
   are lower-cased and must be a possible family (letters, digits, `.` and `_`; a holder's family is
   the part before its first `-` or `:`), so a key that could never match is refused when the config
   loads instead of silently doing nothing. It is installed when the app is built
   (`leases.configure_holder_kinds`) and is in `RESTART_REQUIRED_KEYS`.
3. Still descriptive only: nothing preempts or places on the kind (D43, D53).

**Upgrading.** An install whose own tenant leased under a family the old table knew, and no longer
does, gets `kind: other` for those leases until it adds the family to `leases.holder_kinds` with
the kind it had (`render` for an image server). Capability `lease_holder_kinds` names the key.

**Surfaces.** `core/leases.py` (`LEASE_KINDS`, `LEASE_KIND_VALUES`, `configure_holder_kinds`,
`lease_kind`), `config.py` (`LeaseKind`, `LeasesConfig.holder_kinds`, `RESTART_REQUIRED_KEYS`),
`api/app.py`, `config.example.yaml`, generated `docs/reference/settings.md` and
`docs/contracts/settings-schema.json`, capabilities `lease_holder_kinds`;
`tests/unit/test_lease_holder_kinds.py`, and the lease tests' example holder renamed to `imagegen`.

## D85 -- A no-GPU staging mode: stub children, a fake VRAM ledger, nothing touches a card

**Problem.** Every multi-card behaviour of this round (leases, the walk, virtual copies, the stock
llama-server surface) had to be proven end to end before it reached a rig whose cards are in use
around the clock, and the only way to run the product was against real GPUs. A fake GPU probe
existed (`gpu.backend: fake`, `SF_FAKE_GPUS`), but its free memory never moved when a child started,
and the only stub child lived inside `tests/unit/test_supervisor.py`, unreachable from a real
`serve`. A staging instance had to download an engine and load real weights.

**Decision.**

1. `engine.stub` (`SF_ENGINE__STUB`, default `false`) launches
   `studioforge.testing.stub_llama_server` for every load instead of `llama-server`. `ensure_engine`
   and the boot check are satisfied by a synthetic `stub` `EngineInfo` (its `--version`, `--help` and
   `--list-devices` come from the stub): no download, no install, no `active.json`.
2. It cannot switch on by accident: start-up refuses `engine.stub` unless the GPU probe is the fake
   one, logs `engine_stub_mode` at WARNING, and `/health.build` reads `<sha>+stub`.
3. `FakeGpuProbe` keeps a child ledger. The supervisor charges a ready stub child to it (the plan's
   per-card bytes, or `--stub-vram-mib` in the plan's proportions) and credits it back on exit or
   crash; `measure_child_vram` reads the ledger, so `GET /api/gpus` shows free memory move and D51
   observation rows are written.
4. The stub is stdlib only. It parses the real `llama-server` argv and answers `/health`, `/props`,
   `/slots`, `/metrics` (`llamacpp:*`, counters advance per request), `/tokenize`, `/detokenize`,
   `/apply-template`, `/completion`, `/v1/completions`, `/v1/chat/completions` (streaming too),
   `/v1/embeddings`, `/embedding`, `/infill`, `/reranking` and `/lora-adapters`
   deterministically: text is a pure function of the prompt and `seed`. Pacing (`--stub-tps` /
   `SF_STUB_TPS`) is off by default; set it to see busy slots and tok/s.
5. The supervisor unit tests run the same stub as their fake child (`test_supervisor.FAKE_CHILD`
   is a shim to it), so one implementation serves tests and staging.

**Not done.** The stub proves the plumbing, not a real card's arithmetic; real-GPU staging stays the
test for memory behaviour. Fake cards do not yet carry D89's `uuid` / `pci_bus_id` / bandwidth
(null). The unit suite's in-process native stub (`tests/unit/native_stub.py`, D90) is a second stub
to unify later.

**Surfaces.** `testing/stub_llama_server.py` (new), `core/engine.py` (`stub_mode`, `stub_info`,
`stub_features`, `launch_prefix`), `core/gpu.py` (`FakeGpuProbe.attach_child` / `release_child` /
`child_vram`), `core/supervisor.py` (`stub_children`, ready/exit ledger hooks), `core/manager.py`
(`measure_child_vram`), `build.py` (`mark_stub_engine`, `+stub`), `api/app.py`, `config.py`
(`EngineConfig.stub`), `config.example.yaml`, `docs/DEVELOPMENT.md` "No-GPU staging", generated
settings docs; `tests/unit/test_stub_llama_server.py`, `test_engine_stub_mode.py`,
`test_fake_vram_ledger.py`, `test_stub_staging_smoke.py`, `test_supervisor.py`.

## D86 -- A virtual record has its own names only, and a resident one cannot be pulled out from under its instance

**Problem.** A review of the multi-card paths (2026-11-09) found virtual records (copies and
personas) wrong in six ways. A copy inherited its base's `publisher`/`repo`, and aliases were
claimed in sorted-id order, so a copy whose id sorted before the base took `repo`,
`publisher/repo` and the trimmed forms: PATCH, DELETE and JIT loads by those names acted on the
copy. A new virtual id was checked only against non-virtual ids, so it could shadow another
model's short alias. Deleting a base with a resident own-server copy was not blocked (the copy's
row went, its instance ran on unreachable); `DELETE /api/virtual-models/{id}` while resident
answered 200 and orphaned the instance; reverting a resident copy's settings to the defaults made
`serving_record` return the base while the copy's instance stayed up. `POST /api/virtual-models`
read only `ctx_size` and `kv_cache_type` and silently dropped `device_override`,
`kv_cache_type_v`, `priority` and the rest, and a re-POST overwrote a live copy. A base delete left
its copies' settings rows behind for a later copy of the same id to inherit, and `refresh_ttl` /
`request_ttl_cap` looked up the record's own id instead of the one that serves it.

**Decision.**

1. A virtual record is reachable by its full id and its own name only; it never takes the base's
   repo-level aliases, and real models claim aliases before virtual ones.
2. Creating a virtual id equal to any existing id or alias is refused: 409 `model_id_conflict`,
   with `studioforge.colliding_model_id` naming the owner.
3. Deleting a base, deleting a virtual, re-POSTing an existing copy, or reverting an own-server
   copy's launch settings to the defaults while its instance is resident is refused with 409
   `model_loaded`: unload first.
4. `POST /api/virtual-models` accepts every launch setting, at the top level or in `settings{}`,
   validates them like a settings save before anything is written, and reports names it does not
   know in `ignored_fields` (additive: an unknown name is not a 400).
5. A base delete removes its copies' settings rows; a new virtual id starts from the defaults.
   `refresh_ttl` and `request_ttl_cap` resolve the serving record.

**Not done.** `model_loaded` is 409 on these routes and 400 in the catalog's downloader entry; the
revert guard covers the REST settings save, not yet the GUI and MCP save paths.

**Surfaces.** `core/registry.py` (alias order, `_id_conflict`, `_validate_settings`,
`_persist_settings`, cascade), `api/mgmt_routes.py` (`create_virtual_model`,
`_virtual_launch_fields`, `refuse_serving_flip_while_resident`, `delete_model`),
`core/manager.py` (`refresh_ttl`, `request_ttl_cap`), `error_catalog.py` (`model_id_conflict`),
`docs/LIMITATIONS.md`, generated errors docs, capabilities `model_id_conflict_code`,
`virtual_model_launch_fields`; `tests/unit/test_virtual_copies.py`, `test_registry.py`.

## D87 -- A lease's models are its holder's, and the load path honours the lease

**Problem.** The 2026-11-09 multi-card review found the lease and the load path disagreeing about
who owns what. A grant on [2,3] naming a base stopped a resident `base@b` copy on those cards as an
idle non-owner, and the reply did not say so (A-1). A holder that took a lease naming X and then
called `load_recommended(X)` could land X on other cards, leaving the lease empty and X an ordinary
resident the next grant evicts (A-2). Another load's eviction ladder could stop a model a lease
names, and stopped victims that freed nothing on the target cards (A-9). Any load in flight refused
a grant on unrelated cards with 503 (A-10). `devices: "auto"` picked exactly one card and ignored
`planner.excluded_devices` and the owner's placement (A-14). Release and expiry left the lease's
models resident, with no way to ask otherwise (A-22). Docstrings said a grant loads the model; it
never did (A-11). The MCP `reserve_gpus` lacked the REST options and MCP leases were unowned (A-21).

**Decision.**

1. The models a lease names are its holder's. A grant naming a base keeps a resident
   `<base>@<tag>` copy on the wanted cards and names it in the lease (`adopted`). The planner's
   eviction never stops a model another lease names, and only stops models that free VRAM on the
   target cards (the transient-OOM retry follows the same rule).
2. `load_recommended` walks the cards of a lease that names the model (a saved `device_override`
   still wins), and the dry run agrees. `lease_id` on `POST /load`, `/load-recommended` and
   `GET /plan-recommended` (and the MCP load tools) binds the load to a lease the caller holds;
   another key's lease is 403 (D80 ownership).
3. A grant is refused only by an in-flight load whose planned cards overlap.
4. `devices: "auto"` honours `excluded_devices` and the named models' saved placement and takes
   `count` cards of one `class_key`.
5. The grant reply lists `evicted` and `adopted`. Release and expiry unload the lease's idle models
   on its cards (owner decision F-2); `DELETE /api/leases/{id}?unload=false` keeps them; the
   benchmark's own leases are unchanged. A grant reserves; it does not load.
6. Lease records carry the Kubernetes Lease names (`holder_identity`, `lease_duration_seconds`,
   `acquire_time`, `renew_time`, `lease_transitions`, `allocation.devices`) beside equal-valued
   legacy keys. `PATCH /api/leases/{id}` renews; `POST .../touch` stays as a deprecated alias with
   `Deprecation` and `Link` headers.
7. A 409 keeps `error.code: lease_conflict` and its exact words; `error.studioforge.code` names the
   case: `lease_outranked`, `resident_outranks`, `resident_pinned` or `lease_conflict`. A slot 507
   carries `requested_parallel`; a 503 `model_busy` row carries `in_flight`.
8. MCP `reserve_gpus` takes `auto`, `min_free_gib`, `prefer`, `avoid`, `count` and `model_ids` and
   binds the caller's key; `release_gpus` takes `unload`; new `renew_lease` and `touch_lease`
   (29 management tools, 39 through `sfctl mcp`).

**Not done.** `allocation.devices[].uuid` is null until the probe reports card uuids (D89 adds
them). The panel's "Release lease" button does not yet say it unloads. A walk refusal does not yet
carry `max_parallel_that_fits` beside `requested_parallel` everywhere (D88 adds it to the walk).

**Surfaces.** `core/leases.py` (field aliases, `class_key`, `choose_auto_devices` count),
`core/manager.py` (grant/adopt/evict, `release_lease(unload_owned)`, `_loading` planned devices,
`lease_id` plumbing), `core/planner.py` (`_evictable`, the two victim loops),
`api/mgmt_routes.py` (lease and load routes, `PATCH /api/leases/{id}`), `api/auth.py`
(PATCH is tenant-protocol scope), `mcp/management.py`, `mcp_policy.py`, `capability_registry.py`,
`error_catalog.py`, the `sfctl mcp` tool count, docs `TENANTS.md`,
`BENCHMARKING.md`, `OPENCLAW*.md`; capabilities `lease_ownership`, `lease_bound_loads`,
`lease_release_unloads`, `lease_k8s_fields`, `lease_auto_count`, `lease_refusal_codes`;
`tests/unit/test_lease_ownership.py`, `test_leases.py`, `test_lease_vacate.py`, `test_mcp.py`,
`test_companion.py`.

## D88 -- The walk is the load: one D51 history, margins, a slot step-down, a card-class key

**Problem.** The load-recommended walk, its lease-free twin and `/profiles` each planned with a
bare `Planner(config, probe)` that had no `observation_lookup`, so the walk priced every placement on
the formula while the real load, planned by the main planner, applied the D51 correction on top
(A-3). Measured 2026-11-09: a 6-slot plan on a 24 GiB pair (33.8 GB Q8, 16384/slot, q8_0) measured
about 1% under its estimate; D51's 10% band put it 0.03 GiB over usable, the load was refused, and
nothing stepped down to 5 -- the retry ran only on `gpu_leased`. A fit response carried no usable,
needs or margin, no alternatives and no "most slots at this context" (A-8), so a client could not
see "refused by 0.03 GiB" coming. Slot sizing read live usable VRAM only, ignoring the eviction
credit the fit was decided with (A-13). And the D51 key named the device COUNT only: a correction
learned on a 32 GiB pair was spent on a 24 GiB pair, a layer and a tensor split shared one row, and
a replaced GGUF under the same id inherited the old correction; a fresh copy had no history (A-12).

**Decision.**

1. Every walk planner shares the main planner's observation lookup and sink
   (`Planner.sibling`, `ModelManager._walk_planner`), so the dry run prices what the real load is
   charged.
2. Fit and refusal bodies carry `needs_bytes`, `usable_bytes`, `margin_bytes` (and per card),
   `observed_applied`, `formula_bytes` / `observed_bytes`, `headroom_fraction`,
   `max_parallel_that_fits` (always) and `alternatives` (every slot count up to the first miss,
   most first). `estimate_bytes.total` in plan-recommended is the corrected total; the formula
   figure is `formula_bytes`.
3. A real-load `insufficient_vram` re-walks once with `max_slots = refused - 1`, never below
   `min_slots`, and notes the miss on the plan; a refusal that cannot step down carries
   `requested_parallel`, the first load's numbers and the walk's `alternatives` beside the
   planner's own message.
4. Slot sizing uses the capacity the fit was decided on (`LoadPlan.usable_bytes_per_gpu`), eviction
   and preemption credit included.
5. The D51 key adds `class_key` (the placement's card classes, `<arch>-<GiB>g` sorted and joined
   with `+`), `split_mode` and `gguf_size` (migration 011, `SCHEMA_VERSION` 11; owner decision F-6).
   Older rows are legacy matches used only when no exact row exists. A virtual copy with no adapters
   or draft borrows its base's rows.
6. `load_dry_run` / `load_route_for` back `POST /models/load?dryRun=true` (D90).

**Not done.** The planner still prices tensor-mode VRAM per card like the layer split (D83);
`placements.py`'s own bare planner should become a sibling; speed is not yet in fit responses.

**Surfaces.** `core/planner.py` (`sibling`, `observation_pass`, `fit_margin`, `device_class_key`,
`placement_class_key`, the D51 key), `core/manager.py` (`_walk_planner`,
`_step_down_after_refusal`, `_slot_refusal`, margin fields, `load_dry_run`, `load_route_for`),
`core/catalog.py` (`slots_for_plan` capacity), `db.py` + `migrations/011_observation_device_class.sql`,
`types.py` (`LoadPlan` margin fields), `api/mgmt_routes.py`, docs `CATALOG.md`, `LIMITATIONS.md`;
capabilities `plan_margin`, `load_recommended_step_down`, `observation_class_key`;
`tests/unit/test_planner_fit_margin.py`, `test_planner_observation_key.py`,
`test_slots_unified_pool.py`, `test_cli_commands.py`.

## D89 -- Card facts in GPU Feature Discovery names, and cards grouped by class, never by name

**Problem.** A GPU record carried `index`, `name`, total/free/used bytes, utilization, temperature
and compute capability -- no uuid, no PCI bus id, no bandwidth, no class -- so a client grouping
"alike" cards had to match marketing names. The throughput table knew three cards by name and fell
back on VRAM alone (>= 30 GiB is a 5090, >= 23 GiB a 3090), so a 48 GB workstation card was priced
as a 5090; `hardware_modes` built `dual_*` from the top two classes by index, with no three-card
mode and no single for a second class (A-19). A portability risk for every box that is not the
reference rig.

**Decision.**

1. GPU records carry the NVIDIA GPU Feature Discovery names -- `uuid`, `product`, `memory_mib`,
   `memory_free_mib`, `compute_major` / `compute_minor`, `family`, `pci_bus_id`, `driver_version`
   -- and `studioforge{class_key, memory_bandwidth_gbps, class_label}`. Legacy fields stay. NVML
   static facts are read once per card and each degrades to null on its own.
2. `class_key` is `<arch>-<GiB>g` (`sm_120-32g`, `gfx1100-24g`), never a marketing name or an
   index; clients group cards by it. The lease auto placement (D87) and the D51 key (D88) use the
   same formula and trust the card's own value.
3. Bandwidth = NVML memory bus width x max memory clock x 2 / 8. The throughput table resolves by
   name, then measured bandwidth, then `class_key`, then a bounded VRAM band (30-36 GiB, 23-26
   GiB); anything else is the pessimistic unknown profile, labelled by its `class_label`.
4. `hardware_modes` gives a `dual_<class>` for every class with two cards, a three-card mode,
   `all_gpus`, `single_<best>` and a single for a lone card of another class; known cards keep
   their slugs (`dual_5090`), others are named by `class_key`.
5. `/metrics` adds the OpenTelemetry `hw_gpu_memory_{usage_bytes,limit_bytes,utilization_ratio}`
   gauges (labelled by uuid); the `studioforge_` gauges stay as aliases.
6. A no-GPU staging card (D85) takes these facts from `SF_FAKE_GPUS`; a missing `uuid` /
   `pci_bus_id` is synthesized from the index, bandwidth never is.

**Not done.** `hf_meta._gpu_class` keeps a duplicate class rule; MCP output schemas must allow the
extra GPU fields when they arrive.

**Surfaces.** `types.py` (`GpuInfo` fields and computed GFD names), `core/gpu.py` (NVML static
facts, `SF_FAKE_GPUS` facts), `core/throughput.py` (`GPU_PERF_BY_CLASS_KEY`, `gpu_perf_of`),
`core/placements.py` (mode families), `core/metrics.py`, `api/mgmt_routes.py` and
`mcp/management.py` GPU summaries, `docs/CATALOG.md`, `docs/DEVELOPMENT.md`; capabilities
`gpu_card_facts`, `hardware_mode_families`, `hw_gpu_memory_metrics`;
`tests/unit/test_gpu_card_facts.py`, `test_gpu.py`, `test_placements.py`, `test_mcp.py`.

## D90 -- A clean superset of stock llama-server: router vocabulary, native routes, identity

**Problem.** A client written for stock `llama-server` -- or one that probes "an OpenAI-compatible
server on :1234" -- could not use StudioForge as one. The router vocabulary b12110 ships
(`GET /models` with `status.value`, `POST /models/load|unload`, `?autoload`) did not exist; the
per-model native routes (`/props`, `/slots`, `/tokenize`, `/completion`, ...) were reachable only
on a child's internal port; nothing told StudioForge apart from llama-server, LM Studio or vLLM, and
a response did not say which model and engine produced it. Management errors had one envelope with
no standard form, and the StudioForge-specific spellings that now have standard twins were not
marked as aliases.

**Decision.**

1. The root surface of llama-server b12110 -- `GET /models`, `POST /models/load` (with
   `?dryRun=true`) and `/models/unload`, `?autoload`; `/props`, `/slots`, `/tokenize`,
   `/detokenize`, `/apply-template`, `/completion`, `/infill`, `/embedding`, `/reranking` --
   forwards to the selected child unchanged; only `/props` gains a `studioforge` block. Verified
   against the b12110 README: `status.failed` / `exit_code` live inside `status`; the child
   ignores an unknown `model` in a body.
2. The model selector is the body's `model`, then `?model=`, then `X-SF-Model`; with none, the one
   resident model able to serve the route, else `models.default_model`, else 400
   `model_required`. GET natives never load unless `?autoload=true`; `?autoload=false` on a POST
   is 404 `model_not_loaded` instead of a just-in-time load.
3. `POST /models/load` is routed by `ModelManager.load_route_for` -- the one rule its dry run uses
   too (`load_dry_run`, D88): a body that places the model (`devices`, `parallel`, a KV type, or
   `force`) or names no `context_length` is the explicit load, a window alone is the strict walk.
   `lease_id` (body or query) binds it to a lease the caller holds, as on the per-model routes
   (D87). The dry run answers with `dry_run: true` and `dry_run_of`.
4. KServe `/v2/health/live|ready` and `/v2/models/{id}/ready`; `/health.product ==
   "StudioForge"`; a public `GET /api/capabilities?brief=true` (product, version, features,
   decisions only; `server.public_capabilities_brief`, owner decision F-5).
5. `Server: StudioForge/<version>`, `X-Request-Id` (a sane client id echoed), `X-SF-Model` and
   `X-SF-Engine` on every response a model produced (`server.identity_headers`, default on, F-7).
6. RFC 9457 `application/problem+json` on management routes by `Accept` negotiation only (F-9);
   the legacy `error{}` envelope stays the default.
7. `Deprecation` + `Link: <docs/MIGRATION.md>; rel="deprecation"` on the old load / plan / unload
   aliases and the lease `touch` (F-10; no `Sunset` yet). `/v1/models` gains `status`,
   `architecture` (modalities), `meta`, `studioforge.loaded_instances` and `?loaded=true`.

**Not done.** The request id is not yet handed to the supervisor's in-flight record; native
`/completions` 404s without a custom fix text; identity headers are not on an unhandled 500;
`POST /slots/{id}?action=save|restore|erase` is not mounted. `tests/unit/native_stub.py` is a second
stub child beside D85's.

**Surfaces.** `api/native_routes.py`, `api/identity.py`, `api/problem.py` (new), `api/app.py`,
`api/openai_routes.py`, `api/admin_routes.py`, `api/auth.py` (public paths, inference natives),
`__main__.py` (`server_header=False`), `config.py` (`server.identity_headers`,
`server.public_capabilities_brief`), `config.example.yaml`, `settings_schema.py`,
`error_catalog.py` (`model_required`, `model_not_loaded`, `tool_call_parse_failed`,
`context_exceeds_training`), `core/manager.py` (`load_route_for` `force`, `load_dry_run`
`lease_id`), `core/capabilities.py` (`brief_report`), `capability_registry.py`, `docs/API.md`,
generated contracts; capabilities `router_models_api`, `native_routes`, `model_selector`,
`identity_headers`, `health_product`, `capabilities_brief`, `kserve_v2_health`, `problem_json`,
`autoload_param`, `deprecation_headers`; `tests/unit/test_native_routes.py`,
`test_router_routes.py`, `test_identity_headers.py`, `test_problem_json.py`.

## D91 -- Several instances of one model, by default: a second holder never replaces the first

**Problem.** One model id was one llama-server child, so two holders of the same model fought over
one instance. Live, 2026-11-14 02:10: holder A served a 27B Q8 on [2,3] with three streams; holder B
leased [0,1] naming the same id and unloaded it. The unload route passed
`force=may_unload_lease_held(...)`, and `lease_holder_may_act` accepted "the owning key" first --
every bench run on the client shares ONE inference key, so B counted as A and the unload ran as a
forced one: A's streams died, and A's next request JIT-reloaded the id on the default ladder
(262144 x 1 slot). A copy needed a persistent virtual model, a registry edit and a settings PATCH
per copy, with parity the client's burden (B.1).

**Decision.**

1. **Instances under a lease.** `POST /api/leases` (and MCP `reserve_gpus`) take
   `instances: [{model, count?, gpus?, tag?, launch?, load?}]` (Triton's `instance_group` shape).
   A copy is `<model>:<n>` -- LM Studio's instance identifier, the base being the plain id -- or
   `<model>@<tag>` (the virtual-copy convention; a tag with `count > 1` numbers its copies `<tag>1`,
   `<tag>2`). The id works in `model` on every OpenAI-shape and native route. Numbers start at 2 and
   are **not reused within a server run** (one counter per model, kept above every id restored from
   persisted leases) -- a deliberate change from the brief's "smallest free integer, gaps reused",
   so that a late request for a released `X:2` always gets 404 `instance_not_found` and never
   reaches a new holder's copy. A tag is reusable when a new lease asks for it explicitly
   (reproducible names across runs). A numbered id is assigned, and a tag re-checked, synchronously as the copy
   is made, and the registry and the lease book both refuse an id another lease holds, so two
   grants racing (or a grant and a bound load) never share one. A taken id or alias (the judge's
   persistent `...@b` included) is 409 `instance_id_conflict`.
2. **Parity is the server's.** An instance's record is a deep copy of the base's record and
   settings; `launch` may set `ctx_size` (alias `context_length`), `parallel` or
   `min_slots`/`max_slots`, `kv_cache_type`, `kv_cache_type_v` -- any other key is 400
   `launch_key_not_allowed`. Placement follows the instance's cards (`device_override` = `gpus`,
   the lease's cards by default; `allowed_devices` cleared; `main_gpu`/`draft_device_override`
   cleared when off them) and it is never pinned (its life is its lease's). It has no settings of
   its own: a settings save, a virtual-model delete or a `persist` on it is 400 `unsupported`.
3. **All or nothing.** Instances with `load: true` (the default) load before the grant returns and
   are reported as actually loaded (`id`, `model` -- the exact chat string -- `devices`,
   `ctx_per_slot`, `parallel`, `kv_cache_type(_v)`, `state`, `engine_tag`). One failure unloads the
   rest, drops every record, releases the lease and answers ONE error with the failure's status and
   code and `error.studioforge.instances[]` (`state` loaded / rolled_back / failed /
   not_attempted, `code`, `reason`), `lease_rolled_back: true`.
4. **A second holder never replaces the first.** A lease naming model X (the old `model_ids`
   shape) while another holder holds X -- another lease names it, or it serves another client's
   streams on other cards -- does not name X: it gets its own `X:<n>` (`origin: second_holder`,
   reserved and unloaded like any named model). A load bound to a lease (`lease_id`) does the same
   instead of the old 409. A lease-less forced reload, or a load-recommended that would reshape
   another holder's resident, is 409 `instance_held` naming the holder unless the caller is an
   admin; a grant whose cards carry another lease's resident is refused the same way. A non-admin
   forced reload of a copy serving requests someone else labelled (`X-SF-Client`) is 409
   `instance_in_use`, the copy's own lease included (a key may be shared). A forced or
   shaped load (`ctx_size`, `parallel`, KV types, `devices`; any load-recommended) of another
   holder's copy by its exact id -- or of a lease's copy bound with `lease_id` -- is 409
   `instance_held` unless the caller is that lease's holder or an admin, and only the holder's own
   loads (or the server's own lifecycle load) rewrite the stored restore shape. A load that waited
   at the gate while its copy's lease ended stops the child it spawned and answers 410
   `instance_released`.
5. **Holder identity, not key equality (8a).** Ownership for load, unload and reload is decided by
   the lease the caller names (`X-SF-Lease`, `X-SF-Lease-Id`, body or query `lease_id` -- a bound
   load's own lease included), else its `X-SF-Client` label matched EXACTLY to a lease's holder,
   else the key that took the lease. The key counts only for a caller whose label vouches for the
   holder: none, the holder's name, the exact label the lease was taken with (`holder_label`,
   recorded from the creating request's `X-SF-Client` in the normal form every request's label is
   compared in -- whitespace collapsed, parentheses dropped, 64 characters -- and read back the same
   way at restore; migration 013 -- a holder leasing as
   `openclaw` and labelling `openclaw-main`), or exactly its family root (`crucibleforge` for a
   lease held as `crucibleforge-judge`, D55's compatibility case). An exact match wins: a label that
   IS one standing lease's holder name or recorded label means that lease only, never another
   through the family root. Any other label -- `bench-run-p` for a lease held as `bench-run-d`,
   same family or not, with or without a standing lease of its own -- makes the caller someone else
   whatever key it shares: `lease_holder_may_act` refuses it, and a
   non-admin such caller naming the lease to bind a load, release, renew, or in `X-SF-Lease` is 403
   `permission_denied` before the key is consulted. For a load bound to a lease, every other lease
   is another holder's. A request in flight is the caller's own only when it carried the caller's
   own label -- never on the peer address, which every tenant of one box shares.
6. **Routing.** An exact instance id routes exactly. A base id from a caller that holds its own
   instance of it goes there (the least busy of its own); anyone else -- and a caller whose
   identity matches two holders' leases -- gets the base resident, else JIT, as before.
7. **Unload.** A base id from a holder unloads that holder's own instance (`unloaded_id` names it;
   several is 409 `instance_ambiguous`); another holder's instance only on its exact id, admin AND
   `force` (409 `instance_held`). `force` on the REST, native and LM Studio unload routes is only
   what the caller sent -- the D55 waiver rides apart (`lease_ok`) -- and a lease-held model serving
   another client's requests is 409 `instance_in_use` naming them unless `force` (requests past
   the bounded in-flight window count as another client's). The GUI and the MCP `unload_model`
   tool (admin scope) keep their explicit force. LM Studio's `/api/v1/models/unload` resolves a base
   id to the caller's own copy before it looks for a loaded instance.
8. **Lifecycle.** Instances belong to their lease. Release (`?unload=false` too), idle expiry and
   every other end: the ids become unreachable at once, the children stop busy or not (in flight:
   410 `instance_released`, or an SSE error frame mid-stream), the records go, then the lease.
   A later request naming the id is 404 `instance_not_found` -- as is any `<model>:<n>` nobody
   created -- never a JIT load. Specs persist with their lease (migration 012,
   `gpu_leases.instances_json`): a restart rebuilds the records unloaded and
   the first request loads EXACTLY the stored shape (devices, ctx per slot, slots, KV), never the
   ladder. A torn instances column loses the instances, never the lease.
9. **Surfaces.** `/v1/models`: the base's `studioforge.loaded_instances[]` lists every loaded
   instance (`id`, `devices`, `config.context_length`, `parallel`, `lease_id`, `holder`,
   `ephemeral`), and each instance is its own entry with `studioforge.ephemeral: true`, `lease_id`,
   `holder`, `devices`. Lease rows (`GET /api/leases`, `/api/status`, MCP `gpu_leases`,
   `server_status`) carry `instances[]` with live state; `/api/status loaded[]` rows carry
   `lease_id`, `holder`, `ephemeral`, `base_model_id`; `GET /api/models` lists instances only with
   `?include_ephemeral=true`. `sfctl status` and `sfctl leases list` show instances with holder
   and cards, `sfctl leases add --instance` takes them; the panel's lease line names them.

**Not done.** The dry runs (`?dryRun=true`, `plan-recommended`, `GET /plan`) answer for the model
as named: a bound dry run of a model another lease names is still the old 409 where the real load
now makes a copy. Base-id pooling across holders stays deferred (F-4). The idle residents a failed
all-or-nothing grant evicted are not brought back. An instance whose base left the library at
restart is dropped from its lease with a warning. MCP `load_model` and `load_recommended`
(`inference` scope) carry the caller's key, its `lease_id` and whether it is an admin, but no
`X-SF-Client` label (MCP tools see no request headers), so for a COPY the key never identifies the
holder there: a non-admin forced or shaped load of a copy -- by its id, or by a base id the key
resolves to a copy -- must name the copy's own lease (`lease_id`). A base model keeps the pre-D91
key rule on MCP (a tenant whose lease names X loads and force-reloads X with its key, as before);
of the two ways to restore that, the narrower one was chosen -- the stricter rule applies to copies
only -- rather than letting a key prove whenever it holds exactly one standing lease.
MCP lease ownership (`release_gpus`, `renew_lease`, `lease_id` on the load tools) stays the key
plus the explicit lease id, as before; `unload_model` is `admin` scope and keeps its operator
force. Numbered ids are
monotonic only within one run: after a restart a released (not restored) number may be handed out
again.

**Surfaces.** `core/instances.py` (new: ids, launch keys, `Caller`, `claims`,
`names_other_holder`, `ephemeral_record`, `instance_row`, the errors), `core/manager.py`
(`grant_lease(instances)`, `_grant_instances`, `_retarget_load`, `route_for`, `unload_target`,
`_refuse_cutting_others`, `_load_instance`, `_end_instances`, `_restore_instances`, release and
expiry), `core/leases.py` (instance specs in the book, the row and `lease_view`),
`core/registry.py` (ephemeral records), `types.py` (`LeaseInstance`, `GpuLease.instances`,
`ModelRecord.ephemeral` / `lease_id`), `db.py` + `migrations/012_lease_instances.sql` and `013_lease_holder_label.sql` (`SCHEMA_VERSION` 13),
`api/holder.py` (new), `api/mgmt_routes.py`, `api/openai_routes.py`, `api/native_routes.py`,
`api/lmstudio_routes.py`, `mcp/management.py`, `error_catalog.py` (`instance_released`,
`instance_held`, `instance_in_use`, `instance_ambiguous`, `instance_id_conflict`,
`launch_key_not_allowed`), the companion's `leases` and `status`, `gui/state.py`, docs
`MULTI-INSTANCE.md` (new), `TENANTS.md`, `API.md`, `LIMITATIONS.md`, `OPENCLAW.md`; capabilities
`lease_instances`, `multi_instance_default`; `tests/unit/test_lease_instances.py`,
`test_lease_instances_staging.py`.


## D92 -- A load that runs over its plan into a card's headroom is unloaded, not served

**Problem.** 2026-11-25 22:09 JST, live 2.3.0 (b12110): CrucibleForge leased the 5090 pair and asked for
DeepSeek-R1-0528-Qwen3-8B Q4_K_M at 8 x 79,872 tokens, q8_0 K/V. The planner estimated 54,356 MB (KV
47,736); the child measured 59,831 MB (+10.1%, 31,173 MB on GPU0). `observe` logged "vram prediction
error exceeds the bar" and "a device holds more than its planned share", and the load was served. GPU0
was left with ~1.4 GiB of 32 -- inside the 10% headroom the planner promises to keep. On Windows an
over-full card does not fail: WDDM pages the child's allocations, and every decode step waited on the
bus. The model served ~5 tok/s per request (GPUs 35-45% busy at ~110 W) for ten hours, with no error,
until the client was stopped. The rig reproduced the healthy side on 2026-11-26: the same model at
7 x 79,872 (4.5 / 7 GiB left) ran 125 tok/s per request, at 8 x 24,576 118; D51 had meanwhile learned
the measurement and now refuses 8 x 79,872 up front (507, "reduce parallel from 8 to 7"). That only helps
the second load of a configuration; the first one is the one that overflows.

**Decision.** After the post-load observation, `ModelManager._enforce_post_load_headroom` reads a fresh
GPU snapshot and `planner.post_load_headroom_shortfall` refuses the load when **both** hold:

1. it measured more than `PREDICTION_ERROR_WARN_PCT` (5%) over what the plan reserved, and
2. a card of the plan now has less free VRAM than `headroom_fraction` of its total.

Then the child is stopped and the caller gets `507 insufficient_vram` with `details.reason:
"post_load_overrun"`, the planned and measured bytes, `over_pct`, `short_devices`, `requested_parallel`
and the suggestion "reduce parallel from N to N-1". The observation is already stored, so the retry is
planned from the measurement (D51). A lease grant with instances (D91) rolls back exactly as for any
other failed load.

Never refused: a load within the bar (however full the card), an overrun that still leaves the headroom,
a full card the plan does not use (another tenant's), `headroom_fraction: 0`, and a load nothing could
measure. `planner.post_load_headroom_check: false` restores warn-and-serve.

**Why not shrink and reload in place.** The caller asked for a shape; silently serving another one
breaks clients that size their work from the slot count (CrucibleForge does). A 507 with the numbers is
what they already handle -- the client fell back 9 -> 8 slots on the same evening.

**Surfaces.** `core/planner.py` (`post_load_headroom_shortfall`), `core/manager.py`
(`_record_actual_vram` returns the measured bytes; `_enforce_post_load_headroom`), `config.py`
(`planner.post_load_headroom_check`), `tests/unit/test_post_load_headroom.py`.

## D93 -- Downloads fetch what was asked from one commit, a models scope, and caps on what a GGUF may carry

**Problem.** A read-only security audit of 2.3.x (2026-12-11) found seven low-risk gaps: `POST
/api/downloads` fetched a vision projector nobody asked for (`include_mmproj` defaulted to true);
every file came from `resolve/main`, so a repo updated between the listing and the transfer (or
between a pause and a resume) could hand over bytes from another commit than the one whose sha256
was listed; nothing said which commit or check a model file came with once it was in the library; a
download that fit "to the last byte" was admitted and left the volume holding the library, the
registry and the logs at zero; a GGUF's embedded chat template of any size went to the engine's
Jinja compiler at load; the Python GGUF reader accepted 1,048,576 metadata keys and 512 MiB strings;
override templates were parsed in a plain `jinja2.Environment`; and the only key that could queue
a download was `admin`, which also deletes models, rewrites config and mints keys.

**Decision.**

1. **Projector on request.** `include_mmproj` defaults to `false` on `POST /api/downloads`. Every
   in-repo caller that always fetched it now says so: `studioforge get`, `sfctl download` (it already
   sent the flag), both setup wizards. The LM Studio route `POST /api/v1/models/download` still
   sends `true`: LM Studio clients send no such flag and expect a vision model to arrive able to see.
   The MCP `download_model` tool keeps its own `true` default (its docstring tells agents to).
2. **One commit per download.** `revision` on `POST /api/downloads`, `studioforge get --revision`
   and `sfctl download --revision`: a full 40-hex commit sha, or `main`, nothing else (`400
   invalid_revision`, before any request). The listing is read at that commit
   (`/api/models/{repo}/revision/{rev}`), and whichever way it was read the commit the listing
   names (`sha`) is carried on every option, every file row (`downloads.revision`, migration 015)
   and into `file_url`, so files are fetched from `resolve/<sha>/` -- the commit the published
   sha256 belongs to, across pauses and restarts. A listing without a sha (old mirrors, test
   fakes) and rows written before 015 fetch `main` as before. The sha256 check is unchanged.
3. **Integrity per model file.** `GET /api/models` rows gain `file_integrity: [{file, role, sha256,
   verified, revision}]`, one per file a load reads, from the completed download row of that exact
   path; `null`s for a file this server did not download or whose row aged out (30 days).
4. **A disk floor.** Admission refuses a queue that would leave less than `max(LOW_FREE_BYTES,
   models.download_min_free_gb)` free (default 10 GiB; the setting can raise the floor, never lower
   it below the point the panel already calls the disk low). `insufficient_disk` now carries
   `min_free_bytes` and `short_bytes`.
5. **Template and metadata caps.** A load (every path through `_refuse_unsupported`) is refused
   with `400 chat_template_too_large`, before any child is spawned, when the embedded
   `tokenizer.chat_template` exceeds `MAX_TEMPLATE_BYTES` and no `settings.chat_template_file`
   override is set. The existing 256 KiB cap is reused rather than a new 1 MiB one: it is already
   the ceiling on an override (so an embedded template gets no more room than one an operator
   writes), and the largest template in the rig's 59-file library is 28 KiB -- 9x headroom. The
   reader caps drop to 65,536 keys and 16 MiB per string: the same library peaks at 70 keys and a
   28 KiB longest string (tokenizer arrays are one key each, every entry its own short string, and
   a 262k-entry vocabulary still reads). An over-cap file is a `GgufError`, which the scan already
   treats as an unreadable file; the rest of the library lists normally.
6. **Sandboxed parse.** Override templates are parsed in `jinja2.sandbox.ImmutableSandboxedEnvironment`
   (still parse-only; same extensions, same verdicts).
7. **A `models` key scope.** Ordered `read < inference < models < admin`: each scope's routes are a
   superset of the one before, so a plain ordering is exact and every existing check
   (`allows("admin")`, `allows("inference")`) keeps its meaning -- an admin key still does
   everything, an inference key still cannot download. `models` adds exactly: every write under
   `/api/downloads` (queue, pause, resume, cancel, leftovers delete), `GET /api/downloads/leftovers`,
   `POST /api/v1/models/download`, and the MCP `download_model` / `cancel_download` tools. Nothing
   else `admin` guards moves. Tokens are `sf-m-...`; `keys create --scope models` works from the CLI,
   the API and the panel. The `api_keys.scope` CHECK is widened by rebuilding the table (migration
   016, rows copied as they are); no existing key changes. Download routes stay D32-gated on an
   install without credentials, as before.

**Surfaces.** `core/hf_search.py` (`validate_revision`, `GgufRepoInfo.sha`,
`LogicalDownload.revision`, `repo_info(revision=)`), `core/downloader.py` (row `revision`,
`file_url`, `download_floor_bytes`, `file_integrity`), `api/mgmt_routes.py`, `api/auth.py`
(`_MODELS_PATHS`), `authkeys.py`, `mcp_policy.py`, `core/chat_template.py`
(`oversized_embedded_template`), `core/manager.py`, `core/gguf.py`, `config.py`
(`models.download_min_free_gb`), migrations 015/016, `tests/unit/test_security_hardening_d93.py`.

## D94 -- Report where a model's weights live: gpu_bytes / cpu_bytes

**Context.** MakoBench sized Qwen4-35B-A3B Q8_0 loads (60 GB files) from the file size and ran them on
all four cards, pausing its second lane. 20.27 GiB of each file is the per-layer n-gram lookup table
(`per_layer_token_embd.weight`), which llama.cpp keeps in host memory (D73), so the GPU part is about
38 GB: the same as the table-free variant that runs on the 5090 pair. StudioForge's planner already
knew; its clients could not see it.

**Decision.** `GET /api/models` rows and the plan answer report `gpu_bytes` (size_bytes minus the
host-resident tensors) and `cpu_bytes`, computed by `planner.resident_weight_bytes` with the same rule
as `device_weight_bytes`, so a client and the planner agree. No load behaviour changes; free-form
`--override-tensor` stays refused (GPU-only policy). Capability `resident_weight_bytes`.

**Files.** `core/planner.py`, `core/manager.py` (`plan_preview`), `api/mgmt_routes.py`,
`core/capabilities.py`, `tests/unit/test_planner_host_tensors.py`.


## D95 -- Opt-in live run monitor; looped stacks split where llama.cpp actually puts them

**Context.** 2026-12-16, a MakoBench lane on the 5090 pair: Inkling-2-Mini-26B Q8_0 (`inkling2_loop`,
24 real layers, layers 6-18 run three times) at 3 slots x 89960 measured GPU0 28.5 GiB / GPU1 3.9 GiB
against a plan of 15.8 / 16.1, GPU0 98% full, and served ~14.5 tok/s a stream (43.5 tok/s in total)
for hours. Nothing failed and nothing warned: D92's post-load check runs once, and the plan's total was
right -- only the split was wrong. `llama-fit-params` (b13342) showed why: llama.cpp deals layers out
against the UNROLLED count (24 + 13 x 2 = 50), so `--tensor-split 0.5,0.5` put all 24 real layers on
the first card (25.0 GiB) and the output layer alone on the second, and it puts each repeat's KV
cache on the card owning its unrolled index (the last card). The status page's tok/s is one request's
own rate, and `/metrics`' `tokens_predicted_total` moves only when a request finishes, so a long
generation reads as zero there for its whole length.

**Decision.**

1. **Looped stacks.** `gguf.read_meta` records `loop_start/loop_end/loop_count` (META_FORMAT_VERSION
   9). `planner.unrolled_layer_count` is `n_layer + (end - start + 1) x (count - 1)`. Measured on the
   3090 pair (llama-batched-bench, decode tok/s at 1 / 3 / 6 streams): the whole loop on one card
   (boundary at `loop_start`) 39.6 / 71.3 / 89.5; an even split 23.4 / 53.4 / 79.4; the loop on the
   first card 14.9 / 29.0 / 70.9 -- every boundary inside the loop costs a cross-card hop per
   repeat. So `loop_contained_split` places the layers before the loop on the leading cards and the
   loop and everything after it on the last, when that card can hold it (the plan carries
   `tensor_split_space: "engine"`, llama.cpp's own fractions, passed verbatim). Otherwise the plan's
   proportional split is translated at launch by `engine_tensor_split`, which sets each boundary
   where weights (per real layer) plus cache (per unrolled layer) reach the card's share. Every
   non-looped model is unchanged.
2. **Live run monitor, off unless a load asks.** `monitor` on `POST /api/models/{id}/load` (and the
   MCP `load_model`): `true` (report only), a list of fixes, or `{interval_s, fixes, min_gen_tps,
   min_slots, min_ctx_per_slot}`; `PUT/DELETE /api/models/{id}/monitor` and MCP `set_monitor` on a
   loaded model. Every `monitor.interval_s` (300 s) a check reads `/slots` (`n_decoded` per slot ->
   `aggregate_tps` over every stream per wall-clock second, and `per_stream_tps`), measures the
   child's VRAM per card, and reports planned vs actual with a verdict (`ok` within 10%,
   `planner_under` above -- "the planner needs work for this architecture" -- `planner_over` more
   than 20% below), `could_add_slots` / `could_raise_ctx_per_slot_to` from the free memory over
   headroom, and issues: `card_full` and `vram_overrun` (critical), `split_mismatch`,
   `slow_generation` (below `min_gen_tps`, or under `slow_fraction` of the run's own first healthy
   checks), `restarted`, `not_ready`.
3. **Fixes are opt-in, one flag each.** `drop_slots`, `drop_context`, `add_devices` (free cards, the
   lease's own when leased), tried in that order, sized from the measured deficit. A critical memory
   issue acts on the first check; slow generation after `strikes_to_fix` (2) checks in a row;
   `fix_cooldown_s` (600) between fixes and `max_fixes` (3) per run. A fix is the rebalancer's
   forced reload (plan before stop, `allow_evict=False`, the lease kept) with `evict_busy=True`: it
   cuts the run's own in-flight requests, which is why each fix needs its flag.
4. **Where it shows.** `GET /api/monitor` (all monitored runs plus the last finished ones),
   `GET /api/models/{id}/monitor` (report, issues, fixes, history), `POST .../monitor/check`,
   MCP `monitor_status`; a `monitor` summary on `/api/status` loaded rows; `monitor_issues` on
   `/health`; a warning log line per issue; every check and fix appended to
   `<data_dir>/logs/monitor.jsonl` for tuning future runs. Capabilities `live_monitor`,
   `loop_aware_split`.

**Amendment (same day, after deploy).** The loop-contained placement OOM'd live on the 5090 pair:
Inkling-2-Mini Q8_0 at 3 x 89960 with q8_0 KV, ts 0.12/0.88, asked for a 6.4 GiB (pipeline-parallel)
then 4.8 GiB compute buffer on the last card, where `llama-fit-params` predicts about 1 GiB; the 3090
bench never saw it because it ran short contexts. It is now opt-in
(`planner.loop_contained_split`, default false). Looped models get the weights+cache balanced
engine-space split by default, which leaves every card below what the old all-on-one-card
placement already held (21.9/50.7/82.6 tok/s at 1/3/6 streams on the 3090 pair, against 14.9/29.0/70.9
for the unrolled-index split). Turn it on once the last card's compute buffer is measured and budgeted.

**Files.** `core/monitor.py`, `core/monitor_runner.py`, `core/planner.py`
(`unrolled_layer_count`, `engine_tensor_split`, `loop_contained_split`), `core/supervisor.py`,
`core/gguf.py`, `core/manager.py`, `api/mgmt_routes.py`, `api/app.py`, `mcp/management.py`,
`mcp_policy.py`, `config.py` (`monitor.*`), `types.py` (`LoadPlan.tensor_split_space`),
`error_catalog.py` (`monitor_off`), `capability_registry.py`, `tests/unit/test_monitor.py`.


## D96 -- qwen4exp: count the MTP layer's cache, the indexer key and the indexer's compute

**Context.** 2026-12-16. The planner sized Swift-Qwen4-35B-A3B Q8_0 (`qwen4exp`) at 1048576 total
context x 8 slots on the 5090 pair at 48.8 GiB; `llama-fit-params` (b13342) puts it at about 60 GiB
(weights 34.2, context 13.8, compute 11.5), so the auto-context x8 choice overshot the cards. Three
causes, each measured with fit-params across 65536..1048576 total, 1 and 8 slots, ub 1024, q8_0 KV:

1. The interval rule (`full_attention_interval` 4) finds 10 attention layers in 41 blocks. The GGUF's
   `attention.recurrent_layers` marks 11: the MTP layer 40 attends and llama.cpp gives it a cache.
2. Each attention layer also caches one sparse-attention indexer key (`attention.indexer.key_length`,
   128) per cell, in the K cache type: 12672 elements per cell in all, against the planner's 10240.
3. The indexer's f32 score buffers grow with the TOTAL context times the micro-batch on every card:
   about 4.0 bytes per (cell x ubatch token) with one slot and 5.5 with more. The planner charged only
   the kq mask, which grows with the per-slot context.

**Decision.** `gguf.py` reads `recurrent_layers`, `indexer_key_length` and `indexer_head_count`
(META_FORMAT_VERSION 10). `kv_layers` prefers the explicit mask to the interval rule and carries the
indexer key as `KvLayer.extra_k`; the recurrent-state count reads the mask. `indexer_compute_bytes`
charges the score buffers per device in place of the kq mask when larger (MoE and dense branches).
Planned against fit-params afterwards: KV within 2%, compute within 8%, totals 2-4% high (1048576 x 8:
61.9 vs about 60.1; 524288 x 8: 49.8 vs about 48.0). Models without these keys are unchanged.
Capability `indexer_aware_planner`.

**Files.** `core/gguf.py`, `core/planner.py`, `core/capabilities.py`,
`tests/unit/test_planner_qwen4exp.py`.

## D97 -- Monitor: judge a run against its pre-monitor speed; `restart` for engine-side slowdowns

**Context.** 2026-12-17. The first live monitor reading on the 5090 pair (Inkling-2-Mini-26B Q8_0,
9 slots x 73728, held by a benchmark lane) showed 6.2 tok/s per stream with 4 streams busy, both
cards ~80% idle and over 9 GiB free on each, and no issue raised. The engine log shows the run held
~15 tok/s per stream at ~9 busy streams for 4h20m; at 04:38:38 llama.cpp's `graphs reused` counter
froze (222461, never moving again): from then on it rebuilt the compute graph for every token on
one CPU thread, and every stream fell to 6-7 tok/s. The monitor had attached 14 s earlier, so its
own baseline (its first checks) *was* the slow speed, and 6.2 is above the 5 tok/s floor. No
memory fix would have helped; a reload at the same shape is what does.

**Decision.**

1. When monitoring starts, the runner reads the child's lifetime `/metrics` once:
   `tokens_predicted_total / tokens_predicted_seconds_total` (llama.cpp sums decode time per slot,
   so this is what one stream saw) and `n_busy_slots_per_decode`, kept as `pre_monitor` (at least
   2000 finished tokens, else nothing). It survives a fix's reload.
2. `slow_generation` also fires when per-stream speed is under `monitor.history_slow_fraction`
   (0.5) of `pre_monitor` while no more streams are busy than it averaged (half a slot of slack).
   Fewer streams never make each one slower, so that comparison is about the engine, not the load;
   a busier window is not judged against it.
3. Every `slow_generation` issue carries `memory_ok`: every card of the placement had free memory
   over its headroom and no memory issue was raised.
4. New fix `restart`: reload at the same parallel, context and cards. Proposed only when there is no
   memory deficit, and only once per run (after a successful restart, a second collapse goes to the
   next enabled fix -- the shape is then the problem). Opt-in like every fix.

**Not changed.** The speed estimate (`est_single_stream_tps`) over-states looped MoE stacks: 151
tok/s against a measured ~20 for one stream on this model (50 unrolled layers, launch-bound MoE).
It is informational and raises nothing; correcting it needs single-stream measurements across
looped models first.

**Files.** `core/monitor.py`, `core/monitor_runner.py`, `config.py`, `config.example.yaml`,
`core/capabilities.py`, `api/mgmt_routes.py`, `mcp/management.py`, `docs/API.md`,
`tests/unit/test_monitor.py`.

## D98 -- Several engines side by side, and nobody is moved without being asked

**Context.** One llama.cpp build served everything. A model that needs another one (a new architecture, a
fork) could only be had by moving every other model too, or by hand-placing a folder and typing its name into
a free-text field. Builds piled up (29 on the reference machine) because nothing removed them: `prune()` had
no caller, and had it had one it would have deleted a build that a model pinned. And
`Supervisor.features_for` kept the first load's answer for "the active engine" under that name, so after an
activation new children ran with the previous build's option set until the server restarted.

**Decision.**

1. **One default, exactly as before**: `engines/active.json`. "Activate" and "set default" are one operation;
   the `/api/engine/*` routes and every field they return are unchanged.
2. **The choice, in order**: the model's pin (`settings.engine_tag`), a rule a person wrote
   (`engines/rules.json`), the default. Only when the default's own library certainly lacks the model's
   architecture (D66) does StudioForge pick another installed, healthy build that has it
   (`engine.auto_select`). A model that loads on the default is never moved, whatever is installed later.
   "Cannot tell" counts as "loads".
3. **The table of known requirements only suggests.** It ships empty rather than guessed: a row needs a build
   number checked against that build's own library.
4. **Custom builds** (a fork's GitHub release, an https archive with its sha256, a build on this machine) are
   copied into a folder of their own, proven with `--version` and `--help` (every option StudioForge passes on
   each load must be there), then renamed into place. Never over an existing build, never the default. Per-file
   checksums are kept in `about.json` and compared by the health check.
5. **An engine is a program this server runs.** `engine.custom_engines` is `local` by default: an admin key is
   not enough over the network. That key and `engine.repo` can be changed only from this machine. Engines no
   longer inherit credentials from the server's environment.
6. **Removing** has no force: the refusal names each thing that depends on the build and how to release it.
   **Rolling back** goes to `previous` in `active.json`.
7. A reload "of what is stale" asks each model for its own build, so a pinned model is not reloaded on every
   activation, and the check of saved flags skips models that run elsewhere.

8. **One spelling** (amended 2026-12-23, hours after the first version went live). Windows opens `B100` and
   `b100.` as the folder `b100` while the guards compared text, so a delete under another spelling removed the
   default engine. A tag is now looked up among the folder names and the folder's own spelling is what is
   compared, stored and returned. A rules file that cannot be read for a moment leaves the last good rules in
   force and refuses edits. A listing reads the engine files once, not once per model on the event loop
   (129 models and 29 builds: about 5 ms), and the builds' tables are read ahead in a thread. A build that a
   loading, running or pinned model uses, or that is the only one able to load a model, cannot be removed.

**Not done.** Backends that are not `llama-server` (vLLM, a remote OpenAI-compatible server). The planner, the
VRAM accounting, slots and the GPU-only policy all speak llama-server's options; such a backend belongs in a
separate kind of entry that is proxied and leased, not in this list. See `docs/REVIEW-20261222.md`.

**Files.** `core/engine_library.py`, `core/engine.py`, `core/manager.py`, `core/supervisor.py`,
`core/arch_support.py`, `api/engines_routes.py`, `api/mgmt_routes.py`, `api/app.py`, `config.py`,
`error_catalog.py`, `sfctl engine`, the Engines page, `tests/unit/test_engine_library.py`.

## D99 -- A model server that crashes recovers by itself, or says why not

**Context.** 2026-12-22. A child died loading with `0xC0000409` on
`GGML_ASSERT(sched->context_buffer != NULL)`: most likely system memory, not VRAM. `ggml_assert` is
a transient marker, so the failure reached the eviction retry, found nothing to evict on its card
and was given up on. The caller got "exited with code 3221226505" above fourteen lines of banner;
its next request loaded the model 0.2 s later.

**Decision.**

1. A crash (NTSTATUS, fatal signal, failed `GGML_ASSERT`) that the eviction retry does not handle
   gets one more launch of the same plan, evicting nothing, after the dead child is confirmed gone
   and its VRAM has settled. Never for a configuration error, an unknown architecture, named VRAM
   exhaustion, a missing DLL, SIGKILL or Ctrl+C. A load launches at most twice.
2. A failure is told once (`core/load_failure.py`): the code in words, the usual cause when the
   output names one, whether it was retried, the next step, and the lines that matter. Engine
   output stays off the open listings (D55/D66); it is in the model's log, the Logs page,
   `sfctl logs` and `last_failure` on the model log route.
3. `gateway.max_restarts` counts crashes in a row; ten minutes of serving starts a new count. A
   model given up on frees its port and log, stays listed as failed with its reason, and loads
   fresh on the next request.
4. An unload or shutdown ends a load in progress. A child that outlives a failed start stays
   visible, and no second child starts beside it.
5. "No GPU" is looked at again every 60 s. A card that stops answering is listed with no free
   memory and named. `/health` notices an engine installed after boot.
6. Model logs rotate under `logging.file_max_mb` / `file_backups` when the model next starts.

7. **Amended 2026-12-23.** Every NVML query and the reopening share one lock: a reader that met the reopening
   saw healthy cards as lost and full. A deliberate unload also ends the requests queued for that load and a
   load between a crash and its second try; they fail with `502 model_load_failed` saying so, instead of the
   model starting again.

8. **A stop does not end in a crash** (2026-12-23). A shutdown closed every thread's SQLite connection, also one
   that the start-up scan was using at that moment; SQLite runs without the interpreter lock, so the process
   died with an access violation (reproduced outside the server in every run). Each connection now has a lock
   that every call holds, and a close waits for it, five seconds at most; a call that takes longer keeps its
   connection. Before that the shutdown ends a scan between two files: cancelling the boot never reached its
   thread, which went on working behind a stopped server.

**Not changed.** The eviction retry: a bare `GGML_ASSERT` with an evictable model on the card still
evicts it.

**Files.** `core/load_failure.py`, `core/supervisor.py`, `core/manager.py`, `core/gpu.py`,
`core/doctor.py`, `errors.py`, `error_catalog.py`, `api/app.py`, `api/mgmt_routes.py`,
`api/openai_routes.py`, `api/native_routes.py`, `gui/models_view.py`, `gui/tabs/` (`logs`, `setup`,
`status`, `dashboard`, `chat`), `testing/stub_llama_server.py`, `sfctl` `cli.py`,
`docs/RUNBOOK.md`, `tests/unit/test_crash_recovery.py`, `tests/unit/test_failure_surfaces.py`.

## D100 -- The library survives a drive that goes away; verify, tags and disk use

**Context.** One of the reference machine's library drives dropped off the bus for a while. Windows reports
that as WinError 433 (errno 22), which `Path.is_dir` raises instead of answering False, so every scan failed
whole, the healthy drive's models with it, and a server restarted in that window came up with an empty
list. A folder `os.walk` could not list was skipped in silence and read as "removed", which the sweeper
answers by unloading. The review around it found deletes that reached too far (a symlink's target, a
draft model in use, the settings of a model whose files were only away) and that a published sha256 was
lost with its download row after 30 days, so nothing could be verified later.

**Decision.**

1. **Unreachable is not removed**, for a root, a folder, or a drive lost mid-scan. A process that starts
   while a drive is away rebuilds its records from the GGUF metadata cache, marked `stale`. Loading one
   is `503 model_files_unavailable` before anything is evicted; the file is checked at that moment, so a
   returned drive needs no rescan to work.
2. **One bad item costs that item**: any parser failure, a torn row, one unreadable settings field.
   Scans are serialised.
3. **Deletes refuse what they would break**: `409 model_in_use` (another model's draft), `409
   adapter_in_use`, `409 library_unavailable`. `force=true` overrides the first two, never for a loaded
   model. A symlink is unlinked, not its target. If no file could be removed, settings, note and
   virtual copies stay.
4. **Verify on demand** re-hashes against the recorded sha256, one job at a time in a daemon thread. With
   no recorded hash it checks the GGUF structure and says `no_recorded_hash`, never "verified". Hashes
   move to `file_hashes` before download rows are pruned.
5. **Tags and a note** have their own table, not `ModelSettings`: a tag there would count as a launch
   override, giving a persona its own server and asking for reloads.
6. **Disk use** reports what a delete really frees: a projector another model uses is left out.

7. **Files that move while the server runs** (amended 2026-12-23). A delete is refused (`409
   model_files_moved`) when a file is not where the last scan found it. When none of the model's weight files
   could be removed, nothing else is dropped. Settings, note and virtual copies stay when the same relative
   path exists under another library folder; the answer names that copy in `other_copy`. A recorded sha256
   follows a file to another library folder by relative path and size, and the listing then says
   `length-only` until the file is verified again. A projector stays while any other model file is in its
   folder. Of two copies of one model the first folder's is used, unless it is cut short and the other is
   whole.
8. **Disk space for downloads.** Counted are this download and what is queued or running, not what is paused.
   A refused resume leaves the download as it was. A forced download checks the space before it deletes, with
   the replaced files counted as free. Not done: keeping the old file until the new one is complete.

**Not changed.** An unmounted Linux mount point that is an empty folder still reads as removed.

**Files.** `core/registry.py`, `core/downloader.py`, `core/diskspace.py`, `core/model_files.py`,
`core/model_notes.py`, `core/manager.py` (`_refuse_unavailable_files`), `api/model_files_routes.py`,
`api/mgmt_routes.py`, `api/app.py`, `db.py`, migration 017, `gui/tabs/model_files.py`,
`gui/tabs/models_page.py`, `gui/tabs/models.py`, `gui/tabs/download.py`, `sfctl`,
`tests/unit/test_library_resilience.py`, `test_downloader_review_d100.py`, `test_model_files.py`,
`test_panel_model_files.py`.

## D101 -- Closed by default without credentials, keys that rotate, an audit log that shows the last line

**Context.** A review on 2026-12-22 reproduced these against the running code. On an install with no
credentials the D32 prefix list was the only gate, so `POST /api/server/stop` and the reads of accounts,
keys, audit and doctor answered any caller, a DNS-rebinding page included; and any web page could load a
model with a `text/plain` POST. After its first rotation the audit log's readers returned the rotated file
and never a new line; crashed changes, most panel actions, CLI changes and refused credentials on reads
left none; one client could flush the files with refusals. A key could only be replaced by revoking it.

**Decision.**

1. **Closed by default.** With no credentials, every served route a key would need `models` or `admin` for
   takes a caller on this machine, unless `_OPEN_INSTALL_ADMIN_ROUTES` names it. A write nobody serves stays
   404/405. `tests/unit/test_route_scopes.py` holds a row per route and fails without one.
2. **Foreign pages** may not write to such an install (`403 origin_not_allowed`). No Origin, loopback pages,
   `server.cors_origins` (`*` included) and browser extensions are unaffected.
3. **A key has a life, not just a secret.** Rotation keeps the id, so leases and registrations hold; the old
   secret works for an overlap (24 h, at most 90 days, 0 for a leak), and rotating again inside it is
   `409 key_rotation_pending` unless confirmed. Renewal moves only the expiry: by default for as long as the
   key was made for (else 30 days), never sooner than it was unless asked. A lapsed key works again and the
   answer says so; a revoked one is refused. Scope never changes. Migration 019, additive.
4. **Nobody is surprised by an expiry.** One rule (`authkeys.key_warnings`) feeds both `keys list` commands,
   the panel, the doctor and the start-up log; the client gets `X-SF-Key-Notice`. A key may have a
   `notice_url`, told 14 and 3 days before and at the lapse, once each across restarts, under the tenant URL
   rule, without any part of the key.
5. **Audit.** Newest file first; crashes, panel, CLI, sign-in, watchdog and credential refusals recorded with
   the address; refusals limited per address and counted; filters in the panel, API and `studioforge audit`.
   Not tamper-evident: whoever can write the data directory can edit it.
6. **A lockout stops guesses, not programs.** On 2026-11-15 one stale key on 127.0.0.1 stopped every other
   program of the machine. A valid issued key (256 random bits) is let through without ending the lockout or
   forgiving what led to it; the PIN, `server.api_key` (also one shaped like an issued key) and passwords
   wait, right or wrong. Lockouts are listed and can be cleared; IPv6 counts by /64, private and link-local
   addresses one by one.
7. `legacy` and `local-cli` are refused as key names: the server revokes whatever carries them.
8. **`GET /api/whoami`** answers any valid key about itself, in switches and in words. Only there does a
   missing key (`missing_api_key`) differ from a wrong one.
9. **Policy stays outside.** `studioforge.key_policy` holds an optional `KeyPolicyHook` and shares only a
   key's public id. A rotation keeps the id, so `key_rotated` receives it twice. A hook that raises never
   stops key management; without one nothing is shown.
10. **The secrets the server keeps** (`hf.token`, `server.api_key`, `mcp.pin`, `cli.key`, a GitHub token from
    the environment) are listed in one place with where they live and their last test, and set, replaced,
    tested or removed where that is safe. The last way in to a networked server is not removed.
11. The watchdog compares the key snapshot's size and file id as well as its time: on a drive with coarse
    timestamps a revocation could be missed.
12. **An optional credential is still a guess** (12 to 16: 2026-12-23, after a review of the live code). Where a
    route answers without one and says more with one (the watchdog's `/health`, listings on an open install,
    the panel's pages), a wrong PIN or `server.api_key` feeds the lockout, each value once, and nothing
    guessable is compared during one. The review made 2,000 guesses at the PIN from a locked address.
13. **The watchdog's key list follows the key table.** One lock for its writers, the CLI included; rewritten in
    place when it cannot be replaced; compared every five seconds. A change says when the watchdog was not told.
14. **A replaced secret stays replaced.** Migration 022 keeps the hash of every secret a rotation replaced: it
    is refused for good, also as `server.api_key`. A renewal never extends the old secret of a rotated key.
15. **A key is not an id.** Pasted where an id belongs it is refused without being repeated, and anything
    shaped like a key is masked in the audit log and the server log.
16. The policy hook hears of revocation, not of expiry, because an expired key can be renewed. Per-key lines in
    `/metrics` are for an admin, like `/api/usage`. Config edits are made one at a time.

**Files.** `api/auth.py`, `api/app.py`, `api/security_routes.py`, `api/native_routes.py`, `authkeys.py`,
`auditlog.py`, `core/accounts.py`, `core/doctor.py`, `credential_guard.py`, `mcp_policy.py`,
`watchdog/server.py`, `cli_commands.py`, `gui/app.py`, `gui/tabs/users_keys.py`, migration 019, the companion,
`tests/unit/test_route_scopes.py`, `test_key_rotation.py`, `test_audit_and_guards_d101.py`, `key_policy.py`,
`core/key_notices.py`, `core/held_secrets.py`, `gui/tabs/key_policy_panel.py`, `gui/tabs/held_secrets_panel.py`,
the companion's `keys_cli.py`.

## D102 -- Usage per key, settings backup, and config errors a person can act on

**Context.** The operator review of 2026-12-22. Nothing recorded who used the server. Per-model settings and
virtual models existed only in `registry.sqlite3`. A bad `config.yaml` named a key but not the value or the
line, and three save paths lost settings: a change waiting for a restart was reverted by the next save, a
section-shaped PATCH reset the keys it did not name, and an empty file overwrote the good `.bak`.

**Decision.**

1. Usage is counted per (UTC day, key, model) from the engine's own numbers; where it reports none, the
   request is marked unknown, never estimated. An ASGI observer and batched writes (migration 018) keep it
   off the request path. No text, no secrets.
2. A settings backup is one checksummed zip without secrets, leases or tenants. Restore validates everything,
   has a dry run, backs up first, applies all or nothing, and treats the file as untrusted.
3. An update is layered on what is saved, not only on what is running. Sections merge. A conflict with a
   pending change is refused rather than resolved by dropping it.

4. **Amended 2026-12-23.** Backup format 2 adds tags, notes and engine rules and lists the custom engines; format
   1 still reads, and an older build refuses a format 2 file as made by a newer one. One unreadable stored
   value costs that value, not the model's row, and a replace never removes a row the file could not carry.
   The configuration is rebuilt when a restore is applied, not when it was planned.

**Files.** `core/usage.py`, `core/backup.py`, `config_explain.py`, `config.py`, `api/usage_routes.py`,
`api/backup_routes.py`, `core/metrics.py`, migration 018, `gui/tabs/usage_panel.py`,
`gui/tabs/backup_panel.py`, `cli_commands.py`, the companion.

## D103 -- Comparing engines for a model, and trying one before it is the default

**Status.** Decided, not in this build: the number is taken so that later entries keep theirs. A server that has
it lists the features `engine_compare` and `engine_trials`; do not infer them from the decision list.

**Context.** With several engines installed (D98), which one suits a model is still found out by hand, and a new
default is all or nothing.

**Decision.** Run the existing benchmark for one model on several installed engines and compare, saying when the
difference is noise; and pin one model to a new build for a limited time with a record of what happened. Neither
changes the default or moves a model without being asked.

## D104 -- Notices: what a person would want to hear about, once each

**Context.** A drive that went away, a model given up on, a key about to lapse, a failed backup: each was visible
to somebody who looked at the right page and to nobody else. On 2026-12-23 a client's key was found to lapse
within a day only because a deploy script printed the doctor's warnings.

**Decision.**

1. A condition is one row per episode: raised once, updated in place while it lasts, announced again only if it
   gets worse, resolved once. Kinds: a model given up on, a library folder gone, low disk space, a key near its
   end, a failed engine check, a failed download or settings backup, damaged files.
2. The facts come from what the server already holds. Nothing polls a GPU or asks an engine.
3. They are shown on the Status page, at `GET /api/notices` and by `sfctl notices`, and optionally sent to one
   webhook: off unless set, under the tenant URL rule, no redirects, five seconds, three attempts, from one
   background task. Names, never keys, prompts or completions.
4. The per-key owner notice of D101 stays separate: it goes to the key's client, these to the server's owner.

Migration 021, additive.

**Files.** `core/notices.py`, `api/notices_routes.py`, `gui/tabs/notices_panel.py`, `config.py`, `sfctl notices`,
`tests/unit/test_notices.py`.

## D110 -- A GPU broker beside the lease book, first only watching

(D105 to D109 are reserved for work on another branch.)

**Context.** The lease book (D43) says who has a card. It has no queue: a refused client polls, whoever asks at the right
moment wins, a holder without a `vacate_url` cannot be asked to leave, an idle model can block a whole card, and programs that
use a card without a lease are invisible. On 2026-12-22 the machine this is built on also ran out of commit memory and of disk space
in one evening, with RAM free.

**Decision.**

1. A broker with priorities, a queue, notices with grace, reservations, night windows and a view of what is really on the cards: `docs/BROKER.md` is
   the contract (`vt.2`), `studioforge/broker/` the core. The core is pure; it knows no model, no HTTP and does no I/O.
2. **It is switched on in steps.** `broker.mode` is `off` (default: no object, no route, no feature flag) or `observe`: it runs beside today's lease
   logic, decides nothing, shows what it sees under `/api/broker/v1` and logs what it would have done. `enforce` is not in this build.
3. Nothing of it can cost the server anything. It measures on a thread of its own; the driver it asks only through the server's probe (NVML is one session per
   process, D99), so a call that hangs costs others what D99 says and takes no worker thread; its API has four worker threads of its own; the acquire route leaves a note in a bounded list and goes on; a failing round is
   counted and after five the broker stops itself; a broken policy or database means "no broker". Only the process that owns the data directory has one.
4. Old clients see no difference in either mode. Only a request that asks to be queued is told `409 broker_disabled`.
5. The broker keeps its state in a file of its own, `broker.sqlite3` next to the registry: no migration, no write lock that the server could wait for, and
   deleting it is a complete reset. Its size is bounded (200 overrides, 200 ended leases, 20 000 audit lines or 180 days). The lease book stays the only record of who has a card.

**Files.** `broker/`, `core/broker_reading.py`, `core/broker_runtime.py`, `api/broker_routes.py`, `api/mgmt_routes.py` (`_broker_beside`), `config.py` (`BrokerConfig`),
`packages/studioforge-tenant`, `scripts/broker_sim.py`, `docs/BROKER.md`, `docs/BROKER-INTEGRATION.md`, `tests/unit/broker/`, `tests/unit/test_broker_observe.py`.

## D111 -- A load must leave system memory, and a restart must not look like "no leases"

**Context.** On 2026-12-22 and again on 2026-12-24 the server process itself died: a 2.3 MB allocation failed inside a library while the machine was at its commit limit,
seconds after a large model had been started. On Windows what a model takes on the cards counts against that limit, too. The tray started the server again; for less than a second it
listed no leases, and one tenant gave its lease up because of that. An acquire in that second could also have got a card that a restored lease holds, and the restored one would have been dropped.

**Decision.**

1. Before anything is evicted, a planned load is held against the free commit charge, read at that moment: what the plan puts on the cards plus 1 GiB, less what the evicted models give back, must leave
   `planner.min_commit_free_gb` (4 GiB). Otherwise `507 insufficient_memory`, with the numbers and a `Retry-After`. The VRAM figures are the estimate because they are what was seen (a 26B model: about 28 GiB). A system without a commit limit is not affected.
2. The leases are restored right after the library scan and before the engine, and until they are the lease routes, `/api/status` and the broker answer `503 server_starting`.
3. A lease whose TTL ran out while the server was down is kept if that was at most 45 s ago, and every restored lease has at least 45 s left: its holder could not renew. A holder that is dead costs its card that much longer.

**Files.** `core/manager.py` (`_refuse_without_memory`, `restore_leases`), `core/leases.py` (`restore`), `api/app.py`, `config.py`.

## D112 -- The broker decides

**Context.** D110 built the broker and let it watch. In the meantime contention was handled by hand: a background model's prompt cache held 60 GiB of system memory while the program its owner was waiting for could not
start, and background picture jobs took a card. Every program on the machine still speaks `vt.1`, so a broker that only serves tickets would have changed nothing.

**Decision.**

1. `broker.mode: enforce`, switched at run time in both directions. Layers, threads and places are in `docs/BROKER-INTEGRATION.md`; states and invariants in `docs/BROKER.md` sections 16 to 19.
2. **Old callers that outrank a holder move it** (`vt1_preempts`, on): a refused acquire or load leaves a *stand-in* ticket, which makes room like any other and is never granted; asking again then works. The answers stay as they were. The class is the policy's, never only what was sent.
3. **The same code watches and decides.** What `observe` logs is computed on a copy of the broker by the functions that `enforce` uses.
4. **It can always be left.** Clearing one attribute returns every answer to today's; tickets, notices and drains are tidied up after that. Too old a picture, a stuck lock and failing rounds all lead there.
5. After a crash or with a damaged database it watches, whatever the configuration says, until somebody switches it on again.
6. **Host memory** can be a reason to move work on another card: a tenant's row says what its programs need (`host_memory_gib`), because `vt.1` cannot.
7. A tenant that is `opt_in` keeps its leases and whatever it loaded without one: nobody else moves either, at no class; the owner can. No client is told a code that it cannot know.
8. The two points D110 left open are settled in `docs/BROKER-INTEGRATION.md`, "Decided while building it".

**Found on the way.** The random days on a whole server showed what the core's own could not: a plan that counted an empty card although an outside program was on it moved a model for nothing. The conformance suite showed that the broker answered from its last picture of the lease book; it now catches up before every answer. An independent review found that who may move a model was decided in several places which disagreed; now one function does, and the random days check it from outside. A second one found that consent hung on a list of labels: what nobody described is now protected, not free to take. It also found two reserves for one resource (now `planner.min_commit_free_gb` alone) and a switch that could be cut off half way.

**Not done.** `docs/BROKER-INTEGRATION.md`, "Known limits".

## D113 -- Settings instead of Advanced: grouped by intent, searched, one save rule

**Context.** The Advanced tab had twelve pages named after the server's parts ("Watchdog & recovery", "Config"). The same key could be
shown in more than one place, a page with typed values lost them when something redrew it, some values saved on blur and others
with a button, a refused value came back as a passing message far from its field, and config keys and developers' notes stood where
a person looks for words. On a phone the menu, the tables and the dialogs did not fit.

**Decision.**

1. The tab is **Settings**: twelve sections named after what a person wants to do. The words are data (`gui/settings_map.py`: section,
   group, label, help, unit, menu words, what to confirm, extra search words); types, limits and defaults still come from the settings
   schema. Every key has exactly one place there or a written reason why it has none, and a test holds that (D26 stands).
2. One rule for saving. A switch or an ordinary menu saves at once and says Saved. Typed values, and the choices that can cut somebody off
   (who may reach a listener, HTTPS), wait in one "Unsaved changes" bar and are written together through `apply_config_updates`, the path
   they always took. What was typed lives in the form, not in the drawn field, so a redraw or a look at another tab cannot lose it.
3. A refused value is explained beside its field in plain words and stays there. The form refuses only what the server refuses.
4. A search covers every setting by label, help, config key and former name, inside closed drop-downs too. "All settings" lists every key with
   its value and the developer's note, and links to the control instead of repeating it.
5. The look is ThemeForge's settings page, save bar and row states, vendored (never edited), with its script for search and moving between sections.
   Where Quasar would draw the control differently from the other ThemeForge apps, the panel writes ThemeForge's own HTML
   (`gui/tabs/native.py`). What only this app needs is in the overlay.
6. Nothing else moves: no key, value, default, route, permission or sign-in rule changed. Every former tab, section and page name still opens
   its place (`nav.LEGACY_ROUTES`, `nav.OLD_ADVANCED_PAGES`). The Peers page, which held one sentence, is now that sentence in About.

**Files.** `gui/nav.py`, `gui/settings_map.py`, `gui/shell.py`, `gui/tabs/settings_page.py`, `settings_form.py`, `settings_panels.py`, `native.py`, `advanced.py`,
`gui/static/sf-panel.js`, `gui/overlays/studioforge-extra.css`, `docs/panel.md`, `tests/unit/test_settings_map.py`, `tests/unit/test_settings_form.py`,
`tests/unit/test_panel_four_tabs.py`.

## D114 -- Tested configurations: a second model list, derived from the saved benchmarks

**Context.** The owner planned a 125B mixture-of-experts model on two cards and asked for a list of the configurations that were
tested, with what they need and how fast they are, that follows the library. The benchmark history had most of it but not the setup
it belonged to: a report named the cards and the context, not the slots, the cache types or the engine build. On the way the planner
turned out to refuse that very file: Q2_0 (2.25 bits per weight) was an unknown tensor type and counted 4.5.

**Decision.**

1. A benchmark result carries `config`, read from the plan and the child's parsed command line (never from the saved settings,
   where `null` means "inherit"), and `vram_by_device`.
2. The list is computed from the saved reports and the library each time (`core/tested.py`), not stored. So it cannot drift: a removed
   model is gone, a file replaced under the same name loses its old figures (size differs), and a model that returns has its own again.
3. One entry per configuration, the newest. The engine build is shown but does not make a new entry. A short and a long prompt do.
4. Figures are named as `llama-bench` names them, `pp` and `tg` in tokens per second, with their token counts.
5. It only shows. It does not recommend, warn, or change how a model loads.
6. The sizes of NVFP4, Q1_0, Q2_0, F8_E4M3 and PTQ1_0 are ggml's; `META_FORMAT_VERSION` 11 makes every header be read again once.

**Files.** `core/tested.py`, `core/benchmark.py`, `core/gguf.py`, `api/mgmt_routes.py`, `gui/tabs/tested.py`, `gui/tabs/models_page.py`,
`gui/nav.py`, `tests/unit/test_tested_configs.py`.

## D115 -- Curated model defaults, which agents can check and add

**Context.** The owner asked that the measured Qwen setup (D114) be the default for that model, that LLMs can verify defaults and add
more, and that the values are the model maker's own recommendation when possible.

**Decision.**

1. A default is a match (a model id, or a pattern with `*`), per-model settings, a `source` and a `note`. Some ship in
   `data/model_defaults.json`; the rest are rows of `model_defaults` (migration 023, additive). An added one wins over a shipped one with
   the same match, and an empty one turns it off. An exact id wins over a pattern, a longer pattern over a shorter one.
2. It stands in for "nothing saved": the registry gives it to a model without a settings row. It is never copied into the row, so a
   correction reaches every model that follows it. Settings somebody saved win whole; `default/use` gives up only the fields it names.
3. Samplers and native context come from the maker's model card. `source` is asked for so that they are looked up, not guessed, and
   `note` says why a value differs. The check also compares with what the GGUF header says. Cache type, slots and micro-batch are ours.
4. `verified` is not a flag anyone sets: it is true while a benchmark with exactly these settings exists on this machine (D114).
5. A default can be for certain cards (`2x RTX 5090`), one for each set. It needs those cards in the machine. A model that follows it is
   planned there first and anywhere else when it cannot go there without unloading another model; cards named by a request or a lease win.
   A recommended load works out cache type and slots itself, so it does not take those from a default. The cards are not written as `allowed_devices`, because that setting makes leases and recommended loads elsewhere fail. `default/use` with
   `cards` is somebody's choice: it saves the settings with `allowed_devices`, which is binding.
6. Reading and checking need a `read` key. Adding, using and measuring need `admin`, like saved settings (D32).
7. A pin and adapters are not part of a default: they are state of one model.

**Files.** `core/model_defaults.py`, `data/model_defaults.json`, `core/registry.py`, `db.py`, `api/mgmt_routes.py`, `mcp/management.py`,
`gui/tabs/models_page.py`, `tests/unit/test_model_defaults.py`.

## D116 -- Planning ahead: needs instead of card numbers, bookings with a start, one plan, and where to move to

**Context.** Four programs wanted four cards on one evening and a person sorted it out by messages. An image service sat on one RTX 5090; a
video pipeline took the same card at priority 1 for two hours while the other 5090 was free; the image service was told to leave and stood
still. Nobody could see who would have which card until when. The broker has a queue and reservations (D110, D112), but on that machine it only
observes, and most callers speak `vt.1`.

**Decision.**

1. A lease keeps what its holder said it needs (`needs`, migration 024, additive): memory per card, card classes, system memory, expected
   end. It is information for the plan and for finding other cards. The expected end never ends a lease.
2. A booking is the reservation that exists (`reserve_devices`), not a second thing. New: a start counted from now, and a number of cards
   of a class instead of their numbers; the server picks cards free in that span.
3. `GET /api/broker/v1/plan` is a view of what the broker knows anyway. It works while observing, for every key with `read`.
4. What changes a decision is behind `leases.plan_ahead`, off by default and independent of `broker.mode`. Bookings order the cards of an
   automatic placement and rule none out: work that is accepted today is accepted with it on. Not behind it, because only a caller that
   uses them meets them: `class_keys` on an acquire, which an automatic placement keeps to, and the check of the new numbers. With a
   broker, `disk_low` is added to replies about a lease while a disk is almost full; no field or status that was there changes.
5. The server tells a holder where to go (`move_to` in the vacate request) and moves nobody. Only the holder knows how to move its own
   program. It is sent to cards it said it can use, or to cards of the class it is on.
6. A reservation still needs `admin`. Letting a tenant book for itself would let it pass its own priority once the broker enforces.

7. The panel (Status page) and the MCP tool `gpu_plan` show the same document as the route. They read it in a worker thread that waits for
   the broker's lock a short while only.
8. A disk that is almost full is told where a tenant looks anyway: in the reply to its renewal, which every `vt.1` program reads, and as an
   event like the one for host memory. It decides nothing. The mark is the broker's own `disk_low_gib`, which the state showed before;
   `notices.low_disk_gb` stays what the owner is told by.

**Not there.** `move_to` is a hint at one moment: another program may take the card first.

**Files.** `types.py`, `db.py`, `core/leases.py`, `core/manager.py`, `core/broker_runtime.py`, `core/broker_hands.py`, `broker/core.py`, `broker/views.py`,
`broker/api.py`, `broker/wire.py`, `api/mgmt_routes.py`, `packages/`, `tests/unit/test_plan_ahead.py`.

## D117 -- On Windows the server goes on listening after a failed accept

**Context.** The API port of a running server was gone: nothing listened on it, while the process, the panel on its own port and the
watchdog answered, and Windows had logged no error. asyncio's Windows loop does that. When `AcceptEx` fails once, because a client
connected and was gone in the same instant (WinError 64 and others), `BaseProactorEventLoop._start_serving` reports "Accept failed on a
socket", closes the listening socket and goes on without it.

**Decision.**

1. `netports.KeepAccepting` sits in front of the proactor's `accept`: a failure of one connection is logged as a warning and the accept is
   made again at once: such clients wait in the listener's queue until they are accepted, and Windows refuses new ones while it is full.
   After 4096 failures in a row, more than that queue holds, it is a fault that lasts, and each further try waits 10 ms. A listener that was closed on purpose ends it, as before.
2. The server and the watchdog run on a loop with it (`asyncio.run(loop_factory=...)`). Other systems keep their loop.
3. A test runs asyncio's own accept loop without the change and expects it to close the port. When that fails, Python has changed and this may go.

**Files.** `netports.py`, `__main__.py`, `watchdog/__main__.py`, `tests/unit/test_keep_accepting.py`.
