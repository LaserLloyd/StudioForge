# HTTP API compatibility

StudioForge listens on LM Studio's port (`1234` by default) and answers the same HTTP surfaces LM Studio
does, so tools written for LM Studio, the OpenAI API or the Anthropic API work by changing a base URL.
This page is the contract: which endpoints exist, which are complete, which are partial, and which say
"not supported" out loud instead of pretending.

One server, one port, one credential per client (a scoped key, if you set up access control):

| Base URL | Family |
| --- | --- |
| `http://HOST:1234/v1` | OpenAI-compatible (`openai` SDK `base_url`) |
| `http://HOST:1234` | Anthropic-compatible (`anthropic` SDK `base_url`; the SDK appends `/v1/messages`) |
| `http://HOST:1234/api/v1` | LM Studio native v1 REST |
| `http://HOST:1234/api/v0` | LM Studio legacy v0 mirror (deprecated upstream, kept) |
| `http://HOST:1234/api` | StudioForge's own management API (not an LM Studio surface) |

## Authentication

On a loopback-only install with no keys and no owner account the server is open, like LM Studio out of
the box (changing the *box* still needs a caller on the machine). Once you create a scoped key
(`studioforge keys create`, or Advanced > Accounts & keys in the panel) or an owner account, and always
when you bind the network, every route except the liveness probes takes a key in **either** header, on
every surface:

```
Authorization: Bearer <key>
x-api-key: <key>
```

Keys have a scope (`read`, `inference`, `models`, `admin`) and may carry an expiry and a rate limit; a
route above a key's scope answers `403 permission_denied`. `models` is `inference` plus the download
queue (queue, pause, resume and cancel downloads, the leftovers list and its delete, and
`POST /api/v1/models/download`, plus the MCP `download_model` and `cancel_download` tools) and nothing
else `admin` may do (D93). The old single `server.api_key` still works as an `admin`
credential and the MCP pairing PIN as an MCP-only one, but both are deprecated. The scope table and the
rules are in [`SECURITY.md`](SECURITY.md).

A key that lapses within 14 days, or whose secret was replaced and stops at the end of the overlap, is
answered with an `X-SF-Key-Notice` header that says so (off with `server.identity_headers: false`).
`GET /api/auth/status` has the caller's own standing under `you`: `kind`, `id`, `name`, `scope`,
`valid_until`, `previous_secret`.

`GET /api/whoami` answers any valid key about itself: `principal` (`kind`, `key_id`, `key_name`,
`expires_in_s`, `replaced_by_rotation`), `scope`, `scopes`, `expires_at`, `last_used_at`, `rotation`, `may`
(booleans) with `may_text` and `summary` in words. It is what a "Test key" button should call: no key is
`401 missing_api_key`, a wrong one `401 invalid_api_key`, others `api_key_revoked` or `api_key_expired`.
Every other route keeps `invalid_api_key` for both a missing and a wrong key.

Managing keys (`admin`, D101): `POST /api/keys/{id}/rotate` with `{"overlap_hours": 24, "expires_in_days":
null, "replace_previous": false}` answers the new `token` once and `previous_valid_until`;
`POST /api/keys/{id}/renew` with `{"days": null, "allow_shorter": false}` extends its life and answers
`previous_expires_at`, `expires_at`, `had_lapsed`, `changed` and a `message`; `PATCH /api/keys/{id}` takes
any of `name`, `expires_in_days` (`null`: never), `rate_limit_rpm` (`null`: no limit), `end_overlap` and
`notice_url` (told before the key lapses; `null`: off). `GET /api/audit` takes `n`, `actor`, `action`, `result`, `surface`, `peer`, `q`,
`since` and `until` (an age such as `24h`, or an ISO time in UTC). `GET /api/auth/lockouts` lists the
addresses shut out for wrong credentials; `DELETE /api/auth/lockouts/{address}` lets one back in.

The `anthropic` SDK sends `x-api-key`, the `openai` SDK sends `Authorization: Bearer`; both work against
every endpoint below.

## Compatibility matrix

Legend: **yes** = implemented as documented upstream; **partial** = implemented with the limits in the
notes column; **501** = answered with an explicit `not_implemented` error; **no** = a JSON 404.

### LM Studio native v1 (`/api/v1`)

| Endpoint | Status | Notes |
| --- | --- | --- |
| `GET /api/v1/models` | yes | LM Studio's `models[]` entries: `key`, `type`, `publisher`, `display_name`, `architecture`, `quantization{name,bits_per_weight}`, `size_bytes`, `params_string`, `loaded_instances[]`, `max_context_length`, `format`, `capabilities{vision,trained_for_tool_use}`. Additive: `arch`, `state` (`loaded`/`loading`/`not-loaded`), `loaded_context_length`, `loaded_instances[].context_length`, and `object`/`data` mirroring the OpenAI list shape. `bits_per_weight` is `null` (not measured). |
| `POST /api/v1/models/load` | yes | Same manager call as `POST /api/models/{id}/load`: the planner decides placement, and a model that cannot fit is its honest `507 insufficient_vram` with the numbers. `context_length` is the per-conversation window (`ctx_size`). `eval_batch_size`, `flash_attention` and `num_experts` are accepted and reported under `ignored` (the planner owns them). `offload_kv_cache_to_gpu: false` is a 400: the server is GPU-only. Extras: `ttl`, `priority`, `parallel`. |
| `POST /api/v1/models/unload` | yes | `{instance_id}` (or `{model}`); 404 `instance_not_found` when nothing is loaded under that name. |
| `POST /api/v1/models/download` | partial | `model` is a Hugging Face `owner/repo` id or link (`quantization` or `hf.co/owner/repo:QUANT` picks the quant); LM Studio's own catalog ids are not available. Extension: `file` or `group_id` picks one option exactly, as on `POST /api/downloads` (below). Needs a caller on the server's machine or a `models` or `admin` key (it writes to disk), exactly like `POST /api/downloads`. Fetches a vision model's projector, as LM Studio does. |
| `GET /api/v1/models/download/status/{job_id}` | yes | `downloading`/`paused`/`completed`/`failed`. `job_id` is a StudioForge download group. |
| `GET /api/v1/models/download/status` | extension | The same shape for every job (`{"jobs": [...]}`). |
| `POST /api/v1/chat` | **501** | LM Studio's chat is stateful and MCP-aware; this server is stateless. Use `/v1/chat/completions`, `/v1/messages` or `/v1/responses`. |
| any other `/api/v1/*` | no | JSON 404 in the standard error envelope. |

A StudioForge model has at most one running instance, so an `instance_id` is the serving model's id. A
persona (a preset-only virtual model) is served by its base model and reports the base's id.

### OpenAI-compatible (`/v1`)

| Endpoint | Status | Notes |
| --- | --- | --- |
| `GET /v1/models`, `GET /v1/models/{id}` | yes | Lists every downloaded model. Additive `state`, `loaded_context_length` and a `studioforge` block. |
| `POST /v1/chat/completions` | yes | Streaming, tools and `tool_choice`, `response_format` (`text`, `json_object`, `json_schema`), vision (`image_url`) for models with an mmproj. Additive `ttl`, `priority`. |
| `POST /v1/completions` | yes | Same JIT loading, `ttl` and `priority`. |
| `POST /v1/embeddings` | yes | Embedding models only. |
| `POST /v1/rerank` | yes | Rerank models only. |
| `POST /v1/responses` | partial | Stateless subset, see below. |
| `POST /v1/tokenize` | extension | llama-server's tokenizer. |
| `/v1/audio/*`, `/v1/images/*`, `/v1/files`, `/v1/batches`, Assistants | no | Out of scope. |

### llama-server router and native routes (D90)

A client written for stock `llama-server` (build b12110, `tools/server/README.md`) works unchanged; the
extras are StudioForge's. The router vocabulary is canonical for model state and load/unload; the older
`/api/models/{id}/load|load-recommended|unload|plan|plan-recommended` routes keep working and answer with
`Deprecation: @1794182400` and `Link: <docs/MIGRATION.md>; rel="deprecation"` (no `Sunset` yet).

| Endpoint | Status | Notes |
| --- | --- | --- |
| `GET /models` | yes | `data[]` of `{id, path, status{value, args?, failed?, exit_code?}, architecture{input_modalities, output_modalities}, sidecars?, studioforge{...}}`. `status.value` is `unloaded`, `loading` or `loaded` (`failed: true` on an unloaded model whose last launch died). `?reload=1` rescans the library first (admin, like `POST /api/models/scan`). |
| `POST /models/load` | yes | `{"model"}` as in llama-server, plus `context_length` (tokens per slot), `devices`, `allowed_devices`, `parallel`, `min_slots`, `max_slots`, `kv_cache_type`, `kv_cache_type_v`, `kv_unified`, `priority`, `persist`, `lease_id`. `context_length` alone is the strict walk of `load-recommended`; `devices` / `parallel` / `kv_cache_type*` / `force` is the explicit load; a bare model is a plain load. Reply: `{"success": true, ...instance}`. Unknown keys are ignored. |
| `POST /models/load?dryRun=true` | extension | The same decision, nothing started (the same routing rule as the load, `lease_id` included): the plan body with `dry_run: true` and `dry_run_of` (`load` or `load_recommended`). |
| `POST /models/unload` | yes | `{"model", "force"?}` -> `{"success": true, "model": <the instance taken down>, "unloaded": bool}`. A base id from a lease holder unloads its own copy (D91). |
| `POST /tokenize`, `/detokenize`, `/apply-template`, `/completion`, `/infill`, `/embedding`, `/reranking` (`/rerank`) | yes | The child's answer, status and body byte for byte (`stream: true` relays the child's SSE untouched, no `[DONE]` added). Needs an `inference` key. |
| `GET /props`, `GET /slots` | yes | The child's JSON; `/props` gains one key, `studioforge` (instance id, devices, split, parallel, `ctx_per_slot`, KV types, batch sizes, engine tag, `lease_id` when leased). `POST /props` is a 405: per-model settings are the source of truth. |
| `GET /v2/health/live`, `GET /v2/health/ready`, `GET /v2/models/{id}/ready` | yes | KServe v2 probes. The two server probes need no key; ready is 503 while booting or draining. A model is ready (200) only when resident and serving, else 503 with its state. |

**Which model.** A POST names it in the JSON body (`model`), a GET in `?model=`; `X-SF-Model` works on both
(body, then query, then header). With no name: the one resident model that can serve the route, else
`models.default_model`, else `400 model_required` listing the loaded ids. A named model that is not
resident is loaded just in time on a POST; a GET never loads unless it says `?autoload=true`.
`?autoload=false` on any inference POST (native, `/v1/chat/completions`, `/v1/completions`,
`/v1/embeddings`, `/v1/rerank`, `/v1/tokenize`) refuses the load with `404 model_not_loaded`.

**Identity headers** (`server.identity_headers`, default on) on every response: `Server: StudioForge/<ver>`,
`X-Request-Id` (the client's own, when it sent a token of 1-128 safe characters; also bound into the log
line), and on responses a model produced `X-SF-Model` (the instance that served it) and `X-SF-Engine`
(the llama.cpp build). `GET /health` adds `product: "StudioForge"`; `GET /api/capabilities?brief=true`
(`product`, `version`, `features`, `decisions`, `feature_decisions`) needs no key
(`server.public_capabilities_brief`, default on).

`GET /v1/models` entries gain llama-server's `status{value, args}`, `architecture{...}` and `meta{n_vocab,
n_ctx_train, n_embd, n_params, size}`, plus `studioforge.loaded_instances[]` and
`studioforge.max_context_length`; `?loaded=true` keeps only resident models. `state` (`not-loaded`
spelling) stays as before.

**Several instances of one model (D91).** A GPU lease may hold copies of a model, `<model>:<n>` (LM
Studio's instance identifier, `n` from 2) or `<model>@<tag>`, each usable in `model` on every route
above. A base model's `studioforge.loaded_instances[]` lists every loaded instance of it --
`{id, config{context_length, parallel}, context_length, devices, parallel, lease_id, holder,
ephemeral}` -- and each copy is its own `/v1/models` entry with `studioforge.ephemeral: true`,
`lease_id`, `holder`, `devices`. A request naming the base id from a caller that holds its own copy
(`X-SF-Lease`, or `X-SF-Client` equal to the lease's holder, or the lease's key) is served by that
copy; `X-SF-Model` says which. The contract is [MULTI-INSTANCE.md](MULTI-INSTANCE.md).

### Anthropic-compatible

| Endpoint | Status | Notes |
| --- | --- | --- |
| `POST /v1/messages` | partial | See below. Streaming, custom tools, images, `tool_use`/`tool_result` round trip. |
| `POST /v1/messages/count_tokens` | no | Use `POST /v1/tokenize`. |
| Message batches, Files, server-side tools (web search, bash, ...) | no | Refused with a 400 naming the parameter. |

### LM Studio v0 (`/api/v0`)

`GET /api/v0/models[/{id}]`, `POST /api/v0/chat/completions`, `/completions`, `/embeddings`: **yes**, kept
as a mirror. Upstream calls v0 deprecated; new clients should use `/api/v1` and `/v1`.

## Per-request extensions

Honoured **identically** on `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`
(top-level body fields) and, for `ttl` and `priority`, on `POST /api/v1/models/load`. They are consumed
by the gateway and never forwarded to the engine.

| Field / header | Meaning |
| --- | --- |
| `ttl` (seconds) | Idle time after which a model this request loaded may unload. A request may **shorten** the idle timer or lengthen it up to its tier's ceiling (`models.ttl_by_priority`); it can never pin a model (`0` and negatives are ignored) and never unpin one the owner pinned. LM Studio defaults to 60 minutes; StudioForge uses its own configured defaults. |
| `priority` (`1`, `2`, `3`) | The load tier: 1 the model a person is chatting with, 2 a dispatched agent, 3 (default) background. Anything else is a 400 naming `priority`. |
| `X-SF-Client: <label>` | Names the caller in logs and `GET /api/status` (otherwise its IP address). Matched exactly to a GPU lease's holder, it also says whose instance a base model id means (D91). |
| `X-SF-Lease: <lease id>` / `lease_id` | The lease the caller acts for: a base model id then means that lease's own copy of the model (D91). The body field is consumed, never forwarded. |

Just-in-time loading is the default everywhere: naming an unloaded model in any inference request loads
it, and concurrent requests queue behind the one load. Streams carry keep-alive frames while it loads.

## `POST /v1/messages` (Anthropic Messages)

The request is translated to a chat-completions body and run through the same path as
`/v1/chat/completions` (model resolution, vision handling, tool validation, tiering, `ttl`), so the two
surfaces behave the same.

* Supported: `model`, `max_tokens` (required), `system` (string or text blocks), `messages` with `text`,
  `image` (base64 or URL), `tool_use` and `tool_result` blocks, `tools` + `tool_choice`
  (`auto`, `any`, `none`, `tool`; `disable_parallel_tool_use`), `temperature`, `top_p`, `top_k`,
  `stop_sequences`, `stream`.
* Response: `content[]` blocks (`text`, `tool_use`, and `thinking` only when the request enabled
  `thinking` and the engine separates reasoning), `stop_reason` (`end_turn`, `max_tokens`, `tool_use`,
  `stop_sequence`), `usage.input_tokens` / `output_tokens` from the engine's own counts.
* `stop_sequence` is reported only when the engine says which word stopped generation; otherwise a
  stop-sequence stop reads `end_turn`.
* Streaming events: `message_start`, `content_block_start`, `content_block_delta` (`text_delta`,
  `input_json_delta`, `thinking_delta`), `content_block_stop`, `message_delta`, `message_stop`, plus
  `ping` while a model loads and `error` if the engine fails mid-stream.
* Not supported (400, named parameter): document and search-result blocks, server tools, `thinking`
  blocks replayed from history are dropped.
* Errors use Anthropic's envelope, `{"type":"error","error":{"type":"invalid_request_error", "message":
  "...", "code":"..."}}`, with StudioForge's stable `code` added. Authentication failures come from the
  shared middleware and keep the OpenAI envelope; both official SDKs read `error.message` from either.
* Anthropic recommends a large context for agentic use; load the model with `context_length` 32768 or
  more (`POST /api/v1/models/load`).

## `POST /v1/responses` (OpenAI Responses, stateless subset)

* Supported: `model`, `input` (a string, or items: `message`, `function_call`, `function_call_output`;
  parts `input_text`, `output_text`, `input_image`), `instructions`, `tools` (type `function`),
  `tool_choice`, `parallel_tool_calls`, `temperature`, `top_p`, `max_output_tokens`, `text.format`
  (`text`, `json_object`, `json_schema`), `stream`.
* Response: a `response` object with `output[]` (`message` with `output_text` content, `function_call`
  items) and `usage`; `status` is `incomplete` with `incomplete_details.reason = max_output_tokens`
  when the budget ran out.
* Streaming events: `response.created`, `response.in_progress`, `response.output_item.added`,
  `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`,
  `response.function_call_arguments.delta` / `.done`, `response.content_part.done`,
  `response.output_item.done`, `response.completed` (`response.incomplete` when truncated), `error`.
* Not supported (400 `unsupported_parameter`): `previous_response_id`, `item_reference` and
  `background` (they need a response store; send the whole conversation in `input`), built-in tools
  (web search, file search, MCP, computer use, code interpreter), `input_file`. `store`, `metadata`,
  `user`, `include`, `reasoning` and `truncation` are accepted and ignored; `store` is echoed `false`.
  Reasoning items are not emitted.

## Downloads and deletes for a remote operator

Everything below works over HTTP with an `admin` key (the reads need only `read`; the download queue
also takes a `models` key), so routine model work needs nobody at the server. `sfctl` and the MCP tools wrap the same routes.

**Pick a download exactly.** `GET /api/hf/repo/{repo_id}` lists every option with `group_id`,
`files` (repo paths), `dest_files` (the names they will be stored under), `in_subfolder` and
`subfolder_refusal`. `POST /api/downloads` takes `repo_id` plus at most one selector:

| Selector | Matches |
| --- | --- |
| `quant` | The option with that quant label (case-insensitive). If two options share it, the answer is `400 ambiguous_quant` and `error.studioforge.matches` lists each (`group_id`, `files`, `total_bytes`); nothing is queued. |
| `file` | The option whose `files` contains this repo path, e.g. `Model-Q8_0/Model-Q8_0.gguf`; the bare basename works when exactly one option has it (else `400 ambiguous_file`). |
| `group_id` | The option with exactly this `group_id`; if two options share it, `400 ambiguous_group_id` (use `file`). |
| none | The largest option the planner says fits. |

An unknown `file`/`group_id` is `400 download_option_not_found` with every option in
`error.studioforge.options`; two selectors at once are `400 invalid_request`. The answer adds
`model_id` (the registry id the finished model will have) and `dest_files`:

```json
{"group_id": "...", "repo_id": "org/Model-GGUF", "quant": "Q8_0",
 "files": ["Model-Q8_0/Model-Q8_0.gguf"], "mmproj": null,
 "model_id": "org/Model-GGUF/Model-Q8_0", "dest_files": ["Model-Q8_0.gguf"],
 "revision": "0123456789abcdef0123456789abcdef01234567",
 "downloads": [{"id": "...", "status": "queued", "sha256": "...", "verified": null,
                "revision": "0123...4567", "...": "..."}]}
```

**Projector and commit (D93).** `include_mmproj` defaults to `false`: send `true` to fetch a vision
model's projector with it (`studioforge get`, `sfctl download`, the setup wizards and
`POST /api/v1/models/download` all send it). `revision` pins the commit every file is fetched from:
a full 40-character commit sha, or `main`; anything else (another branch, a tag, a short sha) is
`400 invalid_revision` before any request leaves the server. Either way the answer's `revision`, and
each progress row's, is the commit the repository listing named; files are fetched from it
(`resolve/<sha>/...`), so the published `sha256` they are checked against belongs to the same commit.
`null` means the listing named none and the files come from `main`. The CLI flags are
`studioforge get --revision <sha>` and `sfctl download --revision <sha>`.

**Disk floor (D93).** A queue is refused with `400 insufficient_disk` when the free space left after
everything queued would fall below the larger of 10 GiB and `models.download_min_free_gb`;
`error.studioforge` carries `free_bytes`, `queued_bytes`, `min_free_bytes` and `short_bytes`.
Counted are this download and everything else queued or running, not paused downloads. A refused resume
leaves the download as it was. A forced download counts the files it replaces as free, and deletes them
only after this check.

**Files in a repo folder** are stored flat in `<models.dir>/<publisher>/<repo>/` under their
basename. Allowed: a single file, or one complete shard set whose parts share a folder (a projector
may sit elsewhere). Every path segment is validated (no `..`, `.`, backslash, colon, empty
segment, reserved device name, or more than three segments), and the destination must resolve
inside `models.dir` or one of `models.extra_dirs`. Two repository paths, root-level ones included,
that would be stored under one name (compared case-insensitively) refuse both options in the repo
listing (`subfolder_refusal` names both paths) unless both publish the same sha256. A destination
that is already taken answers `409 dest_collision` and nothing is queued or moved: two files of the
download land on one name, another queued/running/paused download writes it, or, for a repo-folder
file, a file is already there that no hash proves to be the same one (sizes differ, the sha256
differs, no sha256 is published, or the file is too large to re-hash; a file this server itself
downloaded with a sha256 check counts as proven; `force` replaces it). Two concurrent requests are
checked one after the other.

**Progress rows** (`GET /api/downloads`) carry `sha256` (the hash the repository published, or
`null`) and `verified`: `"sha256"` (the bytes were hashed), `"length-only"` (no hash was published,
or a large file already on disk was adopted by size), or `null` until the file is finished. It is
stored with the row, so it survives a restart (`null` for rows finished before database migration 014).
Rows also carry `revision` (the commit the file is fetched from; `null` = `main`, and for rows written
before migration 015).

**Integrity per model file (D93).** Each `GET /api/models` row carries `file_integrity`: one
`{"file", "role", "sha256", "verified", "revision"}` per file a load reads (shards in order, then the
projector; `role` is `"model"` or `"mmproj"`, `file` the file name). The other three come from the
completed download row of that exact path -- `sha256` (the hash the repository published),
`verified` (`"sha256"`, `"length-only"`) and `revision` (the commit) -- and are `null` for a file this
server did not download. Finished download rows are kept 30 days; what they recorded is kept after
that (D100). `studioforge ls --json` passes the rows through unchanged.

**Verify on demand (D100).** `POST /api/models/{id}/verify` (admin) re-reads the model's files in the
background and compares them with their recorded sha256. It answers with a job at once: `job_id`,
`state` (`queued`, `running`, `completed`, `failed`, `canceled`), `progress` (`fraction`, `bytes_done`,
`bytes_total`, `file`, `speed_bps`, `eta_s`), `files[]` and `verdict`. Poll
`GET /api/verify/jobs/{job_id}`; `DELETE` it to cancel; `GET /api/verify/jobs` lists this server
session's jobs, newest first. Jobs run one at a time, and asking again for a model that is queued or
running returns that job. A virtual model is checked as its base. The `verdict` of a completed job:

| `verdict` | Means |
| --- | --- |
| `verified` | every file has a recorded sha256 and matches it |
| `partly_verified` | the files with a recorded sha256 match it; the others only passed the structural check |
| `no_recorded_hash` | nothing to compare with: the header is readable and no tensor is cut off, which does not prove the contents |
| `damaged` | a hash differs, or a file is not a complete GGUF |
| `unavailable` | a file is missing or cannot be read |

A file moved to another library folder keeps its recorded hash: it is found by the same path under the
other folder and the same size. `GET /api/models` then gives `verified` as `length-only` at most, because
nobody has hashed the file since the move. When such a file has another hash, its `detail` says that it
differs from what was downloaded to the other folder: damaged in the move, or another version of the same
size. Deleting one of two copies hands the recorded hash to the copy that stays.

Each file's `status` is `ok`, `mismatch`, `structure_ok`, `structure_bad`, `missing`, `unreadable` or
`not_checked`, with `detail`, `expected_sha256` and `actual_sha256`.
`GET /api/models/{id}/verify` gives the last result after a restart too, with `checked_at`,
`changed_since` (a file's size or modification time has moved since) and the `job` in flight.

**Tags and a note per model (D100).** `GET /api/models/{id}/notes` answers `{"model_id", "tags",
"note", "updated_at"}`. `PUT` replaces both; `PATCH` changes what it names: `tags`, `add_tags`,
`remove_tags`, `note` (writes are admin). Tags are stored in lower case, at most 32 per model and 40
characters each; a note is at most 4000 characters. They survive rescans and restarts, are never a
launch setting, and never cause a reload. `GET /api/models` rows carry `tags` and `note`, and
`?tag=coding&tag=fast` (or `?tag=coding,fast`) keeps the models that have all of them.
`GET /api/library/tags` lists the tags in use with counts. These are the owner's own words; the tags
of `GET /api/model-gate` are derived from the model.

**Disk use (D100).** `GET /api/library/disk` answers `models[]` (largest first: `weights_bytes`,
`mmproj_bytes`, `total_bytes`, and `freed_by_delete_bytes`, which leaves out a projector
that something else needs; `mmproj_kept` then names it and `mmproj_wanted_by` the model or file that
needs it), `folders[]` (one per library folder: `models_bytes`, `adapters_bytes`, `leftovers_bytes`,
`other_bytes`, `drive_free_bytes`, `available`) and `drives[]`, each drive once.

**A library folder that is away (D100).** Models under a folder or drive that cannot be reached stay
listed with `stale: true` and `stale_reason`, also when the server was started in the meantime. Loading
one answers `503 model_files_unavailable` before anything is evicted, and deleting its files
`409 library_unavailable`. The file is looked at when it is needed, so a drive that is back works at
once; `POST /api/models/scan` clears the mark.

**Where the weights live (D94).** Each `GET /api/models` row and every `GET /api/models/{id}/plan`
answer carry `gpu_bytes` and `cpu_bytes`: the weight bytes a load puts on the GPUs, and the bytes
llama.cpp keeps in host memory whatever `-ngl` says (the per-layer token-embedding / n-gram lookup
table `per_layer_token_embd.weight` of Gemma-3n and the Qwen4 / Qwen3.8-Flash-Next families, D73).
They come from the GGUF tensor table and sum to `size_bytes`; `mmproj_bytes` and the KV cache are
separate. Size a card choice from `gpu_bytes`, not the file size: a Qwen4-35B-A3B Q8_0 is a 60 GB
file with about 38 GB on the GPUs. Without a tensor table the whole file is `gpu_bytes`.

**Delete honestly.** `DELETE /api/models/{id}?delete_files=true&confirm=true` removes the model's
files, its leftover `<file>.part` and `<file>.corrupt-*` files, its finished download rows, and the
`publisher/repo` and `publisher` folders if that left them empty (never a model directory itself).
It answers `200 {"model_id", "files_deleted", "removed": [...], "failed": [], "download_rows_removed": [...]}`
only when every path went; otherwise `500 delete_incomplete` with `removed` and `failed`
(`{path, reason}`) in `error.studioforge`. A model a standing GPU lease names (or a copy of it) is
refused with `409 model_leased`, as a loaded one is with `model_loaded`; deleting the files of a
model whose file, or another shard of whose set, a queued/running/paused download writes is refused
with `409 download_active` (`error.studioforge.downloads`). The panel's delete takes the same path.
A `.part` that any download row other than a completed one names (failed and canceled rows keep
theirs for a Resume) is never removed. `virtual_models_removed` (present when there were any) names the virtual copies that went
with their base; no rescan brings those back.

Deleting the files of a model that others name as their `draft_model_id` answers `409 model_in_use`
(`error.studioforge.draft_for`); `force=true` deletes them anyway, unless one of those models is
loaded (`model_loaded`). `DELETE /api/adapters/{id}` answers `409 adapter_in_use` for an adapter a
model's saved settings attach (`force=true` overrides) or a loaded model has applied (nothing
overrides). A model file that is a symlink is unlinked; what it points to stays.

**When the files move (D100).** A model whose file is not where the last scan found it is refused with
`409 model_files_moved`, and nothing is changed: rescan (`POST /api/models/scan`) and delete again. When
none of a model's files could be deleted, the model stays listed as it was, with its saved settings,
note and virtual copies. When the same file also exists under another library folder, that copy stays;
the answer names it in `other_copy`, and the settings, note and virtual copies are kept for it. The next
scan lists it. A projector stays while another model uses it, or while a model file beside it is in no
list yet, such as a quant with a shard missing; adapters, MTP heads and models with another projector do not
hold it. The files that are left of a split model can be deleted when a shard is gone and is under no other
library folder. A model found in two library folders is read from the first one, unless
that copy is cut short and the other is not.

**Leftovers.** `GET /api/downloads/leftovers` (admin: it shows absolute paths) lists stale
`<name>.gguf.part` and `<name>.gguf.corrupt-YYYYmmdd-HHMMSS[-n]` files under the model directories
that no download row owns (every row not `completed` owns its `.part`): `path`, `kind`,
`size_bytes`, `modified_at`, `age_s`, plus `count` and `total_bytes`.
`DELETE /api/downloads/leftovers?confirm=true` (admin) removes them, re-checking ownership just
before each file, and answers `removed[]` and `freed_bytes`, or `500 delete_incomplete` with
`removed[]`/`failed[]`. Both answer `503 leftovers_unavailable` on a secondary instance and while
the download queue is still loading at startup.

## Live run monitor (D95)

Off unless a load asks for it. Turn it on with the load, or on a model already loaded:

```http
POST /api/models/{id}/load
{"parallel": 8, "ctx_size": 65536, "lease_id": "...", "monitor": {"fixes": ["drop_slots"]}}

PUT /api/models/{id}/monitor
{"interval_s": 300, "fixes": ["drop_slots", "drop_context"], "min_gen_tps": 5}
```

`monitor` takes `true` (checks and reports only), a list of fixes, or the object above. Each fix is
off unless named, and a fix **reloads the model, cutting its in-flight requests**:

| fix | what it does |
|---|---|
| `restart` | the same shape again; only for slow generation with memory to spare, once per run (D97) |
| `drop_slots` | fewer slots, same context per slot, sized from the memory deficit |
| `drop_context` | less context per slot, same slots |
| `add_devices` | spread onto free cards (the lease's own cards when leased) |

A card out of headroom (`card_full`, `vram_overrun`) acts on the first check; slow generation after
`monitor.strikes_to_fix` checks in a row. Slow means per-stream speed under `monitor.min_gen_tps`,
under `monitor.slow_fraction` of the run's first checks, or (D97) under
`monitor.history_slow_fraction` of what the run averaged *before* the monitor attached (llama.cpp's
lifetime counters, reported as `pre_monitor`) while no more streams are busy than then. A
`slow_generation` issue carries `memory_ok`: true means every card had room, so the engine, not
memory, is the cause, and `restart` is the fix that helps. `GET /api/models/{id}/monitor` returns the last report:

- `throughput.aggregate_tps`: every stream together, tokens per wall-clock second (from `/slots`);
  `per_stream_tps`: what one request sees; `busy_slots`.
- `planned_bytes` / `measured_bytes` / `delta_pct` and `verdict`: `ok` (within 10%),
  `planner_under` (the planner needs work for this architecture), `planner_over` (memory left
  unused); `per_gpu[]` the same per card, with `free_bytes` and `spare_bytes`.
- `could_add_slots` and `could_raise_ctx_per_slot_to`: what the free memory over headroom would hold.
- `issues[]`: `card_full`, `vram_overrun`, `split_mismatch`, `slow_generation`, `restarted`,
  `not_ready`; `fixes[]`: each fix applied, with `from` / `to` and `result`.

`GET /api/monitor` lists every monitored run and the last finished ones. `POST
/api/models/{id}/monitor/check` runs a check now (`{"allow_fix": true}` lets it fix).
`DELETE /api/models/{id}/monitor` stops it. MCP: `load_model(monitor=...)`, `monitor_status`,
`set_monitor`. `/health` carries `monitor_issues`, and every check is appended to
`<data_dir>/logs/monitor.jsonl`.

## Engines (D98)

Several llama.cpp builds can be installed at once: one default, and a pin, a rule or an automatic choice
for the models that need another. What that means is in [`ENGINES.md`](ENGINES.md#several-engines-side-by-side).

| Route | Scope | What it does |
| --- | --- | --- |
| `GET /api/engines` | `read` | `default`, `previous_default`, `engines[]` (tag, name, version, source, health, `used_by`, ...), `rules[]` |
| `GET /api/engines/{tag}` | `read` | The same row with `files` (sha256 each), `size_bytes` and `features` |
| `PATCH /api/engines/{tag}` | `admin` | `name`, `notes` |
| `DELETE /api/engines/{tag}` | `admin` | `409 engine_in_use` names what still uses it; `leftovers` names the folder of files that were in use and stayed |
| `POST /api/engines/{tag}/default` | `admin` | The same as `POST /api/engine/activate` `{"tag"}` |
| `POST /api/engines/{tag}/check` | `admin` | `{"load_test": false}`: files, start, options, GPUs |
| `POST /api/engines/add` | `admin`, on this machine unless `engine.custom_engines` says otherwise | `source` (`github`, `url`, `local`), `name`, `version`, and `repo`/`release`/`asset`, `url`/`sha256`, or `path` |
| `POST /api/engines/rollback` | `admin` | The previous default becomes the default |
| `POST /api/engines/prune` | `admin` | `{"keep": null, "dry_run": true}`: remove old official builds nothing uses |
| `GET`, `POST /api/engines/rules`, `DELETE /api/engines/rules/{id}` | `read`, `admin` | `{"engine_tag", "architecture", "model", "note"}`; `affects` lists the models that match now, `cannot_load` those among them the engine cannot load |
| `GET /api/models/{id}/engine` | `read` | `choice` (`engine_tag`, `source`, `reason`), `suggestion`, `engines[]`, `running`, `reload_needed` |
| `PUT /api/models/{id}/engine` | `admin` | `{"engine_tag": "b13581"}` pins, `null` unpins |

`GET /api/engine` and the other `/api/engine/*` routes are unchanged: `active` there is the default engine.
A loaded model carries `resolved_engine_tag` (the build it runs on) and `engine_source`. A model that no
installed engine can load is still `400 unsupported_architecture`; `error.studioforge.suggestion` now says
what would help (`action`: `pin`, `install`, `unpin` or `find`).

## Usage by key (D102)

Requests, prompt tokens, completion tokens and errors per API key, model and UTC day. Counts only:
no prompt or reply text and no key secret is stored. Admin scope (on an install with no keys: from
the server's own machine).

```http
GET /api/usage?from=2026-12-01&to=2026-12-31&key=laptop&model=org/model-Q4_K_M&group_by=key,model
```

| parameter | meaning |
|---|---|
| `from`, `to` | UTC days, `YYYY-MM-DD`, both included |
| `key` | a key id (`key:ab12...` or `ab12...`) or a key name |
| `model` | an exact model id |
| `group_by` | comma list of `day`, `key`, `model` (default all three; empty for totals only) |
| `limit` | most rows returned (default 1000, up to 10000); `truncated` says if more exist |

```json
{"from": null, "to": null, "group_by": ["key"],
 "rows": [{"key_id": "key:ab12cd34", "key_name": "laptop", "requests": 41, "errors": 1,
           "prompt_tokens": 90211, "completion_tokens": 18444, "total_tokens": 108655,
           "unknown_usage_requests": 2}],
 "totals": {"requests": 41, "errors": 1, "prompt_tokens": 90211, "completion_tokens": 18444,
            "total_tokens": 108655, "unknown_usage_requests": 2},
 "truncated": false, "enabled": true, "retention_days": 400}
```

- **Metered:** the inference POSTs of `/v1` (chat, completions, embeddings, rerank, messages,
  responses), `/api/v0` and the llama-server natives (`/completion`, `/infill`, `/embedding`,
  `/reranking`, `/rerank`). Tokenize, detokenize, apply-template and token counting are not.
- **Tokens are the engine's own.** A stream is read from its closing usage frame, or from the final
  `timings` when the client did not ask for usage. When the engine reports nothing (the client hung
  up mid-stream, a native embedding reply, a failed load), the request is counted in
  `unknown_usage_requests` and adds no tokens. Nothing is estimated.
- **Errors** are requests answered 4xx or 5xx, or ending in an error frame inside a 200 stream.
  Requests refused at authentication (401, a key over its rate limit) have no key and are not
  counted. A request that names no known model is counted under `model: ""`.
- `key_id` is `key:<id>`, `owner:<name>`, `legacy` (`server.api_key`), `local` or `anonymous`.
- Totals are written every few seconds off the request path (reading flushes first) and kept for
  `usage.retention_days`; `usage.enabled: false` stops counting.
- `GET /metrics` carries the same counters since start, per key:
  `studioforge_key_requests_total`, `_errors_total`, `_prompt_tokens_total`,
  `_completion_tokens_total`, `_unknown_usage_total` (`key` and `name` labels; past 100 keys the rest
  share `key="other"`), for an `admin` caller only, like `GET /api/usage`. The rest of `/metrics` is `read`.

`sfctl usage [--from] [--to] [--key] [--model] [--group-by]` prints it; in the panel:
Advanced, Accounts & keys, Usage by key.

## Settings backup (D102)

Admin scope (on an install with no keys: from the server's own machine). The upload is the zip itself
as the request body.

```http
POST /api/backup                      -> application/zip
POST /api/backup/inspect?mode=merge   (body: the zip) -> the changes, writes nothing
POST /api/backup/restore?mode=merge&confirm=true   (body: the zip) -> applies them
```

Without `confirm=true` a restore is a dry run. `mode` is `merge` (default: add and overwrite) or
`replace` (also remove model settings, tags and notes, engine rules and virtual models the backup
does not have). Both answer `{manifest, mode, changes: {config[], model_settings, virtual_models,
model_notes, engine_rules, benchmarks}, warnings[],
needs_restart[], needs_reload[], nothing_to_change, applied}` (`auto_backup` after a restore). A file
that is not a valid backup is `400 invalid_backup`, one from a newer build `400 backup_too_new`, one
over 32 MiB `413`; a config the server would refuse to save (an exposed bind with no account, say) is
refused with that error. What is and is not in the zip:
[`CONFIGURATION.md`](CONFIGURATION.md#backup-and-restore-d102).

## Notices (D104)

What a person would want to hear about without looking. Admin scope (on an install with no keys: from
the server's own machine).

```http
GET  /api/notices?unread=false&active=false&limit=100
POST /api/notices/read    {"ids": [3, 4]}   or {"all": true}
POST /api/notices/test    -> {"ok": bool, "detail": "..."}
```

`GET` answers `{notices: [{id, kind, severity, subject, message, action, raised_at, resolved_at,
active, read}], unread, active, enabled, webhook: {configured, host, last_error}}`, newest change
first. `severity` is `info`, `warning` or `error`. One row per episode of a condition: it is not repeated
while the condition lasts, and it gets a `resolved_at` (and turns unread once more) when it ends.

| `kind` | Raised when |
| --- | --- |
| `model_gave_up` | a model kept crashing and is no longer restarted |
| `library_drive` | a model folder cannot be reached |
| `disk_space` | a model or data drive has less free than `notices.low_disk_gb` |
| `key_expiry` | an API key lapses within 14 days (`info`), 3 days (`warning`) or has (`error`) |
| `engine_check` | an installed engine failed its check, or there is no engine |
| `download_failed` | a download is in the failed state |
| `backup` | the last settings backup could not be made |
| `damaged_files` | verification found a model file damaged |

With `notices.webhook_url` set, each `raised`, `updated` (it got worse) and `resolved` is POSTed
there:

```json
{"schema": "studioforge.notice/v1", "event": "raised", "id": 12, "kind": "disk_space",
 "severity": "warning", "subject": "...", "message": "...", "action": "...",
 "raised_at": "2026-01-31T12:00:00Z", "resolved_at": null, "text": "..."}
```

The address follows the tenant URL rule (loopback, a tailnet address, or a host in
`tenants.allowed_hosts`), redirects are not followed, each send has 5 seconds and 3 attempts.

## The OpenClaw-style flow

OpenClaw preloads through the native load endpoint, then chats. The same three calls work for any
LM Studio client:

```bash
# 1. What is downloaded, and what is loaded? (`key` is the id to use everywhere else.)
curl -s http://HOST:1234/api/v1/models -H "Authorization: Bearer $KEY" | jq '.models[] | {key, state, loaded_instances}'

# 2. Preload a model with a 32k window, and let it idle out after ten minutes.
curl -s http://HOST:1234/api/v1/models/load -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "vendor/model-Q4_K_M", "context_length": 32768, "ttl": 600}'
# -> {"type":"llm","instance_id":"vendor/model-Q4_K_M","context_length":32768,"status":"loaded",...}

# 3. Chat with that key, on whichever surface the client speaks.
curl -s http://HOST:1234/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "vendor/model-Q4_K_M", "messages": [{"role": "user", "content": "hello"}]}'
```

`POST /api/v1/models/unload` with `{"instance_id": "vendor/model-Q4_K_M"}` releases it. If the load
does not fit, the answer is `507` with the planner's numbers (`error.studioforge`), never a silent CPU
spill; see [`OPENCLAW.md`](OPENCLAW.md) for how an agent should react.

## Errors

Every route answers errors with `{"error": {"message", "type", "code", "param"}}` (an optional
`studioforge` block carries diagnostics; `/v1/messages` uses Anthropic's envelope with the same `code`).
Unknown routes, including anything unrecognised under `/api/v1`, are JSON 404s in that envelope.

Management routes (`/api/*` except the LM Studio trees, and `/models/*`) answer RFC 9457
`application/problem+json` to a caller that sends `Accept: application/problem+json`: `type`
(`urn:studioforge:error:<code>`), `title`, `status`, `detail`, `instance` (`urn:studioforge:request:<id>`,
the `X-Request-Id`), `code`, `fix`, `retry_after_s` and `studioforge`, with the legacy `error{}` object
embedded whole. Without that header the body is the envelope above, unchanged, plus a `Deprecation` marker;
the default flips only once every caller has migrated. Inference routes never negotiate.

Codes introduced with the compatibility surface:

| `code` | HTTP | Where | Meaning |
| --- | --- | --- | --- |
| `not_implemented` | 501 | `POST /api/v1/chat` | This server does not implement the endpoint; `error.studioforge.alternatives` lists what to use. |
| `unsupported_parameter` | 400 | `/v1/messages`, `/v1/responses`, `/api/v1/models/*` | A field or content type that would change the answer is not supported; `param` names it. |
| `instance_not_found` | 404 | `POST /api/v1/models/unload`; every route taking `model` (D91) | The model exists but has no loaded instance; or a lease instance id whose lease ended, or that never existed (never JIT-loaded). |
| `instance_released` | 410 | an inference request in flight (an SSE error frame mid-stream) | The lease that owned the instance ended under the request (D91). |
| `instance_held` | 409 | load, unload, lease grant | The instance belongs to another holder; only an admin with `force` on its exact id may touch it (D91). |
| `instance_in_use` | 409 | `POST /api/models/{id}/unload`, `/models/unload`, `/api/v1/models/unload` | A lease-held model is serving other clients' requests; `error.studioforge.in_flight_clients` names them. Send `force: true` to cut them (D91). |
| `instance_ambiguous` | 409 | unload | A base id names several of the caller's own copies; name the exact id (D91). |
| `instance_id_conflict` | 409 | `POST /api/leases` | An instance tag's id is taken (D91). |
| `launch_key_not_allowed` | 400 | `POST /api/leases` | An instance `launch` key other than the context, slots and KV types (D91). |
| `download_not_found` | 404 | `GET /api/v1/models/download/status/{job_id}` | No such download job. |
| `model_required` | 400 | native routes, `POST /models/load` and `/models/unload` | No model was named and the choice is not unique; `error.studioforge.resident` lists the loaded ids. |
| `model_not_loaded` | 404 | any inference POST with `?autoload=false`; native `GET`s | The model is not resident and this request said not to load it. |
| `tool_call_parse_failed` | 502 | `/v1/*` | The engine could not parse the model's tool call; its own message is kept verbatim. |
| `context_exceeds_training` | 400 | `load-recommended`, `POST /models/load` | The context asked for is past the trained window; `error.studioforge.n_ctx_train` has the number. |

The existing codes (`model_not_found`, `insufficient_vram`, `model_busy`, `context_exceeded`, ...) apply
unchanged.

## Verifying compatibility

`tests/unit/compat/` pins the wire formats offline, including the official `openai` and `anthropic`
SDKs against an in-process app. `tests/compat/` runs the same flows against a real test instance on an
alternate port (never the live one):

```bash
COMPAT_BASE_URL=http://127.0.0.1:11234 COMPAT_MODEL=<chat model id> \
  uv run pytest tests/compat -m compat -q -p no:cacheprovider
```

The example payloads in `tests/fixtures/lmstudio/` are derived from LM Studio's documentation, not
captured from a running LM Studio; the README beside them says which. Set `COMPAT_LMSTUDIO_URL` to diff
the model-list shape against a real LM Studio 0.4 or later.
