# Findings in the lease and scheduling code, 2026-12-22

For the builders of the GPU priority and queue broker. The engine, model, crash, security and operations
work of 22-23 December did not change this code; these came up on the way. Line numbers are of the branch
`review/engines` on 23 December. Neither is fixed. Both come from reading the code, not from a reproduction.

## 1. A lease's own copy of a model hides that the model's drive is away

- **Where:** `core/instances.py`, `instance_record()`: the copy is made with `stale: False` and
  `stale_reason: None`, whatever the base record says.
- **What happens:** a model whose drive has gone is marked `stale` and refused with
  `503 model_files_unavailable` before anything is touched (`core/manager.py`,
  `_refuse_unavailable_files`, D100). That check looks only at `record.stale`. A copy (`X:2`, `X@tag`) made
  under a lease reads as present, so its load plans, may evict idle models, and only then dies on the
  missing file.
- **Scenario:** the library drive is away; a client takes a lease with `instances: [{model: X}]` and sends a
  request to the copy.
- **Suggested fix:** carry `stale` and `stale_reason` over from the base. They were probably cleared because
  a saved copy is rebuilt at start-up, before the first scan; the check looks at the disk itself, so a
  record that is marked `stale` but present still loads.

## 2. A crash that is not about VRAM can evict a bystander

- **Where:** `core/manager.py`, `TRANSIENT_LOAD_MARKERS` contains `"ggml_assert"`; `_start_with_retry` then
  evicts the least recently used unpinned model on the card and tries again.
- **What happens:** any failed assertion counts as "out of memory just now". On 22 December a child died on
  `GGML_ASSERT(sched->context_buffer != NULL)`, most likely because system memory ran out. There was nothing
  to evict on that card. Had there been, an idle model would have been unloaded for a fault that freeing
  VRAM does not cure.
- **Suggested fix:** let a failed assertion with no memory message beside it take the crash retry of D99
  first (same plan, nothing evicted), and evict only if the output names an allocation failure. The crash
  retry already exists next to the eviction retry and runs only when that one declines.
