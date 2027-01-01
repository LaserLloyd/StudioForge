# studioforge-tenant

The tenant side of StudioForge's **VRAM Tenant Protocol (`vt.1`, and `vt.2` below)**, as one small Python package:
lease a GPU before you allocate on it, keep the lease alive while you work, release it when you
stop, announce yourself to the registry, and answer a vacate request the way the protocol expects.
The contract itself is [`docs/TENANTS.md`](../../docs/TENANTS.md) in the StudioForge repository;
this package is the client every tenant would otherwise write by hand.

Pure Python 3.12, **`httpx` only**, never imports `studioforge`. It does not start StudioForge, does
not start anything else, and never sends `force`.

## Install

```bash
# in the StudioForge checkout, on the GPU box
cd packages/studioforge-tenant && uv build --wheel -o dist
# in the tenant's own virtualenv
uv pip install ./dist/studioforge_tenant-*.whl
```

## Use

```python
import asyncio, secrets
from studioforge_tenant import (
    TenantClient,
    Granted,
    Refused,
    Unreachable,
    Unsupported,
    vacate_asgi_route,
)

TOKEN = secrets.token_urlsafe(32)  # minted per process; never logged

client = TenantClient(
    "http://127.0.0.1:1234",  # StudioForge
    "speechforge",  # holder == holder_family == registry name
    priority=2,  # the D46 class of your claims (see TENANTS.md §2)
    vacate_url="http://127.0.0.1:1236/v1/speech/vacate",
    vacate_token=TOKEN,
    api_key=None,  # or the server's key / MCP PIN when one is set
    version="0.9.1",
    kind="module",  # "module" shows a Warm button on StudioForge's GUI
    health_url="http://127.0.0.1:1236/health",
    warm_url="http://127.0.0.1:1236/v1/speech/warm",
    capabilities=["stt", "tts"],
)


async def boot() -> None:
    await client.release_stale()  # a crash of ours, or a StudioForge restart (D61)
    await client.register()  # idempotent; Unsupported on an older server


async def open_session() -> int | None:
    outcome = await client.acquire("auto", prefer=[3, 2], min_free_gib=8, idle_ttl_s=1200)
    match outcome:
        case Granted(lease_id=lease_id, devices=[device]):
            asyncio.create_task(client.touch_loop(lease_id, while_active=session_is_busy))
            return device  # allocate HERE, and nowhere else
        case Refused(retryable=True, retry_after_s=wait):
            ...  # cool down `wait` seconds, ask again
        case Refused():
            ...  # lease_conflict / insufficient_vram: stand down or elsewhere;
            # outcome.considered says what stood on each card
        case Unsupported():
            return (await client.acquire([3])).devices[0]  # pre-D78 server: name the card
        case Unreachable():
            ...  # SpeechForge S16: only onto a card NVML shows clearly free
    return None


# the D56 callback, mounted on the tenant's own server (Starlette / FastAPI shown):
app.mount("/v1/speech/vacate", vacate_asgi_route(client.token_matches, drain_unload_release))
```

`drain_unload_release(request: VacateRequest)` is yours: stop taking new work, finish the piece in
flight, free the VRAM, `await client.release(request.lease_id)`. Answer within the drain budget
(`request.deadline_s`, 180 s by default); the route itself already refused anything that was not a
`POST`, from loopback, carrying your token in constant time.

## Outcomes

| Outcome | Meaning | What to do |
| --- | --- | --- |
| `Granted(lease_id, devices, view, placement)` | the card is yours | allocate on `devices`; `touch_loop`; `release` when done |
| `Refused(status, code, message, retry_after_s, considered, details)` | StudioForge said no and why | `retryable` (`lease_vacating`, `model_busy`, `priority_hold`) → wait and re-ask; otherwise stand down or ask for another card |
| `Unreachable(reason)` | no answer, or not a StudioForge | S16: load unleased only onto a clearly free card; never treat silence as a grant |
| `Unsupported(missing, reason)` | the server predates what was asked (`auto_placement`, `tenant_registry`) | fall back: explicit devices, no registration |

Every call is bounded by `timeout_s` (5 s) and returns a value rather than raising.

`touch` renews with `PATCH /api/leases/{id}` (StudioForge 2.4, D87). A server older than 2.4
answers that with 405; the client then uses the older `POST /api/leases/{id}/touch` for the rest of
its life, so one client works against both.

## How SpeechForge would adopt it

SpeechForge's `lease.py` (its S3/S16) already does what this package does, in its own words. The
mechanical change: replace its `LeaseClient` with `TenantClient("...:1234", "speechforge", 2,
vacate_url=..., vacate_token=...)`; `acquire(device)` becomes `acquire([device])` — or
`acquire("auto", prefer=[3], min_free_gib=8)` to let StudioForge pick the first free 3090 instead of
walking `gpu.devices` itself; `touch`, `release`, `release_stale` keep their names and semantics;
its vacate FastAPI route becomes `app.mount(VACATE_PATH, vacate_asgi_route(client.token_matches,
residency.vacate))`. Behaviour it keeps unchanged: class 2, never `force`, the idle TTL of
`idle_unload_s + 300`, the S16 rule on `Unreachable`. New: `await client.register()` at boot with
`kind="module"`, `health_url` and `warm_url`, so the Tenants card shows it and the operator can warm
it from StudioForge's panel.

## How an image-generation tenant would adopt it

Such a tenant holds ComfyUI's card under its own holder name at class 3 (the job's class
when a job re-asks), registers `VACATE_PATH` with a per-process token, adopts an existing lease
at boot and fails open. With this package: `TenantClient("...:1234", "imagegen", 3,
vacate_url=..., vacate_token=...)`; the pinned card is `acquire([pin.index])` (explicit, so a
better class can still ask it to vacate — automatic placement never triggers D56); the boot-time
adoption becomes `release_stale()` followed by a fresh `acquire`, or stays as it is (adoption is
a valid choice the protocol allows); `touch_loop(..., while_active=lambda: queue_busy())` replaces
its own keep-alive; `register(kind="tenant", health_url=".../health", status_url=".../ui/api/status")`
puts it on the Tenants card. Its `lease_mode` ladder (`off`/`advisory`/`hold`/`hold_forced`) stays
its own policy; the package simply never sends `force`, so `hold_forced` would remain a direct
call if the operator insists on it.

Neither repository is modified by this package existing; adoption is each project's own change.

## `vt.2`: wait for a card instead of being refused

[`docs/BROKER.md`](../../docs/BROKER.md) adds priorities, a queue and polite preemption. `BrokerSession` is its client, for programs that work
in threads (from asyncio: `await wait_async(request)`), and it needs nothing but the standard library. It can be adopted today: against a server without the
broker it sends `vt.1` calls only, and by default gives up where `TenantClient` does.

```python
from studioforge_tenant import BrokerSession, KeySource, claim

key = KeySource("<your data folder>/secrets.env")  # or the variable STUDIOFORGE_API_KEY

with BrokerSession("http://127.0.0.1:1234", "video-pipeline", key=key) as broker:
    request = broker.request(
        claims=[
            claim("render", min_free_gib=30, prefer=[1, 0]),
            claim("helper", min_free_gib=20, prefer=[2, 3], optional=True),
        ],
        priority=2,  # 1 a person waits, 2 a person asked, 3 background
        host_memory_gib=50,
        expected_duration_s=5400,
        grace_s=90,
        on_preempt=leave,  # giving a handler is what makes you preemptible
        job_id=random_id,
    )  # opaque: never a title or a file name
    lease = request.wait(cancel=stop, on_update=lambda w: show(w.message))
    if not lease:
        show(lease.message)  # NotGranted: cancelled, expired, refused, down, key
    else:
        work(
            lease.cards("render"), lease.cards("helper")
        )  # an empty list: the optional card was not granted
        lease.release()


def leave(lease, notice):  # in its own thread; notice.seconds_left()
    if not notice.forced:
        return finish_soon()  # only asked; a worse notice calls this again
    stop_taking_work()
    save()
    free_memory()
    lease.release()  # you are already back in the queue:
    resume_when(lease.successor)  #   lease.successor.wait()
```

| | |
| --- | --- |
| `request.wait(mode="once")` | Now or not at all; `retry_after_s` says when asking again may help |
| `lease.guard(minutes=60)`, `lease.checkpoint()` | Not to be preempted for a while (class 2: 75 min; class 3: 20 min, and class 1 passes); a good moment to stop |
| `lease.shrink([2])`, `lease.set_priority(1)`, `lease.set_remaining(900)`, `lease.set_pids([...])` | Give back some cards; change class; help the estimates; say which processes are yours |
| `lease.release(requeue=True)` | Yield early and keep the place |
| `lease.ended` | `None`, `released`, `yielded`, `preempted` (**not** a failure) or `lost` |
| `broker.pause(["my-lane"], devices=[0, 1], for_s=7200)`, `broker.extend(id, for_s=...)`, `broker.clear_reservation(id)` | Lend the cards of your own lanes, with your own key. Go on with your own pausing whatever it answers |
| `broker.presence(True)`, `broker.reserve(...)`, `broker.set_tenant(...)` | Presence; the owner's settings (admin key) |

Expected trouble is a false value with a `message` for people, never an exception.

### Against an older server

| | |
| --- | --- |
| `vt1_retry="today"` (default) | Asks again where `Refused.retryable` says so; a card that is simply held ends the wait at once with `code="lease_conflict"` |
| `vt1_retry="always"` / `"never"` | Asks until `max_wait_s` / asks once |
| `acquire_timeout_s` | 900 s by default there: an acquire may load models before it answers |
| `NotGranted("down", code="reply_lost")` | The answer was lost and a lease may stand in your name; `details["leases"]` names candidates. It is not asked again behind your own lease |
| `holder`, `vt1_force`, `vt1_reason`, `vt1_ttl_s`, `vacate_url`, `vacate_token` | Sent as given |
| `lease.is_vt1` | Then `guard`, `checkpoint` and `shrink` answer `False`: there is no such thing |

A request with several claims is the one thing `vt.1` cannot say: they become several leases, taken one after the other and all given back if a required one is missing.

### Keys

The key lives in **one place per program**: the line `STUDIOFORGE_API_KEY=...` in that program's secrets file, or the environment variable of that name, which wins. There is no
parameter for it, it never goes into a URL, and a changed file is noticed without a restart.

- `broker.whoami()` is what a "Test key" button needs: tenant, scopes, default priority, ceiling, and a plain sentence. `KeyProblem.kind` is `missing`, `rejected` or `too_weak`; its message
  says where to set the key.
- `KeySource.status()` is what a Keys page needs: set or not, from where, the last four characters. `store()` and `remove()` change the file and keep it private to its owner.
- From a shell: `python -m studioforge_tenant keys list|set|test|remove --file <secrets file>`; `set` reads the value from a prompt or stdin.

### Testing your program

```python
from studioforge_tenant.testing import FakeBroker

with FakeBroker(speed=20) as fake:  # loopback, a free port, standard library only
    held = fake.hold([1])  # someone else has card 1
    ...  # your program, with fake.url
    fake.end(held)
    fake.preempt(lease_id)
    fake.go_down()
    fake.come_up()
    fake.set_occupied(0, gib=8)
```

With `FakeBroker(plan_ahead=True)` a program that is asked to leave is told where to go: take a lease with a `vacate_url` on card 1, ask for card 1 at a better class, and the
request your program gets has `move_to`. Book cards with `POST /api/broker/v1/overrides` (`count`, `class_keys`, `starts_in_s`) and read `GET /api/broker/v1/plan`; `fake.set_disk(12)` makes
the disk low (`disk_low` in every reply about a lease, event `disk.low`).

`FakeBroker(protocol="vt.1")` is an older server. `python -m studioforge_tenant.testing --port 1289` serves one by hand.

**Vendoring:** copy `src/studioforge_tenant/` whole (MIT-0, `httpx` only). `testing/` may be left out of a release.

## Licence

MIT-0 (MIT No Attribution), the same terms as StudioForge.
