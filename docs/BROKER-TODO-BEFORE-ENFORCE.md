<!-- SPDX-License-Identifier: MIT-0 -->
# Before the broker may enforce

Two findings of the review of the `observe` build (2026-12-23). Neither matters while the broker only observes. What else `enforce` needs is in
[`BROKER-INTEGRATION.md`](BROKER-INTEGRATION.md).

## 1. A change that cannot be saved must be refused

**Now.** Once the broker's database is closed or cannot be written, `POST /api/broker/v1/overrides` still answers `201` and `PUT /api/broker/v1/presence` still
answers `200`, though nothing was saved. An override made while the server shuts down is lost, and its caller was told that it stands. In `observe` an override keeps
nobody off a card, so nothing goes wrong yet.

**Why.** `BrokerService._save` catches the `StoreError`, logs it and sets `saved = False`; only `submit` with a queue and `change_policy` look at the outcome. Routes that
read the database, or save a policy, already answer `503 broker_not_ready` with `Retry-After`.

**To do.** Creating, changing and clearing an override: save first or take the change back, then answer `503 broker_not_ready`, as `submit` does for a ticket. Decide the same
for presence: it is short-lived and may stay in memory, but then `BROKER.md` has to say so.

**Done when** a test closes the database and shows that no override route reports success, and that the refused override is not in the state either.

## 2. Look at free commit memory before switching over

**Now.** During the review, free commit memory was just under the broker's own `low` mark (`host_low_gib`, 24 GiB). While it observes, the level is only shown. With `enforce`
it decides: from `low` on (under 24 GiB) new class 3 work waits, from `short` on (under 16) class 2 waits too and the largest idle model is unloaded, and at `critical`
(under 8) a lease may be told to leave.

**To do.** Before a deploy with `enforce`, read `host_memory` in `GET /api/broker/v1/state` and look through the hourly `broker observe: the last hour` lines (`host_memory`) for how often
the level was `low` or worse. If that is the machine's normal state, adjust `host_reserve_gib`, `host_low_gib` and `host_short_gib` in the policy first, or `enforce` begins with everybody waiting.

**Done when** the check before the deploy prints the free commit memory and its level, and the marks have been compared with some days of observing.
