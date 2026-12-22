# SPDX-License-Identifier: MIT-0
"""The GPU broker: priorities, a queue and polite preemption (docs/BROKER.md).

A self-contained core. It knows cards, memory, tenants, leases and time; it knows nothing of
models, engines or HTTP, does no I/O and imports nothing else of this server
(``tests/unit/broker/test_isolation.py`` enforces it). **It is not wired into the live lease
routes yet**; ``docs/BROKER-INTEGRATION.md`` says how that is done.

``model``      data, limits, clock, effects
``policy``     who counts as which tenant, and which class that gives
``hostmem``    commit charge: declared, used, left
``occupancy``  what is really on the cards, against what leases explain
``scheduler``  one pure decision: who gets which cards, and who has to leave
``core``       the state machine around it: requests, leases, notices, terms, restarts
``events``     CloudEvents envelope, ring buffer, per-key visibility
``views``      the contract's documents (lease, ticket, state, whoami), filtered per caller
``store``      SQLite persistence
``keyhook``    the interface to key management
``simulator``  deterministic tenants on a fake clock, and trace replay
"""
