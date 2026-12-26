# SPDX-License-Identifier: MIT-0
"""The decision itself, without a broker around it."""

from __future__ import annotations

import copy
import itertools
import random
import time
from typing import Any

import pytest

from studioforge.broker.hostmem import Memory
from studioforge.broker.model import Card, Claim, Limits, Process, Spec
from studioforge.broker.occupancy import Occupancy
from studioforge.broker.scheduler import (
    CardView,
    Holder,
    Model,
    OpenWindow,
    Reach,
    Step,
    View,
    Want,
    class_against,
    decide,
    find_placement,
    satisfiable,
)

LIMITS = Limits()
PLENTY = Memory("ok", 200.0, 0.0, 16.0)
BENCH = frozenset({"bench"})


def card(index: int, holder: str | None = None, **more: Any) -> CardView:
    size = more.pop("size", 32.0)
    given = {"class_key": f"c{size:g}", "total_gib": size, "free_gib": size, "bare_gib": size}
    return CardView(index, holders=(holder,) if holder else (), **{**given, **more})


def want(id: str, *claims: Claim, priority: int = 3, tenant: str = "translator", **more: Any):
    at = more.pop("at", 0.0)
    spec = Spec(claims=claims or (Claim(),), **more.pop("spec", {}))
    return Want(id, tenant, priority, at, at, 1000.0 - at, spec, **more)


def holder(id: str, *devices: int, priority: int = 3, tenant: str = "bench", **more: Any):
    values = {"mode": "requeue", "created_at": 0.0, "leaves_at": 1045.0, **more}
    return Holder(id, tenant, priority, devices, **values)


def view(
    cards: list[CardView], *wants: Want, holders: tuple[Holder, ...] = (), **more: Any
) -> View:
    return View(
        now=1000.0,
        limits=LIMITS,
        memory=PLENTY,
        occupancy=Occupancy(healthy=True),
        cards={c.index: c for c in cards},
        holders={h.id: h for h in holders},
        wants=wants,
        **more,
    )


def free(cards: list[CardView]) -> dict[int, Reach]:
    return {c.index: Reach(c, Step.FREE) for c in cards}


# -- finding cards -------------------------------------------------------------------------


def brute_force(claims: list[Claim], cards: list[CardView], used: frozenset[int]) -> bool:
    if not claims:
        return True
    claim, rest = claims[0], claims[1:]
    ok = [c for c in cards if c.index not in used and c.total_gib >= claim.min_free_gib]
    if claim.devices is not None:
        named = [c for c in ok if c.index in claim.devices]
        picks = [named] if len(named) == len(claim.devices) else []
    else:
        ok = [c for c in ok if claim.class_key in (None, c.class_key)]
        ok = [c for c in ok if c.index not in claim.avoid]
        found = itertools.combinations(ok, claim.count)
        picks = [list(p) for p in found if len({c.class_key for c in p}) == 1]
    return any(brute_force(rest, cards, used | {c.index for c in p}) for p in picks)


@pytest.mark.parametrize("seed", range(60))
def test_a_placement_is_found_exactly_when_there_is_one(seed):
    dice = random.Random(seed)
    cards = [card(i, size=dice.choice([16.0, 24.0, 32.0])) for i in range(dice.randint(1, 7))]
    claims = []
    for n in range(dice.randint(1, 4)):
        if dice.random() < 0.3:
            some = tuple(dice.sample(range(len(cards)), dice.randint(1, min(2, len(cards)))))
            claims.append(Claim(f"c{n}", devices=some))
        else:
            claims.append(
                Claim(
                    f"c{n}",
                    count=dice.randint(1, 3),
                    class_key=dice.choice([None, None, "c16", "c32"]),
                    min_free_gib=dice.choice([0, 20, 30]),
                    avoid=(0,) if dice.random() < 0.2 else (),
                )
            )
    found = find_placement(claims, free(cards), Step.FREE)
    assert (found is not None) == brute_force(claims, cards, frozenset())
    if found is not None:
        taken = [d for devices in found.values() for d in devices]
        assert len(taken) == len(set(taken))


@pytest.mark.parametrize("seed", range(40))
def test_the_cheapest_set_of_victims_is_found_as_by_trying_all(seed):
    """Class, lost work, spare cards and age, in that order, over every possible set of cards."""
    dice = random.Random(seed)
    cards, holders = [], []
    while len(cards) < 7:
        size = dice.choice([1, 1, 1, 2, 3])
        some = tuple(range(len(cards), len(cards) + size))
        id = f"l{len(holders)}"
        more = {"lost_s": float(dice.randint(0, 3)), "created_at": float(dice.randint(0, 3))}
        more["can_shrink"] = dice.random() < 0.3
        holders.append(holder(id, *some, priority=dice.choice([2, 3]), **more))
        cards += [card(d, id) for d in some]
    count = dice.randint(1, 4)

    def price(chosen: tuple[int, ...]) -> tuple[Any, ...]:
        cut = [h for h in holders if set(h.devices) & set(chosen)]
        return (
            len(cut),
            sorted(-h.priority for h in cut),
            sum(h.lost_s for h in cut),
            sum(len(set(h.devices) - set(chosen)) for h in cut if not h.can_shrink),
            sorted(-h.created_at for h in cut),
        )

    found = decide(view(cards, want("r", Claim(count=count), priority=1), holders=tuple(holders)))
    best = min(price(c) for c in itertools.combinations(range(len(cards)), count))
    assert price(found.verdicts["r"].placement["main"]) == best


def test_a_claim_that_fits_anywhere_leaves_the_only_card_of_a_picky_one():
    cards = [card(0, size=16.0), card(1, size=32.0)]
    claims = [Claim("any", prefer=(1,)), Claim("big", min_free_gib=30)]
    assert find_placement(claims, free(cards), Step.FREE) == {"any": (0,), "big": (1,)}


def test_the_search_ends_soon_even_when_every_card_is_different():
    cards = [card(i, f"l{i}") for i in range(16)]
    holders = tuple(holder(f"l{i}", i, lost_s=float(i)) for i in range(16))
    hard = view(cards, want("r", Claim(count=8), priority=1), holders=holders)
    started = time.perf_counter()
    found = decide(hard).verdicts["r"]
    assert time.perf_counter() - started < 1.0
    assert found.placement == {"main": tuple(range(8))}, "those that lose least"


def test_satisfiable_looks_at_the_machine_and_not_at_who_is_on_it():
    busy = [Card(0, "big", 32.0, 1.0), Card(1, "big", 32.0, None)]
    assert satisfiable(busy, [Claim(count=2)])
    assert not satisfiable(busy, [Claim(count=3)])
    assert not satisfiable(busy, [Claim("a", devices=(0,)), Claim("b", devices=(0, 1))])


# -- the decision --------------------------------------------------------------------------


def test_deciding_changes_nothing_and_always_says_the_same():
    cards = [card(0, "a"), card(1, "b"), card(2)]
    wants = [want(f"r{i}", priority=1 + i % 3, at=float(i)) for i in range(6)]
    moment = view(cards, *wants, holders=(holder("a", 0), holder("b", 1, priority=2)))
    before = copy.deepcopy(moment)
    first = decide(moment)
    assert moment == before
    shuffled = view(cards, *reversed(wants), holders=(holder("b", 1, priority=2), holder("a", 0)))
    second = decide(shuffled)
    assert first.verdicts == second.verdicts and first.leases == second.leases


def test_no_card_is_promised_twice_in_one_round():
    moment = view([card(0), card(1)], *[want(f"r{i}", priority=1, at=float(i)) for i in range(5)])
    verdicts = decide(moment).verdicts
    assert [verdicts[f"r{i}"].outcome for i in range(5)] == ["grant", "grant", *["wait"] * 3]


def test_who_may_borrow_a_set_aside_card_does_not_collect_it_for_itself():
    """The first request keeps its mark on the card, though the second could use it for now."""
    holders = (holder("busy", 1, mode="ask", done_at=5000.0), holder("long", 2, mode="ask"))
    cards = [card(0), card(1, "busy"), card(2, "long", size=16.0)]
    first = want("first", Claim(devices=(0, 1)), priority=2)
    second = want("second", Claim(devices=(0, 2)), at=1.0, spec={"expected_duration_s": 60.0})
    found = decide(view(cards, first, second, holders=holders))
    assert found.holds[0].request_id == "first"
    assert found.verdicts["first"].set_aside == (0,)
    assert found.verdicts["second"].set_aside == ()


def test_among_equal_victims_the_one_with_the_fewest_cards_too_many_goes():
    holders = (holder("wide", 0, 1, 2), holder("narrow", 3))
    cards = [card(i, "wide") for i in range(3)] + [card(3, "narrow")]
    found = decide(view(cards, want("r", priority=1), holders=holders))
    assert set(found.leases) == {"narrow"}


def test_among_equal_victims_the_youngest_goes():
    holders = (holder("old", 0, lost_s=5.0), holder("young", 1, created_at=500.0, lost_s=5.0))
    found = decide(view([card(0, "old"), card(1, "young")], want("r", priority=1), holders=holders))
    assert set(found.leases) == {"young"}


def test_nobody_is_cut_for_a_plan_that_hangs_on_somebody_who_can_only_be_asked():
    holders = (holder("cut", 0), holder("ask", 1, mode="ask", can_ask=True))
    moment = view(
        [card(0, "cut"), card(1, "ask")], want("r", Claim(count=2), priority=1), holders=holders
    )
    found = decide(moment)
    assert set(found.leases) == {"ask"} and not found.leases["ask"].forced


@pytest.mark.parametrize(
    ("asker", "other", "expected"),
    [
        (want("r", window=BENCH, tenant="bench"), holder("h", 0, tenant="translator"), 2),
        (want("r", window=BENCH, tenant="bench"), holder("h", 0, tenant="bench"), 3),
        (want("r", window=BENCH, tenant="bench", priority=2), holder("h", 0), 2),
        (want("r", outranks=True), holder("h", 0), 0),
        (want("r"), holder("h", 0), 3),
    ],
)
def test_the_class_that_cuts(asker, other, expected):
    assert class_against(asker, other) == expected


def test_aging_changes_the_place_in_the_queue_and_not_the_right_to_cut():
    old = want("old", at=1000.0 - LIMITS.reserved_after_s)
    found = decide(view([card(0, "h")], old, holders=(holder("h", 0),)))
    assert not found.leases


def test_a_window_without_work_waiting_changes_no_ranks():
    moment = view(
        [card(0)],
        want("waited", at=0.0),
        want("requested", priority=2, at=500.0),
        windows=(OpenWindow(BENCH),),
        class3_grants={0: {"bench": 900.0}},
    )
    assert decide(moment).verdicts["requested"].outcome == "grant"


# -- speed ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["blocked", "cutting"])
def test_two_hundred_requests_and_sixteen_cards_take_well_under_a_tenth_of_a_second(kind):
    """The bound is generous for a busy machine; measured on an idle one it is a few times less."""
    dice = random.Random(1)
    mode = "ask" if kind == "blocked" else "requeue"
    holders = tuple(holder(f"l{i}", i, mode=mode, lost_s=dice.random()) for i in range(16))
    wants = [
        want(
            f"r{i}",
            *[Claim(f"c{n}", count=dice.choice([1, 1, 2, 4])) for n in range(dice.choice([1, 2]))],
            priority=dice.choice([1, 2, 3]),
            at=float(i),
        )
        for i in range(200)
    ]
    moment = view([card(i, f"l{i}") for i in range(16)], *wants, holders=holders)
    times = []
    for _ in range(5):
        started = time.perf_counter()
        decide(moment)
        times.append(time.perf_counter() - started)
    assert min(times) < 0.1


@pytest.mark.parametrize(
    ("outsider", "wants", "unloads"),
    [(6.0, 30.0, []), (0.0, 31.5, []), (6.0, 24.0, ["other"]), (0.0, 30.0, ["other"])],
)
def test_no_model_is_unloaded_for_a_request_that_could_not_start_then(outsider, wants, unloads):
    """The asker's own model is part of what the bare card offers, not memory on top of it."""

    def model(id: str, gib: float, priority: int, tenant: str) -> Model:
        return Model(
            id=id,
            tenant=tenant,
            priority=priority,
            devices=(0,),
            ready_at=0.0,
            busy=False,
            present=False,
            pinned=False,
            stay_until=0.0,
            yields_at=5000.0,
            by_timer=False,
            own_time_until=None,
            keeps_its_time=False,
            drain_until=None,
            unloading=False,
            commit_gib=gib,
            gib={0: gib},
        )

    models = {"mine": model("mine", 10.0, 1, "chat"), "other": model("other", 8.0, 3, "bench")}
    one = card(
        0,
        free_gib=13.0 - outsider,
        bare_gib=31.0,
        models=("mine", "other"),
        processes=(Process(0, 99, 0.0, outsider, "other"),) if outsider else (),
    )
    asks = want(
        "rq",
        Claim(devices=(0,), min_free_gib=wants),
        priority=1,
        tenant="chat",
        spec={"vt2": not outsider, "model_ids": ("mine",)},
    )
    assert list(decide(view([one], asks, models=models)).models) == unloads
