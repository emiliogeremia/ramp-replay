"""The memory answers from records or refuses. These tests use a real simulated shift."""
import numpy as np
import pytest

from ramp_replay.memory import backtest, checks, priority, reconstruct, trends
from ramp_replay.memory.answer import EXAMPLES, Memory
from ramp_replay.store import StoreError


@pytest.fixture
def memory(filled):
    site, store, _ = filled
    return Memory(store, site["zone"])


@pytest.mark.parametrize("question", EXAMPLES)
def test_every_example_question_gets_an_answer(memory, question):
    a = memory.ask(question)
    assert a["ok"], a["text"]
    assert a["reading"] and a["text"]


@pytest.mark.parametrize("question", ["Why did the driver speed?", "Who was in the taxilane?", "How many people were injured?", "Will there be an accident tomorrow?", "What is the weather in Paris?", "How many people were smoking?",
                                      "asdf", "How many vehicles were in the hangar?", "Is the ramp safe?"])
def test_questions_the_record_cannot_answer_are_refused(memory, question):
    a = memory.ask(question)
    assert not a["ok"] and not a["rows"]


def test_counts_match_the_database(memory):
    for kind, words in (("zone", "wrong zone alerts"), ("speed", "speeding alerts"), ("prop", "propeller alerts")):
        a = memory.ask(f"How many {words}?")
        assert a["ok"] and a["count"] == memory.store.value("SELECT COUNT(*) FROM incidents WHERE kind=?", kind)


def test_while_engines_running_really_overlaps_an_engine(memory):
    a = memory.ask("How many vehicles were on the stand while engines were running?")
    assert a["ok"]
    engine = memory.store.rows("SELECT start, end FROM facts WHERE kind='engine'")
    assert all(any(r["start"] < e["end"] and r["end"] > e["start"] for e in engine) for r in a["rows"])


def test_answers_carry_evidence_and_limits(memory):
    a = memory.ask("Show every wrong zone alert")
    assert a["rows"] and all(r["incident"] and r["provenance"] == "simulated" for r in a["rows"])
    assert any("simulated" in l for l in a["limits"])


def test_nothing_recorded_is_not_zero(store):
    a = Memory(store).ask("How many alerts last week?")
    assert not a["ok"] or "recorded" in a["text"] or a["limits"]


# ---- rebuilding, backtests, checks
def test_an_incident_is_rebuilt_from_the_record(memory):
    i = memory.store.incidents("i.kind='zone'")[0]
    view = reconstruct.rebuild(memory.store, i["id"])
    assert any(l.get("main") for l in view["lines"]) and [l["t"] for l in view["lines"]] == sorted(l["t"] for l in view["lines"])
    assert set(i["tracks"]) <= {t["number"] for t in view["scene"]["tracks"]} and view["limits"]


def test_backtest_repeats_history_and_a_tighter_limit_flags_less(memory):
    same = backtest.compare(memory.store, {"speed": {"limit": 8.0}})["rules"]["speed"]
    assert same["replayed"] == same["proposed"]
    tight = backtest.compare(memory.store, {"zone": {"hold": 60}})["rules"]["zone"]
    assert tight["proposed"] < tight["replayed"] and tight["playback_match"] > .6
    with pytest.raises(StoreError):
        backtest.compare(memory.store, {"zone": {"colour": 2}})


def test_checks_only_draw_windows_without_flags(memory):
    s = memory.store.value("SELECT id FROM sessions LIMIT 1")
    made = checks.draw(memory.store, s, 10, seed=1)
    flags = memory.store.rows("SELECT start, COALESCE(end, key_time) AS end FROM incidents WHERE session=?", s)
    for w in memory.store.rows(f"SELECT * FROM checks WHERE id IN ({','.join(map(str, made))})"):
        assert not any(f["start"] < w["end"] and f["end"] >= w["start"] for f in flags)
    assert checks.estimate(memory.store)["checked"] == 0
    for c in made:
        checks.answer(memory.store, c, "sam", "clear")
    e = checks.estimate(memory.store)
    assert e["checked"] == len(made) and e["missed"] == 0 and e["missed_high"] > 0       # no misses found is not no misses
    with pytest.raises(StoreError):
        checks.answer(memory.store, made[0], "sam", "missed")


def test_miss_estimate_is_right_on_average():
    """Hide a known number of misses, sample 20 windows at a time, and see that the interval holds them."""
    from ramp_replay.evaluation.stats import weighted_poisson
    rng, inside, totals = np.random.default_rng(3), 0, []
    for _ in range(400):
        active, quiet = rng.random(120) < .10, rng.random(360) < .01
        a, q = rng.choice(active, 16, False).sum(), rng.choice(quiet, 4, False).sum()
        total, low, high = weighted_poisson([a, q], [120 / 16, 360 / 4])
        truth = active.sum() + quiet.sum()
        totals.append(total - truth)
        inside += low <= truth <= high
    assert inside / 400 > .9 and abs(np.mean(totals)) < 2


def test_queue_order_is_only_used_when_it_beats_guessing(memory):
    store = memory.store
    assert priority.train(store, 0)["used"] in (True, False)
    for i in store.incidents():
        store.verdict(i["id"], "sam", "real" if np.random.default_rng(i["id"]).random() < .5 else "false")
    report = priority.train(store)
    if not report["used"]:
        assert store.value("SELECT COUNT(*) FROM incidents WHERE priority IS NOT NULL") == 0


def test_trends_need_enough_data(memory):
    t = trends.trend_of(memory.store, memory.store.incidents(), "UTC")
    assert "weeks" in t and "not" in t["text"].lower() or t["weeks"]


def test_a_stand_is_not_mixed_up_with_its_gear_spot(memory):
    from ramp_replay.memory.language import Reader, _zone
    zones = {"Gear spot A2": "gear", "Stand A2": "stand", "Taxilane": "taxilane"}
    assert [_zone(Reader(t), zones) for t in ("on stand a2", "at a2", "in gear spot a2", "near the taxilane")] == ["Stand A2", "Stand A2", "Gear spot A2", "Taxilane"]


def test_a_shift_nobody_judged_has_no_false_alarm_rate(memory):
    from ramp_replay.memory.checks import false_alarms
    memory.store.db.execute("DELETE FROM verdicts")
    assert false_alarms(memory.store)["false_per_hour"]["rate"] is None
