"""Marking real pictures against labels: what counts as found, wrong, and not counted."""
import json

import numpy as np

from ramp_replay.evaluation.real import add_up, detector_marks

LABELS = dict(frames=[dict(index=7, objects=[dict(cls="aircraft", box=[100, 100, 500, 300]), dict(cls="person", box=[600, 200, 620, 250]), dict(cls="person", box=[700, 200, 720, 250])], unsure=[[900, 100, 950, 200]])])


def found(index):
    assert index == 7
    return np.array([[102, 98, 498, 305, .9, 0], [601, 201, 621, 251, .8, 2], [600, 199, 619, 249, .7, 2], [905, 105, 945, 195, .9, 2], [300, 600, 330, 680, .05, 2]])


def test_a_box_counts_once_and_an_unsure_place_counts_for_nothing():
    objects, boxes = detector_marks(LABELS, found)
    assert [o[2] for o in objects] == [1, 1, 0]                        # the third person was missed
    assert sorted(boxes) == [["aircraft", "right"], ["person", "right"], ["person", "wrong"]]      # a second box on the same person is wrong, the unsure and the weak one are left out


def test_the_card_adds_up_and_calls_expected_flags_right():
    flags = [dict(clip="a", judged_by="a tester", flags=[dict(kind="zone", start=1, verdict=v, why="") for v in ("real", "expected", "false")])]
    card = add_up([detector_marks(LABELS, found)], flags, "note")
    assert (card["clips"][0]["real"], card["clips"][0]["false"]) == (2, 1)
    assert card["detector"]["person"]["recall"]["hits"] == 1 and card["detector"]["person"]["recall"]["n"] == 2
    json.dumps(card)
