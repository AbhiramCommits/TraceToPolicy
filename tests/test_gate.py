import pytest

from tracetopolicy.loop import DEFAULT_THRESHOLDS, gate


def decide(before, after, tokens=(100.0, 100.0)):
    """Outcomes are one letter per task: c is correct, anything else is a way to fail."""
    models = []
    for outcomes, mean_tokens in zip((before, after), tokens, strict=True):
        models.append(
            {
                "accuracy_final": outcomes.count("c") / len(outcomes),
                "mean_tokens_per_task": mean_tokens,
                "task_outcomes": {i: "correct" if o == "c" else o for i, o in enumerate(outcomes)},
            }
        )
    return gate(*models, DEFAULT_THRESHOLDS)


def test_better_model_is_promoted():
    promote, reasons, details = decide("ccccxxxx", "ccccccxx")
    assert promote and "improved" in reasons[0]
    assert details["accuracy_delta"] == 0.25


@pytest.mark.parametrize("after", ["ccccxxxx", "xxxxcccc", "cccxxxxx", "xxxxxxxx"])
def test_equal_or_worse_model_is_refused(after):
    promote, reasons, _ = decide("ccccxxxx", after)
    assert not promote and "did not improve" in reasons[0]


def test_better_model_that_breaks_three_tasks_the_same_way_is_refused():
    promote, reasons, details = decide("ccccxxxxxx", "cyyycccccc")
    assert not promote and details["broken_tasks"] == {"y": 3}
    assert reasons == ["too many solved tasks now fail: {'y': 3}"]


def test_a_failure_that_only_changes_its_kind_is_not_a_regression():
    assert decide("cxxxxxxx", "ccyyyyyy")[0]


def test_cost_is_counted_per_solved_task():
    assert decide("ccxxxxxx", "ccccxxxx", tokens=(100, 190))[0]  # twice the answers
    promote, reasons, _ = decide("ccccxxxx", "cccccxxx", tokens=(100, 190))
    assert not promote and "tokens per solved task rose 52.0%" in reasons[0]


def test_a_model_that_solves_nothing_can_be_replaced():
    assert decide("xxxxxxxx", "ccccyyyy", tokens=(50, 500))[0]


def test_models_must_have_seen_the_same_tasks():
    with pytest.raises(ValueError, match="same tasks"):
        decide("cc", "ccc")
