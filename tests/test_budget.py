from ensemble_ppml.privacy.budget import within_budget


def test_no_budget_allows_everything():
    assert within_budget(None, None) is True
    assert within_budget(123.0, None) is True


def test_no_epsilon_yet_is_allowed():
    assert within_budget(None, 8.0) is True


def test_budget_enforced():
    assert within_budget(3.0, 8.0) is True
    assert within_budget(7.999, 8.0) is True
    assert within_budget(8.0, 8.0) is False     # reached the budget -> reject
    assert within_budget(9.0, 8.0) is False


def test_infinite_epsilon_over_finite_budget():
    assert within_budget(float("inf"), 8.0) is False
