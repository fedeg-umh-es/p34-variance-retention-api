import math

from evaluation.skill import relative_skill


def test_relative_skill_matches_expected_formula() -> None:
    assert math.isclose(relative_skill(8.0, 10.0), 0.2)
    assert math.isclose(relative_skill(10.0, 10.0), 0.0)
