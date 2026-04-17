"""Skill score computations relative to an explicit baseline."""


def relative_skill(model_error: float, baseline_error: float) -> float:
    """Compute skill as improvement relative to the baseline error."""
    if baseline_error == 0:
        return 0.0
    return 1.0 - (model_error / baseline_error)
