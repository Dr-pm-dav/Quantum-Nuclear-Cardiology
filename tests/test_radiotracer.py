import pytest

from quantum_nuclear_cardiology.radiotracer import get_tracer, uptake_ratio


def test_half_life_activity_halves_after_one_half_life():
    tracer = get_tracer("Tc-99m sestamibi")

    assert tracer.remaining_activity(1000.0, tracer.half_life_minutes) == pytest.approx(500.0)


def test_decay_corrected_count_rate_uses_remaining_activity():
    tracer = get_tracer("Tc-99m tetrofosmin")
    count_rate = tracer.decay_correct_count_rate(5000.0, 1000.0, tracer.half_life_minutes)

    assert count_rate == pytest.approx(10.0)


def test_uptake_ratio_rejects_zero_rest_reference():
    with pytest.raises(ValueError):
        uptake_ratio(1.0, 0.0)

