from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Radiotracer:
    name: str
    radionuclide: str
    half_life_minutes: float

    def remaining_activity(self, injected_activity_mbq: float, elapsed_minutes: float) -> float:
        if injected_activity_mbq < 0:
            raise ValueError("Injected activity must be non-negative.")
        if elapsed_minutes < 0:
            raise ValueError("Elapsed minutes must be non-negative.")
        decay_factor = 0.5 ** (elapsed_minutes / self.half_life_minutes)
        return float(injected_activity_mbq * decay_factor)

    def decay_correct_count_rate(self, counts: float, injected_activity_mbq: float, elapsed_minutes: float) -> float:
        remaining = self.remaining_activity(injected_activity_mbq, elapsed_minutes)
        if remaining <= 0:
            raise ValueError("Remaining activity must be positive.")
        return float(counts / remaining)


TRACERS: dict[str, Radiotracer] = {
    "tc-99m sestamibi": Radiotracer("Tc-99m sestamibi", "Tc-99m", 360.6),
    "tc-99m tetrofosmin": Radiotracer("Tc-99m tetrofosmin", "Tc-99m", 360.6),
    "tl-201 chloride": Radiotracer("Tl-201 chloride", "Tl-201", 4380.0),
    "rb-82 chloride": Radiotracer("Rb-82 chloride", "Rb-82", 1.27),
}


def get_tracer(name: str) -> Radiotracer:
    key = name.strip().lower()
    if key not in TRACERS:
        available = ", ".join(sorted(tracer.name for tracer in TRACERS.values()))
        raise KeyError(f"Unknown tracer {name!r}. Available tracers: {available}")
    return TRACERS[key]


def uptake_ratio(stress_corrected: float, rest_corrected: float) -> float:
    if math.isclose(rest_corrected, 0.0):
        raise ValueError("Rest corrected count rate must be non-zero.")
    return float(stress_corrected / rest_corrected)

