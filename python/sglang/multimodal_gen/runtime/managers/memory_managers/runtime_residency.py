# SPDX-License-Identifier: Apache-2.0
"""Follow the VRAM that is actually free while the server runs.

Startup calibration places components for the VRAM that was free at startup.
Later another process can take part of it, and a request can be larger than
the calibrated shape. Before each request the worker compares the expected
peak of the current placement with what the device can give now; when it does
not fit, the residency planner picks a lower-memory placement for the current
budget and the worker applies it before the request runs. An out-of-memory
error inside the forward does the same with the observed shortfall, and the
request is retried from its pre-forward state. When the VRAM comes back, the
calibrated placement is restored exactly by rolling the runtime rounds back.

Residency only decides where weights live; the kernels and their inputs are
the same, so a request produces the same bytes under every placement.
"""

from __future__ import annotations

import re

from sglang.multimodal_gen.runtime.managers.memory_managers.auto_residency import (
    AppliedResidencyChange,
    WarmupMemoryRecord,
    estimate_default_workload_peak_bytes,
)

# Restoring moves weights back to the GPU; wait until the freed VRAM has been
# seen at two request boundaries so a co-tenant that frees and re-claims
# memory does not make every request pay a transition. The calibrated
# placement must also fit with this much of the budget to spare, so restore
# and demotion do not trigger on the same budget.
RESTORE_CONFIRMATIONS = 2
RESTORE_MARGIN_FRACTION = 0.05
# Allocations outside the measured peak (allocator rounding, library
# workspaces) still need room when the measured reserved/allocated gap is 0.
MIN_ALLOCATOR_MARGIN_BYTES = 256 * 1024**2
# Demote-and-retry attempts for one request. The second attempt sees the
# first attempt's corrected estimate, so a third is rarely more informative
# than the error it would hide.
MAX_OOM_RETRIES = 2
MIN_OOM_CORRECTION_BYTES = 256 * 1024**2

_TRIED_TO_ALLOCATE = re.compile(
    r"tried to allocate\s+([0-9.]+)\s*(b|kib|mib|gib|tib)", re.IGNORECASE
)
_UNIT_BYTES = {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3, "tib": 1024**4}


def failed_allocation_bytes(error: BaseException | str) -> int:
    """Size of the allocation an allocator OOM reports, or 0 when absent."""
    match = _TRIED_TO_ALLOCATE.search(str(error))
    if match is None:
        return 0
    return int(float(match.group(1)) * _UNIT_BYTES[match.group(2).lower()])


class RuntimeResidencyGovernor:
    """Per-rank state for placement changes after startup calibration.

    ``records`` describe the calibrated placement. Runtime rounds only lower
    device memory, so planning a further round from those records overstates
    the current usage and errs toward moving more weights off the device.

    Like the startup planner, the governor trusts the calibrated placement for
    the default workload at the budget it was calibrated with, even where the
    extrapolated peak exceeds that budget: warmup ran it, and video warmups
    are shorter than the request they stand for.
    """

    def __init__(self) -> None:
        self.records: list[WarmupMemoryRecord] = []
        self.constant_weight_bytes = 0
        self.calibrated_budget_bytes = 0
        self.trusted_units = 0
        self.rounds: list[list[AppliedResidencyChange]] = []
        self._measured_peaks: dict[int, int] = {}
        self._restore_streak = 0
        self.last_units: int | None = None
        # (units, budget) at which the last demotion found nothing to apply
        self._failed_demotion: tuple[int, int] | None = None

    @property
    def calibrated(self) -> bool:
        return any(record.succeeded for record in self.records)

    @property
    def demoted(self) -> bool:
        return bool(self.rounds)

    def calibrate(
        self,
        records: list[WarmupMemoryRecord],
        *,
        constant_weight_bytes: int,
        budget_bytes: int,
        default_units: int | None,
    ) -> None:
        self.records = list(records)
        self.constant_weight_bytes = constant_weight_bytes
        self.calibrated_budget_bytes = budget_bytes
        self.trusted_units = max(
            [default_units or 0]
            + [record.workload_units() for record in records if record.succeeded]
        )
        self.rounds = []
        self._measured_peaks = {}
        self._restore_streak = 0
        self._failed_demotion = None

    def calibrated_peak_bytes(self, units: int) -> int | None:
        return estimate_default_workload_peak_bytes(
            records=self.records,
            target_units=units,
            constant_weight_bytes=self.constant_weight_bytes,
        )

    def expected_peak_bytes(self, units: int) -> int | None:
        """Allocated peak of a request of ``units`` under the current placement.

        Completed requests on this placement are the ground truth; the
        calibrated estimate only contributes the activation difference between
        their shape and this one.
        """
        calibrated = self.calibrated_peak_bytes(units)
        if self._measured_peaks:
            reference_units = min(
                self._measured_peaks, key=lambda measured: abs(measured - units)
            )
            measured = self._measured_peaks[reference_units]
            if reference_units == units:
                return measured
            reference_calibrated = self.calibrated_peak_bytes(reference_units)
            if calibrated is None or reference_calibrated is None:
                return None
            return max(0, measured + calibrated - reference_calibrated)
        if self.rounds:
            # Not measured since the last change; the request that triggered
            # the change runs next and provides the measurement.
            return None
        return calibrated

    def shortfall_bytes(
        self, *, units: int, budget_bytes: int, margin_bytes: int
    ) -> int:
        """How far the current placement exceeds the budget for ``units``.

        The margin is the allocator's own overhead, not the planner's reserve:
        a placement calibrated close to the budget still fits it.
        """
        if not self.rounds and self._calibrated_budget_holds(units, budget_bytes):
            return 0
        expected = self.expected_peak_bytes(units)
        if expected is None:
            return 0
        return max(0, expected + margin_bytes - budget_bytes)

    def _calibrated_budget_holds(self, units: int, budget_bytes: int) -> bool:
        return units <= self.trusted_units and budget_bytes >= (
            self.calibrated_budget_bytes * (1 - RESTORE_MARGIN_FRACTION)
        )

    def oom_correction_bytes(
        self, *, units: int, observed_peak_bytes: int, failed_bytes: int
    ) -> int:
        """Planning correction after an OOM at ``units``.

        The request needed at least what it held plus the allocation that
        failed; charge the estimate's error on top of the planner's own peak.
        """
        needed = observed_peak_bytes + failed_bytes
        expected = self.expected_peak_bytes(units) or self.calibrated_peak_bytes(units)
        error = needed - expected if expected is not None else failed_bytes
        return max(error, failed_bytes, MIN_OOM_CORRECTION_BYTES)

    def calibrated_placement_fits(
        self, *, units: int, budget_bytes: int, margin_bytes: int
    ) -> bool:
        if units <= self.trusted_units and budget_bytes >= self.calibrated_budget_bytes:
            return True
        calibrated = self.calibrated_peak_bytes(units)
        if calibrated is None:
            return False
        return calibrated + margin_bytes <= budget_bytes * (1 - RESTORE_MARGIN_FRACTION)

    def should_restore(
        self, *, units: int, budget_bytes: int, margin_bytes: int
    ) -> bool:
        """Restore at a request boundary, for servers that are never idle."""
        if not self.rounds:
            self._restore_streak = 0
            return False
        fits = self.calibrated_placement_fits(
            units=units, budget_bytes=budget_bytes, margin_bytes=margin_bytes
        )
        self._restore_streak = self._restore_streak + 1 if fits else 0
        return self._restore_streak >= RESTORE_CONFIRMATIONS

    def record_round(self, applied: list[AppliedResidencyChange]) -> None:
        self.rounds.append(applied)
        self._measured_peaks = {}
        self._restore_streak = 0
        self._failed_demotion = None

    def take_rounds(self) -> list[list[AppliedResidencyChange]]:
        rounds, self.rounds = self.rounds, []
        self._measured_peaks = {}
        self._restore_streak = 0
        self._failed_demotion = None
        return rounds

    def record_failed_demotion(self, *, units: int, budget_bytes: int) -> None:
        self._failed_demotion = (units, budget_bytes)

    def demotion_known_to_fail(self, *, units: int, budget_bytes: int) -> bool:
        """Whether planning again would repeat the last failed demotion.

        Nothing changed that could make it succeed until the request grows
        smaller or the budget grows back.
        """
        if self._failed_demotion is None:
            return False
        failed_units, failed_budget = self._failed_demotion
        return units >= failed_units and budget_bytes <= failed_budget * (
            1 + RESTORE_MARGIN_FRACTION
        )

    def record_request_peak(self, *, units: int, peak_allocated_bytes: int) -> None:
        self.last_units = units
        self._measured_peaks[units] = max(
            peak_allocated_bytes, self._measured_peaks.get(units, 0)
        )
