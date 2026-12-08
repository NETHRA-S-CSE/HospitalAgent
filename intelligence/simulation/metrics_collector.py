"""Continuous-time telemetry and metrics computation for SimPy hospital simulation."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from intelligence.simulation.resource_manager import HospitalResourceManager
from intelligence.simulation.schemas import (
    DepartmentSimulationMetrics,
    InventorySkuMetrics,
    PatientJourney,
    SimulationMetrics,
)


METRIC_DEFINITIONS: dict[str, str] = {
    "immediate_admission_rate": "admitted_with_zero_wait / total_incoming_requests",
    "admission_fulfillment_rate": "admitted_patients / total_incoming_requests",
    "mean_admitted_waiting_time_mins": "mean waiting_time_mins over admitted patients only (excluding unresolved waiting patients)",
    "mean_waiting_censored_elapsed_mins": "mean elapsed waiting (sim_end_minute - arrival_minute) over patients still in waiting queue at simulation end",
    "time_weighted_avg_queue_length": "integral(queue_length(t) dt) / total_simulation_minutes",
    "time_weighted_bed_utilization_pct": "(integral(occupied_plus_reserved_beds(t) dt) / (total_physical_beds * total_simulation_minutes)) * 100",
    "time_weighted_equipment_utilization_pct": "(integral(in_use_plus_reserved_equipment(t) dt) / (total_equipment_units * total_simulation_minutes)) * 100",
    "staff_coverage_rate": "successful_emergency_staff_slot_acquisitions / total_emergency_staff_slots_requested (or 1.0 when none requested)",
}


class SimulationMetricsCollector:
    """Tracks time-series samples and solver/resource metrics over a simulation run."""

    def __init__(self, rm: HospitalResourceManager) -> None:
        self.rm = rm
        self.allocation_attempts: int = 0
        self.successful_allocations: int = 0
        self.partial_allocations: int = 0
        self.infeasible_allocations: int = 0
        self.solver_status_counts: Counter[str] = Counter()
        self.solver_latencies_ms: list[float] = []
        self.solver_only_latencies_ms: list[float] = []
        self.latency_phase_totals_ms: Counter[str] = Counter()
        self.max_queue_length: int = 0
        self.max_dept_queue_length: Counter[str] = Counter()

        # Hourly / periodic telemetry series for evaluation plots
        self.timeline_minutes: list[float] = [0.0]
        self.queue_length_series: list[int] = [0]
        self.dept_occupancy_series: dict[str, list[float]] = {
            d.code: [self._dept_occ_pct(d.code)] for d in rm.departments
        }
        self.inventory_series: dict[str, list[int]] = {
            sku: [st.current_stock] for sku, st in rm.inventory_by_sku.items()
        }

    def _dept_occ_pct(self, dept_code: str) -> float:
        beds = [b for b in self.rm.beds_by_num.values() if b.department_code == dept_code]
        if not beds:
            return 0.0
        used = sum(1 for b in beds if b.status in ("occupied", "reserved"))
        return round((used / len(beds)) * 100.0, 2)

    def observe_queues(self) -> None:
        q_len = len(self.rm.waiting_queue)
        if q_len > self.max_queue_length:
            self.max_queue_length = q_len
        by_dept = Counter(j.department_code for j in self.rm.waiting_queue.values())
        for d, cnt in by_dept.items():
            if cnt > self.max_dept_queue_length[d]:
                self.max_dept_queue_length[d] = cnt

    def record_allocation_cycle(
        self,
        solver_status: str,
        fulfillment_status: str,
        latency_ms: float,
        *,
        solver_only_ms: float | None = None,
        breakdown_ms: dict[str, float] | None = None,
    ) -> None:
        self.allocation_attempts += 1
        self.solver_status_counts[solver_status] += 1
        self.solver_latencies_ms.append(float(latency_ms))
        self.solver_only_latencies_ms.append(float(latency_ms if solver_only_ms is None else solver_only_ms))
        if breakdown_ms:
            for k, v in breakdown_ms.items():
                self.latency_phase_totals_ms[k] += float(v)
        if fulfillment_status == "COMPLETE":
            self.successful_allocations += 1
        elif fulfillment_status == "PARTIAL":
            self.partial_allocations += 1
        elif fulfillment_status in ("INFEASIBLE", "MODEL_INVALID", "SOLVER_TIMEOUT"):
            self.infeasible_allocations += 1

    def record_hourly_sample(self, now_minute: float) -> None:
        self.timeline_minutes.append(round(float(now_minute), 2))
        self.queue_length_series.append(len(self.rm.waiting_queue))
        for d in self.rm.departments:
            self.dept_occupancy_series[d.code].append(self._dept_occ_pct(d.code))
        for sku, st in self.rm.inventory_by_sku.items():
            self.inventory_series[sku].append(st.current_stock)

    def finalize_metrics(
        self,
        total_duration_mins: float,
    ) -> tuple[SimulationMetrics, dict[str, DepartmentSimulationMetrics], dict[str, Any], list[PatientJourney]]:
        """Close time integrals at end_minute and compute verified metrics cleanly."""
        self.rm.advance_time_weighted_areas(total_duration_mins)
        dur = max(1e-6, float(total_duration_mins))

        journeys = list(self.rm.all_journeys.values())
        total_incoming = len(journeys)
        admitted_list = [j for j in journeys if j.admitted_minute is not None]
        completed_list = [j for j in journeys if j.status == "discharged"]
        still_admitted_list = [j for j in journeys if j.status == "admitted"]
        waiting_end_list: list[PatientJourney] = []
        for j in self.rm.waiting_queue.values():
            j.waiting_time_mins = max(0.0, float(total_duration_mins) - float(j.arrival_minute))
            j.censoring_status = "right_censored_waiting"
            waiting_end_list.append(j.model_copy(deep=True))

        immediate_cnt = sum(1 for j in admitted_list if j.waiting_time_mins <= 1e-6)
        adm_waits = [j.waiting_time_mins for j in admitted_list]
        censored_waits = [j.waiting_time_mins for j in waiting_end_list]
        all_restricted_waits = adm_waits + censored_waits
        total_accumulated_wait = round(sum(all_restricted_waits), 6)

        total_beds = max(1, len(self.rm.beds_by_num))
        total_eq = max(1, len(self.rm.equip_by_tag))

        bed_util_pct = round((self.rm._area_beds_occupied / (total_beds * dur)) * 100.0, 2)
        eq_util_pct = round((self.rm._area_equip_in_use / (total_eq * dur)) * 100.0, 2)
        queue_integral_mins = round(float(self.rm._area_queue_len), 6)
        avg_q_len = round(self.rm._area_queue_len / dur, 6)

        staff_hours = [
            s.hours_worked_week_to_date + s.committed_hours_outside_horizon
            for s in self.rm.staff_by_code.values()
        ]
        # Proposed working-hour violations check against policy max_weekly_hours
        limit = float(self.rm.policy.max_weekly_hours or 48.0)
        hist_codes = {v.resource_id for v in self.rm.historical_staff_violations}
        proposed_hr_violations = sum(
            1
            for s in self.rm.staff_by_code.values()
            if s.employee_code not in hist_codes
            and (s.hours_worked_week_to_date + s.committed_hours_outside_horizon) > limit + 1e-6
        )

        # Staff bundle request coverage rate
        tot_staff_slots_req = sum(
            sum(j.required_staff_roles.values()) if hasattr(j, "required_staff_roles") else 0
            for j in journeys
        )
        assigned_staff_slots = sum(len(j.assigned_staff) for j in admitted_list)
        waiting_staff_slots = sum(j.required_staff_slots for j in waiting_end_list)
        staff_denom = assigned_staff_slots + waiting_staff_slots
        staff_cov = round(assigned_staff_slots / staff_denom, 4) if staff_denom > 0 else 1.0

        inv_metrics: dict[str, InventorySkuMetrics] = {}
        stockouts_tot = 0
        uncovered_tot = 0
        for sku, st in sorted(self.rm.inventory_by_sku.items()):
            conserved = (st.opening_stock + st.replenished_quantity - st.fulfilled_consumption) == st.current_stock
            if not conserved or st.current_stock < 0:
                raise AssertionError(f"Inventory conservation violated for {sku}: {st}")
            stockouts_tot += st.stockout_events
            uncovered_tot += st.uncovered_consumption
            inv_metrics[sku] = InventorySkuMetrics(
                sku=sku,
                unit=st.unit,
                opening_stock=st.opening_stock,
                replenished_quantity=st.replenished_quantity,
                fulfilled_consumption=st.fulfilled_consumption,
                uncovered_consumption=st.uncovered_consumption,
                closing_stock=st.current_stock,
                stockout_events=st.stockout_events,
                reorder_alerts_triggered=st.reorder_alerts_triggered,
                stock_conservation_verified=conserved,
            )

        # Add any active equipment still down at end of sim to downtime total cleanly
        extra_down = sum(
            max(0.0, total_duration_mins - down_t)
            for down_t in self.rm._equip_down_since.values()
        )
        total_downtime = round(self.rm.equipment_total_downtime_mins + extra_down, 2)

        dept_metrics: dict[str, DepartmentSimulationMetrics] = {}
        for dept in self.rm.departments:
            d_code = dept.code
            d_all = [j for j in journeys if j.department_code == d_code]
            d_adm = [j for j in d_all if j.admitted_minute is not None]
            d_comp = [j for j in d_all if j.status == "discharged"]
            d_wait = [j for j in waiting_end_list if j.department_code == d_code]
            d_imm = sum(1 for j in d_adm if j.waiting_time_mins <= 1e-6)
            d_waits = [j.waiting_time_mins for j in d_adm]
            d_beds = [b for b in self.rm.beds_by_num.values() if b.department_code == d_code]
            d_cap = max(1, len(d_beds))
            dept_metrics[d_code] = DepartmentSimulationMetrics(
                department_code=d_code,
                bed_capacity=len(d_beds),
                incoming_requests=len(d_all),
                admitted_patients=len(d_adm),
                completed_journeys=len(d_comp),
                still_waiting_at_end=len(d_wait),
                unfulfilled_requests=len(d_wait),
                immediate_admission_rate=round(d_imm / len(d_all), 4) if d_all else 1.0,
                admission_fulfillment_rate=round(len(d_adm) / len(d_all), 4) if d_all else 1.0,
                time_weighted_occupancy_pct=round((self.rm._area_dept_occupied[d_code] / (d_cap * dur)) * 100.0, 2),
                final_occupied_beds=sum(1 for b in d_beds if b.status in ("occupied", "reserved")),
                final_available_beds=sum(1 for b in d_beds if b.status == "available"),
                mean_admitted_wait_mins=round(float(np.mean(d_waits)), 2) if d_waits else None,
                max_queue_length=self.max_dept_queue_length[d_code],
                time_weighted_avg_queue_length=round(self.rm._area_dept_queue[d_code] / dur, 4),
            )

        latencies = self.solver_latencies_ms
        metrics = SimulationMetrics(
            total_incoming_requests=total_incoming,
            admitted_patients=len(admitted_list),
            completed_patient_journeys=len(completed_list),
            patients_admitted_still_in_bed_at_end=len(still_admitted_list),
            patients_waiting_at_end=len(waiting_end_list),
            unfulfilled_requests=len(waiting_end_list),
            immediate_admission_rate=round(immediate_cnt / total_incoming, 4) if total_incoming else 1.0,
            admission_fulfillment_rate=round(len(admitted_list) / total_incoming, 4) if total_incoming else 1.0,
            mean_admitted_waiting_time_mins=round(float(np.mean(adm_waits)), 3) if adm_waits else None,
            median_admitted_waiting_time_mins=round(float(np.median(adm_waits)), 3) if adm_waits else None,
            p90_admitted_waiting_time_mins=round(float(np.percentile(adm_waits, 90)), 3) if adm_waits else None,
            p95_admitted_waiting_time_mins=round(float(np.percentile(adm_waits, 95)), 3) if adm_waits else None,
            max_admitted_waiting_time_mins=round(float(np.max(adm_waits)), 3) if adm_waits else None,
            mean_waiting_censored_elapsed_mins=round(float(np.mean(censored_waits)), 3) if censored_waits else None,
            max_waiting_censored_elapsed_mins=round(float(np.max(censored_waits)), 3) if censored_waits else None,
            mean_all_arrival_restricted_waiting_time_mins=round(float(np.mean(all_restricted_waits)), 3) if all_restricted_waits else None,
            total_accumulated_waiting_mins=total_accumulated_wait,
            queue_time_integral_mins=queue_integral_mins,
            max_queue_length=self.max_queue_length,
            time_weighted_avg_queue_length=avg_q_len,
            time_weighted_bed_utilization_pct=bed_util_pct,
            staff_coverage_rate=staff_cov,
            staff_mean_projected_weekly_hours=round(float(np.mean(staff_hours)), 2) if staff_hours else 0.0,
            staff_max_projected_weekly_hours=round(float(np.max(staff_hours)), 2) if staff_hours else 0.0,
            staff_working_hour_violations_proposed=proposed_hr_violations,
            staff_historical_violations_detected=len(self.rm.historical_staff_violations),
            time_weighted_equipment_utilization_pct=eq_util_pct,
            equipment_failures_count=self.rm.equipment_failures_count,
            equipment_total_downtime_mins=total_downtime,
            resource_transfer_count=sum(j.transfers_count for j in journeys),
            inventory_stockout_count=stockouts_tot,
            inventory_uncovered_events=uncovered_tot,
            allocation_attempts=self.allocation_attempts,
            successful_allocations=self.successful_allocations,
            partial_allocations=self.partial_allocations,
            infeasible_allocations=self.infeasible_allocations,
            solver_status_distribution=dict(self.solver_status_counts),
            mean_allocation_latency_ms=round(float(np.mean(latencies)), 3) if latencies else 0.0,
            median_allocation_latency_ms=round(float(np.median(latencies)), 3) if latencies else 0.0,
            p95_allocation_latency_ms=round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
            mean_solver_only_latency_ms=round(float(np.mean(self.solver_only_latencies_ms)), 3)
            if self.solver_only_latencies_ms
            else 0.0,
            latency_breakdown_ms={
                k: round(v / self.allocation_attempts, 3)
                for k, v in sorted(self.latency_phase_totals_ms.items())
            }
            if self.allocation_attempts > 0
            else {},
            independent_validation_failures=self.rm.validation_failures_count,
            hard_constraint_violations=len(self.rm.proposed_constraint_violations),
            metric_definitions=METRIC_DEFINITIONS,
        )

        resource_metrics = {
            "inventory_by_sku": {k: v.model_dump() for k, v in inv_metrics.items()},
            "timeline_minutes": self.timeline_minutes,
            "queue_length_series": self.queue_length_series,
            "dept_occupancy_series": self.dept_occupancy_series,
            "inventory_series": self.inventory_series,
        }
        return metrics, dept_metrics, resource_metrics, waiting_end_list
