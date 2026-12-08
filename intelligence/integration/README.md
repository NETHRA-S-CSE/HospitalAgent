# HospitalAgent — Member 2 Integration Package (`intelligence/integration/`)

> **Provisional Handover Boundary:** Everything inside `intelligence/integration/` documents **Member 2's implemented Python computational layer** and proposes **provisional** integration contracts (`contract_status="proposed_pending_team_approval"`). Neither `contracts/api_contracts.json` nor `contracts/data_schema.json` has been modified without cross-team sign-off.
> **Safety Guardrail:** Every forecast, optimization proposal, and simulation metric carries `synthetic_only=True`, `is_clinically_validated=False`, and `executable=False` (`requires_human_approval=True` on recommendations/plans). Live operational writes require Member 3 backend constraint revalidation and authorized human approval.

---

## Contents

| File | Purpose | Audience |
| :--- | :--- | :--- |
| [`tool_reference.md`](tool_reference.md) | Complete signatures, inputs, units, timestamp guards, sample JSON outputs, and Master Plan discrepancy notes for all 18 implemented public functions across forecasting, optimization, and simulation. | Members 1 & 3 |
| [`member_1_handover.md`](member_1_handover.md) | Domain-by-domain mapping for Bed, Staff, Emergency, Inventory, Equipment, Patient Flow agents and Central Orchestrator against `origin/feature/agents`. | Member 1 |
| [`member_3_handover.md`](member_3_handover.md) | Dependency setup, dataset-to-PostgreSQL seeding map, live snapshot construction, exception-to-HTTP guidelines, non-blocking simulation execution, and pre-execution revalidation against `origin/feature/fullstack`. | Member 3 |
| [`dataset_schema_reference.md`](dataset_schema_reference.md) | Schema, row counts, nullability, PK/FK keys, units, and usage boundaries across all 13 synthetic CSVs in `datasets/raw/`. | Members 1 & 3 |
| [`error_reference.md`](error_reference.md) | Typed exceptions, native OR-Tools solver statuses (`OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `MODEL_INVALID`, `UNKNOWN`), fulfillment statuses, and recommended backend status mapping. | Members 1 & 3 |
| [`proposed_api_contracts.json`](proposed_api_contracts.json) | Machine-readable provisional JSON contract for computational inputs/outputs and error envelopes (`contract_status="proposed_pending_team_approval"`). | All Members |
| [`proposed_data_schema.json`](proposed_data_schema.json) | Machine-readable provisional operational & historical data schema proposal (`contract_status="proposed_pending_team_approval"`). | All Members |
| [`contract_approval_checklist.md`](contract_approval_checklist.md) | 20 cross-team integration sign-off items tagged `Confirmed by existing evidence`, `Proposed`, `Conflicting`, or `Pending approval`. | All Members |
| [`examples/`](examples/run_all_examples.py) | Standalone runnable Python examples + verified JSON sample outputs in `examples/sample_outputs/`. | Members 1 & 3 |
