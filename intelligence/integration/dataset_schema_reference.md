# Member 2 Synthetic Dataset Schema Reference (`dataset_schema_reference.md`)

All 13 CSVs are generated deterministically by [`datasets/generate_data.py`](../../datasets/generate_data.py) using **seed `42`**, spanning **365 days** (`2025-12-08T00:00:00+00:00` through `2026-12-07T23:00:00+00:00`, UTC) across 5 departments (`ER=20, MED=50, ICU=16, SURG=24, PED=20`, total `130` beds). Raw CSVs in `datasets/raw/` are Git-ignored and contain **0% real patient data**.

---

## 1. Inventory of All 13 Datasets (Verified Counts & Nullability)

| Dataset Filename | Actual Rows | Primary Key | Foreign Keys | Nullable Columns (`null count`) | Units / Timestamps | Primary Intended Use |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `departments.csv` | `5` | `id` (`int64`), `code` (`ER,MED,ICU,SURG,PED`) | — | None (`0`) | `bed_capacity` (beds); `created_at` (ISO UTC) | DB seeding, capacity lookup, SimPy init |
| `beds.csv` | `130` | `id` (`int64`), `bed_number` | `department_id -> departments.id` | None (`0`) | `status` (`available,occupied,reserved,maintenance`); `updated_at` (ISO UTC) | **Current snapshot** DB seeding, SimPy init |
| `patients.csv` | `25,671` | `patient_id` (`str`) | — | None (`0`) | `age_group` (`pediatric,adult,senior`), `sex` (`F,M,O`), `created_at` (ISO UTC) | Synthetic patient IDs (**no M3 DB table**) |
| `patient_admissions.csv` | `25,671` | `admission_id` (`str`) | `patient_id -> patients`, `department_id -> departments`, `bed_id -> beds` | `bed_id` (`704`), `bed_number` (`704`), `discharge_timestamp` (`704`), `length_of_stay_hours` (`704`) | `waiting_time_mins` (min), `length_of_stay_hours` (h); ISO UTC timestamps | Admission/emergency targets, SimPy historical replay, evaluation |
| `bed_occupancy_history.csv` | `43,800` | `record_id` (`int64`) | `department_id -> departments.id` | None (`0`) | Hourly stock counts (beds), `occupancy_rate_pct` (%); `timestamp` (ISO UTC) | Bed & admission forecasting history, lag construction |
| `staff_members.csv` | `78` | `id` (`int64`), `employee_code` | `department_id -> departments.id` | None (`0`) | `workload_score` (`0..100`), `shift_duration_hours` (`8`), `max_weekly_hours` (`48`); `updated_at` (ISO UTC) | **Current snapshot** DB seeding, SimPy init |
| `staff_shift_history.csv` | `28,470` | `shift_record_id` (`int64`) | `department_id -> departments`, `staff_id -> staff_members` | None (`0`) | `shift_date` (`YYYY-MM-DD`), `shift_start_utc`/`shift_end_utc` (ISO UTC), `workload_score` (`0..100`) | Staff forecast training & inference shift history (**contains historical `>48h` weeks**) |
| `equipment_items.csv` | `68` | `id` (`int64`), `asset_tag` | `department_id -> departments.id` | None (`0`) | `utilization_pct` (`%`), `is_portable` (`bool`); `updated_at` (ISO UTC) | **Current snapshot** DB seeding, SimPy init |
| `equipment_availability_history.csv` | `24,820` | `record_id` (`int64`) | `department_id`, `equipment_id -> equipment_items` | None (`0`) | `date` (`YYYY-MM-DD`), `utilization_pct` (`%`), `downtime_hours` (`0..24` h) | Daily equipment failure/downtime empirical priors |
| `inventory_items.csv` | `8` | `id` (`int64`), `sku` | — (**hospital-wide pool**) | None (`0`) | SKU-native integer units (`boxes,units,bags,packs,bottles,tubes`); `updated_at` (ISO UTC) | **Current snapshot** DB seeding, SimPy init |
| `inventory_consumption_history.csv` | `14,600` | `consumption_id` (`int64`) | `department_id`, `inventory_item_id -> inventory_items` | None (`0`) | `date` (`YYYY-MM-DD`), integer SKU units (`opening, consumed, restocked, closing`) | Inventory forecast training & history (`0` stockouts in raw period) |
| `emergency_demand_history.csv` | `8,760` | `record_id` (`int64`) | — (`department_code="ER"`) | None (`0`) | Hourly ER emergency counts, `surge_level` (`normal,elevated,critical`); `timestamp` (ISO UTC) | Emergency surge calibration & diagnostics |
| `waiting_time_observations.csv` | `21,918` | `observation_id` (`str`) | `admission_id`, `patient_id`, `department_id` | None (`0`) | `waiting_time_mins` (min), `occupancy_rate_pct_at_arrival` (%); `timestamp` (ISO UTC) | Descriptive wait analysis & diagnostic benchmarking |

---

## 2. Critical Semantic & Integrity Notes for Integration

1. **Operational Snapshot vs Historical Tables:** `beds.csv`, `staff_members.csv`, `equipment_items.csv`, and `inventory_items.csv` reflect the end-of-period operational snapshot (`2026-12-07T23:00:00Z`) matching Member 3's ORM tables in `backend/database/models.py`. The remaining `*_history.csv`, `patient_admissions.csv`, and `waiting_time_observations.csv` tables are **historical time series** currently absent from Member 3's PostgreSQL schema.
2. **Centralized Inventory Ownership (`inventory_items` has NO `department_id`):** Physical stock is managed in a single centralized hospital pool (`8` SKUs `SUP-GLV-001`..`SUP-BCT-008`), whereas `inventory_consumption_history.csv` attributes consumption events to the `5` departments while maintaining hospital-wide balance (`closing_stock == opening_stock + restocked_quantity - sum(dept quantity_consumed)`). Cross-SKU aggregation is invalid because units differ (`boxes` vs `tubes` vs `bags`).
3. **Known Historical Staff Roster Issue (`>48h` Weeks):** `staff_shift_history.csv` contains **2,211 historical staff-week records exceeding `48h`** (up to `56h`/week from 7 consecutive 8h shifts in synthetic generation). **Never present `staff_shift_history.csv` as a compliant optimal schedule.** Both OR-Tools (`staff_optimizer.py`) and the SimPy `HospitalResourceManager` detect and record those historical excess weeks (`existing_historical_violations`) and block affected staff from new assignments under strict `48h` policy limits.
4. **Emergency Arrival Deduplication in Feature Engineering:** `emergency_arrivals_count` is merged cleanly from `patient_admissions.csv` onto hourly department timestamps so emergency admissions are **not double-counted** alongside routine admissions (`total admissions_count` in `bed_occupancy_history.csv` already includes emergency admissions, while `unmet_bed_demand` records rejected overflow separately).
5. **Unmet Demand (`704` rows in `patient_admissions.csv`):** Rows with `status="unmet_demand"` and `unmet_bed_demand=True` deliberately store `NULL` for `bed_id`, `bed_number`, `discharge_timestamp`, and `length_of_stay_hours` because no physical bed was allocated.
6. **Reserved vs Occupied Beds:** In both `beds.csv` (`status="reserved"`) and OR-Tools hard constraints, reserved beds count as unavailable for un-authorized arrivals (`occupied + available + reserved + maintenance == total_capacity` strictly preserved everywhere).
