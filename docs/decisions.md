# Decision Log

Each entry: what we decided, why, alternatives, and when to revisit.
Configs that have produced results are never edited; add a new config instead.

## D1 — Repository structure

**Decision:** `src/surgiflow/{sim,agents,evaluation}`, plus `configs/`, `scripts/`, `tests/`, `report/`, `results/`, `docs/`.
**Why:** Simulator, agents, and evaluation are separate pieces that different people own.
**Revisit:** If a module grows large enough to split.

## D2 — Environment

**Decision:** Conda env `FAI`, Python 3.14, the course `requirements.txt` unchanged, plus a "project additions" section with pinned versions.
**Why:** Same environment as the course assignments; everyone already has it.

## D3 — Git workflow

**Decision:** One long-lived branch per person, PRs into protected `main` (0 required approvals), "Create a merge commit" only, sync from main at the start of each session.
**Why:** Simple for a 3-person team working at different hours.
**Alternatives:** One branch per task; required approvals.
**Revisit:** If unreviewed merges start breaking shared code, require 1 approval.

## D4 — Compute

**Decision:** Run everything locally (M1 Pro, CPU). No Explorer cluster.
**Why:** Tabular RL and SA/GA are CPU-bound; a GPU doesn't help. Parallelize across seeds with `multiprocessing`; use `caffeinate` for long runs; checkpoint training.
**Revisit:** If full experiments take too long on our laptops.

## D5 — Scope (`configs/base.json`)

**Decision:** 3 hospitals with different capabilities, 4 zones with a fixed travel-time matrix, 1-day horizon in minutes (600 regular OR minutes, beyond that is overtime), electives at 85% utilization, about 12 emergencies/day across 3 urgency levels.
**Why:** Small enough to debug and train quickly; capability differences make "nearest hospital" a poor policy, which is the gap the proposal targets.
**Alternatives:** Real road maps (too complex); identical hospitals (allocation becomes trivial).
**Revisit:** Once baselines and first methods work → add `large.json` / `surge.json`.

## D6 — Discrete-event simulator core (task 2.1)

**Decision:** A heap of timed events (ARRIVAL, END). The clock jumps to the earliest event; ties keep insertion order. After every event, free rooms are filled by a pluggable scheduling policy (signature updated in D9) (FIFO by default). Output is a log of surgery, room, arrival, start, end.
**Why:** Exact times and no wasted steps, so it's fast enough for RL training. The policy plug-in lets SA/GA/RL replace FIFO without changing the engine.
**Alternatives:** Fixed time steps (simpler, but slower and less precise).
**Revisit:** The policy will likely need more state (rooms, hospital, beds); defined in task 1.5.

## D7 — Inter-hospital transfers

**Decision:** Add `transfer_time_min` (3x3 hospital -> hospital) to `base.json`, alongside the 4x3 zone -> hospital `travel_time_min`. Only waiting patients (not mid-surgery) can be transferred, only to a hospital capable of their procedure. Transfer time adds to their wait, and the objective adds a small per-transfer penalty. Transferring is a policy action.
**Why:** An overloaded hospital can hand patients to one with free capacity, which is the network-coordination gap in the proposal.
**Alternatives:** No transfers (allocation only at arrival); post-surgery ICU transfers (deferred to task 2.5).
**Revisit:** When setting objective weights (1.6), tune the transfer penalty.

## D8 — Objective function (task 1.6)

**Decision:** Cost = 1·wait + 10·delay + 0.5·overtime + 0.2·disruption + 100·imbalance + 15·transfers (weights in `base.json`). Emergency wait is multiplied by urgency (critical x4, urgent x2, semi-urgent x1). All components are also reported separately.
**Why:** Priority order: missed deadlines > critical waits > other waits > overtime > disruption and balance. One shared function makes every method's score comparable.
**Alternatives:** Optimizing each metric separately (multi-objective, hard to compare); unweighted sum (minutes of overtime would count as much as minutes a critical patient waits).
**Revisit:** Sensitivity analysis on the weights once methods are working.

## D9 — Shared interfaces (task 1.5)

**Decision:**

- `Surgery` is the one shared patient type. `duration` is the planned length policies see; `actual_duration` is the true, hidden length (2.3). Also: `urgency`, `procedure`, `zone`, `call_time`, `max_wait`, `needs_bed`, `bed_stay`, `planned_room`, `planned_start`, `transfers`.
- Generator (2.6): `generate(config, seed) -> Instance` (electives + emergencies). All randomness lives here, including later overruns, cancellations and surges.
- Simulator: `Instance` + policies -> log. Deterministic.
- Scheduling policy: `policy(hospital, clock) -> Surgery | None` (None keeps the room free).
- Allocation policy: `allocate(patient, network, clock) -> hospital id`, called at the emergency's call time (CALL event); default is nearest capable hospital. The patient arrives after the travel time.
- `Surgery.start_time` and `Hospital.inbound` are readable by policies and the allocator (read-only, like all simulator state). A cancelled patient's CALL and ARRIVAL events are dropped, so they never enter a queue.
- Every log record has the fields in `interfaces.LOG_FIELDS`, which the objective reads.
  **Rules:** policies never read `actual_duration`; policies never modify the network; an emergency's wait is measured from `call_time` (includes travel); an elective's `arrival` is its `planned_start`.
  **Update:** names aligned with Zaiba's 2.3–2.5 work (`actual_duration`, `needs_bed`, `call_time`) when merging PR #52.
  **Why:** Lets generator, simulator and policies be built and tested in parallel; the same seed gives every method identical inputs.
  **Alternatives:** Randomness inside the simulator (methods would face different days; harder to test).
  **Revisit:** Add the transfer hook in 2.11.

## D10 — Overtime and unserved patients in the objective

**Decision:**

- Overtime counts only surgeries that _started_ during regular hours (before `regular_hours_min`) and ran past it, measured until the room is actually free (`room_release`, so bed-blocking counts). Surgeries started after regular hours are on-call work and don't count.
- Patients who never get surgery (`sim.unserved()`: still waiting or still travelling when the run stops) are scored: emergencies keep accumulating wait and delay until `horizon_min`; electives count as disrupted until `horizon_min`. Every unserved patient also costs a flat 200 (`weights.unserved`).
- The objective also reports `patients` (served + unserved), not weighted, for per-patient averages. Raw totals are only compared within the same config.
  **Why:** In a test day (seed 1, emergencies only), night emergencies made overtime 78% of the cost (1733 of 1110 total); with the fix it is 135 of 311. Without the unserved penalty, a policy that never operates would score zero disruption and zero overtime.
  **Choosing 200:** more than the overtime cost of doing the longest procedure late (cardiac, 180 min x 0.5 = 90), so operating late always beats not operating.
  **Revisit:** Weight sensitivity analysis once the evaluation harness (2.9) runs full days.

## D11 — Elective generation and the instance generator (task 2.6)

**Decision:**

- `generate(config, seed) -> Instance` and `load_instance(sim, instance)` in `sim/generator.py`. All randomness for a day happens here; the simulator stays deterministic (D9).
- Three random streams per seed: `seed*1000+1` electives, `+2` emergencies, `+3` cancellations. Emergencies reuse `generate_emergencies`; electives reuse `sample_actual_duration` and `sample_bed_need`.
- Electives are the hospital's default plan. Every room is filled back to back from minute 0. Each case is general (0.7) or cardiac (0.3), never trauma, and only procedures the hospital can do (Northside: general only). Planned duration = the procedure's `mean_duration_min`; `actual_duration` is hidden. A case is added only if it brings the room's planned total closer to the target (`target_utilization` × `regular_hours_min` = 510); otherwise the room is full. `arrival = planned_start`. Ids are `H{hospital}-R{room}-{k}` (unique, never clashing with emergency ids `E0, E1, ...`).
- Cancellations: each elective with `planned_start > 0` is cancelled with probability `cancellation_prob` (0.05), at a uniform minute in `[0, planned_start)`. Every elective uses exactly two draws, so changing the probability never moves anyone's cancel time. Stored in `Instance.cancellations` as `(surgery_id, minute)`.
- `load_instance` deep-copies the instance and loads electives, emergencies, then cancellations (matched to the copies by id), in that fixed order. Each run also needs a fresh `Network`, since the simulator writes into hospitals too.
- Config keys `electives.procedure_mix` and `electives.cancellation_prob` come from `base.json`; the generator falls back to the same values (0.7/0.3, 0.05) if a config omits them.

**Why:** Separate streams keep each part of the day independent, so tuning one part doesn't change the others. Every method gets the same day (common random numbers). The "closer to target" rule never plans a room past regular hours (a room stops between 420 and 599 planned minutes), so overtime only comes from overruns and emergencies. Cancelling only before `planned_start` makes cancellations the same under every method; a later cancellation would depend on the policy and, since the objective doesn't score cancellations, would reward delaying electives. The deepcopy stops one run from leaking `start_time`, `arrival` and `hospital` into the next.

**Measured (base.json):** about 44 electives a day (Central 18.3, Riverside 13.8, Northside 12.0, over 100 seeds). Planned room totals are always 450 or 540 (cases are multiples of 90), 79% at 540; mean utilization 86.9%. First cases (minute 0) can't be cancelled, so about 1.7 cancellations a day (about 3.8% of all electives). Method comparisons come from the evaluation harness (D14) and are not recorded here, since they change whenever the config does.

**Alternatives:** Never exceed the target (rooms average well under 85%); keep adding until past the target (the plan itself would need overtime); one shared random stream (simpler, but any change reshuffles the whole day); cancellations after `planned_start` (more realistic, but needs a cancellation penalty in the objective first).

**Assumptions and sources:** The 85% target and the 70/30 mix are modelling assumptions; none of our reviewed papers gives values for them. The 5% cancellation rate is also an assumption (all causes, before the planned start); the only sourced figure we found is lower and narrower: about 1.1% of elective surgeries in England cancelled by hospitals for non-clinical reasons in 2019–20 (NHS England, cited in Gökalp, Gülpınar & Doan 2023, _EJOR_ 309, 832–844). The modelling choices are in line with the literature: lognormal surgery durations (Gökalp et al. 2023, citing May et al. 2000 and Strum et al. 1998, 2000; also Shehadeh & Padman 2022, _Computers & OR_ 137, 105523), planned duration equal to the procedure's average with the actual duration random and exponential gaps between emergency arrivals (Zhao et al. 2026, _IJPR_ 64(2), 719–750), and a 10-hour regular OR day (Gökalp et al. 2023). Overtime and idle time are both costly (Shehadeh & Padman 2022; Zhao et al. 2026), which is why rooms are filled to about 85% rather than 100%. All numbers are in the config so they can be varied.

**Revisit:** Run 1.1% as a sensitivity case (team decision: 5% is the base; as a new config file, since configs that have produced results are not edited); if we find sourced figures for utilization or case mix; if the simulator starts using `planned_room`; when SA/GA replace the default plan (disruption is then measured against their plan); late cancellations if the objective adds a cancellation cost; cancellations caused by bed or capacity shortage (reported as a real cause in Shehadeh & Padman 2022 and Gökalp et al. 2023; ours are random).

## D12 — Durations, emergencies/cancellations and the bed layer (tasks 2.3–2.5)

**Decision:**

- Actual duration is lognormal around the planned duration (`sample_actual_duration`, sigma 0.25). The mu shift keeps the average equal to the planned length, so some cases overrun and some finish early. Minimum 1 minute. Policies only see `duration` (planned).
- Emergencies arrive as a Poisson process (`arrivals_per_day`). Urgency is drawn from `urgency_levels`, the procedure from `emergencies.procedure_mix` (uniform if the key is missing), and the zone uniformly.
- Bed layer: after surgery a patient needs an ICU/recovery bed with probability `icu_prob` per procedure. The stay is lognormal (sigma 0.3) around `icu_stay_min` (default 480). A room stays blocked until a bed frees up (`blocked_min`).
- All draws happen in the generator, so every method sees the same patients (D9).
- Config keys: duration_sigma (0.25), bed_stay_sigma (0.3), procedures.\*.icu_stay_min (480), emergencies.procedure_mix (general 0.5 / trauma 0.3 / cardiac 0.2), electives.procedure_mix, electives.cancellation_prob. Code keeps these values as defaults. priority removed; urgency (1 = critical) is the only urgency field.

**Why:** Lognormal is the standard model for surgery durations (Gökalp et al. 2023, citing May et al. 2000 and Strum et al. 1998, 2000; Shehadeh & Padman 2022). A 10-hour regular OR day (600 min) matches Gökalp et al. 2023. Downstream beds limit OR throughput (Shehadeh & Padman 2022).

**Assumptions:** sigma values, the 480-min default stay and the emergency procedure mix are modelling choices, not sourced.

**Revisit:** Fit sigma per procedure if we find data. Add `icu_stay_min` per procedure to base.json.

## D13 — Demo viewer (2.10 / 5.5)

**Decision:** An animated, interactive replay of one simulated day built with matplotlib (`src/surgiflow/viz/`, run with `scripts/demo.py`): Gantt chart of every OR, a map with ambulances moving from zone to hospital, and live bars for ORs busy, patients waiting and beds in use. Play/pause, speed and a time slider; exports to GIF/MP4 for slides.
**How it works:** The simulation runs first; the viewer only replays its log (`Timeline.state_at(t)`), so it can't affect results. `timeline.py` has no plotting code and is tested in CI. The demo uses the same days and methods as the harness, so it always shows what was measured.
**Why matplotlib, not pygame:** Already installed, the same drawing code gives static report figures and video exports, and it can be tested headless.
**Note:** Map positions are for display only; travel times still come from `travel_time_min`.

## D14 — Evaluation harness (2.9)

**Decision:** `evaluation/harness.py` + `scripts/evaluate.py` run every method on the same seeded days from the generator (default 50) and report, per method: mean cost, 95% confidence interval, per-patient cost and each component; plus a head-to-head count against a reference method (better / worse / tied on the same day). Results go to a new `results/eval_<timestamp>/` folder with the config, seeds, methods and git commit.
**Fresh state per run:** every (method, day) gets a new `Network`, new patients (`load_instance` deep-copies) and a new `Setup`. Reusing a Network took seed 1 from cost 1261 to 47,916 (Emmanuel's check), because rooms busy at minute 1440 were never freed.
**Adding methods (2.8, SA, GA, RL):** a top-level `build(cfg) -> Setup` in `evaluation/methods.py`. `Setup.before_run` lets SA/GA replace the elective plan before the day starts.
**Why paired comparison:** methods face identical days, so "better on 155/200 days" removes day-to-day luck that averages alone hide.
**Why standard library only:** CI installs only pytest.
**First result (200 days, base.json):** urgency-first + nearest beat FIFO + nearest on 155 days, tied 45, lost 0; mean cost 1124 vs 1657, mostly by cutting minutes past the safe-wait limit (4 vs 29) at the price of more elective disruption (1478 vs 1269).

## D15 — Capacity-aware allocation baseline (task 2.8)

**Decision:** `capacity_aware_policy(patient, network, clock)` in `agents/baselines.py`. For every hospital that can do the procedure it estimates the minutes from the call to the start of surgery, and sends the patient to the smallest. Arrival = now + travel time. Each room is expected to free at `start_time + duration` (planned; an overrunning surgery counts as free now). Everyone already waiting or inbound is assumed to go first, each taking the earliest free room (greedy list scheduling); the patient then starts at the later of their arrival and the earliest free room. Ties go to the nearer hospital, then the lower id. Raises if no hospital is capable. Registered in the harness as `fifo+capacity` and `urgency+capacity`. The nearest-hospital baseline already exists (`nearest_capable_policy`).

**Why:** An emergency's wait is measured from the call and includes travel (D9), so this estimates exactly what the objective scores. Nearest-capable ignores queues. Counting `inbound` stops several calls in a row from all being sent to the same "empty" hospital. Assuming everyone is ahead makes no assumption about the scheduling policy it is paired with, and never underestimates the wait.

**Limits:** Uses planned durations only, so estimates are wrong when surgeries overrun. Ignores recovery beds (a room blocked waiting for a bed looks free), booked electives that have not arrived yet, and future calls. Under urgency-first it overestimates the wait of urgent patients, who would jump the queue. Trauma calls (30% of emergencies) can only go to Central, so there is no choice for them.

**Result (200 days, base.json, harness D14):** vs nearest with the same scheduler, mean cost 1282 vs 1547 under FIFO (better on 112 days, worse on 25, tied 63) and 1000 vs 1049 under urgency-first (better on 85, worse on 50, tied 65). A modest gain; under urgency-first the difference in means is within the 95% intervals. Scheduling matters more than allocation here (urgency-first vs FIFO: 1049 vs 1547).

**Alternatives:** Count only patients at least as urgent as ahead (accurate with urgency-first, too optimistic with FIFO); least-loaded hospital ignoring travel; a hard rule preferring hospitals that meet `max_wait` (minimizing the estimate already favours them).

**Revisit:** Urgency-aware queue estimate; include bed availability; if the emergency procedure mix changes; RL allocation (4.x) should beat this.

## D16 — Urgency-first scheduling baseline (task 2.7)

**Decision:** `urgency_first_policy(hospital, clock)` in `agents/baselines.py`. When a room is free it picks the waiting patient with the smallest `(urgency, arrival, id)`: lower urgency number first (1 critical, 2 urgent, 3 semi-urgent), electives (urgency `None`) after every emergency, ties to the earlier arrival, then the lower id. It never returns `None` while someone is waiting, reads only `urgency`, `arrival` and `id`, and does not modify `hospital.waiting`. FCFS already exists as `fifo_policy` in `core.py`.

**Why:** The objective weights emergency waits by urgency and charges 10 per minute past `max_wait` (D8), so serving the most urgent first is the simplest rule aimed at the largest costs, and it is what a human scheduler would do by default. The id as the last tie-break makes the choice deterministic, so runs are reproducible (D9). Never idling a room keeps it a plain dispatching rule that is easy to compare against.

**Limits:** Electives can starve if emergencies keep arriving. Non-preemptive (a surgery in progress is never interrupted). Ignores `max_wait`, durations, overtime and what is about to arrive.

**Result (200 days, base.json, harness D14):** vs FIFO with nearest-hospital allocation, mean cost 1049 vs 1547; better on 157 days, worse on 1, tied 42. Minutes past the safe-wait limit drop from 26 to 3, at the price of more elective disruption (1360 vs 1187).

**Alternatives:** Earliest deadline first (`call_time + max_wait`); shortest planned duration first; urgency with aging so electives cannot starve; holding a room free for expected emergencies.

**Revisit:** Add an earliest-deadline baseline if the team wants a third; aging if elective starvation shows up in results; SA/GA and RL scheduling (3.x, 4.x) should beat this.

## D17 — Elective plan representation and neighbour moves (task 3.1)

**Decision:** `agents/plan.py`. A plan is, per hospital and room, the ordered list of elective ids; start times are derived back to back from minute 0 using planned durations. Electives never change hospital, each appears once, and no room is planned past `regular_hours_min`. Moves: swap two cases in a room, swap two cases between rooms of one hospital, move one case to another room of the same hospital. Same-length swaps are rejected (they change no start time). Plans are immutable; a move returns a new Plan.
**Why:** Small, cheap moves for SA (3.3), and the same representation works as a GA chromosome (3.4). Only planned durations are used (D9).
**Finding:** Cases are 90 or 180 min and most rooms are planned at 540, so on full days only reordering within a room is feasible (~18% of random moves allowed over 50 days).
**Revisit:** A soft regular-hours limit penalised through the cost (3.2) if SA needs more freedom; `planned_room` is not enforced by the simulator (D11).

## D18 — Plan cost and stability penalty (task 3.2)

**Decision:** `agents/plan_cost.py`. Cost of a plan = mean objective (D8) over K = 8 sampled days, each run through the real simulator with the method's own scheduling and allocation policies. A sampled day redraws every elective's actual duration and bed need (config sigmas) and a fresh set of emergencies, from the stream `seed*1000 + 7`. Scenarios are built once per day and shared by every plan (common random numbers). No cancellations in scenarios. Stability = Σ |start − ref start| + 30 per room change; cost = expected + λ·stability, λ = 0 for static planning. Adds `Network.from_dict`.
**Why:** Optimises exactly what the harness measures; the planner sees only planned durations and procedures (D9). Common random numbers make small differences between plans detectable.
**Revisit:** K and the 30-minute room-change weight; λ for 3.5; sampling cancellations.

## D19 — Simulated annealing for the static elective plan (task 3.3)

**Decision:** `agents/sa.py`, registered as `sa+urgency+capacity`. Starts from the default plan; T0 set so an average uphill move is accepted with probability 0.8 (from 30 sampled moves); geometric cooling to 1% of T0 over 1000 iterations; keeps the best plan; own stream `seed*1000 + 8`. Runs in `Setup.before_run`; `Simulator.apply_plan` moves each elective's arrival to its new start and sets `planned_start` (disruption is measured against the committed plan). About 0.3 s per day.
**Result (50 days, base.json):** vs `urgency+capacity`, mean cost 981.5 vs 981.6, better on 26 days, worse on 24; mean daily difference 0 (95% CI ±46). No measurable gain.
**Why no gain:** (1) SA overfits its 8 scenarios: plans it finds are 124 cheaper on those but only ~19 cheaper on 60 fresh scenarios (15 days); K = 30 doesn't help (16 out of sample, 4× slower), so noise is not the limit. (2) The search space is narrow (D17): on full days SA can only reorder. (3) The simulator ignores `planned_room` and urgency-first serves emergencies first, so the plan mainly sets when electives become available.
**Side effect:** Moving a case earlier than its D11 cancellation time means it is operated on instead of cancelled (1.12 vs 1.4 cancellations per day). This is not information leakage (SA never sees cancellations); operating on these patients mostly adds cost (disruption, overtime), so it does not favour SA.
**Revisit:** Soft regular-hours limit (D17); enforcing `planned_room` in the simulator; warm-start replanning on disruption (3.5), where a plan can react to what actually happens; GA (3.4) on the same cost for comparison.

## D20 — Boston network (real structure, synthetic patients)

**Decision:** Add `configs/boston.json`, generated by `scripts/build_boston_config.py` from `data/boston/hospitals.csv` and `zones.csv`, next to `base.json` (kept for tests and debugging). The network structure is real: the five Level I adult trauma centres in Boston (MGH, Brigham, BIDMC, BMC, Tufts) and two community hospitals with EDs (St. Elizabeth's, Faulkner), at their real locations and trauma levels; 15 Boston neighbourhoods as zones. Patients are synthetic but calibrated to be realistic. Sources and every assumption are in `docs/boston_network.md`.
**Scale (option 1):** we model the acute-care OR capacity emergencies compete for, not every OR: 4 ORs at Level I centres with 600+ beds, 3 at other Level I centres, 2 at community hospitals, 2 recovery/ICU beds per OR (21 ORs total). Demand keeps base.json's pressure per OR: 28 emergency surgeries/day. Full scale (hundreds of ORs) would make SA slow, the demo unreadable and tabular RL infeasible.
**Travel:** 2 min + 1.35 x straight-line miles / 20 mph. Road miles match the two trips documented in the state's Carney closure plan; measured times can replace estimates via `data/boston/travel_overrides.csv`.
**Realism added to the generator (optional keys, base.json unaffected):** `emergencies.zone_weights` (calls weighted by neighbourhood population) and `emergencies.hourly_profile` (quiet nights, busy days; thinning of a Poisson process).
**What-if:** `configs/boston_with_carney.json` adds Carney Hospital (Dorchester, closed Aug 2024) with the same city demand.
**First results (50 days, urgency+capacity as reference):** urgency+capacity is best (mean 2436); capacity-aware allocation matters far more than in base (urgency+nearest 2969, worse on 46/50 days; fifo+nearest 6065 with 164 minutes past safe-wait limits per day). SA with k=8 is worse here (+77, better on 20/50), consistent with the overfitting found on base.
**Carney (100 days):** closing it adds about 3.5 min from call to surgery for South Dorchester and 4.1 min for Mattapan; the network-wide cost barely changes. Carney is modeled as general-only, so trauma and cardiac patients went downtown either way.
**Revisit:** measured travel times; EMS incidents by neighbourhood for zone weights; a sourced emergency-surgery rate; peak/off-peak travel tables.

## D21 — Inter-hospital transfers (2.11)

**Decision:** Transfers are a third, optional policy: `transfer(hospital, network, clock) -> [(surgery, destination id), ...]`, set with `Setup(transfer=...)` and asked after every event (once free rooms are filled) for each hospital with patients waiting. A moved patient leaves the queue, is `inbound` at the destination for `transfer_time_min`, then joins its queue. The simulator enforces D7's rules (only waiting patients, only to a capable hospital, never to itself) plus at most `max_transfers=1` per patient, so nobody ping-pongs. Every move is recorded in `sim.transfers`. Default is no transfer policy, so every existing method and result is unchanged.
**Baseline `transfer_if_faster` (agents/transfers.py):** for each waiting emergency, estimate when it would start here vs at each capable hospital (transfer time + that queue, planned durations only), and move it if somewhere is at least 30 minutes sooner. It counts patients it is already sending to a destination, so it doesn't overfill one hospital. Electives are never moved.
**Objective:** wait still counts from the original call (so transfer time is included), plus 15 per transfer; transfers of patients never operated on now count too.
**Why a separate policy and not part of allocation:** allocation decides once, at the call; transfers repair that decision when the queue changes afterwards (overruns, a burst of critical cases).
**Results (50 days):**

- With capacity-aware allocation, transfers are rarely needed: 0 per day on base, 0.36 on Boston (2436 -> 2407, better on 12/50 days, worse on 2).
- With naive nearest-hospital allocation, transfers repair most of the damage on Boston: 3.2 per day, 2969 -> 2601 (better on 45/50 days), recovering about two thirds of the gap to capacity-aware allocation (2436).
  **Known limits:** transfers are not modeled inside SA's practice days (plan_cost), and nothing ever moves electives or post-surgery patients (ICU overflow transfers stay out of scope).
  **Revisit:** margin and urgency rules; transfers as an RL action (part 4).

## D22 — RL allocation as an MDP (tasks 4.1, 4.2)

**Decision:** `agents/rl_env.py`. The agent decides allocation only: at each emergency call, which hospital the patient goes to. Scheduling stays urgency-first and transfers are off by default (D25 also trains with them on), so any change in cost comes from allocation.

- **Episode** one day; **step** one emergency call (about 27 per Boston day).
- **Actions** 0–3 = one of 4 candidate hospitals. Two views (two agents):
  - `ranked` (Agent B): the 4 capable hospitals with the lowest capacity-aware estimate of call-to-surgery time (D15; ties by travel, then id). Action 0 = `capacity_aware_policy`, so the agent learns when to deviate from the heuristic.
  - `nearest` (Agent A): the 4 nearest capable hospitals, no estimate. Action 0 = `nearest_capable_policy`, so the agent learns capacity-awareness from scratch.
- **State** `ranked`: (urgency, best estimate ≤20/20–60/>60 min, gap to the 2nd, 3rd and 4th: ≤5/5–15/>15 min). `nearest`: (urgency, load of each of the 4: free room / all busy / queue, counting ambulances on the way). 243 states each; missing candidates (fewer than 4 capable hospitals, only on base.json) get their own value.
- **Hospital identity:** not in the state. Measured over 200 Boston days, the estimate's mean error is between −3.2 and +0.4 min at every hospital (late by more than 30 min on 3–7% of patients), so the hospital's name would add little information for 7× more states.
- **Reward** minus emergency cost with the objective's weights (urgency-weighted wait + 10 × minutes past `max_wait`). `own`: each step gets its own patient's cost. `system`: each step gets the cost all waiting emergencies add until the next call. Both sum over a day to the objective's emergency wait + delay cost (tested). `own` is the main reward; it beat `system` in every design experiment.
- Rewards are computed after the day from `sim.log`: `RLAllocator` records (state, action) at every call; `transitions()` pairs each step with the next (the last is terminal). The simulator is unchanged.
- **Seeds (shared with D23):** training 100000 + 10000 × run + day, tuning 5000–5099 (learning curves, all tuning), test = harness seeds 0–199 (final numbers only).

**Why:** One action per hospital would need 3^7 × 3 = 6,561 states × 7 actions on Boston, far too many for a table. Ranked candidates keep the table small on any network. On Boston the top candidates are usually close (2nd within 10 min of the best on 83% of calls, median gap 2 min), so the ranked state records the gaps, not each candidate's absolute wait. Two views separate two questions: can RL learn what the heuristic knows (Agent A), and can it improve on it (Agent B)?
**Design experiments (60 validation days, 3 training runs each, 3,000 days, own reward):** Agent A: 3/4/5/7 candidates closed 59/66/51/42% of the gap between nearest and capacity-aware; 4 load levels instead of 3 did not help; 6,000 training days did not beat 3,000. Agent B: 3/4/5/7 candidates gave +20/+6/+32/+68 vs the heuristic with margin 10 (+67/+35 for 3/4 without margin). Too many states are visited too rarely to learn. An oracle that knows the future would beat the heuristic by 13.7%, but measured from observable information no deviation from it helps reliably, so Agent B can match the heuristic but not beat it. These were exploratory runs made while choosing the design, with throwaway scripts outside the repo. The chosen design (4 candidates, margin 10 for Agent B) was re-run reproducibly with `scripts/train_tabular.py`, 10 runs, on test days: see D25 for the numbers to cite. The other variants and the oracle figure remain exploratory.
**Limits:** Actions are ranks, not hospitals, so the agent cannot learn facts about a particular hospital. Electives' disruption and overtime are not in the reward; the harness still scores the full objective. Transfers are off in the main result (on in D25's second experiment).
**Revisit:** Time of day as a feature; function approximation (not tabular) with richer observations. Results: D25.

## D23 — Learned allocation with function approximation (complements D22)

**Relation to D22:** Emmanuel's D22 solves the same decision with tabular Q-learning/SARSA over ranked candidates (transfers off, emergency-only reward) and lists function approximation as its Revisit item. This entry is that item: linear features, the full objective as reward, transfers on. Both reach the same conclusion from different directions.
**Decision:** RL makes the allocation decision (which hospital, at each emergency call); scheduling stays urgency-first and transfers stay `transfer_if_faster`. Layered rather than one joint agent: a tabular joint agent is infeasible, and the shared reward lets the allocation agent learn downstream effects (later transfers, queues).
**Method:** linear approximate Q-learning and SARSA, from scratch (`agents/rl/`). Q(s,a) = w . phi(s,a) with 15 features (`features.py`): the capacity-aware estimate, an urgency-aware estimate (urgency-first lets critical patients jump the queue, which the capacity-aware estimate ignores), travel, queue and free rooms, bed pressure, trauma centre used for a non-trauma case, risk of passing the safe-wait limit, plus situation features (time left, network load, urgency).
**Warm start:** initial weights reproduce the capacity-aware rule exactly (tested), so learning starts from the best baseline. The first 50 episodes learn only the situation weights.
**Reward:** semi-Markov. Between two calls, minus the cost that built up in between (`accrued.py`); one undiscounted episode per day. The rewards over a day add up to minus the day's objective (tested; only the day-level imbalance term is left out).
**Seeds:** training 100000+, tuning (choose best weights) 5000-5099, test 0-49/0-199 (harness only).
**Grounding:** follows ambulance ADP practice (linear value functions over basis functions, Maxwell, Henderson and Topaloglu); warm start addresses the slow/unstable learning reported there.
**First result (base, 200 test days):** no improvement. Every alpha in {0.002, 0.01, 0.05}, Q-learning and SARSA, looked 1-2% better on tuning days but was 10-18 cost units worse on test days (worse on more days than better). The gains were noise picked by the selection step, and TD updates drift away from the warm start. This matches the literature: Maxwell et al. found standard value-function fitting may not find good policies and tuned weights by direct search instead.
**Next:** Boston (7 hospitals, more room for allocation to matter); measure allocation headroom with a rollout allocator (3.7); direct search over the same weights.
**Boston (100 test days):** rl-q 2305.5 vs urgency+capacity+transfer 2285.2; better on 44/100 days, worse on 56. The learning curve dipped and returned to the warm start; per-call rewards are dominated by noise from the rest of the day.
**Multiple runs (Boston, 100 test days):** 8 trainings (Q-learning and SARSA, 3 independent runs each plus a slow variant). 3 runs never improved on the starting weights on tuning days; the other 5 went 43-47 wins out of 100 against capacity-aware, averaging +6.5. Learning from whole-day rewards finds no reliable gain.
**Committed model:** `models/alloc_linear_q_boston.json` = `train_rl.py --config configs/boston.json --algo q --alpha 0.002` (1500 episodes, best on tuning days at episode 1500, tuning cost 2261.5). Reproduces byte for byte.

## D24 — Lookahead (rollout) allocation (3.7)

**Decision:** `agents/rollout.py`. At each call, for the 3 most promising hospitals (by the capacity-aware estimate), copy the simulation as it is, send the patient there, and play the rest of the day with the base rules (capacity-aware for later calls, urgency-first, transfer_if_faster). Repeat on 12 sampled futures and pick the lowest average cost. All candidates face the same sampled futures (common random numbers). Registered as `lookahead+urgency+transfer`.
**No peeking (tested):** inside each copy, real future calls and cancellations are removed and fresh calls are sampled from the config; every unfinished surgery gets a fresh duration sampled around its planned length (in-progress ones: longer than already elapsed). A test gives two days with the same visible situation but different hidden futures and checks the decision is identical. Another checks the real simulation is untouched.
**Why:** measures how much room is left above capacity-aware allocation, and is itself a search-based method (rollout = one step of policy improvement over a base rule).
**Results:**

- base, 100 test days, 4 futures: 973.3 vs 971.1 (36 better / 39 worse / 25 tied). No room on the 3-hospital network.
- Boston, 100 test days, 4 futures: 2254.2 vs 2285.2 (52/48), not significant.
- Boston, 60 test days, paired: 4 futures -2.4 (95% CI -62.9 to +58.2); **12 futures -66.2 (95% CI -125.3 to -7.1)**, about 3% better. Fewer critical delays, slightly more disruption and transfers.
  **Conclusion:** allocation above capacity-aware has little room: about 3% on Boston, none on base. A lookahead with enough futures finds it; learning from day-level rewards (D22, D23) could not. Cost: roughly 6 s per Boston day here with 12 futures.
  **Next:** distil the lookahead into the linear allocator (imitation), so the gain is available at the cost of one feature evaluation; RL proper moves to a decision with more room (replanning, D-next).

**Update (D27):** `resample_future` drew random durations for in-progress surgeries in the simulator's heap order, which depends on their real (hidden) end times, so samples were weakly tied to hidden information. Now drawn in surgery-id order (found by D27's no-peeking test). The lookahead was re-measured after the fix on test days 0-49: Boston −85.2 (−3.5%, 95% CI −158.9 to −11.5, better on 30/50); base −6.9 (CI −52.1 to +38.3). Same conclusion as above.

## D25 — Tabular RL results (tasks 4.3–4.6)

**Decision:** Train both D22 agents with Q-learning and SARSA (`agents/tabular.py`, `agents/tabular_train.py`, `scripts/train_tabular.py`): 3,000 training days, ε from 0.3 to 0.02 (linear), α = 1/visits, γ = 0.5; Agent B with margin 10 (it leaves action 0 only if another action's Q-value is more than 10 better). **10 independent runs per agent**, decided before looking at test results, and all 10 are reported. Each run keeps its final agent, not its best checkpoint (D23 showed best-checkpoint selection overstates results). Transfers off for the main result; the same training with `--transfers` (transfer_if_faster on during training and testing) as a second experiment.
**Registered:** `tab-{nearest,ranked}-{q,sarsa}+urgency` and `...+urgency+transfer` in `methods.py`, using run 0 (chosen before testing, not the best run). `scripts/eval_tabular_runs.py` plays all 80 models on test days 0–199 against the matching heuristic, paired by day. Models are committed in `models/`.
**Results (Boston, 200 test days).** diff = agent − capacity-aware on the same day (negative = agent better), mean over 10 runs with a 95% CI over runs. Gap closed = share of the gap between nearest and capacity-aware.

| agent         | transfers | diff [95% CI]           | runs better on average | gap closed | transfers/day |
| ------------- | --------- | ----------------------- | ---------------------- | ---------- | ------------- |
| A, Q-learning | off       | +175.7 [+158.3, +193.1] | 0/10                   | 65.6%      | —             |
| A, SARSA      | off       | +170.4 [+156.3, +184.5] | 0/10                   | 66.7%      | —             |
| B, Q-learning | off       | −3.4 [−12.4, +5.5]      | 6/10                   | 100.7%     | —             |
| B, SARSA      | off       | −1.3 [−7.8, +5.3]       | 7/10                   | 100.2%     | —             |
| A, Q-learning | on        | +69.8 [+62.9, +76.7]    | 0/10                   | 58.7%      | 2.02          |
| A, SARSA      | on        | +77.7 [+66.7, +88.7]    | 0/10                   | 54.0%      | 2.02          |
| B, Q-learning | on        | −3.3 [−9.2, +2.7]       | 7/10                   | 101.9%     | 0.40          |
| B, SARSA      | on        | −8.0 [−16.0, +0.1]      | 8/10                   | 104.7%     | 0.41          |

Heuristics: urgency+nearest 2821.0, urgency+capacity 2309.6 (transfers off); urgency+nearest+transfer 2458.2 (2.90 transfers/day), urgency+capacity+transfer 2289.2 (0.35/day).

**What it shows:**

- **Agent A learns capacity-awareness from experience.** Starting from "always the nearest hospital", every run closes about two thirds of the gap to the hand-built heuristic. With transfers on, it needs fewer of them than nearest does (2.0 vs 2.9 per day): it makes fewer mistakes that need repairing.
- **Agent B matches the heuristic within about 0.5% in all four settings; it does not beat it.** The best result, SARSA with transfers (−8.0, CI −16.0 to +0.1, better on average in 8/10 runs), is suggestive but its CI reaches zero. Q-learning vs SARSA: no difference the data supports.
- **Why 10 runs:** with 3 runs, B looked worse without transfers (run 0: +4.7 and +17.1) and better with them (−0.6 to −22.1), which suggested that transfers made the difference. With 10 runs both settings are ties. Single runs whose CI excludes zero (1 of 10 in two groups) are what chance predicts when testing 10 runs.
- **Consistent with D23 and D24:** linear RL found no gain, and the rollout found about 3% only by sampling the future (6 s per day). The information visible at the moment of a call is already used well by capacity-aware allocation; what headroom remains comes from not knowing the future.

**Limits:** One network (Boston) and one weighting of the objective. The `own` reward (D22) leaves out the 15-per-transfer penalty, so with transfers on the agent doesn't see it (about 6 per day for B and 30 for A); the test table scores the full objective, penalty included. Tuning-day and test-day means for the same model differ by up to about 20; only test days are reported. The 13.7% oracle figure in D22 comes from exploratory scripts and was not re-run here.
**Revisit:** Add the transfer penalty to the reward (this changes D22's reward, so it's a team decision) and retrain the transfers-on agents; time of day in the state.

## D26 — Genetic algorithm for the static elective plan, tuning and benchmark (3.4, 3.6, 3.8)

**Decision:** `agents/ga.py`, registered as `ga+urgency+capacity`. Same chromosome, cost and moves as SA (D17–D19): a Plan, scored by PlanCost (K = 8 practice days), mutated with `Plan.neighbour`. Crossover per hospital: the child takes each hospital's whole room layout from one parent (always valid, since electives never change hospital); rooms holding the same cases in both parents also get their order mixed (order crossover). Tournament selection (3), 2 elites, crossover probability 0.8, first population = default plan + mutants (warm start). Each distinct plan is scored once (cache). Own stream `seed*1000 + 9`.
**Equal budget:** SA's 1000 iterations are only ~150–230 real cost evaluations per day (most random moves are infeasible on full days, D17), so the GA gets 200. `anneal` gained an optional `history` (doesn't change the run) for convergence curves.
**Tuning (3.6), on tuning days only:** `scripts/tune_search.py` scores each setting by its improvement over the default plan on 40 FRESH practice days it never searched on (base: 12 tuning days; Boston: 6).

| setting | base: gain on practice days | base: gain on fresh days | Boston: practice | Boston: fresh |
|---|---|---|---|---|
| SA, 1000 iters, K=8 (default) | 143 | 16 ± 20 | 256 | 29 ± 31 |
| SA, K=16 | 98 | 27 ± 28 | 223 | 37 ± 33 |
| SA, 5000 iters | 170 | 25 ± 23 | 338 | 25 ± 62 |
| GA, 200 evals, pop 20, 2 moves, K=8 (default) | 148 | 24 ± 24 | 254 | 16 ± 70 |
| GA, 200 evals, pop 10, 1 move | 153 | 22 ± 21 | 275 | 32 ± 54 |
| GA, K=16 | 97 | 20 ± 18 | 213 | 26 ± 50 |
| GA, 1000 evals | 172 | 18 ± 20 | 349 | 38 ± 46 |

Every setting gains 6–10× more on the days it searched than on fresh days; no setting's fresh-day gain is distinguishable from zero or from the others. More search raises the in-sample number, not the real one. Defaults kept.
**Convergence (3.9):** `scripts/convergence.py` → `results/figures/sa_ga_convergence_base.png`. Same 200-evaluation budget, 12 tuning days: GA climbs faster early (55 vs 26 after 10 evaluations), both end near 145 on their practice days; on fresh days SA keeps 16, GA 24.
**Benchmark (3.8), test days 0–49, paired by day vs `urgency+capacity`:**

| | base | Boston |
|---|---|---|
| SA | −0.0 (95% CI −46.0 to +46.0), 26/24 days | **+77.0 (+0.2 to +153.9), 20/30, +3.2%** |
| GA | +21.7 (−32.8 to +76.3), 24/25 | +47.0 (−37.3 to +131.2), 24/26 |

**Conclusion:** optimizing a fixed morning plan doesn't pay: SA and GA find plans that are much better on the days they're scored on but not on new days, and on Boston SA is slightly worse. GA reaches good in-sample plans faster than SA, but that only means it overfits faster. Consistent with D19.
**Why:** the plan only sets when electives become available (the simulator ignores rooms, D11/D19), most moves are infeasible on full days (D17), and the day's real cost comes from emergencies a morning plan can't know about (the clairvoyant gap, D24 discussion).

## D27 — Warm-start replanning on disruption (3.5)

**Decision:** `agents/replan.py`, registered as `replan+capacity+transfer`. When an emergency is sent to a hospital during regular hours, that hospital's not-yet-started electives are re-sequenced by a short SA (20 iterations) that starts from the current sequence (warm start). Scheduling uses `PlanOrderPolicy`: emergencies by urgency exactly as urgency-first, then electives in the latest replanned order. Allocation stays capacity-aware; transfers stay `transfer_if_faster`.
**What may change:** only the ORDER in which waiting electives go into free rooms. Patients still arrive at their booked time and disruption is still measured against the morning plan, so the replanner can't improve its numbers by moving the goalposts (tested).
**Scoring a candidate order:** copy the simulation, send the new emergency, give the copy the candidate order, play the rest of the day on 12 sampled futures with the lookahead's no-peeking rules (D24, shared code `fork`/`resample_future`/`send` in `rollout.py`); all candidates share the same futures. Plus λ × total position change (stability), so only clearly better reorders are adopted.
**Tested:** with no replans it is exactly `urgency+capacity+transfer` (6 days, both networks); same visible situation with different hidden futures gives the same decision; booked times never move; the real simulation is untouched; repeatable.
**Leak found and fixed:** the no-peeking test first FAILED: in-progress surgeries got their sampled durations in heap order, which depends on real end times. Now drawn by surgery id (also affects the lookahead; see D24 update).
**Tuning (3.6), tuning days 5000–5019, paired vs urgency+capacity+transfer** (`scripts/tune_replan.py`):

| setting | base | Boston |
|---|---|---|
| 4 futures, λ=0 | −11.6 [−33.7, +10.5] | +4.9 [−89.2, +99.0] |
| 12 futures, λ=0 | −10.1 [−45.6, +25.5] | +25.1 [−58.0, +108.1] |
| **12 futures, λ=5 (chosen)** | **−17.0 [−43.5, +9.5]** | **−9.7 [−46.1, +26.8]** |
| 12 futures, λ=20 | −12.3 (2/20 days differ) | +1.1 (barely changes anything) |

Chosen by the rule fixed in advance (best mean on tuning days); none is significant. Without a stability penalty, Boston got worse: the replanner chased noise in its sampled futures.
**Benchmark (3.8), test days 0–49, paired vs urgency+capacity+transfer:** base −14.6 (−1.5%, 95% CI −40.5 to +11.4; better 15, worse 6, tied 29); Boston +18.4 (+0.8%, CI −26.0 to +62.9; 21/20/9). Lookahead allocation on the same days: Boston −85.2 (−3.5%, CI −158.9 to −11.5).
**Conclusion:** re-sequencing electives during the day gives no reliable gain. With urgency-first scheduling, emergencies already jump the queue, and among electives (90 or 180 min) the order mostly trades disruption against overtime. Of everything tried for parts 3 and 4, only the lookahead allocator beats the best rule, by about 3.5% on Boston, and only by sampling futures at run time (~6 s per day).
**Limits:** reordering only (no moving electives between hospitals, no postponing, no holding a room for an expected emergency); triggers only on emergencies during regular hours; ~10 s per Boston day.