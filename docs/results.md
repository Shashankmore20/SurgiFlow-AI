# Results (5.2), SA vs GA (3.9) and error analysis (5.3)

All numbers in sections 1 and 2: Boston network (`configs/boston.json`), **test days 0–199**, current code (after the D27 leak fix). Every method runs on the same 200 seeded days, so differences are paired by day. 95% CI = 1.96 × standard error of the per-day differences. Reference = the best rule, **urgency-first + capacity-aware + transfers**. Section 3 (error analysis) was computed on test days 0–49.

Reproduce:

```bash
python scripts/make_results.py --run --config configs/boston.json --seeds 200
```

`make_results.py` runs every method on the same days (or merges earlier `evaluate.py` runs, and stops if the same method/day disagrees between them), writes `results/final/boston_table.csv|md` and the two figures below. The run was reproduced on a second machine with identical results.

## 1. Main table (5.2)

| Method                                               | Mean cost | vs best rule | 95% CI           | days better / worse |
| ---------------------------------------------------- | --------: | -----------: | ---------------- | ------------------: |
| FIFO + nearest                                       |      5498 |      +140.2% | [+123.2, +157.1] |             0 / 200 |
| Urgency-first + nearest                              |      2821 |       +23.2% | [+20.2, +26.3]   |            10 / 190 |
| Urgency-first + nearest + transfers                  |      2458 |        +7.4% | [+5.6, +9.2]     |            41 / 159 |
| Urgency-first + capacity-aware                       |      2310 |        +0.9% | [+0.2, +1.5]     |             16 / 44 |
| **Urgency + capacity-aware + transfers (best rule)** |  **2289** |            — | —                |                   — |
| GA morning plan                                      |      2343 |        +2.3% | [+0.7, +4.0]     |            89 / 111 |
| SA morning plan                                      |      2340 |        +2.2% | [+0.4, +4.1]     |            83 / 117 |
| Replanning on disruption                             |      2291 |        +0.1% | [-0.8, +1.0]     |             78 / 81 |
| **Lookahead allocation**                             |  **2206** |    **-3.6%** | **[-5.3, -2.0]** |        **117 / 83** |
| Tabular RL, from nearest (A)                         |      2497 |        +9.1% | [+6.7, +11.4]    |            47 / 153 |
| Linear RL                                            |      2295 |        +0.3% | [-1.4, +2.0]     |            91 / 109 |
| Tabular RL, from capacity-aware (B)                  |      2267 |        -1.0% | [-1.9, -0.1]     |             47 / 36 |

Days that tie (identical cost) are counted in neither column. SA and GA run without transfers; against their own baseline (urgency + capacity-aware, no transfers) they are +1.3% and +1.4%, within noise. Tabular RL rows are one trained agent each (run 0, chosen before testing). Agent B's single model looks 1.0% better here, but across all 10 training runs (D25) the mean gain is 0.35% (−8.0 per day, 95% CI over runs −16.0 to +0.1), so B is a tie with the rule, not an improvement. A is worse in all 10 runs.

![Change vs best rule](images/boston_vs_best_rule.png)

**Reading it:**

- **Allocation is where the network matters.** Prioritising urgent patients and sending them where the queue is short, not just where it's closest, takes cost from 5498 to 2310 (−58%). Transfers recover about 70% of the nearest-vs-capacity-aware gap, but once allocation is good they add little (+0.9% → 0).
- **Only the lookahead beats the best rule** (−3.6%, better on 117/200 days). It samples possible futures at every call, ~6 s per day.
- **Optimising the morning plan (SA, GA) or re-sequencing electives during the day (replanning) doesn't help** on unseen days.
- **RL learns allocation but doesn't beat the rule:** A goes about two thirds of the way from nearest to capacity-aware; B and linear RL tie with it.

## 2. SA vs GA (3.9)

Both search the same thing: the morning elective plan (D17), scored by its mean cost on K = 8 sampled "practice" days (D18), with the same moves. SA (Zaiba, D19) changes one plan at a time; GA (D26) keeps a population of 20, combines parents per hospital and mutates with the same moves. Budgets are matched at about 200 real cost evaluations per day (SA's 1000 iterations are mostly infeasible moves).

![SA vs GA convergence](images/sa_ga_convergence_base.png)

|                                                        | SA                  | GA                   |
| ------------------------------------------------------ | ------------------- | -------------------- |
| Gain on its practice days after 10 evaluations (base)  | 26                  | 55                   |
| Gain on its practice days at 200 evaluations (base)    | 143                 | 147                  |
| Same plans scored on 40 fresh days (base)              | 16 ± 20             | 24 ± 24              |
| Test days 0–49 vs urgency + capacity-aware, base (D26) | −0.0 [−46.0, +46.0] | +21.7 [−32.8, +76.3] |
| Test days 0–199 vs best rule, Boston                   | +2.2% [+0.4, +4.1]  | +2.3% [+0.7, +4.0]   |

- **Speed:** GA gets to a good plan faster: twice SA's gain after 10 evaluations, because crossover copies whole hospital layouts that already work. Both end at the same place.
- **Quality:** none on new days. Both keep only 6–16% of their practice-day gain on fresh days, and no tuned setting (more iterations, larger K, smaller population, D26 table) changed that. On 200 Boston test days both are about 2% worse than the best rule, and within noise of their own no-transfer baseline.
- **Verdict:** GA is the better optimiser, but optimising this plan is the wrong lever. The plan only decides when electives become available, and a day's cost is driven by emergencies the morning plan can't see. Section 3 shows what that does to the components.

## 3. Error and failure analysis (5.3)

_The figure below uses test days 0–199; the numbers in sections 3.1–3.6 were computed on test days 0–49, before the 200-day run. Their conclusions match the 200-day table._

![Cost components vs best rule](images/boston_components.png)

Mean change in each weighted cost component per day (cost units, not %). Components (D8/D10): urgency-weighted wait, delay past the safe limit (×10), overtime (×0.5), disruption of the elective plan (×0.2), transfers (×15), imbalance and unserved (×200).

### 3.1 Where the best rule's cost comes from

On the reference the average day costs 2407: wait 1322, disruption 646, overtime 353, delay 46, unserved 20, imbalance 15, transfers 5. Day-to-day cost (1232 to 4450) follows wait (correlation 0.96), overtime and disruption (both 0.83): **expensive days are busy days.** The five worst days have 134–145 patients against an average of 128, and they are among the 10 worst days for every method except FIFO (day costs rank almost the same across methods: rank correlation ≥ 0.82 with the best rule). Most of the variance between days is the day itself, which is why every comparison is paired.

### 3.2 Unserved patients are an end-of-day artefact

Every method has exactly the same 5 unserved patients across the 50 days (days 20, 23, 25, 28, 43). All five are emergencies called in the last 11 minutes of the 24-hour horizon (minutes 1429–1439) whose ambulance hasn't arrived when the simulation stops. Each costs 200, so they add 20 per day to every method. Because they're identical for all methods, the paired comparisons are unaffected, but absolute costs are slightly inflated.

The one exception: linear RL has a sixth unserved patient on day 20. A call at minute 1426 was sent to a hospital 16 min away instead of 9, so the patient was still in the ambulance at minute 1440. That one choice costs 200, which is 4 per day of linear RL's +57.

**Fix if continued:** run the day to the horizon plus the longest travel time, or charge en-route patients their wait so far instead of the flat 200.

### 3.3 SA and GA: cheaper overtime, longer emergency waits

Against their own baseline (urgency + capacity-aware), the searched plans cut overtime (SA −12, GA −15 per day) but raise wait (+54, +55) and delay past safe limits (+15, +12); SA also raises disruption (+19).

Our interpretation, consistent with these numbers but not tested directly: the practice days reward plans that pack electives so rooms finish on time. On the real day that leaves less slack when emergencies arrive, so they wait longer. That fits the overfitting numbers in section 2: the search learns the practice days' emergencies, not emergencies in general.

### 3.4 Lookahead: wins on busy days, loses on quiet ones

The lookahead loses on 20 of 50 days (worst: +430 on day 23). Splitting the days by how expensive they are for the best rule:

| Day type (best rule cost)    | Days | Lookahead mean change | Days lookahead better |
| ---------------------------- | ---: | --------------------: | --------------------: |
| Light (cheapest third)       |   17 |               **+55** |                6 / 17 |
| Middle                       |   16 |                  −117 |               11 / 16 |
| Heavy (most expensive third) |   17 |                  −196 |               13 / 17 |

The per-day difference correlates −0.46 with how busy the day is. On its five worst days the lookahead's loss is almost all wait and delay (+145 to +386 wait).

On quiet days the rule's choice is already right, and the lookahead's 12 sampled futures sometimes predict congestion that doesn't come, sending patients somewhere slower. It also adds a little disruption (+10) and transfers (+5) on average.

**Fix if continued:** only use the lookahead when the network is loaded (for example when the receiving hospital has a queue), and fall back to the rule otherwise. This is a cheap test we didn't run; on these numbers it could recover most of the light-day losses.

### 3.5 RL agents

- **A (tabular, from nearest):** +100 wait, +77 disruption, +31 delay. It learned to avoid the worst nearest choices but still sends emergencies to busy hospitals, where they bump electives (disruption) and wait. Its state only sees a coarse ranking of hospitals (D22), not how long each queue is.
- **B (tabular, from capacity-aware) and linear RL:** within a few points of the rule on every component. Their states hold roughly what the rule already uses, so the best they can learn is the rule. The lookahead's 3.6% comes from anticipating calls that haven't happened yet, which no RL state includes.
- The RL reward leaves out disruption, overtime and the transfer penalty (D22). Agents can't learn to avoid costs they're never charged for, which fits A's disruption number.

### 3.6 Transfers repair, but at a price

With nearest-hospital allocation, transfers cut the wait penalty from +334 to +41 but leave disruption high (+129) and add +43 in transfer penalties. Fixing a poor allocation after the fact recovers most of the cost, not all of it. Good allocation needs transfers only 0.35 times a day.

### 3.7 Process failures we caught

- **Hidden-information leak (D27):** the lookahead's future sampling drew durations in an order that depended on real, hidden end times. No result looked wrong; it was found only because a test fed two identical visible states with different hidden futures and required the same decision. Fixed, and the lookahead re-measured (−3.5% on 50 days, −3.6% on 200).
- **Overfitting looks like progress:** SA/GA and early RL checkpoints looked 2–10% better on the days they were selected on. Only scoring on separate fresh days and test days showed this.
- **Too few runs:** with 3 RL training runs, transfers seemed to decide whether agent B beat the rule; with 10 runs both settings are ties (D25).

### 3.8 Limits of these results

- **Network:** one network (Boston, 7 hospitals) with synthetic patients, calibrated to public numbers (D20); one weighting of the objective.
- **Methods:** replanning only reorders electives; RL rewards don't cover every cost component.
- **Evidence:** 200 test days per method for the main table (section 3: 50). The lookahead's CI (−5.3% to −2.0%) is clear of zero.
