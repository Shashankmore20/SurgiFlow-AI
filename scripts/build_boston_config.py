"""Build configs/boston.json (and the Carney what-if) from data/boston/*.csv.

The hospitals, their locations, trauma levels and capabilities are real
(sources in data/boston/hospitals.csv and docs/boston_network.md). Everything
else is a documented model chosen to be realistic, not measured data:

  travel time  = OVERHEAD + CIRCUITY * straight-line miles / SPEED_MPH
  OR capacity  = the acute-care ORs we model per hospital (not the full OR suite)
  demand       = scaled to keep the same OR pressure as base.json

If data/boston/travel_overrides.csv exists (columns: zone, hospital, minutes),
those measured times replace the estimates, e.g. Google Maps times.

    python scripts/build_boston_config.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "boston"

# ---- travel model (assumptions, see D20) ----------------------------------
CIRCUITY = 1.35        # road miles per straight-line mile in a dense city
SPEED_MPH = 20.0       # average ambulance road speed, lights on, city streets
OVERHEAD_MIN = 2.0     # leaving the scene / pulling into the bay
MIN_TRAVEL = 3         # nothing is closer than 3 minutes door to door

# ---- capacity model (assumptions, see D20) --------------------------------
OR_LARGE_ACADEMIC = 4  # Level I with 600+ beds
OR_LEVEL_I = 3         # other Level I centres
OR_COMMUNITY = 2       # community hospitals with an ED
ICU_PER_OR = 2         # recovery/ICU beds available to our modeled ORs, per OR

# ---- demand (assumptions, see D20) ----------------------------------------
BASE_EMERGENCIES_PER_OR = 12 / 9    # base.json: 12 emergencies a day for 9 ORs
# relative emergency arrival rate by clock hour (0 = midnight); mean is 1.0.
# Typical ED shape: quiet before dawn, rising through the morning, busy until evening.
HOURLY_PROFILE = [0.55, 0.50, 0.45, 0.40, 0.40, 0.45, 0.60, 0.80, 1.00, 1.15, 1.25, 1.30,
                  1.30, 1.30, 1.25, 1.25, 1.25, 1.25, 1.20, 1.15, 1.05, 0.95, 0.80, 0.65]


def miles(a, b):
    """Great-circle distance in miles between two (lat, lon) points."""
    (la1, lo1), (la2, lo2) = [(math.radians(x), math.radians(y)) for x, y in (a, b)]
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 3958.8 * 2 * math.asin(math.sqrt(h))


def travel_minutes(a, b):
    road = CIRCUITY * miles(a, b)
    return max(MIN_TRAVEL, round(OVERHEAD_MIN + road / SPEED_MPH * 60))


def n_or(h):
    if h["trauma_level"] == "I":
        return OR_LARGE_ACADEMIC if h["beds"] and int(h["beds"]) >= 600 else OR_LEVEL_I
    return OR_COMMUNITY


def read_csv(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def build(include_closed=False):
    hospitals = [h for h in read_csv("hospitals.csv")
                 if h["status"] == "open" or include_closed]
    zones = read_csv("zones.csv")
    hpos = [(float(h["lat"]), float(h["lon"])) for h in hospitals]
    zpos = [(float(z["lat"]), float(z["lon"])) for z in zones]

    travel = [[travel_minutes(z, h) for h in hpos] for z in zpos]
    overrides = DATA / "travel_overrides.csv"
    if overrides.exists():
        hidx = {h["key"]: j for j, h in enumerate(hospitals)}
        zidx = {z["name"]: i for i, z in enumerate(zones)}
        for row in read_csv("travel_overrides.csv"):
            if row["zone"] in zidx and row["hospital"] in hidx:
                travel[zidx[row["zone"]]][hidx[row["hospital"]]] = int(row["minutes"])
    transfer = [[0 if i == j else travel_minutes(a, b) for j, b in enumerate(hpos)]
                for i, a in enumerate(hpos)]

    cfg_h = []
    for i, h in enumerate(hospitals):
        ors = n_or(h)
        cfg_h.append({
            "id": i, "name": h["name"], "short": h["short"],
            "n_or": ors, "n_icu_beds": ICU_PER_OR * ors,
            "capabilities": h["capabilities"].split("|"),
            "trauma_level": h["trauma_level"], "lat": hpos[i][0], "lon": hpos[i][1],
        })
    total_or = sum(h["n_or"] for h in cfg_h)
    open_or = sum(n_or(h) for h in read_csv("hospitals.csv") if h["status"] == "open")

    base = json.loads((ROOT / "configs" / "base.json").read_text())
    cfg = {
        "time_unit": "minutes",
        "horizon_min": base["horizon_min"],
        "regular_hours_min": base["regular_hours_min"],
        "duration_sigma": base["duration_sigma"],
        "bed_stay_sigma": base["bed_stay_sigma"],
        "hospitals": cfg_h,
        "zones": [z["name"] for z in zones],
        "zone_locations": [list(p) for p in zpos],
        "travel_time_min": travel,
        "transfer_time_min": transfer,
        "procedures": base["procedures"],
        "electives": base["electives"],
        "emergencies": {
            **base["emergencies"],
            # demand is the same city whether or not Carney is open
            "arrivals_per_day": round(BASE_EMERGENCIES_PER_OR * open_or),
            "zone_weights": [int(z["population_approx"]) for z in zones],
            "hourly_profile": HOURLY_PROFILE,
        },
        "objective": base["objective"],
        "meta": {
            "generated_by": "scripts/build_boston_config.py",
            "sources": "data/boston/*.csv, docs/boston_network.md, decision D20",
            "modeled_or_total": total_or,
            "travel_model": {"circuity": CIRCUITY, "speed_mph": SPEED_MPH,
                             "overhead_min": OVERHEAD_MIN,
                             "overrides_applied": overrides.exists()},
        },
    }
    return cfg


def calibration_report():
    """Compare the travel model with the two road distances / times documented
    in the state's Carney closure plan (Carney -> BMC, Carney -> BID Milton)."""
    carney, bmc, milton = (42.2785, -71.0660), (42.3350, -71.0726), (42.2552, -71.0711)
    for name, dest, doc_miles, doc_minutes in (
            ("Carney -> BMC", bmc, 6.1, "31 (off-peak, per plan)"),
            ("Carney -> BID Milton", milton, 2.2, "6 off-peak / 14 peak")):
        road = CIRCUITY * miles(carney, dest)
        print(f"  {name:22} model {road:4.1f} road mi, {travel_minutes(carney, dest):3d} min"
              f"   | documented {doc_miles} mi, {doc_minutes} min")


def main():
    for include_closed, out in ((False, "boston.json"), (True, "boston_with_carney.json")):
        cfg = build(include_closed)
        (ROOT / "configs" / out).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"wrote configs/{out}: {len(cfg['hospitals'])} hospitals, "
              f"{cfg['meta']['modeled_or_total']} ORs, {len(cfg['zones'])} zones, "
              f"{cfg['emergencies']['arrivals_per_day']} emergencies/day")
    print("travel model check against documented trips:")
    calibration_report()


if __name__ == "__main__":
    main()
