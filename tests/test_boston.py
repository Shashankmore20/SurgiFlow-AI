"""Tests for the Boston network configs (D20)."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

from surgiflow.evaluation.harness import run_day
from surgiflow.evaluation.methods import METHODS
from surgiflow.sim.core import Network
from surgiflow.sim.emergencies import generate_emergencies

ROOT = Path(__file__).resolve().parent.parent
BOSTON = ROOT / "configs" / "boston.json"
CARNEY = ROOT / "configs" / "boston_with_carney.json"
sys.path.insert(0, str(ROOT / "scripts"))
import build_boston_config  # noqa: E402


def load(p):
    return json.loads(p.read_text())


def test_configs_match_the_builder():
    # the committed configs are exactly what the script builds from data/boston/
    assert load(BOSTON) == json.loads(json.dumps(build_boston_config.build(False)))
    assert load(CARNEY) == json.loads(json.dumps(build_boston_config.build(True)))


def test_real_hospitals_and_carney_only_in_the_what_if():
    names = [h["name"] for h in load(BOSTON)["hospitals"]]
    assert "Massachusetts General Hospital" in names and "Boston Medical Center" in names
    assert "Carney Hospital" not in names
    assert "Carney Hospital" in [h["name"] for h in load(CARNEY)["hospitals"]]


def test_same_city_demand_with_or_without_carney():
    a, b = load(BOSTON)["emergencies"], load(CARNEY)["emergencies"]
    assert a == b


def test_tables_have_the_right_shape():
    for p in (BOSTON, CARNEY):
        net = Network.from_config(p)                    # also validates both tables
        cfg = load(p)
        assert len(cfg["zone_locations"]) == len(cfg["zones"])
        assert len(cfg["emergencies"]["zone_weights"]) == len(cfg["zones"])
        assert len(net.hospitals) == len(cfg["hospitals"])


def test_only_trauma_centres_take_trauma():
    for h in load(BOSTON)["hospitals"]:
        assert ("trauma" in h["capabilities"]) == (h["trauma_level"] == "I")


def test_zone_weights_steer_where_calls_come_from():
    cfg = load(BOSTON)
    cfg["emergencies"]["zone_weights"] = [0] * (len(cfg["zones"]) - 1) + [1]
    zones = {z for s in range(5) for _, z, _ in generate_emergencies(cfg, random.Random(s))}
    assert zones == {len(cfg["zones"]) - 1}


def test_hourly_profile_makes_nights_quieter():
    cfg = load(BOSTON)
    by_hour = Counter()
    for s in range(300):
        for t, _, _ in generate_emergencies(cfg, random.Random(s)):
            by_hour[(7 + t // 60) % 24] += 1
    night = sum(by_hour[h] for h in (2, 3, 4))
    day = sum(by_hour[h] for h in (11, 12, 13))
    assert day > 2 * night


def test_average_daily_volume_matches_the_config():
    cfg = load(BOSTON)
    n = [len(generate_emergencies(cfg, random.Random(s))) for s in range(300)]
    assert abs(sum(n) / len(n) - cfg["emergencies"]["arrivals_per_day"]) < 1.5


def test_a_boston_day_runs_end_to_end():
    row = run_day(METHODS["urgency+capacity"], BOSTON, 0)
    assert row["patients"] > 100 and row["total"] > 0
