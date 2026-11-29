"""P0 (2026-11-29): the paired-Δ gate must use an honest interval, and D32 must
be executable rather than prose.

The numbers below are the real dvalin certification (`cert_r7_gb50_s10300`):
naive +0.0080, opponent-t −0.0041, bootstrap +0.0012. The old gate (`ci_low`)
accepted; the clustered bounds do not, which is the whole point of the change.
"""

from __future__ import annotations

import pytest

from eval.scoreboard import (
    d32_verdict,
    noninferiority_gate,
    paired_ci_low,
    paired_power,
    pairs_for_power,
)

DVALIN_HALF = {
    "n_pairs": 1600,
    "delta": 0.030625,
    "se": 0.011553,
    "ci_low": 0.007980,
    "ci_high": 0.053270,
    "opponent_cluster_ci_low": -0.004087,
    "opponent_cluster_ci_high": 0.065337,
    "cluster_boot_ci_low": 0.001250,
    "cluster_boot_ci_high": 0.063125,
}
DVALIN_HALF_2 = {
    "n_pairs": 1600,
    "delta": 0.014375,
    "se": 0.012211,
    "ci_low": -0.009560,
    "ci_high": 0.038310,
    "opponent_cluster_ci_low": -0.015600,
    "opponent_cluster_ci_high": 0.044300,
    "cluster_boot_ci_low": -0.011900,
    "cluster_boot_ci_high": 0.041300,
}
DEGO_HALF = {
    "n_pairs": 1600,
    "delta": 0.1869,
    "se": 0.0124,
    "ci_low": 0.1626,
    "opponent_cluster_ci_low": 0.1315,
    "cluster_boot_ci_low": 0.1363,
}


def test_conservative_ci_takes_the_minimum_present():
    low, key = paired_ci_low(DVALIN_HALF, "conservative")
    assert key == "opponent_t"
    assert low == pytest.approx(-0.004087)
    # A legacy payload with only the naive field still works, and says so.
    low, key = paired_ci_low({"ci_low": 0.004}, "conservative")
    assert (low, key) == (0.004, "naive")


def test_explicit_estimator_and_unknown_name():
    assert paired_ci_low(DVALIN_HALF, "naive")[0] == pytest.approx(0.007980)
    assert paired_ci_low(DVALIN_HALF, "cluster_boot")[0] == pytest.approx(0.001250)
    with pytest.raises(ValueError):
        paired_ci_low(DVALIN_HALF, "wilson")


def test_merge_gate_flips_from_naive_to_conservative():
    naive = noninferiority_gate(DVALIN_HALF, tolerance=0.02, ci="naive")
    honest = noninferiority_gate(DVALIN_HALF, tolerance=0.02)
    # Non-inferiority tolerance −2pp is loose, so both accept; the *reported*
    # bound must differ, which is what a reader/report now sees.
    assert naive["accept"] and honest["accept"]
    assert honest["ci_low"] < naive["ci_low"]
    assert honest["ci_used"] == "opponent_t"
    assert honest["ci_low_naive"] == pytest.approx(0.007980)


def test_merge_gate_rejects_a_real_regression_under_both():
    bad = {"delta": -0.05, "se": 0.01, "ci_low": -0.07,
           "opponent_cluster_ci_low": -0.08, "cluster_boot_ci_low": -0.075}
    assert not noninferiority_gate(bad, tolerance=0.02)["accept"]
    assert not noninferiority_gate(bad, tolerance=0.02, ci="naive")["accept"]


def test_d32_requires_both_halves_and_reports_power():
    strong = d32_verdict([DEGO_HALF, DEGO_HALF])
    assert strong["status"] == "stable_pass"
    assert strong["ci"] == "conservative"

    # dvalin: naive says provisional, the clustered bounds say fail.
    naive = d32_verdict([DVALIN_HALF, DVALIN_HALF_2], ci="naive")
    honest = d32_verdict([DVALIN_HALF, DVALIN_HALF_2], ci="conservative")
    assert naive["status"] == "provisional"
    assert honest["status"] == "fail"
    assert honest["halves_passing"] == 0
    # Same data, so the same (low) power to have certified a 2.2pp effect.
    assert honest["power"] == pytest.approx(naive["power"])
    assert honest["power"] < 0.2


def test_d32_provisional_when_exactly_one_half_passes():
    verdict = d32_verdict([DEGO_HALF, DVALIN_HALF_2])
    assert verdict["status"] == "provisional"


def test_power_matches_the_measured_se_reality():
    # 1,600 pairs → SE 1.19pp, and the reported CI is two-sided 95% (z=1.96), so a
    # true 2pp effect clears CI_low>0 on one set ~39% of the time and on both D32
    # sets only ~15%; 3pp → ~51% both; 4pp → ~85% both.
    assert paired_power(0.02, 0.0119, rule="single") == pytest.approx(0.39, abs=0.03)
    assert paired_power(0.02, 0.0119, rule="both_halves") == pytest.approx(0.15, abs=0.03)
    assert paired_power(0.03, 0.0119, rule="both_halves") == pytest.approx(0.51, abs=0.04)
    assert paired_power(0.04, 0.0119, rule="both_halves") > 0.80
    assert paired_power(0.05, 0.0119, rule="both_halves") > 0.95
    # More pairs must never reduce power.
    assert paired_power(0.03, 0.0084) > paired_power(0.03, 0.0119)


def test_pairs_for_power_sizes_the_dvalin_case():
    required = pairs_for_power(0.022, se_at=0.0119, n_at=1600)
    assert required is not None and 4800 <= required <= 12800
