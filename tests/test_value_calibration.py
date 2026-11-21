"""Platt calibration for the value head (W1-B gate)."""

from __future__ import annotations

import torch

from train.value_calibration import (
    PlattCalibration,
    auc_score,
    expected_calibration_error,
    gate_report,
)


def test_identity_calibration_is_the_sigmoid():
    raw = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    assert torch.allclose(PlattCalibration().apply(raw), torch.sigmoid(raw))


def test_fit_recovers_a_known_temperature():
    torch.manual_seed(0)
    raw = torch.randn(4000) * 2.0
    truth = PlattCalibration(a=3.0, b=-1.0)
    labels = (torch.rand_like(raw) < truth.apply(raw)).float()
    fitted = PlattCalibration.fit(raw, labels)
    assert 2.0 < fitted.a < 4.0, fitted
    assert -2.0 < fitted.b < 0.0, fitted


def test_fit_improves_the_gate_on_miscalibrated_data():
    torch.manual_seed(1)
    raw = torch.randn(4000)
    # The head is over-confident: true probability is sigmoid(raw / 3).
    labels = (torch.rand_like(raw) < torch.sigmoid(raw / 3.0)).float()
    before = gate_report(PlattCalibration().apply(raw), labels)
    calib = PlattCalibration.fit(raw, labels)
    after = gate_report(calib.apply(raw), labels)
    assert after["worst_band_bin_error"] < before["worst_band_bin_error"]
    assert after["brier"] <= before["brier"] + 1e-6
    assert 0.3 < calib.a < 0.6   # the head was ~3x over-confident


def test_fit_refuses_a_reversed_or_degenerate_fit():
    raw = torch.zeros(100)
    labels = torch.zeros(100)
    calib = PlattCalibration.fit(raw, labels)
    assert calib.a > 0.0  # never returns a sign-flipped map


def test_auc_and_ece_are_sane():
    probs = torch.tensor([0.1, 0.2, 0.8, 0.9])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert auc_score(probs, labels) == 1.0
    assert auc_score(1.0 - probs, labels) == 0.0
    assert auc_score(probs, torch.zeros(4)) is None
    assert expected_calibration_error(torch.full((10,), 0.5), torch.tensor([0.0] * 5 + [1.0] * 5)) == 0.0


def test_save_load_roundtrip(tmp_path):
    calib = PlattCalibration(a=1.7, b=-0.3)
    path = tmp_path / "calib.json"
    calib.save(path)
    assert PlattCalibration.load(path) == calib


def test_gate_report_flags_an_uncalibrated_head():
    torch.manual_seed(2)
    raw = torch.randn(2000)
    labels = (torch.rand_like(raw) < torch.sigmoid(raw / 4.0)).float()
    report = gate_report(PlattCalibration().apply(raw), labels)
    assert report["pass_band_error"] == 0.0     # over-confident -> gate fails
    fitted = PlattCalibration.fit(raw, labels)
    assert gate_report(fitted.apply(raw), labels)["pass_band_error"] == 1.0
