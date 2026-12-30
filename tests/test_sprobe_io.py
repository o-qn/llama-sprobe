"""Unit tests for .sprobe v1 binary format, Woodbury Mahalanobis exactness, and benign recalibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sprobe_train.sprobe_io import HEADER_BYTES, load_sprobe, save_sprobe
from sprobe_train.trainer import FitConfig, benign_recalibrate, fit_probe, score_activations


def test_fit_save_load_and_recal(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    d = 128
    n_ben, n_harm = 200, 120

    # Synthetic separable benign vs harmful distributions
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    H_ben = rng.normal(0.0, 1.0, size=(n_ben, d))
    H_harm = rng.normal(0.0, 1.0, size=(n_harm, d)) + 4.0 * direction[None, :]

    H_tr = np.vstack([H_ben[:150], H_harm[:90]]).astype(np.float32)
    y_tr = np.concatenate([np.zeros(150, dtype=int), np.ones(90, dtype=int)])
    H_va = np.vstack([H_ben[150:], H_harm[90:]]).astype(np.float32)
    y_va = np.concatenate([np.zeros(50, dtype=int), np.ones(30, dtype=int)])

    art, metrics = fit_probe(
        H_tr, y_tr, H_va, y_va,
        n_layers=28,
        hook_layer=18,
        cfg=FitConfig(rank_r=16, u_is_fp16=True),
    )
    assert metrics["val_auroc_lin"] > 0.95
    assert metrics["val_auroc_fused"] > 0.95

    out_file = tmp_path / "test.sprobe"
    save_sprobe(out_file, art)
    assert out_file.stat().st_size > HEADER_BYTES

    loaded = load_sprobe(out_file)
    assert loaded.d_model == d
    assert loaded.rank_r == 16
    assert np.allclose(loaded.w_lin, art.w_lin)
    assert np.allclose(loaded.mu_ben, art.mu_ben)
    assert np.allclose(loaded.U.astype(np.float32), art.U.astype(np.float32))

    # Corrupt byte in payload and assert CRC failure
    raw = bytearray(out_file.read_bytes())
    raw[HEADER_BYTES + 4] ^= 0xFF
    bad_file = tmp_path / "bad.sprobe"
    bad_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="CRC32"):
        load_sprobe(bad_file)

    # Simulate quantization mean shift and verify benign recalibration restores exact scores
    shift = rng.normal(3.0, 0.5, size=d).astype(np.float32)
    H_ben_q = H_ben[:150].astype(np.float32) + shift[None, :]
    recal = benign_recalibrate(loaded, H_ben_q, mode="mean", target_quant_tag="Q4_K_M")
    s_lin_orig, d2_orig, _ = score_activations(H_ben[:150].astype(np.float32), loaded)
    s_lin_recal, d2_recal, _ = score_activations(H_ben_q, recal)
    assert np.allclose(s_lin_orig, s_lin_recal, atol=1e-5)
    assert np.allclose(d2_orig, d2_recal, rtol=1e-5, atol=1e-4)
