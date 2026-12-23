import torch
import pytest

from centurion import CenturionModel, centurion_loss, get_config, centurion_100, centurion_x
from centurion.params import count, kv_cache_bytes

TINY = ["centurion-100-tiny", "centurion-x-tiny"]


def test_full_spec_numbers():
    r = count(centurion_100())
    assert 560e9 < r["total"] < 575e9            # "~567B"
    assert 52e9 < r["active"] < 55e9             # "~53B"
    assert 4.5e9 < r["active_loop_extra_per_pass"] < 6e9   # "+~5B when the loop runs"
    kv = kv_cache_bytes(centurion_100(), 262_144)
    assert 10.5e9 < kv["global_layers"] < 11e9    # "~10.7 GB at 262k"


def test_layer_map_counts():
    kinds = [r["attention"] for r in centurion_100().layer_map()]
    assert kinds.count("sliding") == 60 and kinds.count("linear") == 20 and kinds.count("global") == 20


def test_centurion_x_smaller_cache_same_budget():
    a, b = count(centurion_100()), count(centurion_x())
    assert abs(a["total"] - b["total"]) / a["total"] < 0.01
    assert kv_cache_bytes(centurion_x(), 262_144)["total"] < kv_cache_bytes(centurion_100(), 262_144)["total"] / 3


@pytest.mark.parametrize("name", TINY)
def test_param_counter_matches_module(name):
    cfg = get_config(name)
    m = CenturionModel(cfg)
    assert count(cfg)["total_with_mtp"] == m.num_params()


@pytest.mark.parametrize("name", TINY)
def test_train_step_and_outputs(name):
    torch.manual_seed(0)
    cfg = get_config(name)
    m = CenturionModel(cfg)
    x = torch.randint(0, 256, (2, 17))
    out = m(x[:, :-1])
    loss, terms = centurion_loss(out, x[:, 1:], cfg)
    loss.backward()
    assert torch.isfinite(loss)
    assert len(out.tap_logits) == 3 and out.verifier_risk.shape == (2, 16)
    assert len(out.mtp_logits) == cfg.mtp_heads
    assert m.corr_gate.grad is not None


def test_causality():
    """Changing a future token must not change earlier outputs (draft injection included)."""
    torch.manual_seed(0)
    m = CenturionModel(get_config("centurion-100-tiny")).eval()
    x = torch.randint(0, 256, (1, 12))
    y = x.clone(); y[0, -1] = (y[0, -1] + 1) % 256
    a, b = m(x, passes=1), m(y, passes=1)
    assert torch.allclose(a.logits[:, :-1], b.logits[:, :-1], atol=1e-4)


def test_loop_and_early_exit():
    m = CenturionModel(get_config("centurion-100-tiny")).eval()
    x = torch.randint(0, 256, (1, 8))
    assert m(x, passes=2).loop_passes == 2
    o = m(x, stop_after_tap=0)
    assert o.exited_at == m.cfg.tap_layers[0]


def test_record_trace():
    m = CenturionModel(get_config("centurion-x-tiny")).eval()
    o = m(torch.randint(0, 256, (1, 8)), passes=1, record=True)
    assert len(o.trace["lens"]) == m.cfg.n_layers
    assert o.trace["experts"]
