"""The browser engine (docs/assets/engine.js) must compute what the PyTorch model computes.

Builds a randomly initialised tiny model for each preset (Centurion-X covers latent KV,
hyper-connections and Mixture-of-Depths), exports it unquantised, runs the JavaScript
port under Node and compares logits, tap confidences, verifier risk and loop passes.
"""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from centurion.config import PRESETS
from centurion.model import CenturionModel
from centurion.train import save
from centurion.webexport import export_web

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = r"""
globalThis.window = globalThis; globalThis.performance = require('perf_hooks').performance;
require(process.argv[2]); require(process.argv[3]);
const m = CenturionEngine.load(process.argv[4]); const out = [];
for (const p of JSON.parse(process.argv[5])) {
  const ids = CenturionEngine.encode(p);
  const r1 = m.forward(ids, { passes: 1 }), r2 = m.forward(ids, { passes: m.cfg.loop_max_passes }), ra = m.forward(ids, {});
  out.push({ p1: Array.from(r1.logits), p2: Array.from(r2.logits), pa: Array.from(ra.logits), passes: ra.passes,
             conf: r1.taps.map(t => t.conf), risk: r1.risk });
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("preset", ["centurion-100-tiny", "centurion-x-tiny"])
def test_js_engine_matches_pytorch(tmp_path, preset):
    torch.manual_seed(0)
    cfg = PRESETS[preset]()
    model = CenturionModel(cfg).eval()
    with torch.no_grad():                      # make the side paths matter so they are tested
        model.corr_gate.fill_(0.5)
        for b in model.blocks:
            if b.mod is not None:
                b.mod.bias.fill_(0.0)
                b.mod.weight.normal_(std=0.2)
    ck = tmp_path / "m.pt"
    save(model, cfg, ck)
    js_model = export_web(str(ck), str(tmp_path / "m.js"), quantize=False)
    runner = tmp_path / "run.js"
    runner.write_text(RUNNER)
    prompts = ["The capital of France is", "1 + 2 = 3", "x" * 80]
    res = json.loads(subprocess.check_output(
        ["node", str(runner), js_model, os.path.join(ROOT, "docs", "assets", "engine.js"), cfg.name.lower(), json.dumps(prompts)]))
    with torch.no_grad():
        for p, r in zip(prompts, res):
            x = torch.tensor([list(p.encode())])
            o1, o2, oa = model(x, passes=1), model(x, passes=cfg.loop_max_passes), model(x)
            assert np.allclose(r["p1"], o1.logits[0, -1].numpy(), atol=2e-3)
            assert np.allclose(r["p2"], o2.logits[0, -1].numpy(), atol=2e-3)
            assert np.allclose(r["pa"], oa.logits[0, -1].numpy(), atol=2e-3)
            assert r["passes"] == oa.loop_passes
            assert np.allclose(r["conf"], [float(c[0, -1]) for c in o1.tap_conf], atol=1e-4)
            assert abs(r["risk"] - float(o1.verifier_risk[0, -1])) < 1e-4


@pytest.mark.parametrize("quantize", [False, True])
def test_load_web_round_trip(tmp_path, quantize):
    """webexport -> load_web gives back the same model (exactly, or within int8 rounding)."""
    from centurion.webexport import load_web
    torch.manual_seed(1)
    cfg = PRESETS["centurion-x-tiny"]()
    model = CenturionModel(cfg).eval()
    ck = tmp_path / "m.pt"
    save(model, cfg, ck)
    js = export_web(str(ck), str(tmp_path / "m.js"), quantize=quantize)
    back = load_web(js)
    x = torch.tensor([list(b"Tokyo is in Japan.")])
    with torch.no_grad():
        a, b = model(x, passes=1).logits, back(x, passes=1).logits
    if quantize:
        assert (a.argmax(-1) == b.argmax(-1)).float().mean() > 0.9
        assert torch.allclose(a, b, atol=0.15)
    else:
        assert torch.allclose(a, b, atol=1e-5)


def test_shipped_weights_load():
    """The trained weights the website ships load into PyTorch and still know a fact."""
    from centurion.observe import generate
    from centurion.webexport import load_web
    path = os.path.join(ROOT, "docs", "data", "model-centurion-100-tiny.js")
    if not os.path.exists(path):
        pytest.skip("site weights not exported")
    assert generate(load_web("centurion-100-tiny"), "The capital of France is", 7)["text"].startswith(" Paris")


def test_head_atlas_scores():
    """A head that always looks one step back scores ~100% 'previous' and is named for it."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from make_heads import KINDS, name_head, scores_for
    R, S = 4, 30
    A = torch.zeros(1, R + S, R + S)
    for i in range(R + S):
        A[0, i, max(0, i - 1)] = 1.0
    ids = list(b"abcabcabcabcabcabcabcabcabcabc")
    sc, ch = scores_for(ids, A, R)
    s = {k: float(sc[k][0]) for k in KINDS}
    lift = {k: s[k] / max(1e-6, ch[k]) for k in KINDS}
    assert s["previous"] > 0.95 and name_head(s, lift) == "previous"
