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
