"""Run from the source root with python examples/quickstart_smollm2.py.

Uses the frozen local SmolLM2-135M and NumPy/SciPy. To relocate the models
directory set MODEL_ROOT. The default imports the source checkout. Set
FSP_INSTALLED=1 to exercise an installed wheel. No model files are modified.
This is an in-sample API demonstration, not an evaluation of transfer.
"""
import json
import os
from pathlib import Path
import sys
from time import perf_counter

START = perf_counter()
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("FSP_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT / "fsp_toolkit" if (ROOT / "fsp_toolkit/pyproject.toml").exists() else ROOT))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from native import LlamaSwiGLUEngine, rms, vrms
from smoltok import SmolTokenizer
import fsp_toolkit as fsp


def main():
    net = LlamaSwiGLUEngine(dtype=np.float32)
    tok = SmolTokenizer()
    layer = net.L-1
    W = net.W(layer).astype(float)
    gamma = net.finish[0].astype(float)
    calibration = ("The first light reached the bridge while the city was still quiet. "
                   "Several boats passed under the arches before the clock struck seven. "
                   "Two people waved from the bank and walked back to the station.")
    syntax = ["The car", "The cars", "The train", "The trains",
              "The house", "The houses"]
    facts = ["The capital of France is", "The capital of Japan is"]

    def states(prompts):
        tokens = [tok.encode(p) for p in prompts]
        ids = np.zeros((len(tokens), max(map(len, tokens))), dtype=int)
        for i, row in enumerate(tokens):
            ids[i, :len(row)] = row
        _, cache = net.forward(ids, capture=[layer])
        _, h, y = cache[layer]
        return h.astype(float), y.astype(float), np.asarray(list(map(len, tokens)))

    def readout(a, b):
        i, j = tok.encode(" "+a), tok.encode(" "+b)
        assert len(i) == len(j) == 1
        return net.E[i[0]].astype(float) - net.E[j[0]].astype(float)

    # All calibration tokens enter the uncentered second moment. In the last
    # block no operation after down_proj mixes tokens. Adding H @ delta.T at
    # a readout is equivalent to applying the delta at every position.
    C = states([calibration])[0][0]
    h, y, lengths = states(syntax + facts)
    last = (np.arange(len(lengths)), lengths-1)
    H, keys = np.split(h[last], [len(syntax)])
    X, fact_x = np.split(y[last], [len(syntax)])
    contrast = np.array([1., -1.]*3)[:, None] * readout("is", "are")
    G = vrms(X, contrast, gamma)
    Hpair, Gpair = H.reshape(3, 2, -1), G.reshape(3, 2, -1)
    rng = np.random.default_rng(20261222)
    audit = fsp.audit_perturbation_budget(Hpair, Gpair, C,
        Hpair[:, 0]-Hpair[:, 1], rng.standard_normal((3, net.m)))

    def margin(delta):
        return float(np.sum(rms(X + H @ delta.T, gamma)*contrast, axis=1).mean())

    def direct(w, task, cal):
        return fsp.surgical_edit(w, H_task=task, G_task=Gpair, H_cal=cal,
                                 mode="direct", rank=1, metric_budget=.001)

    edit = direct(W, Hpair, C)
    scale = rng.permutation(np.geomspace(30.**-.5, 30.**.5, net.m))
    gauge = fsp.verify_gauge_invariance(direct, W, Hpair, C, scale=scale,
                                         permutation=np.arange(net.m))
    if not gauge["passed"] or gauge["max_output_error"] >= 1.e-11:
        raise ArithmeticError(gauge)

    # Swap the two capitals in a two-option contrast. A local linear target
    # of +2 nats sets the size of the residual write for each prompt.
    target = np.array([1., -1.])[:, None] * readout("Tokyo", "Paris")
    def scores(dx):
        return np.sum(rms(fact_x + dx, gamma)*target, axis=1)
    before = scores(0.)
    grad = vrms(fact_x, target, gamma)
    dY = grad * ((2. - before) / np.sum(grad**2, axis=1))[:, None]
    batch = fsp.batch_knowledge_edit(W, keys.T, dY.T, C, lam=1.)
    after = scores(keys @ batch.T)

    # F.T @ F = sum_i A_i.T @ A_i / (n d). Keep mu fixed across gauges.
    F = fsp.task_sensitivity_factor(Hpair, Gpair)
    def weighted(w, h, cal):
        return fsp.fsp_protected_compress(w, cal, mode="weighted",
            task_factor=fsp.task_sensitivity_factor(h, Gpair), mu=0.5,
            scale="standardized", target_rank=16)
    compression = fsp.verify_gauge_invariance(weighted, W, Hpair, C,
        scale=scale, permutation=np.arange(net.m))
    if not compression["passed"] or compression["max_output_error"] >= 1.e-11:
        raise ArithmeticError(compression)
    L, R = fsp.fsp_protected_compress(W, C, mode="weighted", task_factor=F,
        mu=0.5, scale="standardized", target_rank=16, return_factors=True)
    print(json.dumps(dict(
        toolkit=fsp.__version__, model="SmolLM2-135M", block=layer+1,
        calibration_tokens=len(C), budget_audit=audit,
        direct_mean_margin=dict(before=margin(np.zeros_like(W)), after=margin(edit)),
        swiglu_30x=gauge, weighted_svd_30x=compression,
        alpha=fsp.standardized_weight(C, task_factor=F),
        batch_new_minus_old=dict(prompts=facts, targets=["Tokyo", "Paris"],
                                 before=before.tolist(), after=after.tolist()),
        weighted_compression=dict(rank=L.shape[1], parameters=L.size+R.size,
             original_parameters=W.size, training_margin=margin(L @ R - W)),
        elapsed_seconds=round(perf_counter()-START, 3)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
