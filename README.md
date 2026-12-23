# FSP Toolkit 2.2.0

Measure how a language model's feed-forward projection responds to a perturbation, construct low-rank edits, and test how those edits behave under channel rescaling. The core routines use NumPy and SciPy. A separate adapter collects activations and gradients from supported Hugging Face models.

**Sihua Fu** · Shandong Xiehe University · [Source and examples](https://github.com/fusihua/fsp-toolkit) · [Report an issue](https://github.com/fusihua/fsp-toolkit/issues) · [Citation](https://github.com/fusihua/fsp-toolkit/blob/main/CITATION.cff)

## Install from source

Use Python 3.11 or newer in a fresh virtual environment. Clone the repository and enter its root directory.

~~~sh
git clone https://github.com/fusihua/fsp-toolkit.git
cd fsp-toolkit
~~~

For core routines, install the local checkout with NumPy and SciPy.

~~~sh
python -m pip install .
~~~

To use the Hugging Face adapter, install the checkout with its optional PyTorch and Transformers dependencies.

~~~sh
python -m pip install ".[hf]"
~~~

## A rank-one edit without a checkpoint

This example creates synthetic paired activations, signed gradients and independent calibration rows. It checks that an edit transforms consistently under a channel permutation and positive rescaling. The test concerns numerical equivariance only. Measuring usefulness requires held-out data.

~~~python
import numpy as np
import fsp_toolkit as fsp

rng = np.random.default_rng(120)
W = rng.normal(size=(8, 16))
H = rng.normal(size=(12, 2, 16))
G = rng.normal(size=(12, 2, 8))
X = rng.normal(size=(64, 16))

def edit(w, h, x):
    return fsp.surgical_edit(w, H_task=h, G_task=G, H_cal=x,
                             rank=1, metric_budget=0.01)

delta = edit(W, H, X)
report = fsp.verify_gauge_invariance(edit, W, H, X, span=30)
assert delta.shape == W.shape and report["passed"]
print(report)
~~~

## Practitioner Decision Guide

| Goal | Start with | Measure | Watch for |
|---|---|---|---|
| Audit a perturbation | audit_perturbation_budget | Paired RMS at two normalizations | A single prompt can hide cancellation |
| Find sensitive axes | fit_safe_fsp, rank 1 | Residuals and held-out response at measured KL | Inspect channels with weak support |
| Steer a behavior | surgical_edit, direct, rank 1 or 4 | Signed shifts, flips, collateral loss | Calibrate each sign separately |
| Write several facts | batch_knowledge_edit, lam 1 | Canonical, conditional transfer and neighbors | A fitted key may fail on another phrasing |
| Reduce projection rank | weighted, standardized, compare mu 0 and 0.05 | Blind PPL, margin and accuracy at equal rank | Refit moments after changing inputs |
| Test channel transport | verify_gauge_invariance, span 30 | Angle, relative error, output difference | Keep target and randomness fixed |

## Offline installation and tests

With NumPy and SciPy already installed, run these commands from the repository root to install the core package and test the source checkout offline.

~~~sh
python -m pip install --no-index --no-deps .
python -m unittest discover -s tests -v
~~~

To build a wheel for another environment, run the first command below from the repository root. The second command installs the resulting wheel in an environment that already has the core dependencies.

~~~sh
python -m pip wheel --no-index --no-deps . -w dist
python -m pip install --no-index --no-deps dist/fsp_toolkit-2.2.0-py3-none-any.whl
~~~

The [SmolLM2 example](https://github.com/fusihua/fsp-toolkit/blob/main/examples/quickstart_smollm2.py) uses the source checkout or source distribution and a local SmolLM2-135M checkpoint. Place config.json, tokenizer.json and model.safetensors under ../models/smollm2-135m or set MODEL_ROOT to the parent of the smollm2-135m directory. Run `python examples/quickstart_smollm2.py` from the checkout. Set FSP_INSTALLED=1 to exercise the installed version. The example measures a perturbation budget, steers a grammatical margin, checks 30-fold scaling, swaps two city preferences and returns factors for a compressed projection. Results on the training prompts demonstrate API use only.

The MIT license covers the software. Model weights, corpora and dependencies retain their own terms. No weights or datasets are shipped.

## Arrays and conventions

| Name | Shape | Meaning |
|---|---|---|
| `W` | `(d,m)` | FFN output projection, output by input. Bias stays unchanged. |
| `H` | `(n,2,m)` | Activations entering the projection in adjacent task pairs. |
| `G` | `(n,2,d)` | Derivatives of each member's signed score with respect to the projection output. |
| `X` | `(L,m)` | All valid calibration activations, excluding padding. |
| `C` | `(m,m)` | Uncentered moment `X.T @ X / L`. |
| `H_edit` | `(m,K)` | Batch edit keys stored in columns. |
| `dY_target` | `(d,K)` | Desired residual increments, one per edit key. |

Flattening the first two axes of both `H` and `G` is permitted if pairs stay adjacent. Sign each gradient toward its intended target before passing it in. The implementation averages the two signed outer products within each pair. It does not negate the second derivative again. To supply `C` in place of `X` use `covariance=True` for fitting, editing, compression and diagnostics. The low-level `direct_factors` expects `C` by default. Ensure all supplied moments are positive semidefinite. The budget audit requires raw rows.

## Six operations

The example assumes that `W,H,G,X,H_edit,dY_target` follow the above conventions, `structured` and `isotropic` contain candidate directions in rows, and the dimensions support the requested ranks.

```python
import fsp_toolkit as fsp
audit = fsp.audit_perturbation_budget(H, G, X, structured, isotropic)
p = fsp.fit_safe_fsp(H, G, X, rank=8)
def direct(w, h, x):
    return fsp.surgical_edit(w, H_task=h, G_task=G, H_cal=x, rank=4, metric_budget=.01)
delta = direct(W, H, X)
check = fsp.verify_gauge_invariance(direct, W, H, X, span=30.)
batch = fsp.batch_knowledge_edit(W, H_edit, dY_target, X, lam=1.)
F = fsp.task_sensitivity_factor(H, G)
left, right = fsp.fsp_protected_compress(W, X, mode="weighted", task_factor=F,
    mu=.5, target_rank=min(64, *W.shape), return_factors=True)
```

Use `W + delta` or `W + batch` for an edit. Use `left @ right` for a reconstruction. Keep the two factors separate for storage or inference savings. Apply the right factor first and attach the original bias only to the left projection.

### Budget audit and support-safe pencil

`audit_perturbation_budget` first normalizes each candidate direction to unit Euclidean length. The matched comparison additionally divides by each direction's calibration RMS. Each budget returns factors `cal`, `transfer`, `single` and `cancel` whose product `linear` is a linearized RMS response ratio under isotropic writes. `cost_ratio` is the squared ratio of those two responses. A reversal means the first response exceeds one and the matched response falls below one. Undefined comparisons raise exceptions.

Let `A_i = G[i].T @ H[i] / 2`, `Abar = mean_i A_i`, `S = mean_i (A_i.T @ A_i) / d` and `T` be the task activation second moment. The metric on supported coordinates is

```text
B = (1-gamma) C + gamma diag(C) + beta diag(T)
```

Here `diag` retains only diagonal entries. The defaults are `gamma=.15`, `beta=.05` and `tau_min=.001`. The active set requires positive total channel energy and `C[j,j]/(C[j,j]+T[j,j]) >= tau_min`. Positive channel rescaling carries this ratio unchanged. A permutation reorders it. Fitting and both edit modes pad inactive coordinates with zeros.

`fit_safe_fsp` solves `S u = value B u`. Its `Pencil` contains metric-orthonormal columns `U`, output directions `V`, descending `values`, `support`, `active`, `native_residual`, `scaled_residual`, `orthogonality_error`, `condition_bound`, the effective fit, solver and retry diagnostics. The solver uses Cholesky reduction or a sample-space Woodbury solve for short calibration data. Weak modes trigger an SVD check. The default residual tolerance is `1e-8`. The retry policy may increase the effective task diagonal coefficient up to .25. Inspect `attempts` and `beta`.

To choose the regularization within the training pool, call `fit_safe_fsp(H_in, G_in, X, gamma="auto", beta="auto", validation=validate)`. The callback returns task RMS and positive validation KL for each fitted pencil. The score is RMS divided by the square root of KL. `GRID` combines four calibration shrinkages and three task coefficients. Keep the fitting, tuning and final test splits independent.

### Signed rank-constrained editing

`surgical_edit` defaults to `mode="direct"`. Let `Z` denote the rank-`r` truncation of `Abar B^(-1/2)`. For a nonzero signed gradient, using `metric_budget=eps` yields the optimizer

```text
delta = eps Z B^(-1/2) / ||Z||_F
```

It maximizes the signed mean first variation subject to a rank cap and `tr(delta B delta.T) <= eps**2`. The optimizer can be nonunique if singular values tie across the cutoff. The low-level `U,V = direct_factors(H,G,C,rank=r)` produces the unnormalized direction `V @ U.T`, with `U.T @ B @ U = I`. Thus `||V||_F` gives its metric norm. Cholesky whitening and QR reduction avoid constructing a dense inverse. Short raw calibration data use a thin SVD for the inverse-root action.

To use the paired pencil instead, call `surgical_edit(W, p, mode="pencil", rank=4, dose=.01)`. Calls supplying only a positional pencil retain the 2.0 behavior with a deprecation warning. Either mode accepts `direction="suppress"` to reverse the signed direction. A positive training derivative does not guarantee an improvement in held-out behavior.

Choose exactly one scaling rule. `dose` directly multiplies the unnormalized direction. `metric_budget` enforces the linearized norm constraint in direct mode. `kl_fn(delta)` with `kl_budget` matches a measured deterministic full-sequence cost. `match_kl` uses geometric bracketing and Brent's method, then checks a relative error below `1e-7` by default. A root need not be globally unique. Finite calibration cost cannot guarantee independent test retention.

### Batch editing

`batch_knowledge_edit` uses the key columns to estimate the task diagonal and selects supported coordinates as above. It solves

```text
minimize ||delta H_edit - dY_target||_F^2 + lam tr(delta B delta.T)
```

The positive penalty and supported metric make this solution unique, including with repeated keys. A dual solve works in the space of `K` keys. Use `return_factors=True` for two matrices of shapes `(d,K)` and `(K,m)`. The targets are residual changes supplied by the caller. Evaluation of token-level efficacy, paraphrases, neighboring facts and unrelated text remains essential.

### Compression

`mode="weighted"` solves least squares under `M = C + alpha S`. By default `scale="standardized"` uses `alpha = standardized_weight(X, task_factor=F, mu=mu)`. On each active channel divide the calibration energy c and task energy t by c+t, sum each set of shares, then multiply mu by the ratio of the two sums. Zero task energy gives zero. Explicitly set `scale="raw", mu=1.` for the former default or supply the earlier coefficient. A fixed raw coefficient is equivariant too. Recomputing it from the unstandardized trace ratio breaks this property. Supply `S=S` or `task_factor=F`, with `F.T @ F = S`. Using `mu=0` recovers activation weighting. The top `K` eigenvectors `P` of `W M W.T` give factors `P` and `P.T @ W`. This choice also handles semidefinite moments, where the loss leaves a nullspace unconstrained. For reused calibration data `base_gram=W @ C @ W.T` can be cached. Always invalidate this cache if either input changes. Fix `mu` across a gauge comparison. Recomputing a ratio of traces after scaling can change the objective.

`mode="exact_protect"` is the default for compatibility. Call `fsp_protected_compress(W, X, p, target_rank=64, protect_rank=4)` to preserve the action on `C @ p.U[:,:4]`. This requires full calibration support in the protected subspace. The other 60 directions approximate the residual. Both modes use `K(d+m)` parameters and multiply-accumulates per input when stored as factors. Dense reconstruction alone saves no computation. Exact subspace action does not ensure exact task retention.

### Gauge checks

`verify_gauge_invariance(editor, W, H, X)` calls a deterministic editor twice. It permutes and rescales the last axis of `H` and the calibration channels and applies the reciprocal scaling to `W`. It pulls the resulting delta back before measuring the angle in degrees, relative Frobenius error, maximum entrywise discrepancy and maximum output discrepancy on `H`. Passing requires angle and relative error at most `atol`. The half-angle formula remains accurate near zero. Two zero updates pass trivially. An isolated zero has an undefined angle and fails.

Supply `permutation=np.arange(m)` to test only scaling or `span=1.` for permutation alone. For batch editing use `H_edit.T` as the diagnostic input, transposing it back in the callback. Hold all targets, coefficients and random seeds fixed. This numerical check of an editor assumes exactly transported activations. Whole-model equivalence requires appropriate transformations of the upstream projection and real forward comparisons. A tie across a selected spectral cutoff can change the particular optimizer returned.

## Optional ten-line Hugging Face example

The adapter handles standard dense GPT-NeoX, GPT-2, Llama, Qwen2, Qwen3, Mistral, Gemma, Gemma2, Phi3, OLMo2 and InternLM2 projections under the listed model.layers[i].mlp.down_proj layout. It converts GPT-2's transposed weight layout. The offline tests use mock modules for routing and cleanup. The example below uses a separate PyTorch installation and a local checkpoint.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from fsp_toolkit import surgical_edit, hf_adapter as hf
name = "../models/smollm2-135m"
tok = AutoTokenizer.from_pretrained(name, local_files_only=True, pad_token="<|endoftext|>")
model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True).eval()
batch = lambda rows: tok(rows, padding=True, return_tensors="pt")
(a,), (b,) = [tok.encode(t, add_special_tokens=False) for t in (" is", " are")]
H,G = hf.paired_readouts(model, batch(["The car","The cars","The cat","The cats"]), [a,b,a,b], [b,a,b,a])
X = hf.calibration_activations(model, [batch(["The sky cleared. Birds gathered on the rail as a ferry drew near."])])
patch = surgical_edit(hf.weight(model), H_task=H, G_task=G, H_cal=X, rank=1, metric_budget=.001)
```

Verify that each full completion appends the intended token. Keep inputs, model and masks on one device. Pass the same layer index to every adapter call. The default is the final block. For intermediate layers, `paired_readouts` by default returns derivatives at scored positions only. Use `all_tokens=True` and aggregate valid-token outer products by sequence when global prefix pathways are required.

For a measured budget pass `kl_fn=lambda delta: hf.full_sequence_kl(model, validation, delta)` using a reusable list of batches. The callback averages forward KL over the full vocabulary at valid within-passage next-token positions. `hf.temporary_delta` changes the physical weight and restores it after use, including on exceptions. Use a dedicated evaluation model without concurrent calls. Mixed precision can yield discontinuous measured costs.


## Adapter handoff

`hf.last_token_keys(model, batches, layer=-1)` returns one column per valid prompt in input order. Supply these columns to the batch editor at the same layer. `state, costs = hf.factorized_linear_weights(left, right)` produces NumPy weights named 0.weight and 1.weight. For torch.nn.Sequential use Linear(m,K,bias=False) followed by Linear(K,d,bias=has_bias). Convert both weights with torch.as_tensor, match the destination device and dtype, and copy an existing bias to 1.bias before loading. Use transposed=True only for two Conv1D-style destinations. Confirm a real checkpoint exposes the expected modules before editing. Custom implementations with different names require their own routing.
