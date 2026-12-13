# Flow matching for rigid motion correction in 3D head-and-neck CBCT

**현재 논문 원고 (2026-09-10):** [main.pdf](docs/arxiv/main.pdf) · [main.docx](docs/arxiv/main.docx) ·
[편집 원본 main.tex](docs/arxiv/main.tex) · [빌드 및 최신 편집 기준](docs/arxiv/README.md).
`main_restructured`를 메인으로 승격했으며, 최신 논문의 학습 경로·평가 규약은
위 문서를 따른다. 아래 초기 개발 기록의 bridge 설명과 구분한다.

The 3D extension of `Flow_matching_motion`. Blind rigid patient-motion correction: recover the
volume *and* the per-view 6-DoF motion from a single motion-corrupted cone-beam scan, with a
flow-matching image prior trained on the **geometry bridge**.

## Five-step rigid endpoint guidance

The CQ500 reconstruction uses five evaluations of the pretrained **image-linear
bridge**, a 16-level Hash-INR for per-view rigid motion, and OS-ADMM for the
volume. Run the evaluated 40-round joint refinement on one simulated test scan
from the project root in the `flow_matching` environment.

```bash
python scripts/run_endpoint_guidance.py --run 4 --seed 1004 --fm-fit hybrid \
  --refinement-fit quadratic --refinement-iters 100 --refinement-rounds 40 \
  --refinement-lr-halflife 12 --out data/endpoint5_fused_p04
```

The run starts from the motion-corrupted all-view FDK. At `t = 0, .2, .4, .6, .8`, the
frozen 500k EMA predicts the static endpoint `E = x_t + (1-t) v(x_t,t)`. The 16-level
Hash-INR fits a per-view rigid trajectory to projections of E. While `t < 0.5` it uses the
50-step Euler configuration on the 2x coarse grid: projection MSE, Adam at 0.003, 200
updates with 24 random views each. On the full grid (`t >= 0.5`), `--fm-fit hybrid`
replaces that fit by four all-view Gauss-Newton fits of 100 Adam updates each; the weights
and Adam state persist across the switch. With those poses fixed, an ordered-subsets ADMM
image update uses every measured view, in 10 subsets over three passes, with TV and
nonnegativity. The FM prediction covers the measured barrel. The most recent physical
reconstruction supplies its exterior. At step `k = 0…4`, the bridge moves `1/(5-k)` of the
way from its current image toward the corrected endpoint.

The same estimator, Adam optimizer and OS-ADMM state then carry over into 40
full-resolution rounds after the fifth FM call. Each round linearizes the measured
projections in the six rigid parameters at all 360 views, Adam updates the same Hash-INR
against that damped quadratic, and OS-ADMM updates the image with the fitted poses. A fit
is kept when it stays in the trust region (2 mm, 0.02 rad per view) and lowers the measured
projection MSE on every fourth view; a rejected fit is repeated on the same linearization
at a quarter of the learning rate. The Adam learning rate starts at 0.003 and halves every
12 rounds after round five.

**Scale gauge.** A cone-beam scan cannot separate object size from a translation that
follows the gantry: shrinking the object about the isocentre by `s` and moving each view's
translation to `C_v + (t_v - C_v)/s` (`C_v` the source position) leaves every projection
unchanged. The Hash-INR trajectory is therefore kept on the slice with zero mean radial
translation ([`zero_radial_gauge`](fm3d/rigid_motion.py)); this fixes one scalar and leaves
each view free to move along its beam axis. Scores are reported after rigid alignment and
after similarity alignment (rigid plus one isotropic scale), which removes this gauge as
rigid alignment removes the global pose. `--no-zero-radial` turns the slice off.

**Fused kernels (2026-12-02).** The 40-round chain took 209 s per scan; it now takes 90 s
with the same statements.

| Step (256³, 360 views, RTX A6000) | Before | After | Change |
|---|---:|---:|---|
| Pose linearization, per round | 2149 ms | 245 ms | one pass of a Gauss-Newton kernel accumulates the 6x6 normal equations per view (was six tangent projections) |
| Acceptance check, per round | up to 3 x 166 ms | 45 ms | every fourth view, same views before and after, latest candidate first |
| OS-ADMM image update, per call | 1007 ms | 706 ms | residual formed inside the forward ray pass; image update and extrapolation in one volume pass |
| Full-grid fit at an FM endpoint | 8920 ms | about 2200 ms | four Gauss-Newton fits instead of 200 stochastic updates |

Gates on one scan: [`gate_pose_gauss_newton.py`](scripts/gate_pose_gauss_newton.py) (fused
against six-tangent linearization, relative difference 1.1e-4) and
[`gate_endpoint_admm_fused.py`](scripts/gate_endpoint_admm_fused.py) (fused against
reference sweep, 1.3e-5). Not adopted, measured on p00 and p03: fewer or more OS-ADMM
passes per round, 50/150/200 Adam updates per round, no learning-rate decay, Gauss-Newton
fits from the zero pose, and `torch.compile` of the prior (1.4 s instead of 2.8 s per call
after 29 s of compilation).

In `result.pt`, `x_t` is the last OS-ADMM volume on the acquisition reconstruction grid,
`theta` is the rigid trajectory used for that update, and
`x_final` is a separate FDK using that trajectory. The five FM trajectories are
in `theta_hist` (mm and axis-angle radians), and any later trajectories are in
`refinement_theta_hist`. `metrics.json` holds, for each volume, the rigid-aligned scores
and the `*_similarity` scores with the fitted `scale_percent`, the zero-centred pose
reprojection error after each step and round, and `rpe_scale_gauge_mm` (estimate and truth
both on the zero-radial slice).
The default checkpoint is `logs/fm3d_linbridge/ckpt_iter500000.pth`.
The `--estimator` option selects `hash16` (default) or the earlier 30-knot `akima` fit.
Use `--image-update cg-tv` to compare endpoint guidance with the legacy 3D CG/TV image
solver, and `--no-prior` for the same chain without the FM prior. The CQ500 runner
generates and scores the scan. The inference function
[`reconstruct_rigid_endpoints`](fm3d/endpoint_guidance.py) takes the projections,
acquisition operator and checkpoint directly.

**Results.** CQ500 test split, simulated 10 mm / 10° peak-to-peak Akima motion, one run
per scan. The setting above was selected on p00 and p03; the other 28 test scans are held
out. PSNR and SSIM are measured inside the measured field of view after rigid alignment
and after similarity alignment. RPE is the zero-centred pose reprojection error in detector
millimetres. The 50-step rows are the archived runs, rescored with the same functions.

| Held-out scans (n = 28) | Time per scan | PSNR rigid (dB) | SSIM rigid | PSNR similarity (dB) | SSIM similarity | RPE (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Endpoint chain: 5 FM steps + 40 joint rounds | 88.5 s | 37.70 | 0.9855 | 38.45 | 0.9868 | 0.215 |
| Default geometry bridge, 50 Euler steps | 451 s | 36.58 | 0.9779 | 37.80 | 0.9805 | 0.278 |
| Paired difference | 5.1x faster | +1.12 | +0.0076 | +0.66 | +0.0063 | -0.063 |
| Scans where the endpoint chain is better | | 22/28 | 27/28 | 22/28 | 27/28 | 20/28 |

All six paired differences have Wilcoxon p ≤ 0.002. The endpoint-chain time is the mean
of the 28 runs (maximum 97.9 s); the 50-step time is the mean of two replays on the same
RTX A6000 (p00 454.5 s, p04 446.9 s, compiled prior). Times cover model and optimizer
setup, the cold FDK and every FM, motion and image update, and exclude simulation and
scoring. Those two replays differ from their archived runs by up to 1.2 dB rigid-aligned
and 0.7 dB similarity-aligned PSNR, the rerun spread of one 50-step run.

On the eight scans of the earlier comparison (p04–p11):

| Method | Time per scan | PSNR rigid (dB) | SSIM rigid | PSNR similarity (dB) | SSIM similarity | RPE (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Endpoint chain (this setting) | 89.5 s | 36.61 | 0.9846 | 38.04 | 0.9874 | 0.293 |
| Same chain without the FM prior (`--no-prior`) | 74.1 s | 35.77 | 0.9811 | 37.06 | 0.9842 | 0.360 |
| Endpoint chain before the fused kernels and the gauge slice | 208.7 s | 35.39 | 0.9802 | | | 0.345 |
| Linear bridge, 5 FM steps only | 47.7 s | 30.44 | 0.9312 | | | 1.222 |
| Linear bridge, 50 Euler steps | | 34.13 | 0.9584 | 35.40 | 0.9633 | 0.527 |
| Default geometry bridge, 50 Euler steps | 451 s | 36.15 | 0.9773 | 37.51 | 0.9800 | 0.320 |

The FM prior improves the chain on seven of these eight scans in every score. On single
scans the rigid-aligned PSNR still depends on the simulated motion's own mean radial
translation, which no blind method can recover (p04: 32.92 dB rigid, 38.25 dB similarity).
All results are simulated; no measured scan has been reconstructed with this chain.
[Per-scan results, scripts and logs](data/endpoint_fused_20261202/README.md) ·
[results before the acceleration](data/endpoint_hash16_long_refinement/joint_eight.json)

<details>
<summary>Earlier refinement and Akima experiments</summary>

On the first four held-out CQ500 scans (patients 283–286, seeds 1000–1003),
five FM steps with the default Hash-INR reached 31.04 dB aligned PSNR and
1.107 mm zero-centred reprojection error in 47.7 s on average. At 400 motion
updates per step the means were 31.49 dB, 0.895 mm and 73.7 s. Five extra
joint refinement rounds (200 motion updates each) reached 33.52 dB, 0.580 mm
and 99.3 s. Times are per scan on one RTX A6000 and exclude scan simulation
and scoring. [Matched per-patient results, including the fixed-pose control](data/endpoint_hash16_refinement/paired_first4.csv)

The earlier `--estimator akima` pilot used two held-out CQ500 scans with simulated
10 mm / 10° peak-to-peak motion. PSNR and
SSIM use the rigidly aligned reconstruction inside the measured barrel. RPE is the
zero-centred pose reprojection error in detector mm. Times cover reconstruction on one
RTX A6000 and exclude simulation and evaluation.

| Patient (seed) | PSNR, cold → guided | SSIM, cold → guided | RPE, cold → guided | Time |
|---|---:|---:|---:|---:|
| [283 (1000)](data/endpoint_guidance_pilot/p00_endpoint5_osadmm/metrics.json) | 23.44 → 32.39 dB | .550 → .949 | 6.43 → 1.28 mm | 47.3 s |
| [284 (1001)](data/endpoint_guidance_pilot/p01_endpoint5_osadmm/metrics.json) | 22.78 → 33.76 dB | .553 → .965 | 6.61 → .84 mm | 47.9 s |

On patient 283, the five-step Euler control using the same Akima fit and OS-ADMM image
solver reached 30.89 dB, SSIM .931 and RPE 1.40 mm. [Control metrics](data/endpoint_guidance_pilot/p00_euler5_osadmm/metrics.json)

</details>

## Where this comes from

Three of the lab's projects already hold the pieces, and they turn out to share one algebra:
motion is a right-multiplied object transform on the projection matrix.

| project | what it contributes |
|---|---|
| **Flowmatching-4DCT** | the 3D cone-beam substrate: differentiable ray-march projector (+ Triton kernel), FDK with half-fan / Wang / Ohnesorge, the barrel `measured_region_mask`, 3D UNet, patch-blended prior, 3D TV. Its "4DCT" name is about the *data*; the operator is cone-beam CBCT throughout. |
| **Flow_matching_motion** (2D) | the method: geometry-bridge training, the PnP-TV predictor-corrector posterior loop, band-limited motion estimators, gauge-aware evaluation. |
| **AI_GEOCAL / DTNGC** | how a rigid motion enters a cone-beam `P`: `E = E0 @ T_obj`, `P = K @ E`, pivot at the volume centre; and the projection-domain LNCC objective. |

`fm3d/{geometry_3d,projector_3d,triton_raymarch,tv,unet_3d,unet,prior_patch}.py` are taken from
Flowmatching-4DCT. `fm3d/filters.py` is its ramp filter + FDK scale constant, split out so this
repo carries no 2D fan-beam geometry. Everything else is new.

## The motion model

`theta: (V, 6) = [tx, ty, tz mm | wx, wy, wz rad]`, rotation as an **axis-angle vector**, and the
per-view transform is right-multiplied into the nominal geometry:

```python
P_moved = P_nom @ T(theta)          # (V,3,4) @ (V,4,4)      fm3d/rigid_motion.py
y       = A(x_true; P_moved)        # simulate
x_corr  = FDK(y;     P_moved)       # correct
```

The volume is never warped: a motion update is a `(V,4,4)` matmul, and `d(sinogram)/d(theta)`
flows analytically through the projector's recovery of the rays from `P`.

**Axis-angle, not Euler** — and that is forced, not stylistic. The geometry bridge trains on
partially-corrected geometries `x_t = FDK(y, P_nom @ T(t*theta))`, so `t*theta` must trace the
shortest path from "uncorrected" to "corrected". `exp(t*skew(w))` is the SO(3) geodesic; scaling
Euler angles is not. (AI_Geocal uses `Rz@Ry@Rx` in degrees, which is fine there — it never
interpolates.) Getting this wrong would not crash; it would quietly curve the bridge so the
training velocity no longer points where the inference ODE travels.

## Status

**Milestone 1 (geometry + projector + gates) — done, all gates pass.**

```
python scripts/gate_geometry.py       # ~4 s on one A6000, no dataset, no checkpoint
```

| gate | what it pins down |
|---|---|
| G1 | so(3): `exp`/`log` roundtrip, orthonormality, a finite gradient at `w=0` (the estimator starts there), and `exp((a+b)w) = exp(aw)exp(bw)` — the bridge's licence to interpolate `s*theta` |
| G2 | `theta = 0` leaves `P_nom` bit-for-bit unchanged |
| G3 | `P @ T` projects the object *moved by* `T`, checked against exact array ops (integer-voxel roll; 90-deg rotate by transpose+flip). A sign error here does not crash — it mirrors the reconstruction |
| G4a | autograd `d(loss)/d(theta)` vs central differences, on a smoothed phantom |
| G4b | the descent direction stops moving when the ray sampling is refined |
| G5 | static FDK 30.98 dB → motion 20.76 dB → corrected with the true `theta` 30.51 dB |
| G6 | the bridge path is monotone: 20.76 / 22.13 / 23.90 / 26.79 / 30.51 dB at `t = 0 … 1` |

Montages land in `data/gates/`. **Read them.** G5/G6 clear a numeric threshold, but the failure
that matters — a mirrored or sheared reconstruction that still scores well — is only visible by
eye.

### Two things milestone 1 turned up

**The Triton projector had no adjoint w.r.t. `P`** — *fixed, see below.* `_RayMarch.backward`
returned `gvol, None, None, …`: the exact adjoint in the *volume*, dropping the gradient in the
ray constants, which is exactly where `Pmat` enters. 4DCT never noticed, because it put motion in
a DVF that warps the volume and kept `P` fixed. Here `d(loss)/dP` *is* the motion estimator.

It failed silently — autograd reads a `None` as a zero, so a graph that also differentiates the
volume returns a healthy volume gradient beside a silently-zero `d(loss)/d(theta)`, and the
estimator never moves, converged-looking and with nothing in the log.

**Finite differences on a sharp phantom are a bad gradient test.** Trilinear interpolation makes
the projection only C0 in the sample coordinates, so on sharp edges the analytic gradient (exact,
for the *discretized* operator) and a finite difference (which secants across the kinks, i.e.
approximates the *continuous* operator) legitimately disagree — 15% on one component, and it does
not converge as you shrink the step. Smooth the phantom and they agree to 0.2%. The descent
direction itself is fine: refining `n_samples` 384 → 768 moves it by 0.1% (translation) and 0.6%
(rotation). What is unstable is any single *small* component, which is only a warning about how
to test, not about the code.

**Milestone 2 (everything else) — implemented; smoke test passes on real data.**

```
python scripts/smoke_slab.py                          # ~5 min, no checkpoint needed
python scripts/train_fm3d.py --iters 20000 --amp      # ~4 h on one A6000
python scripts/run_posterior3d.py --ckpt logs/fm3d_a/ckpt_last.pth
```

| module | what it is |
|---|---|
| `fm3d/dataset_slab.py` | virtual slab volumes from the AAPM slice archive (see below) |
| `fm3d/motion_estimation.py` | the three estimators behind one contract, and the projection-domain data terms (`l2si`, **`lncc`**, `ncc`, `ramp`, `l1`) |
| `fm3d/motion_net.py` | `MotionNet6DoF` — AI_Geocal's architecture at the 2D project's **band-limited** hash settings |
| `fm3d/reg_metric.py` | rigid-align-then-score. The headline metric; see the SE(3) gauge below |
| `fm3d/prior_patch.py` | patch-wise prior evaluation, Hann blending, and the global-context channels (milestone 4) |
| `scripts/train_fm3d.py` | geometry-bridge training, 64³ patches, rolling bridge cache |
| `scripts/run_posterior3d.py` | PnP-TV predictor-corrector |

### The data, for now

The real head-and-neck CBCT is not here yet, so the 2D project's AAPM archive (1626 loose
512×512 HU slices) is stacked back into volumes. Adjacent slices in it *are* adjacent anatomy —
but two things had to be measured before that was true:

- **The archive interleaves slices from other levels.** img1367 is near the vertex, img1368 is
  the skull base, img1369 is back at the vertex. Stacking by index puts a skull-base slice inside
  the brain and the coronal reslice comes out streaked. 123 of 1626 are found by the property
  that *deleting* them reconnects their neighbours, and dropped. Without this step no threshold
  works at all: a low one shatters the archive into 5-slice fragments, a high one admits the
  interlopers.
- **What remains is many patients concatenated.** Splitting on consecutive-slice RMS leaves
  **10 runs of ~100 slices** (262 slabs), which reslice cleanly in coronal and sagittal.

The head measures 358 px across, so the pixel size is **~0.5 mm** — not the 1.0 mm the 2D project
assumed, which would make the head 358 mm wide and unable to fit any real CBCT's 26 cm FOV. We
2×-downsample to an isotropic 1 mm grid, **256×256×64**. `dz = 1.0 mm` is an **assumption** (the
archive carries no slice thickness); it changes only how much cone angle a slab subtends.

### Smoke results (oracle: the estimator is handed the true image)

| | aligned PSNR | aligned SSIM |
|---|---|---|
| static FDK (no motion) | 32.59 | 0.713 |
| uncorrected | 22.84 | 0.556 |
| true `theta` | 32.74 | 0.645 |
| **FDK(`theta_hat`), best estimator** | **31.74** | **0.639** |

The estimator reaches **0.56° / 0.91 mm** (gauge-free) and its reconstruction is visually
indistinguishable from the true-`theta` one. That is the ceiling the blind loop is chasing.

**LNCC edges out `l2si`** — 0.91 vs 1.00 mm at 150 iters, and 1.90 vs 3.71 mm at 60, so it also
converges faster. Which is the answer AI_Geocal already had.

`direct` scores terribly in that table and **the comparison is confounded**: stochastic view
subsampling (24 of 360 views per iteration) starves free per-view parameters, which are updated
~1/15 as often as shared ones. It says `direct` is starved, not that it is hopeless.

**Milestone 3 (the Triton adjoint w.r.t. `P`) — done.**

```
python scripts/gate_triton_adjoint.py          # ~1 min
```

`_bwd_kernel` now carries the gradient in the ray constants as well as in the volume. It comes
from the trilinear interpolant's spatial derivative, which the corner weights hand over for free:

```
f      = sum_corners  v * wx * wy * wz            wx = fx (cx=1) or 1-fx (cx=0)
df/dpx = sum_corners  v * (+1 if cx else -1) * wy * wz
```

and with `p_k = A + B*(k+1/2)`:  `d out/d step = sum_k f`,  `d out/d A = step * sum_k df/dp`,
`d out/d B = step * sum_k df/dp * (k+1/2)`. Out-of-bounds corners contribute `v = 0` to both sums,
so `padding_mode='zeros'` is reproduced in the gradient exactly as in the value. `NEED_VOL` /
`NEED_RAY` are compile-time flags — the ray half has to *load* the eight corner values (the volume
half only scatters into them), and the training path, which differentiates the volume with `P`
fixed, must not pay for it.

Gated against `grid_sample`, which autograd differentiates correctly by construction:

| | grid_sample | Triton |
|---|---|---|
| `d(loss)/d(theta)` | reference | **cos = 1.000000**, rel 7e-6 (trans) / 7e-5 (rot) |
| `d(loss)/d(volume)` | reference | cos = 1.000000, rel 2e-5 |
| fwd+bwd through theta | 177 ms, **10.02 GiB** | **58 ms**, **0.62 GiB** |

End-to-end motion estimation: **58 s → 13 s (4.3×)**, and the same-seed accuracy is unchanged
(0.57° / 0.99 mm vs 0.57° / 0.96 mm).

**The 16× memory saving is the bigger prize, and not for the reason you would guess.** Spending it
on more views per iteration buys almost nothing — 360 views × 150 iters costs 15× the time of
24 × 150 and improves rotation from 0.58° to 0.52°, while 24 views × 450 iters is *better*
(0.48°) at a fifth of that cost. Stochastic view subsampling is simply very efficient; iterate
more, don't look at more views. The headroom is what will let the real CBCT run at full size
(512³ volume, 1024×768 panel), which `grid_sample` cannot fit at all.

**Milestone 4 (global context for the patch prior) — implemented, gated.**

```
python scripts/gate_context_unet.py            # ~20 s, CPU, no data, no checkpoint
```

The patch prior had a hole in it. A 64³ patch of a head does not know whether it is orbit or
posterior fossa, nor what the rest of the slab looks like — so it can only learn *local*
structure, and Hann blending hides the seams without fixing that.
[*Local Patches Meet Global Context*](https://arxiv.org/abs/2512.18161) (arXiv:2512.18161) is the
follow-up to the very DiffusionBlend++ that `prior_patch.py` was built on, and it measures the
hole: removing the global-context channel takes FID from **40.8 to 112.1**. Their CT numbers,
LIDC 256³ 8-view: DiffusionBlend 30.43 dB → **33.06 dB**, and **2.75× faster**.

The fix is pure input conditioning — **no architecture change**, only `in_conv` grows:

| ch | content |
|---|---|
| 0 | the patch of `x_t` (what we had) |
| 1 | **the whole `x_t`, resampled onto the patch grid** — the global context |
| 2–4 | the patch voxels' **absolute** (z, y, x) in the volume, normalized to (−1, 1) |

The velocity output stays single-channel and predicts channel 0, so the FM parameterization,
the bridge and the loss are all untouched. `--context none` restores the old prior exactly.
The context channel is rebuilt from the *evolving* `x_t` at every ODE step, which is what makes
inference see the same channel training did. Ported from Flowmatching-4DCT, which had already
implemented and gated it.

`--patch_offsets K` additionally blends `K−1` randomly *shifted* tile grids per step — the FM
analogue of the paper's recurrent noising (K=2 was optimal there). Default 1.

Every failure mode here is bookkeeping — a mis-sliced channel, a coordinate map built from the
*tile* index instead of the *volume* index, a jittered grid that stops covering the border — so
the gate is exact-by-construction rather than statistical. The sharp one is [4]: a probe net that
returns its own coordinate channel must reproduce the analytic coordinate map through the blend,
which can only happen if overlapping tiles agree exactly wherever they overlap.

**Milestone 5 (CQ500 + the field's standard geometry) — implemented and gated; the data itself is not downloaded yet.**

```
python scripts/gate_cq500.py           # ~1 min, no data, no checkpoint
```

The head-motion-compensation literature has standardized on **CQ500** (Qure.ai / CARING: 491
non-contrast head CT scans, DICOM, CC BY-NC-SA 4.0) and on one simulation geometry. CQ500 is
diagnostic *MDCT*, not CBCT: everyone takes its volumes as the clean ground truth and
forward-projects them into a cone beam, which is exactly what we were already doing with AAPM
slabs. `fm3d/dataset_cq500.py` retires three of `dataset_slab.py`'s debts at once — `dz` stops
being a guess (DICOM carries the spacing), the interloper-slice and patient-boundary heuristics
are gone, and we get whole heads instead of 64-slice slabs.

`ConeBeam3DConfig.thies()` — **SID 785 / SDD 1200 / 500×700 panel @ 0.64 mm / 360 views**, shared
by [Thies et al.](https://arxiv.org/abs/2401.09283) (IEEE TMI 2025, and two companions) and
[JRM-ADM](https://arxiv.org/abs/2504.14033). Derived: FOV 288.1 mm, axial coverage 209.3 mm,
M = 1.529. `ConeBeam3DConfig.jrm_adm()` is the same scanner at 0.5 mm pitch and 120 views.

**Which axis of "500 × 700" is lateral is never stated in any of those papers**, and it is not a
detail: `nu = 700` gives a 288 mm FOV that contains a head, `nu = 500` gives 207 mm and truncates
one at every view. Gate [1] pins it. Note also that Thies' own 256³ @ 1 mm evaluation box is
*taller* than the 209 mm the panel sees — 47 mm of it is never measured, which is physical, and
why `measured_region_mask` stays in every metric.

Selection follows Thies Sec. III: thin-slice filter → slice-count outlier cut → **sequential,
patient-level** 150 / 50 / rest split, no RNG. Their two unstated thresholds ("considerably fewer
or more slices"; which of a patient's several thin series to take) are ours and are marked as such
in the module docstring.

The gate does not wait for the download: it **synthesizes a CQ500-shaped DICOM tree** (real DICOM
through SimpleITK, with thick series and slice-count outliers deliberately planted) and runs the
actual indexing, selection, split and projector code over it. It caught a real bug on its first
run — in itself, not the library: its head phantom was larger than the volume it was written into,
so the "head" was pure brain with no skull and no implant, and the HU-clipping check passed on
nothing.

## Next

- Train the prior, then run the blind posterior loop and see how far under the ~31.5 dB oracle
  ceiling it lands. (Deferred: the user is supplying the real data.)
- **`basis` recovers rotation badly** — 10–12° RMSE on both backends at the same seed, against
  0.57° for `net`. An earlier 5.94° was an unseeded lucky run. Probably `n_ctrl=20` is too coarse
  for the `mixed` profile (which contains a step and a jerk), or the lr is wrong for a basis whose
  columns are not unit-norm. Worth one afternoon.
- Swap in the real head-and-neck CBCT when it arrives: `dataset_slab.py` is the only file that
  should need to change, plus a `ConeBeam3DConfig` preset for the real scanner geometry.

## Environment

`conda activate flow_matching` (torch 2.8.0+cu128, triton 3.4.0). 2x RTX A6000.
