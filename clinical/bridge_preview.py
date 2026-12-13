"""Render an actually computed clinical synthetic-motion bridge after its gate passes.

This is an operator diagnostic, not network training or clinical motion correction.
The explicit --value-only-diagnostic mode accepts a report whose value checks
passed but gradient validation is still blocked; it cannot authorize training.
Only central saved-frame slices are stored; the computations use the full gated
reconstruction support and the full measured detector acquisition. No stored crop
or pre-MAR baseline is used as a clean target.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np


TIMES = (0.0, 0.25, 0.5, 0.75, 1.0)
PLANES = ("axial", "coronal", "sagittal")


def require_value_diagnostic(report_path, case_id, fingerprint):
    """Authorize value visualization only, without changing the production gate."""
    from .data import GATE_SCHEMA, GateError, file_sha256, operator_source_hashes, read_json

    report_path = Path(report_path).resolve()
    report = read_json(report_path)
    if report.get("schema") != GATE_SCHEMA or report.get("status") not in {"passed", "blocked"}:
        raise GateError("Value preview requires a completed clinical reconstruction gate report")
    if report.get("case_id") != case_id or report.get("data_fingerprint") != fingerprint:
        raise GateError("Value preview gate case/data fingerprint does not match the current input")
    checks = report.get("checks", {})
    required = ("payload_integrity", "coordinate_convention", "native_reference_agreement",
                "full_volume_support", "projection_consistency", "leap_cuda_backend",
                "full_acquisition", "full_scan_supported", "operator_sources_stable")
    missing = [name for name in required if checks.get(name) is not True]
    if missing:
        raise GateError("Value preview checks have not passed: " + ", ".join(missing))
    if report.get("operator_source_hashes") != operator_source_hashes():
        raise GateError("Operator implementation changed since the value checks; rerun the gate")
    report["_report_path"] = str(report_path)
    report["_report_sha256"] = file_sha256(report_path)
    return report


def slice_layout(shape_zyx, spacing_xyz_mm, metadata):
    """Use saved-coordinate mm, retaining an axial slice inside the provided crop."""
    d, h, w = map(int, shape_zyx)
    dx, dy, dz = map(float, spacing_xyz_mm)
    native_d = int(metadata["crop"]["source_shape_zyx"][0])
    native_dz = float(metadata["spacing_xyz_mm"][2])
    crop_start = int(metadata["crop"]["source_saved_z_start"])
    crop_stop = int(metadata["crop"]["source_saved_z_stop_exclusive"])
    z = d // 2
    native_z = (((z + .5) - d / 2) * dz) / native_dz + (native_d - 1) / 2
    if not crop_start <= native_z < crop_stop:
        target_native = (crop_start + crop_stop - 1) / 2
        target_mm = (target_native - (native_d - 1) / 2) * native_dz
        z = int(np.clip(round(target_mm / dz + (d - 1) / 2), 0, d - 1))
        native_z = (((z + .5) - d / 2) * dz) / native_dz + (native_d - 1) / 2
    if not crop_start <= native_z < crop_stop:
        raise ValueError("No requested axial preview plane lies inside the stored reference crop")
    y, x = h // 2, w // 2
    return {
        "indices_zyx": [z, y, x], "shape_zyx": [d, h, w],
        "spacing_xyz_mm": [dx, dy, dz], "axial_original_saved_z_index": native_z,
        "saved_frame_plane_position_mm": {"axial_z": (z + .5 - d / 2) * dz,
                                           "coronal_y": (y + .5 - h / 2) * dy,
                                           "sagittal_x": (x + .5 - w / 2) * dx},
        "extent_mm": {"axial": [-w*dx/2, w*dx/2, -h*dy/2, h*dy/2],
                      "coronal": [-w*dx/2, w*dx/2, -d*dz/2, d*dz/2],
                      "sagittal": [-h*dy/2, h*dy/2, -d*dz/2, d*dz/2]},
        "axis_labels": {"axial": ["saved x [mm]", "saved y [mm]"],
                        "coronal": ["saved x [mm]", "saved z [mm]"],
                        "sagittal": ["saved y [mm]", "saved z [mm]"]},
        "orientation": "Saved-array axes, origin=lower; not asserted to be patient LPS/RAS",
        "coverage": "Axial plane lies in stored crop; coronal/sagittal planes show full computational support",
    }


def extract_slices(volume, layout):
    z, y, x = layout["indices_zyx"]
    return {"axial": volume[z].detach().cpu().numpy().copy(),
            "coronal": volume[:, y].detach().cpu().numpy().copy(),
            "sagittal": volume[:, :, x].detach().cpu().numpy().copy()}


def _plotting():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "clinical_preview_matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def render_slices(output, case_id, slices, layout, theta, *, velocity=None, mu_max=.08,
                  gradient_validated=True):
    """Render only the actually computed arrays, using a common physical µ window."""
    plt = _plotting()
    validation_note = ("재구성·미분 게이트 통과 후 생성한 진단 영상" if gradient_validated else
                       "재구성·투영 값 검사 통과 · 미분 검증 미통과 · 값 경로만 시각화")
    plane_names = {"axial": "축상면", "coronal": "관상면", "sagittal": "시상면"}
    figsize = (19, 11)
    figure, axes = plt.subplots(3, len(TIMES), figsize=figsize, layout="constrained")
    last_image = None
    for row, plane in enumerate(PLANES):
        for column, t in enumerate(TIMES):
            ax = axes[row, column]
            last_image = ax.imshow(slices[plane][column], cmap="gray", origin="lower",
                                   extent=layout["extent_mm"][plane], vmin=0, vmax=mu_max)
            ax.set_xlabel(layout["axis_labels"][plane][0], fontsize=9)
            if column == 0:
                ax.set_ylabel(plane_names[plane] + "\n" + layout["axis_labels"][plane][1], fontsize=11)
            ax.tick_params(labelsize=8)
            if row == 0:
                endpoint = "\n합성 모션" if t == 0 else "\n합성 정적" if t == 1 else ""
                ax.set_title(f"t={t:g}, s={1-t:g}{endpoint}", fontsize=14)
    figure.colorbar(last_image, ax=axes, shrink=.65, pad=.012, label="native µ [1/mm] · 공통 표시 창")
    figure.suptitle(f"실제 연산으로 생성한 합성 모션 브리지 · {case_id}\n"
                    "x(t) = FDK(A(seed, Pnom T((1−t)θ)), Pnom)   |   t 증가 → 합성 모션 감소\n"
                    "정상 측정 FDK seed 기반 진단 · 학습된 모델 결과 / 실제 임상 모션 보정 결과 아님\n"
                    + validation_note, fontsize=15)
    figure.savefig(output / "bridge_evolution.png", dpi=180)
    plt.close(figure)

    # Compact companion for an inline report: one saved-z plane, the same
    # actual data and common physical display window as the three-plane figure.
    figure, axes = plt.subplots(1, len(TIMES), figsize=(18, 4.8), layout="constrained")
    for index, t in enumerate(TIMES):
        ax = axes[index]
        image = ax.imshow(slices["axial"][index], cmap="gray", origin="lower",
                          extent=layout["extent_mm"]["axial"], vmin=0, vmax=mu_max)
        endpoint = " · 합성 모션" if t == 0 else " · 합성 정적" if t == 1 else ""
        ax.set_title(f"t={t:g}{endpoint}", fontsize=12)
        ax.set_xlabel("saved x [mm]", fontsize=9)
        if index == 0:
            ax.set_ylabel("saved y [mm]", fontsize=9)
        ax.tick_params(labelsize=8)
    figure.colorbar(image, ax=axes, shrink=.8, pad=.01, label="native µ [1/mm]")
    figure.suptitle(f"실제 연산으로 생성한 합성 모션 브리지 · {case_id}\n"
                    "t 증가 → 모션 감소 · 공통 saved-z 단면 · 학습 모델 / 실제 임상 모션 보정 결과 아님", fontsize=14)
    figure.savefig(output / "bridge_axial_overview.png", dpi=180)
    plt.close(figure)

    # Show the physical per-view path used at s=1; every intermediate frame uses s*theta.
    figure, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    views = np.arange(theta.shape[0])
    for axis, label in enumerate(("x", "y", "z")):
        axes[0].plot(views, theta[:, axis], label=label)
        axes[1].plot(views, np.rad2deg(theta[:, axis + 3]), label=label)
    axes[0].set_ylabel("Translation [mm]")
    axes[1].set_ylabel("Axis-angle rotation [deg]")
    axes[1].set_xlabel("Acquired view index")
    for ax in axes:
        ax.legend(ncol=3, loc="upper right")
        ax.grid(alpha=.2)
    figure.suptitle("실제로 적용한 Akima 모션 θ(v) · 중간 단계는 (1−t)θ(v)\n"
                    "제어점 최대 진폭 5 mm / 5° peak-to-peak · 10개 노드 · 단일 고정 표본", fontsize=14)
    figure.savefig(output / "bridge_motion.png", dpi=180)
    plt.close(figure)

    artifacts = ["bridge_evolution.png", "bridge_axial_overview.png", "bridge_motion.png"]
    if velocity is not None:
        magnitude = max(float(np.percentile(np.abs(np.concatenate([velocity[p].ravel() for p in PLANES])), 99)), 1e-8)
        figure, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
        for ax, plane in zip(axes, PLANES):
            image = ax.imshow(velocity[plane], cmap="coolwarm", vmin=-magnitude, vmax=magnitude,
                              origin="lower", extent=layout["extent_mm"][plane])
            ax.set_title(plane_names[plane])
            ax.set_xlabel(layout["axis_labels"][plane][0])
            ax.set_ylabel(layout["axis_labels"][plane][1])
        figure.colorbar(image, ax=axes, shrink=.8, label="dx(t)/dt [native µ per unit t]")
        figure.suptitle("t=0.5에서 실제 계산한 해석적 속도 타깃  −FDK(dA/ds, Pnom)\n"
                        "재구성 값의 변화율이며, 환자의 이동 거리나 학습 모델 예측이 아닙니다.", fontsize=14)
        figure.savefig(output / "bridge_velocity.png", dpi=180)
        plt.close(figure)
        artifacts.append("bridge_velocity.png")

    from PIL import Image
    frames = []
    for index, t in enumerate(TIMES):
        figure, axes = plt.subplots(1, 3, figsize=(12, 4.7), layout="constrained")
        for ax, plane in zip(axes, PLANES):
            ax.imshow(slices[plane][index], cmap="gray", origin="lower", vmin=0, vmax=mu_max,
                      extent=layout["extent_mm"][plane])
            ax.set_title(plane_names[plane])
            ax.set_xlabel(layout["axis_labels"][plane][0], fontsize=9)
            ax.set_ylabel(layout["axis_labels"][plane][1], fontsize=9)
            ax.tick_params(labelsize=8)
        figure.suptitle(f"합성 모션 브리지 진단 · {case_id}\nt={t:g}, s={1-t:g}  |  t 증가 → 모션 감소  |  학습·임상 보정 결과 아님\n"
                        + validation_note, fontsize=12)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=100)
        plt.close(figure)
        buffer.seek(0)
        with Image.open(buffer) as img:
            frames.append(img.convert("RGB"))
    frames[0].save(output / "bridge_evolution.gif", save_all=True, append_images=frames[1:],
                   duration=[900, 500, 500, 500, 1500], loop=0)
    artifacts.append("bridge_evolution.gif")
    return artifacts


def run(args):
    import torch
    from fm3d.rigid_motion import bridge_P_and_dP, random_motion
    from .data import (case_fingerprint, close_case, file_sha256, load_case,
                       operator_source_hashes, require_gate, write_json_new)
    from .runtime import build_operator, load_inputs

    if not math.isfinite(args.mu_max) or args.mu_max <= 0:
        raise ValueError("--mu-max must be a positive finite display window; array values remain unchanged")
    output = Path(args.out).resolve()
    if output.exists():
        raise FileExistsError("Choose a new preview output directory")
    started = time.monotonic()
    sample = load_case(args.package, args.case)
    try:
        if int(sample["label"]) != 0:
            raise ValueError("A synthetic bridge preview requires a normal-labelled case")
        fingerprint = case_fingerprint(sample)
        value_only = bool(args.value_only_diagnostic)
        if value_only:
            gate = require_value_diagnostic(args.gate, args.case, fingerprint)
            if args.with_tangent:
                # A value-pass cannot be used to compute/present an unvalidated
                # derivative as the actual training target.
                gate = require_gate(args.gate, args.case, fingerprint, purpose="training")
        else:
            gate = require_gate(args.gate, args.case, fingerprint, purpose="training")
        if gate["settings"].get("fdk_mode") != "source_native":
            raise ValueError("This preview describes the source-native FDK bridge; its passed gate must use fdk_mode=source_native")
        source_hashes = operator_source_hashes()
        op = build_operator(sample, gate, device=args.device)
        if not value_only and not getattr(op, "supports_geometry_grad", False):
            raise ValueError("Bridge preview requires the gated production geometry-gradient operator")
        layout = slice_layout(op.volume_shape_zyx, op.spacing_xyz_mm, sample["metadata"])
        inputs = load_inputs(sample, gate, device=args.device)
        with torch.no_grad():
            seed_mu = op.fdk(inputs["projections"]).clamp_min(0).detach()
        del inputs
        if not torch.isfinite(seed_mu).all() or not seed_mu.any():
            raise ValueError("The measured full-support FDK seed is empty or nonfinite")
        generator = torch.Generator().manual_seed(args.seed)
        theta = random_motion(op.P_nom.shape[0], trans_mm=5., rot_deg=5., kind="akima",
                              n_nodes=10, amp_mode="fixed", generator=generator, device=args.device)
        slices = {plane: [] for plane in PLANES}
        seed_slices = extract_slices(seed_mu, layout)
        trace = []
        output.mkdir(parents=True, exist_ok=False)
        for t in TIMES:
            step_started = time.monotonic()
            with torch.no_grad():
                P, _ = bridge_P_and_dP(theta, op.P_nom, 1 - t)
                simulated = op.project(seed_mu, P)
                reconstruction = op.fdk(simulated)
                del simulated
                if not torch.isfinite(reconstruction).all():
                    raise FloatingPointError(f"Nonfinite bridge reconstruction at t={t}")
                planes = extract_slices(reconstruction, layout)
                trace.append({"t": t, "s": 1-t, "x_mu_min": float(reconstruction.min()),
                              "x_mu_max": float(reconstruction.max()),
                              "elapsed_seconds": time.monotonic() - step_started})
                del reconstruction
            for plane in PLANES:
                slices[plane].append(planes[plane])
            print(json.dumps(trace[-1]), flush=True)
        velocity_slices = None
        if args.with_tangent:
            with torch.no_grad():
                P, Pdot = bridge_P_and_dP(theta, op.P_nom, .5)
                value, derivative_ds = op.project_tangent(seed_mu, P, Pdot)
                del value
                velocity = op.fdk(-derivative_ds)
                del derivative_ds
                if not torch.isfinite(velocity).all():
                    raise FloatingPointError("Nonfinite analytic bridge tangent")
                velocity_slices = extract_slices(velocity, layout)
                del velocity
        if fingerprint != case_fingerprint(sample) or source_hashes != operator_source_hashes():
            raise RuntimeError("Clinical data or operator implementation changed during preview")
        # Revalidate the actual report as well as the current input/source hashes.
        end_gate = (require_value_diagnostic(args.gate, args.case, fingerprint) if value_only
                    else require_gate(args.gate, args.case, fingerprint, purpose="training"))
        if end_gate["_report_sha256"] != gate["_report_sha256"]:
            raise RuntimeError("Reconstruction gate report changed during preview")
        theta_cpu = theta.detach().cpu().numpy()
        saved = {plane: np.stack(slices[plane]) for plane in PLANES}
        saved.update({"seed_" + plane: seed_slices[plane] for plane in PLANES})
        saved["time"] = np.array(TIMES, dtype=np.float32)
        if velocity_slices is not None:
            saved.update({"velocity_t0_5_" + plane: velocity_slices[plane] for plane in PLANES})
        np.savez_compressed(output / "bridge_slices.npz", **saved)
        np.save(output / "motion_theta_mm_rad.npy", theta_cpu, allow_pickle=False)
        artifacts = render_slices(output, args.case, slices, layout, theta_cpu,
                                  velocity=velocity_slices, mu_max=args.mu_max,
                                  gradient_validated=gate.get("checks", {}).get("operator_geometry_gradient") is True)
        report = {
            "schema": "clinical_fm3d.actual-bridge-preview.v1", "status": "diagnostic_only",
            "case_id": args.case, "data_fingerprint": fingerprint,
            "gate_report": str(Path(args.gate).resolve()), "gate_sha256": gate["_report_sha256"],
            "operator_source_hashes": source_hashes,
            "preview_script_sha256": file_sha256(Path(__file__)),
            "operator_settings": gate["settings"], "device": str(op.device),
            "gpu_name": torch.cuda.get_device_name(op.device) if op.device.type == "cuda" else None,
            "normal_label_status": "provided case label; no new clinical adjudication",
            "value_only_diagnostic_requested": value_only,
            "production_gate_passed": gate.get("status") == "passed"
                                      and "training" in gate.get("permitted_purposes", [])
                                      and gate.get("checks", {}).get("operator_geometry_gradient") is True,
            "gradient_validation": gate.get("checks", {}).get("operator_geometry_gradient") is True,
            "training_permitted_by_this_preview": False,
            "inference_permitted_by_this_preview": False,
            "source_gate_blockers": gate.get("blockers", []),
            "neural_training_executed": False, "clinical_motion_correction_executed": False,
            "clean_clinical_ground_truth": False,
            "seed_definition": "max(full-support source-native FDK(actual measured corrected-log projections), 0)",
            "bridge_definition": "x_t=FDK(A(seed_mu, P_nom T((1-t)*theta)), P_nom)",
            "t0": "synthetic full-motion reconstruction", "t1": "synthetic static reconstruction, not clean clinical GT",
            "tangent_definition": "at t=.5: -FDK(dA/ds,P_nom), s=1-t; existing analytic Joseph tangent" if args.with_tangent else None,
            "motion": {"family": "Akima", "nodes": 10, "control_node_p2p_mm": 5.,
                       "control_node_p2p_deg": 5., "seed": args.seed, "amplitude_mode": "fixed",
                       "realized_p2p_translation_mm": np.ptp(theta_cpu[:, :3], axis=0).tolist(),
                       "realized_p2p_axis_angle_deg": np.ptp(np.rad2deg(theta_cpu[:, 3:]), axis=0).tolist()},
            "slice_layout": layout, "time_points": list(TIMES), "computation": trace,
            "display": {"common_mu_min": 0, "common_mu_max": args.mu_max,
                        "display_only_window": True, "fitted_intensity_scale_applied": False},
            "artifacts": artifacts + ["bridge_slices.npz", "motion_theta_mm_rad.npy"],
            "full_volume_arrays_saved": False, "elapsed_seconds": time.monotonic() - started,
        }
        report["artifact_sha256"] = {name: file_sha256(output / name) for name in report["artifacts"]}
        write_json_new(output / "bridge_preview.json", report)
        print(json.dumps({"report": str(output / "bridge_preview.json"),
                          "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
        return report
    finally:
        close_case(sample)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="data/motion3d_dataset")
    parser.add_argument("--case", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--with-tangent", action="store_true")
    parser.add_argument("--value-only-diagnostic", action="store_true",
                        help="Permit only source-stable, fully passed reconstruction/projection value checks "
                             "while gradient validation is blocked; never authorizes training/inference")
    parser.add_argument("--mu-max", type=float, default=.08,
                        help="Upper common display window in native µ; saved values are not clipped")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Actual bridge preview blocked: {exc}\n")


if __name__ == "__main__":
    main()
