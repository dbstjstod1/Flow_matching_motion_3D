"""Derive manuscript edits from a complete paired-CQ500 statistical report.

This module never runs reconstruction and never edits the active manuscript by
default. ``update_source`` returns candidate TeX plus an audit for the finalizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def red(text):
    return r"{\revisioncolor " + str(text) + "}"


def number(value, places, old=None):
    text = f"{value:.{places}f}"
    return text if text == old else red(text)


def _space_pattern(text):
    return r"\s+".join(re.escape(token) for token in text.split())


class Editor:
    def __init__(self, source):
        self.source = source
        self.edits = []

    def replace(self, old, new, label, *, count=1):
        pattern = _space_pattern(old)
        matches = list(re.finditer(pattern, self.source))
        if len(matches) != count:
            raise ValueError(f"{label}: expected {count} source anchors, found {len(matches)}")
        if old == new:
            return
        self.source = re.sub(pattern, lambda _: new, self.source)
        self.edits.append(dict(label=label, before=old, after=new))

    def paragraph(self, prefix, new, label):
        pattern = _space_pattern(prefix) + r".*?(?=\n\s*\n)"
        matches = list(re.finditer(pattern, self.source, re.S))
        if len(matches) != 1:
            raise ValueError(f"{label}: paragraph anchor missing or ambiguous")
        old = matches[0].group(0)
        self.source = self.source[:matches[0].start()] + new + self.source[matches[0].end():]
        self.edits.append(dict(label=label, before=old, after=new))

    def table_body(self, label, lines):
        marker = r"\label{" + label + "}"
        start = self.source.index(marker)
        mid = self.source.index(r"\midrule", start) + len(r"\midrule")
        end = self.source.index(r"\bottomrule", mid)
        old = self.source[mid:end]
        old_rows = {}
        for line in old.strip().splitlines():
            if "&" in line:
                cells = [cell.strip() for cell in re.sub(r"\\\\\s*$", "", line).strip().split("&")]
                old_rows[cells[0]] = cells
        adjusted = []
        for line in lines:
            cells = [cell.strip() for cell in re.sub(r"\\\\\s*$", "", line).strip().split("&")]
            prior = old_rows.get(cells[0], [])
            for index in range(1, len(cells)):
                value = cells[index]
                plain = value
                if value.startswith(r"{\revisioncolor ") and value.endswith("}"):
                    plain = value[len(r"{\revisioncolor "):-1]
                if index < len(prior) and prior[index] == plain:
                    cells[index] = plain
                elif r"\revisioncolor" not in value:
                    cells[index] = red(value)
            adjusted.append(" & ".join(cells) + r" \\")
        lines = adjusted
        new = "\n" + "\n".join(lines) + "\n"
        self.source = self.source[:mid] + new + self.source[end:]
        self.edits.append(dict(label=label + " numerical body", before=old, after=new))


def update_source(source, report):
    """Return ``(candidate_tex, audit)``; never assume a favorable outcome.

    Unsupported comparative claims are replaced with factual numerical prose.
    Existing clinical passages are preserved. Prior proposed-image appearance
    claims are removed because new quantitative results cannot establish them.
    """
    if report.get("n") != 30:
        raise ValueError("Only the complete matched 30-patient report is accepted.")
    if report.get("schema") != "cq500.clinical_hash.manuscript_results.v1":
        raise ValueError("Unrecognized manuscript report schema.")
    weights = report.get("pose_regularization", {
        "relative_l1": 1.0, "relative_smooth": 1e4, "origin": "clinical"})
    for key in ("relative_l1", "relative_smooth"):
        value = weights.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid reported pose-regularization coefficient.")
    selection = report.get("validation_selection")
    if selection is None:
        if weights != {"relative_l1": 1.0, "relative_smooth": 1e4, "origin": "clinical"}:
            raise ValueError("Non-default weights require validation-selection provenance.")
    elif (weights.get("origin") != "validation_selection"
          or selection.get("status") != "complete"
          or selection.get("validation_indices") != [0, 1, 2]
          or selection.get("validation_seeds") != [2000, 2001, 2002]
          or selection.get("selection_rule", {}).get("primary") != "lowest mean final zero-mean-gauge RPE over all three validation patients"
          or any(selection.get("selected", {}).get(key) != weights[key]
                 for key in ("relative_l1", "relative_smooth"))):
        raise ValueError("Reported weights do not match a complete validation-only selection.")
    g, l = report["arms"]["geometry"], report["arms"]["linear"]
    comp, pair, wins = report["comparators"], report["bridge_comparison"], report["patient_comparisons"]
    for arm in (g, l):
        if len(arm["rows"]) != 30 or len(arm["mae"]) != 6:
            raise ValueError("Incomplete cohort or pose-component summary.")
        for stat in arm["summary"].values():
            if stat.get("n", 30) != 30 or not all(math.isfinite(stat[k]) for k in ("mean", "sd")):
                raise ValueError("Invalid cohort statistic.")
    mean = lambda arm, key: arm["summary"][key]["mean"]
    G = lambda key: mean(g, key)
    C = lambda method, key: comp[method][key]["mean"]
    W = lambda key: wins[key]["n_better"]
    better = lambda method: G("psnr") > C(method, "psnr") and G("ssim") > C(method, "ssim") and G("rpe") < C(method, "rpe")
    image_best = (all(G(k) >= C(method, k) for method in ("autofocus", "jrm", "uncorrected") for k in ("psnr", "ssim"))
                  and all(G(k) >= G("fdk_" + k) and G(k) >= C("jrm", "fdk_" + k) for k in ("psnr", "ssim")))
    superior = better("autofocus") and better("jrm")
    joint_improvement = better("uncorrected")
    bridge_better = all(pair[k]["geometry_minus_linear"] > 0 for k in ("psnr", "ssim")) and pair["rpe"]["geometry_minus_linear"] < 0
    runtime = g["runtime_minutes"]["mean"]
    runtime_n = g["runtime_minutes"]["n"]
    if not math.isfinite(runtime) or runtime <= 0 or not 1 <= runtime_n <= 30:
        raise ValueError("Invalid isolated runtime summary.")
    review = []
    e = Editor(source)

    # Methods: the evaluated network and objective, not the old writing assumption.
    e.replace("hash encoding with resolutions from 16 to 128, two features per level and",
              "hash encoding with base resolution 16 and per-level scale 1.5, two features per level and",
              "Actual hash resolutions")
    e.replace("Adam optimizes the geometry network with a learning rate of $10^{-3}$.",
              "Adam optimizes the geometry network with a learning rate of $10^{-3}$. "
              "The output head is initialized to zero; tanh bounds constrain each translation "
              "and rotation-vector component to $\\pm10$\\,mm and $\\pm10^\\circ$, respectively.",
              "Clinical estimator bounds and initialization")
    objective = r"""\begin{revision}
For simulated pose fitting, a scale-invariant projection loss $D$ fits one
gain over each sampled view batch before computing the mean squared
residual. Pose regularization uses the mean absolute component magnitude
with weight L1_WEIGHT and the mean squared, non-cyclic second temporal difference
with weight SMOOTH_WEIGHT, with translations expressed in millimeters and
rotation-vector components in degrees. Their sum $R$ is weighted by the
current data loss with its gradient detached. The optimized loss is
$[D+\operatorname{sg}(D)R]/D_0$, where $\operatorname{sg}$ denotes
gradient detachment. The fixed denominator $D_0$ is evaluated at zero
poses on the initial full-resolution FDK image before the first prior
update: gains are fitted in 40-view chunks and the losses are averaged
by view count. A floor of $10^{-12}$ prevents division by zero.
This denominator and the Adam state are retained across the
coarse-to-fine transition.
\end{revision}

"""
    objective = objective.replace("L1_WEIGHT", "$" + f"{weights['relative_l1']:g}" + "$")
    objective = objective.replace("SMOOTH_WEIGHT", "$" + f"{weights['relative_smooth']:g}" + "$")
    if selection is not None:
        selection_text = (
            "The two regularization weights were selected from twelve prespecified\n"
            "pairs on three validation patients using the geometry-bridge prior.\n"
            "The pair with the lowest mean final RPE was selected; ties were resolved\n"
            "by higher mean final PSNR, then stronger L1 and temporal-smoothness\n"
            "coefficients. The selected pair was fixed for both\n"
            "bridge arms before evaluating the 30-patient test cohort.\n")
        objective = objective.replace(r"\end{revision}", selection_text + r"\end{revision}")
    marker = r"\subsection{Evaluation metrics and protocol}"
    if source.count(marker) != 1:
        raise ValueError("Missing evaluation-metrics insertion anchor")
    e.source = e.source.replace(marker, objective + marker, 1)
    e.edits.append(dict(label="Simulated pose objective", after=objective))

    # Abstract: only the changed numbers are red when the original claim holds.
    e.replace("Mean peak signal-to-noise ratio (PSNR) reached 37.1\\,dB and mean detector-plane reprojection error (RPE) was 0.27\\,mm.",
              "Mean peak signal-to-noise ratio (PSNR) reached " + number(G("psnr"), 1, "37.1") +
              r"\,dB and mean detector-plane reprojection error (RPE) was " + number(G("rpe"), 2, "0.27") + r"\,mm.",
              "Abstract final image and motion means")
    if pair["psnr"]["geometry_minus_linear"] > 0 and pair["rpe_reduction_percent"] > 0:
        abstract_bridge = "improved PSNR by " + number(pair["psnr"]["geometry_minus_linear"], 1, "1.6") + r"\,dB and reduced RPE by " + number(pair["rpe_reduction_percent"], 0, "33") + r"\% relative to image-linear training."
    else:
        abstract_bridge = red("yielded " + f"{G('psnr'):.1f}" + r"\,dB PSNR and " + f"{G('rpe'):.2f}" + r"\,mm RPE, compared with " + f"{mean(l,'psnr'):.1f}" + r"\,dB and " + f"{mean(l,'rpe'):.2f}" + r"\,mm for image-linear training.")
        review.append("Bridge advantage in the abstract no longer holds; replaced with numerical comparison.")
    e.replace("improved PSNR by 1.6\\,dB and reduced RPE by 33\\% relative to image-linear training.", abstract_bridge, "Abstract bridge comparison")
    e.replace("total processing time averaged 9.1 minutes per patient", "total processing time averaged " + number(runtime, 1, "9.1") + " minutes per patient", "Abstract runtime")
    if not superior:
        e.replace(r"the framework achieved state-of-the-art image reconstruction quality and motion accuracy in comparison with other {\revisioncolor methods} such as learned autofocus and diffusion-based joint reconstruction.",
                  red("the framework was evaluated against learned autofocus and diffusion-based joint reconstruction."), "Neutral abstract comparison")
        e.replace("we demonstrate state-of-the-art image quality and motion accuracy relative to the evaluated learned autofocus and JRM-ADM methods.",
                  "we " + red("evaluate") + " image quality and motion accuracy relative to the evaluated learned autofocus and JRM-ADM methods.", "Neutral contribution claim")
        review.append("Overall superiority to both comparator methods is not supported on all three mean metrics.")

    # Table I. Reaggregate frozen comparator records with the common SD convention.
    entries = [
        ("Uncorrected FDK", comp["uncorrected"], ("psnr", "ssim", "rpe"), False),
        (r"Learned autofocus~\cite{thies25}", comp["autofocus"], ("psnr", "ssim", "rpe"), False),
        (r"JRM-ADM~\cite{depaepe25}, FDK($\widehat{\theta}$)", comp["jrm"], ("fdk_psnr", "fdk_ssim", "rpe"), False),
        ("JRM-ADM, final output", comp["jrm"], ("psnr", "ssim", "rpe"), False),
        (r"Proposed, FDK($\widehat{\theta}$)", g["summary"], ("fdk_psnr", "fdk_ssim", "rpe"), True),
        (r"\textbf{Proposed, $x_{\mathrm{final}}$ (final iterate)}", g["summary"], ("psnr", "ssim", "rpe"), True)]
    best = [max(row[1][row[2][j]]["mean"] for row in entries) if j < 2 else min(row[1][row[2][j]]["mean"] for row in entries) for j in range(3)]
    def stat_cell(stat, digits, bold=False, changed=False):
        payload = f"{stat['mean']:.{digits}f}" + r"\pm" + f"{stat['sd']:.{digits}f}"
        if bold: payload = r"\mathbf{" + payload + "}"
        value = "$" + payload + "$"
        return red(value) if changed else value
    rows = []
    for label, values, keys, changed in entries:
        cells = [stat_cell(values[key], (2, 3, 2)[j], math.isclose(values[key]["mean"], best[j], rel_tol=0, abs_tol=1e-12), changed) for j, key in enumerate(keys)]
        rows.append(label + " & " + " & ".join(cells) + r" \\")
    e.table_body("tab:main", rows)

    # Reconstruction quality, its FDK decomposition, and exact patient counts.
    opening = "The proposed final iterate achieved the highest mean PSNR and SSIM among the evaluated methods, reaching"
    if image_best:
        replacement = opening
    else:
        replacement = "The proposed final iterate " + red("had mean PSNR and SSIM values of")
        review.append("Highest mean image-quality claim replaced because a comparator is higher.")
    e.replace(opening + " 37.12\\,dB and 0.980, respectively",
              replacement + " " + number(G("psnr"), 2, "37.12") + r"\,dB and " + number(G("ssim"), 3, "0.980") + ", respectively", "Reconstruction result opening")
    e.replace("31.93\\,dB PSNR and 0.753 SSIM.", number(G("fdk_psnr"), 2, "31.93") + r"\,dB PSNR and " + number(G("fdk_ssim"), 3, "0.753") + " SSIM.", "Estimated-pose FDK quality")
    e.replace("It resembles FDK at the true poses in the displayed cases, with residual artifacts in both analytic images.",
              "", "Remove unreviewed proposed-image appearance claim")
    dpsnr, dssim = G("psnr") - G("fdk_psnr"), G("ssim") - G("fdk_ssim")
    if dpsnr > 0 and dssim > 0:
        e.replace(r"by 5.2\,dB and 0.226 SSIM, showing the benefit of iterative image refinement beyond analytic motion compensation.",
                  "by " + number(dpsnr, 1, "5.2") + r"\,dB and " + number(dssim, 3, "0.226") + " SSIM, showing the benefit of iterative image refinement beyond analytic motion compensation.", "Image-refinement gain")
    else:
        e.replace(r"The final iterate improves on \(\text{FDK}(\widehat{\theta})\) by 5.2\,dB and 0.226 SSIM, showing the benefit of iterative image refinement beyond analytic motion compensation.",
                  red(r"Relative to \(\text{FDK}(\widehat{\theta})\), the final iterate changed PSNR by " + f"{dpsnr:+.1f}" + r"\,dB and SSIM by " + f"{dssim:+.3f}" + "."), "Neutral image-refinement comparison")
        review.append("The final iterate does not improve both image metrics over estimated-pose FDK.")
    if not (dpsnr > 0 and dssim > 0 and G("rpe") < C("uncorrected", "rpe")
            and G("fdk_psnr") > C("uncorrected", "psnr") and G("fdk_ssim") > C("uncorrected", "ssim")):
        e.replace("The gains include both improved motion compensation and additional image refinement.", red("The two outputs distinguish motion compensation from additional image refinement."), "Neutral output interpretation")
    jdiff, adiff = G("fdk_psnr") - C("jrm", "fdk_psnr"), G("fdk_psnr") - C("autofocus", "psnr")
    asdiff = G("fdk_ssim") - C("autofocus", "ssim")
    if jdiff > 0 and adiff > 0 and asdiff > 0:
        e.replace("2.5\\,dB on average. Relative to learned autofocus, its mean gains were 2.7\\,dB and 0.026 SSIM.",
                  number(jdiff, 1, "2.5") + r"\,dB on average. Relative to learned autofocus, its mean gains were " + number(adiff, 1, "2.7") + r"\,dB and " + number(asdiff, 3, "0.026") + " SSIM.", "FDK comparator gains")
    else:
        e.paragraph("FDK at the proposed poses also outperformed", red("FDK at the proposed poses reached " + f"{G('fdk_psnr'):.2f}" + r"\,dB PSNR and " + f"{G('fdk_ssim'):.3f}" + " SSIM. FDK at the JRM-ADM poses reached " + f"{C('jrm','fdk_psnr'):.2f}" + r"\,dB and " + f"{C('jrm','fdk_ssim'):.3f}" + "; learned autofocus reached " + f"{C('autofocus','psnr'):.2f}" + r"\,dB and " + f"{C('autofocus','ssim'):.3f}" + " SSIM."), "Neutral FDK comparison")
        review.append("At least one original FDK comparator gain is no longer positive.")
    all_image = all(W(k) == 30 for k in ("psnr_vs_jrm", "psnr_vs_autofocus", "ssim_vs_autofocus", "psnr_vs_uncorrected", "ssim_vs_uncorrected"))
    if all_image:
        e.replace("in 28 patients; compared with autofocus, PSNR was higher in all 30 and SSIM in 24.",
                  "in " + number(W("fdk_psnr_vs_jrm"), 0, "28") + " patients; compared with autofocus, PSNR was higher in " + ("all 30" if W("fdk_psnr_vs_autofocus") == 30 else red(str(W("fdk_psnr_vs_autofocus")) + " of 30")) + " and SSIM in " + number(W("fdk_ssim_vs_autofocus"), 0, "24") + ".", "Analytic-output per-patient wins")
    else:
        old = "These improvements were consistent across patients. The proposed final iterate had higher PSNR than JRM-ADM in all 30 patients and exceeded both learned autofocus and uncorrected FDK in PSNR and SSIM in every patient. For analytic outputs, proposed PSNR was higher than FDK at the JRM-ADM poses in 28 patients; compared with autofocus, PSNR was higher in all 30 and SSIM in 24."
        new = (f"The proposed final iterate had higher PSNR than JRM-ADM in {W('psnr_vs_jrm')} of 30 patients. "
               f"Relative to learned autofocus, PSNR and SSIM were higher in {W('psnr_vs_autofocus')} and {W('ssim_vs_autofocus')} patients, respectively; "
               f"relative to uncorrected FDK, the corresponding counts were {W('psnr_vs_uncorrected')} and {W('ssim_vs_uncorrected')}. "
               f"For analytic outputs, proposed PSNR was higher than FDK at the JRM-ADM poses in {W('fdk_psnr_vs_jrm')} patients; "
               f"compared with autofocus, PSNR was higher in {W('fdk_psnr_vs_autofocus')} and SSIM in {W('fdk_ssim_vs_autofocus')}.")
        e.replace(old, red(new), "Updated per-patient comparison")
        review.append("The original all-patient improvement sentence changed to exact per-metric win counts.")

    # Motion recovery and the six-component table.
    e.replace("Mean RPE decreased from 6.12 to 0.27\\,mm during inference",
              "Mean RPE " + ("decreased" if G("rpe") < C("uncorrected", "rpe") else red("changed")) + " from " + number(C("uncorrected", "rpe"), 2, "6.12") + " to " + number(G("rpe"), 2, "0.27") + r"\,mm during inference", "Motion recovery means")
    e.replace("The reduction relative to autofocus occurred in all 30 patients.",
              "The reduction relative to autofocus occurred in " + ("all 30" if W("rpe_vs_autofocus") == 30 else red(str(W("rpe_vs_autofocus")) + " of 30")) + " patients.", "Motion patient wins")
    mae_rows = [("Uncorrected", comp["uncorrected"]["mae"], False),
                (r"Learned autofocus~\cite{thies25}", comp["autofocus"]["mae"], False),
                (r"JRM-ADM~\cite{depaepe25}", comp["jrm"]["mae"], False),
                (r"\textbf{Proposed}", g["mae"], True)]
    min_mae = [min(row[1][j] for row in mae_rows) for j in range(6)]
    lines = []
    for label, values, changed in mae_rows:
        cells = []
        for j, value in enumerate(values):
            txt = f"{value:.2f}"
            if math.isclose(value, min_mae[j], rel_tol=0, abs_tol=1e-12): txt = r"\textbf{" + txt + "}"
            cells.append(red(txt) if changed else txt)
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    e.table_body("tab:dof", lines)
    minima = sum(math.isclose(g["mae"][j], min_mae[j], rel_tol=0, abs_tol=1e-12) for j in range(6))
    mae_opening = ("The proposed method achieved the lowest cohort MAE in " + ("all six" if minima == 6 else red(f"{minima} of the six")) + " components, with translation MAE of at most ") if minima else red("The proposed method had translation MAE of at most ")
    e.replace("The proposed method achieved the lowest cohort MAE in all six components, with translation MAE of at most 0.62\\,mm and rotation MAE of at most 0.26\\ensuremath{^\\circ}.",
              mae_opening + number(max(g["mae"][:3]), 2, "0.62") + r"\,mm and rotation MAE of at most " + number(max(g["mae"][3:]), 2, "0.26") + r"\ensuremath{^\circ}.", "Component MAE extrema")
    if minima != 6: review.append("Proposed is no longer lowest in all six motion components; table minima and prose corrected.")
    largest_t = max(range(3), key=lambda j: g["mae"][j]); largest_r = max(range(3, 6), key=lambda j: g["mae"][j])
    if largest_t not in (0, 1) or largest_r != 5:
        e.replace("Its largest residual errors were in the in-plane translations and gantry-axis rotation.",
                  red("Its largest translation and rotation-vector component errors were in " + [r"$t_x$", r"$t_y$", r"$t_z$", r"$r_x$", r"$r_y$", r"$r_z$"][largest_t] + " and " + [r"$t_x$", r"$t_y$", r"$t_z$", r"$r_x$", r"$r_y$", r"$r_z$"][largest_r] + ", respectively."), "Largest motion components")

    # Paired bridge table, outcome counts and convergence threshold.
    lines = []
    for label, arm in (("Geometry", g), ("Image-linear", l)):
        cells = []
        for key, digits in (("psnr", 2), ("ssim", 3), ("rpe", 3)):
            value, other = mean(arm, key), mean(l if arm is g else g, key)
            cells.append(stat_cell(arm["summary"][key], digits, value <= other if key == "rpe" else value >= other, True))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    e.table_body("tab:bridge", lines)
    if pair["psnr"]["geometry_minus_linear"] > 0 and pair["rpe_reduction_percent"] > 0:
        bridge_text = "The geometry bridge achieved " + number(pair["psnr"]["geometry_minus_linear"], 1, "1.6") + r"\,dB higher PSNR and " + number(pair["rpe_reduction_percent"], 0, "33") + r"\% lower mean RPE."
    else:
        bridge_text = red("The geometry bridge changed mean PSNR by " + f"{pair['psnr']['geometry_minus_linear']:+.1f}" + r"\,dB and mean RPE by " + f"{pair['rpe']['geometry_minus_linear']:+.3f}" + r"\,mm relative to the image-linear bridge.")
    counts = [pair[k]["geometry_wins"] for k in ("psnr", "ssim", "rpe")]
    if len(set(counts)) == 1:
        bridge_text += "\nEach of PSNR, SSIM and RPE favored it in " + number(counts[0], 0, "28") + " of the 30 patient pairs."
    else:
        bridge_text += "\n" + red(f"PSNR, SSIM and RPE favored the geometry bridge in {counts[0]}, {counts[1]} and {counts[2]} of the 30 patient pairs, respectively.")
    gc, lc = g["first_mean_rpe_at_most_half_mm"], l["first_mean_rpe_at_most_half_mm"]
    if gc is not None and lc is not None:
        crossing = r"Under the same 50-update loop, cohort-mean RPE first reached 0.5\,mm or below after " + number(gc, 0, "30") + " updates with the geometry bridge and " + number(lc, 0, "38") + " with the image-linear bridge."
    elif gc is None and lc is None:
        crossing = red(r"Neither bridge reached a cohort-mean RPE of 0.5\,mm or below within the 50-update loop.")
    else:
        reached, crossing_step, missing = ("geometry", gc, "image-linear") if gc is not None else ("image-linear", lc, "geometry")
        crossing = red(f"The {reached} bridge first reached a cohort-mean RPE of " + r"0.5\,mm or below after " + str(crossing_step) + f" updates; the {missing} bridge did not reach this threshold within 50 updates.")
    bridge_text += "\n" + crossing
    e.paragraph("The geometry bridge achieved 1.6", bridge_text, "Bridge results and convergence")

    # Runtime retains unchanged comparator records and updates all proposed claims.
    e.replace("The proposed method averaged 9.1 minutes per patient", "The proposed method averaged " + number(runtime, 1, "9.1") + " minutes per patient", "Runtime results")
    e.table_body("tab:cost", [r"Learned autofocus~\cite{thies25} & 100 & 1.9 min \\",
                              r"JRM-ADM~\cite{depaepe25} & 100 & 4.6 h \\",
                              "Proposed & 50 & " + number(runtime, 1, "9.1") + r" min \\"])
    timing = f"Timing records cover 30 autofocus scans, 27 JRM-ADM scans and {runtime_n} proposed scans. "
    timing += "Only isolated GPU runs contribute to the proposed runtime."
    e.replace("Timing records cover 30 autofocus scans, 27 JRM-ADM scans and 29 proposed scans; one proposed run with GPU contention was excluded.", timing, "Runtime sample count")
    runtime_percent = runtime / (4.6 * 60) * 100
    if better("jrm"):
        e.replace("one-thirtieth of the runtime", number(runtime_percent, 1) + r"\% of the runtime", "Runtime ratio")
    else:
        e.replace("Its higher image and motion accuracy than JRM-ADM was obtained at approximately one-thirtieth of the runtime",
                  red("The proposed implementation required approximately " + f"{runtime_percent:.1f}" + r"\% of the JRM-ADM runtime"), "Neutral runtime comparison")
    if runtime <= 1.9 or not better("autofocus"):
        e.replace("Learned autofocus remained faster, with lower image and motion accuracy under the tested protocol.",
                  red(r"Learned autofocus averaged 1.9 minutes per patient under the tested protocol (Table~\ref{tab:cost})."), "Neutral autofocus runtime comparison")
        review.append("Original autofocus speed/accuracy sentence no longer holds in full.")

    # Interpretations: retain professor prose only where the new comparisons support it.
    if not bridge_better:
        e.replace("With the same network and inference settings, learning intermediate states and velocities induced by decreasing acquisition motion improved both image quality and pose accuracy",
                  red("With the same network and inference settings, the comparison measures the effect of learning intermediate states and velocities induced by decreasing acquisition motion"), "Neutral bridge interpretation")
        review.append("Bridge improvement in all three metrics is not supported; interpretation made neutral.")
    if not bridge_better or not joint_improvement:
        e.replace(r"The matched bridge ablation {\revisioncolor supports} the contribution of motion-directed training to these gains.",
                  red("The matched bridge ablation evaluates the contribution of motion-directed training within the same inference loop."), "Neutral conclusion bridge claim")
    if all(abs(pair[k]["geometry_minus_linear"]) < 1e-12 for k in ("psnr", "ssim", "rpe")):
        e.replace("The matched bridge ablation shows that training endpoints alone do not determine the prior's effectiveness.",
                  red("The matched bridge ablation compares training paths with the same endpoints."), "Neutral equal-bridge interpretation")
    if not (gc is not None and (lc is None or gc < lc) and pair["rpe"]["geometry_minus_linear"] < 0):
        e.replace(r"The earlier reduction of mean RPE below 0.5\,mm further shows that this training path supports more accurate recovery within the same update budget (Fig.~\ref{fig:bridge}).",
                  red(r"Figure~\ref{fig:bridge} compares motion recovery under the same 50-update budget."), "Neutral convergence interpretation")
        review.append("The earlier half-millimeter crossing claim is not supported.")
    if not superior:
        e.replace("framework outperformed the evaluated learned autofocus and JRM-ADM methods in image quality and motion accuracy.",
                  "framework " + red("was compared with") + " the evaluated learned autofocus and JRM-ADM methods in image quality and motion accuracy.", "Neutral conclusion comparison")
        e.replace("refinement yielded better image and motion recovery under the evaluated protocol.",
                  "refinement " + red("was evaluated for joint image and motion recovery") + " under the evaluated protocol.", "Neutral JRM discussion comparison")
        e.replace("The similar qualitative trends in simulation and acquired CBCT are consistent with the intended role of the geometry bridge: reducing motion-related artifacts while preserving anatomical boundaries.",
                  "The acquired CBCT examples complement the simulated evaluation with observations of motion-related artifacts and anatomical boundaries.", "Neutral simulation-clinical linkage")
        e.replace("Acquired-CBCT examples showed a similar qualitative advantage, with clearer anatomical detail and fewer residual motion artifacts.",
                  "Acquired-CBCT examples showed clearer anatomical detail and fewer residual motion artifacts.", "Remove unsupported similarity qualifier")
    pose_and_fdk = (G("rpe") < C("jrm", "rpe") and G("rpe") < C("autofocus", "rpe")
                    and jdiff > 0 and adiff > 0 and asdiff > 0 and G("fdk_ssim") > C("jrm", "fdk_ssim"))
    if not (pose_and_fdk and dpsnr > 0 and dssim > 0):
        e.paragraph("The agreement between lower pose errors", red(r"The direct motion metrics and estimated-pose FDK reconstructions provide complementary assessments of pose recovery (Tables~\ref{tab:main} and~\ref{tab:dof}). Comparing estimated-pose FDK with the final iterate separately assesses the effect of learned and projection-based image updates."), "Neutral combined recovery interpretation")
        review.append("The original agreement/gains interpretation is not fully supported.")
    if not joint_improvement:
        e.replace("Training a 3D flow-matching prior on image changes induced by decreasing acquisition motion improved joint image and pose recovery in head CBCT.",
                  red("We evaluated a 3D flow-matching prior trained on image changes induced by decreasing acquisition motion for joint image and pose recovery in head CBCT."), "Neutral conclusion opening")
        review.append("Joint improvement over uncorrected reconstruction is not supported on all mean metrics.")

    # The full clinical section is outside the inference intervention.
    for start, end in [(r"\subsection{Evaluation on acquired head CBCT}", r"\section{Results}"),
                       (r"\subsection{Acquired head CBCT results}", r"\section{Discussion}")]:
        old = source[source.index(start):source.index(end)]
        new = e.source[e.source.index(start):e.source.index(end)]
        if old != new:
            raise AssertionError("Clinical section changed outside the CQ500 intervention.")
    audit = dict(schema="cq500.clinical_hash.manuscript_edits.v1", edits=e.edits,
                 source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                 candidate_sha256=hashlib.sha256(e.source.encode()).hexdigest(),
                 requires_editorial_review=False, comparative_claim_adjustments=review,
                 visual_claim_policy="Removed the previous proposed-FDK resemblance claim; retained qualitative descriptions of unchanged comparator panels. No new proposed-image visual claim generated.",
                 unchanged_clinical_sections=True, report_schema=report["schema"],
                 pose_regularization=weights,
                 validation_selection=(None if selection is None else {
                     key: selection[key] for key in ("schema", "validation_indices", "validation_seeds", "selected", "selection_rule")}),
                 runtime_ratio_basis="Published comparator runtime 4.6 h (rounded); ratio explicitly approximate.",
                 labels_preserved=["tab:main", "tab:dof", "tab:bridge", "tab:cost", "fig:clinical-comparison-sim", "fig:quant", "fig:motion", "fig:bridge"])
    return e.source, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        raise ValueError("Write a separate candidate; activation belongs to the finalizer.")
    tex, audit = update_source(args.source.read_text(), json.loads(args.report.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(tex)
    args.audit.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"edits": len(audit["edits"]), "requires_editorial_review": audit["requires_editorial_review"]}))


if __name__ == "__main__":
    main()
