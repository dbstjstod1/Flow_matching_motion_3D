"""Render the clinical synthetic-motion bridge as an exportable scientific figure.

This diagram describes the implemented method; it does not load patient arrays,
execute a reconstruction, train a network, or claim clinical accuracy.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile


def render(output_dir: str | Path, *, overwrite: bool = False):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "clinical_bridge_matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    output_dir = Path(output_dir)
    paths = [output_dir / "bridge_construction.png", output_dir / "bridge_construction.svg"]
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Bridge figure exists; choose another directory or use --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)

    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        family = "sans-serif"
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False,
                         "svg.fonttype": "path", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(20, 13), dpi=180, facecolor="#f7f9fc")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    ink, muted, blue, purple, green = "#142c45", "#52677f", "#2864ad", "#7250a1", "#20745d"

    def text(x, y, value, size=15, color=ink, *, align="left", weight="normal", va="center"):
        return ax.text(x, y, value, fontsize=size, color=color, ha=align, va=va,
                       fontweight=weight, linespacing=1.55)

    def panel(x, y, width, height, fill, edge="#d8e1eb", radius=.012, linewidth=1.1):
        rect = FancyBboxPatch((x, y), width, height,
                              boxstyle=f"round,pad=0,rounding_size={radius}",
                              facecolor=fill, edgecolor=edge, linewidth=linewidth)
        ax.add_patch(rect)
        return rect

    def arrow(start, end, color=muted, width=1.8, connection="arc3,rad=0", dashed=False):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                                    linewidth=width, color=color, connectionstyle=connection,
                                    linestyle="--" if dashed else "-", shrinkA=3, shrinkB=3))

    def node(x, y, width, height, heading, body, *, fill="white", color=blue,
             formula=None, body_size=12.7):
        panel(x, y, width, height, fill, edge="#d4dfeb", radius=.009)
        text(x + width / 2, y + height - .025, heading, 16, color, align="center", weight="bold")
        if formula:
            text(x + width / 2, y + height / 2 - .004, formula, 18, ink, align="center")
            text(x + width / 2, y + .020, body, body_size, muted, align="center")
        else:
            text(x + width / 2, y + height / 2 - .019, body, body_size, muted, align="center")

    text(.04, .956, "임상 Flow Matching 브리지는 어떻게 만드는가", 29, weight="bold")
    text(.04, .914, "실제 정상 라벨 데이터의 해부학적 구조에 합성 모션을 더하고, 모션이 줄어드는 재구성 경로의 속도를 학습합니다.", 15, muted)
    panel(.785, .942, .175, .031, "#e9eef5", edge="#e9eef5", radius=.012)
    text(.8725, .9575, "방법 도식 · 학습 실행 결과 아님", 11.4, muted, align="center")

    # 1. The value path in clinical.prepare, including the full-support seed.
    panel(.028, .603, .944, .282, "#edf4fc", edge="#d9e5f3")
    text(.046, .856, "01  브리지 생성", 18, blue, weight="bold")
    text(.224, .856, "전체 재구성 지지영역을 사용하고, 합성 투영의 모션 크기만 바꿉니다.", 13.5, muted)
    panel(.505, .786, .445, .043, "#dfeafb", edge="#cbdcf5", radius=.009)
    text(.7275, .8075, r"무작위 Akima 6-DoF  $\theta(v)$     ·     $t\sim U[0,1]$     ·     $s=1-t$", 14, blue, align="center")
    node(.046, .64, .19, .12, "실제 측정 투영", "정상 라벨 · log/BH/MAR 처리됨",
         formula=r"$y_{\mathrm{normal}}$", body_size=11.3)
    node(.277, .64, .19, .12, "전체 FDK → 비음수 seed", "원본 전체 지지영역 · crop만 쓰지 않음",
         formula=r"$\mu_{\mathrm{seed}}=\max(R_{\mathrm{nom}}(y),0)$", body_size=11.1)
    node(.508, .64, .21, .12, "모션 기하로 합성 투영", "기존 LEAP Joseph 전방 투영",
         formula=r"$y_s=A(\mu_{\mathrm{seed}},P_{\mathrm{nom}}T(s\theta))$", body_size=12)
    node(.759, .64, .193, .12, "고정된 명목 기하로 FDK", "원본 필터·가중치 + 기존 역투영",
         formula=r"$x_t=R_{\mathrm{nom}}(y_s)$", body_size=11.5)
    for left, right in ((.236, .277), (.467, .508), (.718, .759)):
        arrow((left, .704), (right, .704), blue)
    arrow((.613, .786), (.613, .761), blue)
    text(.049, .618, r"$R_{\mathrm{nom}}(y)\equiv\mathrm{FDK}_{\mathrm{source\ native}}(y;P_{\mathrm{nom}})$", 13, muted)
    text(.496, .618, r"$P_{\mathrm{nom}}T(s\theta)$: 뷰별 강체 모션 적용       $v$: 촬영 뷰 순서", 12.2, muted)

    # 2. Endpoint interpretation and the analytic derivative, not clean-image regression.
    panel(.028, .285, .944, .296, "#f3f0f9", edge="#e1d9ef")
    text(.046, .551, "02  경로의 양 끝과 학습 타깃", 18, purple, weight="bold")
    panel(.048, .473, .386, .051, "white", edge="#e1d9ef", radius=.008)
    panel(.568, .473, .384, .051, "white", edge="#e1d9ef", radius=.008)
    text(.241, .4985, r"$t=0,\ s=1$  →  합성 모션 재구성  $x_0$", 15.2, purple, align="center")
    text(.76, .4985, r"$t=1,\ s=0$  →  합성 정적 재구성  $x_1$", 15.2, purple, align="center")
    arrow((.443, .499), (.561, .499), purple)
    text(.501, .519, "모션 감소", 11.5, muted, align="center")
    text(.501, .457, "두 끝점 모두 합성 재구성입니다. 실제 임상 motion-free 정답을 의미하지 않습니다.", 13.5, purple, align="center", weight="bold")

    panel(.048, .315, .425, .118, "white", edge="#e1d9ef", radius=.009)
    text(.2605, .411, "해석적 속도 타깃", 16, purple, align="center", weight="bold")
    text(.2605, .37, r"$u_t=\frac{\partial x_t}{\partial t}=-R_{\mathrm{nom}}\!\left(\frac{\partial A}{\partial s}\right)$", 23, align="center")
    text(.2605, .332, r"$s=1-t$의 음수 부호 · 복원 기하는 $P_{\mathrm{nom}}$으로 고정", 12.8, muted, align="center")
    panel(.545, .315, .407, .118, "white", edge="#e1d9ef", radius=.009)
    text(.7485, .411, "3D 패치 Flow Matching 학습", 16, purple, align="center", weight="bold")
    text(.7485, .378, r"명시적 µ 스케일 변환 → 패치·전역 문맥 → UNet3D", 12.4, muted, align="center")
    text(.7485, .344, r"$v_\phi(\widetilde{x}_t,t)\approx\widetilde{u}_t$", 22, align="center")
    arrow((.48, .371), (.538, .371), purple)
    text(.508, .397, r"$x_t, u_t, t$", 13, purple, align="center")

    # 3. Measured inference has its own input; synthetic targets never become real GT.
    panel(.028, .066, .944, .197, "#edf6f2", edge="#d5e9df")
    text(.046, .234, "03  실제 측정 데이터 추론", 18, green, weight="bold")
    text(.326, .234, "학습된 prior를 적용하고, 실제 투영과의 잔차로 모션과 재구성을 갱신합니다.", 13.1, muted)
    node(.048, .111, .19, .087, "실제 임상 투영", "모션 유 / 무 측정 데이터", color=green, body_size=12)
    node(.279, .111, .19, .087, "초기 전체 FDK", "실제 측정값에서 시작", color=green, body_size=12)
    node(.510, .111, .19, .087, "학습된 패치 prior", "ODE 예측 단계", color=green, body_size=12)
    node(.741, .111, .21, .087, "모션 추정 + 잔차 보정", "투영 적합 · FDK 보정 · 반복", color=green, body_size=11.9)
    for left, right in ((.238, .279), (.469, .510), (.700, .741)):
        arrow((left, .154), (right, .154), green)
    text(.501, .083, "출력: 보정 재구성 + 뷰별 추정 모션     |     paired clean GT 기반 임상 정확도는 별도 검증 필요", 12.6, muted, align="center")
    text(.04, .033, "정상 FDK seed에도 잔여 아티팩트가 있을 수 있습니다. baseline(MAR 전 영상)은 같은 촬영의 영상이며 clean GT로 사용하지 않습니다.", 12.6, muted)
    text(.96, .014, "clinical/prepare.py · clinical/train.py · clinical/infer.py     |     단계별 재구성 검증 통과 후 실행", 10.3, muted, align="right")

    fig.savefig(paths[0], dpi=180, facecolor=fig.get_facecolor(), metadata={"Software": "clinical.visualize_bridge"})
    fig.savefig(paths[1], facecolor=fig.get_facecolor(), metadata={"Description": "Method diagram only; no training execution or clinical accuracy claim"})
    plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/clinical_validation/20261019/visuals")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    for path in render(args.output_dir, overwrite=args.overwrite):
        print(path)


if __name__ == "__main__":
    main()
