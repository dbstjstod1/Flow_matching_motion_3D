# 현재 원고 경로 — 2026-09-10 승격

`main_by_codex.tex` / `.pdf`는 `docs/arxiv/main.tex` / `.pdf`의 동기화 사본이다.
현재 원본은 [메인 TeX](../../main.tex)이며 [메인 PDF](../../main.pdf)에서 확인한다.
수정 후 `python docs/arxiv/build_main.py`로 빌드한다.
아래 내용과 기존 Word 산출물은 승격 전 이력이다.
[현재 편집 기준](../../README.md)이 아래의 이전 설명보다 우선한다.

---

**Codex 개정본 · 2026-09-07**

원본: `/home/mirlab/Desktop/Flow_matching_motion_3D/docs/arxiv/main.tex`

제목 끝과 파일명에 `_by_codex`를 표시했다. 원본의 TEX, PDF, DOCX, 그림 및 생성 스크립트는 수정하지 않았다. 이 폴더의 그림은 복사본이며 Fig. 1만 문구와 개념 화살표를 조정했다.

- 초록·서론·Discussion·결론을 재작성하고 Methods와 Results를 전반적으로 축약했다.
- 수치표의 값, cohort, split, 비교 방법, 절과 그림의 순서를 유지했다. Table 3은 column minima 기준으로 bold를 조정했다.
- Diffusion sampling의 확률성 일반화, bridge와 inference 경로의 정확한 일치, FDK의 독립적 인증, motion bottleneck 해소 등의 주장을 정리했다.
- Eq. 1은 data fidelity를 정의하도록 바꾸고 implicit prior를 별도로 설명했다. Tangent의 chain rule을 명확히 하고 Algorithm에 finite solver와 CG 초기값을 명시했다.
- 최신 JRM-ADM까지 검증되었는지 불명확한 body-ROI 전체 순위·유의성 주장은 제외했다. Linear ablation의 불명확한 metric별 p-value·win count도 제외하고 평균 차이를 유지했다. 1.38 dB는 초록과 본문에서 약 1.4 dB로 표현했다.
- JRM-ADM의 grid·prior-weight adaptation과 runtime의 measured/reported 구분을 명시했다.
- 이번 개정에서 새 실험은 수행하지 않았다. 원고의 기존 보고값과 관련 로컬 문서·코드를 사용했다.

PDF 생성: `/home/mirlab/anaconda3/envs/texbuild/bin/tectonic main_by_codex.tex`

Word 생성: `/home/mirlab/anaconda3/envs/flow_matching/bin/python make_docx_by_codex.py`

원본 TEX SHA-256: `6c2ef4abc805fb10b82903fb826c63e259d2559f255829f97f0f55fdcf638f3b`

**서론 보강 · 2026-09-08**

- 사용자의 피드백에 따라 conventional diffusion/DPS 대비 방법론적 차이를 세 문단으로 보강했다: 기존 sampler의 동작 → noise 수준과 motion correction 상태의 차이 → geometry bridge의 학습 목표와 직접적인 inference update.
- DPS의 clean-image likelihood approximation과 JRM-ADM의 image/motion update 후 diffusion state 전이를 구분해 기술했다. 매 단계 fresh random noise가 반드시 추가된다는 주장은 사용하지 않았다.
- 핵심 장점은 motion amplitude로 학습 경로를 정의하고, analytic tangent로 incremental correction을 지도하며, 현재 reconstruction을 prior와 estimator가 함께 사용한다는 점이다. 초록에도 이 차이를 한 문장으로 추가했다.
- DPS 원 논문을 [18]로 추가했다. 기존 참고문헌 번호와 결과표 수치는 유지했다.
- 확인한 primary sources: https://arxiv.org/html/2209.14687v4 및 https://arxiv.org/html/2504.14033v1 (II.B, Eqs. 19–25).

**제목 및 초록 개정 · 2026-09-08**

- 사용자 요청에 따라 원고 제목의 `_by_codex`를 제거했다. 작업 파일명은 유지했다.
- 초록을 autofocus와 diffusion 접근 → geometry bridge 및 analytic tangent의 기여 → joint inference → 성능과 계산 효율의 순서로 재작성했다.
- 정량지표 나열을 줄이고, 평가한 state-of-the-art 방법 대비 image quality와 motion accuracy의 개선을 중심으로 설명했다. 주장의 범위는 동일 프로토콜의 30명 noiseless simulation 평가로 명시했다.
- 9.3분 추론 시간과 native JRM-ADM 대비 약 30배의 속도 차이를 추가했다. 이는 360-view 조건에서의 전체 구현 비교이며, autofocus 대비 속도 우위나 bridge 단독의 가속 효과를 뜻하지 않는다.
- 새로운 실험 없이 저장된 결과와 원고의 기존 runtime을 사용했다.

**시뮬레이션 표현 및 ablation 비중 조정 · 2026-09-08**

- 사용자 요청에 따라 `noiseless`를 원고에서 제거했다. 초록은 `simulated scans`, Experiments는 실제 CT volume의 numerical forward projection으로 기술했다. Projection simulation에서 추가 photon noise를 도입하지 않고 scatter와 beam hardening을 모델링하지 않았다는 조건은 명시했다.
- Pixel-linear bridge를 초록·서론·Discussion·Conclusion에서 제거했다. 실험 정의와 component-wise 비교를 Results IV.B 말미의 `Bridge ablation` 문단으로 통합하고, 표·그림의 결과는 유지했다.
- Conclusion은 전체 방법의 image/motion 복원 성능과 계산 효율로 마무리하도록 수정했다.

**코드 공개 링크 위치 변경 · 2026-09-08**

- 사용자 요청에 따라 GitHub 주소 문장을 Implementation details에서 Introduction 마지막 문단으로 옮겼다.

**그림 캡션 및 내부 문구 통일 · 2026-09-08**

- 그림 6개의 캡션을 본문과 대조해 정리했다. `re-simulated`는 `generated from the same volume with decreasing motion amplitude`로, prior의 동작은 `updates the image`로 표현했다.
- `motion-free FDK`, `final iterate`, `motion fitting`, `data consistency`, `zero-mean gauge`를 일관되게 사용했다. 영상 캡션에는 axial/coronal 방향, brain window, volume 단위 지표와 measured-FOV 평가 범위를 명확히 했다.
- Fig. 1의 `static FDK`와 `data step` 등을 본문 용어로 통일했다. Fig. 2는 `along the bridge`를 제거하고 Algorithm 1의 FitMotion/CG_5 및 iteration index 표기와 맞췄다. 변경된 도식은 이 폴더의 `fig_manifold_by_codex.py`와 `fig_method_by_codex.py`로 생성한다.
- Fig. 3의 `x_t (final iterate)`는 `final iterate`로, Fig. 4의 주장형 제목은 `Per-patient SSIM`과 `RPE over flow time`으로 바꿨다. Fig. 4 범례와 축 설명도 간결하게 정리했다.
- Fig. 3/4는 `refresh_result_figure_labels.py`로 원본 PDF의 vector text만 변경한다(PyMuPDF 필요). Embedded CT image hashes와 vector drawing count를 확인해 영상 및 곡선 보존을 검증했다. 원본 원고 폴더의 그림과 스크립트는 변경하지 않았다.

**섹션 제목 및 loop 명칭 정리 · 2026-09-08**

- 각 subsection을 forward model, geometry-bridge flow matching, blind rigid-motion correction loop, network/optimization settings, data/motion simulation, evaluation metrics/protocol, image/motion recovery 등 실제 내용에 맞춰 명명했다. III은 `Experimental setup`으로 변경했다.
- `predictor-corrector`는 초록·서론·II.C에서 제거하고, loop의 목적은 `blind rigid-motion correction`, 구현 방식은 `plug-and-play`로 설명했다. 본문과 Fig. 2의 단계 이름을 `Prior update`, `Motion estimation`, `Image refinement`로 통일했다.
- 사용자 요청에 따라 III.A의 추가 photon noise/scatter/beam-hardening 문장을 제거하고 `We apply the same simulation protocol to the proposed method and both comparison methods.`로 교체했다. 이는 이번 paired evaluation의 공통 프로토콜을 뜻하며, 각 선행 논문의 원래 설정과 동일하다는 뜻은 아니다. 실제 설정 차이는 기존 III.A/III.C에 남아 있다.
- Word 생성 스크립트의 heading-number map도 함께 갱신했다.

**Hash MLP 선택 근거 보강 · 2026-09-08**

- 사용자 설명을 반영해 II.C Motion estimation에 이전 Medical Physics 제출 연구에서 확인한 view 간 implicit consistency와 parameter estimation 정확도·안정성 개선을 선택 근거로 추가했다. 여러 최적화 방법과의 비교는 이전 연구에 귀속했다.
- Hash MLP는 trajectory representation이고 Adam/RMSprop/Newton은 optimizer이므로, MLP가 numerical optimization 자체를 대체한다는 서술은 피했다. JRM-ADM의 B-spline control-point RMSprop과 본 방법의 network-parameter Adam을 구분했다.
- 로컬 `/home/mirlab/Desktop/Digitally-Twinned-Neural-Geometry-Calibration/README.txt`의 citation 항목에서 저자·제목을 확인해 [19]를 추가했다. Submitted-to-Medical-Physics 상태와 여러 optimizer 비교에 대한 서술은 사용자가 제공했다. 제출 원고의 최종 제목·비교 방법 목록은 원문 미확인 상태이며 사용자에게 확인을 요청했다. 개별 Newton 계열 방법이나 미확인 정량값은 추가하지 않았다.
- 로컬 비교 자료: `paper_assets_direct_vs_mlp/comparison_table.md` 및 `comparison_summary.txt`는 동일 loss/ROI/projector의 480-view direct-per-view vs MLP 비교를 제공한다. 이 수치는 calibration 실험이므로 현재 motion cohort의 성능으로 인용하지 않았다.
- JRM-ADM RMSprop 확인: `refs/jrm-adm/src/optim/rmsprop_motion_estimation.py`.

**이전 연구 인용 정보 확정 · 2026-09-08**

- 사용자가 Medical Physics 접수 정보를 제공해 [19]의 임시 서지정보를 교체했다. 제목: `Neural Geometry Calibration for CBCT via Learnable Projection Matrix Updates`; 저자: Sungho Yun, Chanyoung Oh, Raymond Moon, Seungryong Cho; 제출일: 2026-08-05; 상태: under review.
- 본문도 `currently under review at Medical Physics`로 수정했다. 접수 정보는 게재 또는 acceptance를 뜻하지 않으므로 권·호·페이지·DOI는 추가하지 않았다.

**선택 근거 문장 축약 · 2026-09-08**

- 사용자 요청에 따라 저널명·under-review 상태는 참고문헌 [19]에만 남겼다. II.C에서는 이전 calibration 연구에서 view 간 implicit consistency가 추정 정확도를 개선했다는 근거를 한 문장으로 인용했다.
- JRM-ADM의 optimizer 비교와 추가 해설은 삭제하고, 본 방법의 Adam 및 optimizer-state 유지 설명만 남겼다.

**Figure 4 범례 위치 조정 · 2026-09-08**

- 두 패널의 범례를 각 그래프 바깥 아래쪽으로 이동하고, 축 설명과 범례 사이에 여백을 확보했다. PDF/PNG와 원고 PDF/Word를 함께 갱신했다.
- `refresh_result_figure_labels.py`에 범례 이동을 반영했다. 범례 기호 5개를 제외한 189개 vector drawing의 좌표와 스타일이 원본과 동일함을 검증했다.
- PDF와 Word 렌더링의 8페이지에서 Figure 4와 캡션 배치를 확인했다.

**이전 연구 명칭 구체화 · 2026-09-08**

- II.C의 `calibration study`를 `neural geometry calibration study`로 수정하고, `No explicit trajectory-smoothness penalty is used.` 문장을 삭제했다. PDF와 Word를 갱신했다.

**JRM-ADM 저자 표기 · 2026-09-08**

- Learned autofocus의 `Thies et al.`과 형식을 맞춰 Comparison methods의 JRM-ADM 설명을 `De Paepe et al. combine ...`으로 수정했다. Introduction의 JRM-ADM 소개에도 저자를 명시했다. PDF와 Word를 갱신했다.

**JRM-ADM 소개 및 구현 설명 축약 · 2026-09-08**

- Introduction과 Comparison methods의 도입에서 JRM-ADM의 원래 목적을 sparse-view head CBCT의 joint reconstruction and motion correction으로 명시했다.
- 사용자가 지정한 reconstruction-grid 확장, prior-weight 재조정, evaluation-frame 배치 및 pose convention 변환 설명을 삭제했다. 이번 비교에 360-view protocol을 사용한다는 문장만 간결하게 남겼다. PDF와 Word를 갱신했다.

**Discussion 및 Conclusion 해석 보강 · 2026-09-08**

- Discussion을 geometry-bridge 학습 목표와 image/pose coupling, analytic/final output의 의미, learned autofocus와 JRM-ADM의 상대적 한계, 계산 효율, 적용 범위 순서로 확장했다.
- Geometry bridge의 효과는 동일 network/loop의 training-path ablation에 연결하되, pixel-linear bridge의 상세 비교는 Results에 유지했다. 추정 pose의 FDK 개선과 final iterate의 추가 4.9 dB 개선을 각각 motion recovery와 joint image refinement의 근거로 해석했다.
- Autofocus의 간접적인 quality objective를 잔여 streak/RPE 및 per-DoF 오차와 연결했다. JRM-ADM의 연조직 대비 손실은 residual geometry error와 image regularization의 상호작용이라는 가능한 설명을 제시했으며, 인과관계나 개별 구성 요소의 기여가 분리 검증되었다고 주장하지 않았다.
- 50 prior evaluations, 짧은 CG update, view subsampling, coarse-to-fine motion fitting을 전체 계산 효율과 연결했다. 약 30배 속도 차이의 공통 360-view 조건 및 autofocus보다 긴 runtime의 범위는 유지했다.
- Conclusion은 정량지표 나열을 줄이고 motion recovery, soft-tissue preservation, geometry/image joint refinement 및 계산 효율이라는 기여 중심으로 다시 작성했다.
- 새 실험이나 수치는 추가하지 않았다. PDF/Word를 재생성하고 참조·줄넘침 검증 및 렌더링 확인을 완료했다(각 14페이지).

**인용 19개 및 Figure 1–6 점검 · 2026-09-08**

- 상세 근거·원문 접근 범위·그림별 수정은 `reference_figure_audit.md`에 기록했다. 공개 원문 및 출판사/저자 자료를 대조했고, 심사 중인 neural geometry calibration 제출 원고는 확보되지 않아 사용자 제공 정보에 근거한 상태를 명시했다.
- Huang의 누락 공저자 M. Unberath, JRM-ADM의 2026년 정식 권호·페이지, stochastic interpolants의 ICML 2024 게재정보, LEAP의 workshop 출처를 반영했다. WDM 명칭과 InDI/I²SB/flow-matching의 인용 범위를 정리했다.
- Thies의 transformed VIF-loss map/Akima nodes, 자체 benchmark의 재구현 출처, 최종 재구성을 제외한 원 논문의 runtime 범위를 명확히 했다. JRM-ADM 영상 업데이트의 quadratic prior penalty를 간결하게 설명하고, whole-volume metrics를 soft-tissue-specific measurement로 해석하는 문장을 수정했다.
- 그림 1의 diffusion scheme을 JRM-ADM에 한정하고 schematic state와 noise schedule을 구분했다. 그림 2의 forward operator/target notation, 그림 3/5의 final-iterate heading 및 PSNR/SSIM 순서, 그림 6의 ground-truth/uncorrected/view-index 용어를 정리했다.
- 그림 3에서 이전 heading redaction 중 빠진 `36.41 dB / 0.982`를 원본에서 복원했다. 모든 qualitative metric 문자열 및 CT image hashes, 데이터 곡선의 vector geometry/style 보존 검사를 통과했다. 그림 4 외부 범례 배치는 유지했다.
- Word의 citation 공백, I²SB superscript 및 less-than 기호 렌더링도 정리했다. PDF/Word 재생성 및 표시 검증을 완료했다.


**전체 구성·표현 개편 및 runtime 범위 정리 · 2026-09-08**

- `manuscript_structure_review.md`의 제안을 반영했다. Abstract/Introduction의 연구 질문과 기여를 선명하게 하고, 학습에서만 true simulated motion이 필요함을 Methods에 명시했다.
- IV.B를 영상 비교 후 motion 비교로 재배열하고, IV.C Effect of the training bridge를 분리했다. Computational cost는 IV.D이며 Word의 수동 reference map도 갱신했다.
- Discussion의 관찰–해석 연결을 살리고 공통 한계를 묶었다. 간결한 Eq. 2–3과 pixel-linear 언급의 Results 중심 배치는 유지했다.
- 세 방법의 환자별 process 시작–종료 로그를 근거로 runtime을 정리했다. Proposed는 기존 9.3분에서 9.0분(30명 평균 542.633초)으로 수정했고, autofocus 1.9분(30명), JRM-ADM 4.6시간(기록이 완전한 27명)을 제시했다. 평가 결과는 모두 기존 30명이며 변경하지 않았다. 전체 process 안에서 수행하는 evaluation/diagnostic 작업은 구현마다 달라 caption에서 명시했다.
- Table 4의 불명확한 Full-view equivalents 열을 제거하고 본문에 view-normalized update count의 의미를 설명했다. 분석 근거: `runtime_scope_audit.json`.
- PDF 및 Word 재생성 완료. 19개 인용, 6개 그림, 4개 표, 3개 수식과 cross-reference 검사를 통과했고, 양쪽 출력은 14페이지다.


**Figure 2 재디자인 · 2026-09-08**

- (a) 다섯 reconstruction을 정렬하고 t/endpoint 표기를 분리했다. Bridge state와 analytic velocity target을 별도 영역으로 배치해 학습의 핵심을 드러냈다.
- (b) Initialize / fixed measured projections → prior update / motion estimation / image refinement → feedback / two outputs 구조로 정리했다. 파랑·주황·초록은 기존 세 단계 의미를 유지한다.
- 원래 NPZ의 다섯 full coronal frame, orientation, 40/420 HU window를 그대로 사용했다. 세부 Adam/CG 설정은 본문과 Algorithm에 두고 그림에서는 주요 동작을 읽기 쉽게 표현했다.
- Vector PDF/SVG 및 400-dpi PNG를 생성했다. 이전 그림과 생성 코드는 `figure2_previous/`에 보존했다. 본문 삽입 폭은 0.95 textwidth로 늘리고 caption을 맞췄다.


**Figure 1·실사용 cohort·Eq. 1 수정 · 2026-09-08**

- Figure 1(a)는 특정 JRM-ADM 구현 대신 Diffusion-based updates라는 일반적인 개념도로 명명했다. 양쪽 녹색 영역은 Motion-free CT images로 통일하고, proposed training endpoint가 motion-free FDK라는 정확한 정의는 짧은 caption에 유지했다.
- Figure 2와 같은 sans-serif 글꼴과 색상으로 정리하고 범례를 아래에 맞췄다. 중간 t label과 화살표의 간섭을 줄였다. PDF/PNG/SVG 출력과 기존 버전(`figure1_previous/`)을 보존했다.
- 실제 연구에 사용한 230명(150 training / 50 validation / 30 test)만 본문에 표시했다. 기존 적격 pool 크기 343과 미사용 test pool을 포함한 143은 본문에서 제외했다. Thies의 patient selection 및 train/validation 크기와 30명 motion-correction evaluation에 기반함을 설명했다. 데이터 파일이나 환자 배정은 변경하지 않았다. 원 논문 근거: `refs/thies_2401.09283_TMI2025.txt`, Data 및 Experiments 절.
- Eq. 1에 data fidelity + lambda_TV TV(x) + R_FM(x)를 복원했다. R_FM은 formal implicit prior이며 실제 구현에서는 명시적 penalty/gradient 대신 velocity update로 작동한다고 정의했다. 수식 개수/번호는 유지했고 Word에서 깨지는 장식적 underbrace는 사용하지 않았다.
- PDF·Word proof 모두 15페이지이며 Figure 1, Eq. 1, data paragraph 배치와 깨진 수식 기호/미해결 참조 검사를 통과했다.

- Fig. 1: identified the grey dashed curve with a “Data-consistency path” legend entry and a concise caption explanation, retaining its schematic interpretation. Regenerated figure assets, manuscript PDF, and Word document; checked the PDF and Word proof.

- Fig. 1 follow-up: moved “Data-consistency path” from the legend to a direct label beside the grey dashed curve and restored the compact three-row legend layout. Rebuilt PDF and Word outputs.

- Abstract tone revision: removed the first-of-its-kind claim, repeated JRM-ADM references, and relative PSNR/speed comparisons. Condensed to approximately 180 words organized around the problem, geometry-bridge/analytic-supervision contribution, joint inference, and cohort findings. Retained a balanced comparison with autofocus and diffusion-based reconstruction plus representative accuracy/runtime measurements. Rebuilt PDF and Word and verified both outputs.

- Abstract challenge framing: added the dependence of learned autofocus on motion-sensitive image-quality objectives and the lack of explicit motion-change supervision in noise-removal priors. Connected these challenges to analytic geometry-bridge supervision and projection-based pose fitting, retaining the restrained tone. Abstract is 218 words (hyphenated compounds counted as one), within 250 words. PDF and Word regenerated and checked.

- Abstract: generalized both “learned autofocus” mentions to “autofocus”; updated PDF and Word.

- Abstract: refined the category name to “autofocus methods” in both mentions and adjusted “depend” for plural agreement; rebuilt PDF and Word.

- Abstract transition: explained why an improved autofocus objective need not establish accurate poses, and how residual artifacts in the image used by projection-based pose fitting can compromise later estimates. Removed the unsupported transition from these methodological limitations to computational difficulty. Abstract is 233 words (246 if hyphenated compounds are split); PDF and Word rebuilt and checked.

- Abstract structure: removed the baseline-limitations discussion so the problem statement leads directly to “We present”. Moved the comparative claim to the results: state-of-the-art reconstruction quality and motion accuracy under the evaluated protocol, outperforming representative autofocus and diffusion-based joint reconstruction methods. Abstract is 186 words; PDF and Word regenerated and verified.

- Title revised to “Geometry-Bridge Flow Matching for Blind Rigid-Motion Correction in Head Cone-Beam CT”. Abstract expanded to 244 words, explaining the bridge endpoints, analytic supervision, coupled image/pose updates, inference inputs, and the analytic reconstruction evidence alongside accuracy and runtime. Preserved the direct “We present” transition and protocol-qualified state-of-the-art claim. PDF and Word rebuilt and verified.

- Geometry bridge naming: clarified that it denotes an image-space path induced by acquisition-geometry changes. Removed the inference-reference sentence from the abstract. Verified the autofocus execution path against bench/thies/recon.py, fast_backprojector.py and PROVENANCE.md §4.5; described the accelerated released-operator implementation and numerical agreement directly. Moved the pixel-linear bridge setup to III.C Comparison methods; integrated its image/RPE and component-wise findings into IV.B Comparative evaluation. Removed the separate training-bridge subsection; Computational cost is IV.C. Updated Discussion links, Table 2 caption, and Word numbering. PDF/Word checks passed with all 6 figures, 4 tables, and 3 equations preserved.

- Original-kernel autofocus retiming requested on GPU 1: archived the accelerated 1.9-minute measurement and marked Table 4 pending. Clarified the accelerated-operator accuracy evaluation and original-kernel runtime protocol; removed the rapid-autofocus comparison from Discussion. Queued all 30 identical test cases with FM3D_THIES_VENDOR_BP=1, full-process timing and GPU-isolation checks, followed by guarded manuscript/PDF/Word updates. Temporarily paused the waiting motion-ablation driver; the timing driver resumes it on exit. CPU preflight and pending PDF/Word checks passed.

- Returned to the accelerated autofocus comparison after the user checked the published 1.86-minute motion-estimation runtime. Cancelled the original-kernel cohort and automatic update after p00 (20.616 min total, 20.092 min estimation); retained the diagnostic and interrupted p01. Restored our measured 1.9-minute full-process mean in Table 4, Results, Discussion, and active audits, explicitly identifying the numerically verified accelerated backprojector. The published and local timing scopes remain distinct. Resumed the existing motion-ablation driver; PDF/Word and cancellation guard verified.


2026-09-08: Removed the accelerated-backprojector implementation paragraph from Learned autofocus comparison methods and the repeated Discussion qualifier. Retained one concise implementation qualification in the runtime table caption. Rebuilt PDF and Word. Queued a separate p14 JRM-ADM diagnostic with the authors' public weights and paper III-B RMSprop counts (600 image / 600 motion updates), preserving existing manuscript results. See data/jrm_released_paper_p14_20260908/status.json; scoring and aligned comparison figures are generated automatically after inference.


2026-09-08: At user request, removed the remaining autofocus acceleration statement from the runtime-table caption; this supersedes the preceding note. Clarified the existing training/inference connection in Introduction and rewrote the opening Discussion paragraph to explain how motion-derived velocity supervision supports the image update used for pose fitting. Tied this interpretation to the controlled bridge comparison while retaining the distinction between aligned correction objectives and identical trajectories. PDF and Word rebuilt and checked. Runtime values and historical audit records unchanged.


2026-09-08: Abstract now explicitly connects motion-derived velocity supervision to the incremental motion-artifact correction sought at each inference step. Replaced the more general acquisition-geometry linkage to keep the explanation concise. PDF and Word rebuilt; abstract remains within 250 words.


2026-09-08: Completed a manuscript-wide terminology and academic-language pass. Standardized motion estimation and geometry-bridge terminology; expanded FDK, PSNR, SSIM, CG, TV, MLP, MAE and EMA at the relevant first uses; clarified network size, mixed precision, downsampling and geometry-distance terminology. Replaced awkward phrases in Results, Discussion and captions with conventional technical prose. Preserved the training/inference alignment explanation, study results and references. Clarified that the stated 256^3 reconstruction grid describes the proposed method. Figure labels checked for consistency. PDF and Word rebuilt; abstract remains below 250 words after removing PDF line-wrap artifacts, with no overfull boxes or undefined references.


2026-09-08: Explicitly introduced study limitations in the final Discussion paragraph. Clarified that the source CT volumes are clinical images but all evaluation projections are numerically simulated with motion. Added a concise final Conclusion paragraph identifying this limitation and the need for further clinical validation with acquired CBCT projection data. Rebuilt and checked PDF and Word.


2026-09-08: Removed the added Conclusion limitation paragraph following the user's clarification; retained the explicit Discussion limitations and clinical-validation requirement. Rebuilt PDF and Word. Suggested linear interpolation bridge as a clearer ablation name; terminology not yet changed.


2026-09-08: Standardized the active manuscript ablation name to image-linear bridge in the definition, results, tables, captions, and motion-trajectory legend. Updated the vector figure refresh rule and motion-figure generator label. Rebuilt PDF and Word; verified no old label remains in the manuscript or figure PDFs, preserved plotted curves, and visually checked the legend. Historical revision records retain their original wording.


2026-09-08: Reorganized into III.C Comparison methods, III.D Ablation settings, IV.B Comparison with existing methods, IV.C Ablation study and IV.D Computational cost. Moved bridge image/RPE and component-wise results into dedicated two-panel Table 4; existing-method tables exclude the ablation row, with bold column minima updated. Computational cost is Table 5. Updated Discussion/figure references and Word section/table maps. Added the adapted motion-estimation-scheme protocol; results reserved in a source comment until experiments complete. Scheduled GPU-1 validation and paired test30 for hash MLP+Adam, Akima+GD and B-spline+RMSprop after the running JRM diagnostic; superseded the old direct-Adam dispatcher while preserving outputs.


2026-09-08: Removed Table 4(b) and the obsolete panel-(a) title; Table 4 now contains only bridge PSNR/SSIM/RPE. Removed the image-linear bridge curves/legend from Fig. 6 and regenerated its PDF/PNG from the unchanged p14 trajectories of the remaining methods. Updated the figure-refresh pipeline to regenerate this reduced comparison. Condensed the component trade-off into one factual sentence noting the image-linear bridge's slightly lower in-plane translation MAEs. Rebuilt and verified PDF/Word, plot appearance and scheduled-experiment source integrity.


2026-09-08: Removed the component-wise error comparison from the bridge ablation at user request. Clarified that the image-linear bridge interpolates voxel intensities rather than constructing intermediate reconstructions through progressive acquisition-geometry correction. Interpreted the geometry bridge gains as consistent with closer alignment between training image-update supervision and iterative motion correction, without claiming identical trajectories or a proven causal mechanism. Rebuilt PDF and Word; verified the revised paragraph, references and page layout.


2026-09-08: Rewrote Discussion into five concise paragraphs: joint recovery evidence, controlled bridge interpretation, observed baseline differences and comparison scope, runtime trade-off, and study limitations. Removed repeated training/inference alignment claims, speculative explanations involving autofocus identifiability and JRM smoothing, and component-error discussion. Retained the geometry-bridge interpretation as plausible rather than a proven mechanism, and limited soft-tissue statements to displayed examples. Preserved the numerical-simulation limitation and need for clinical validation. Rebuilt and checked PDF/Word and Discussion layout; no overfull boxes or undefined references.


2026-09-08: Reorganized Discussion around the Introduction's central gap: Gaussian-corruption training does not explicitly supervise motion-induced image correction for subsequent pose estimation. Ordered the evidence as controlled bridge ablation, comparison with diffusion-based joint recovery, and analytic-output/autofocus comparisons supporting pose recovery independently of the final iterative image. Retained training/inference alignment as the interpretation, while separating controlled design evidence from complete-system comparisons. Condensed runtime scope and kept clinical limitations. PDF and Word rebuilt and checked.


2026-09-08: Prioritized the JRM-ADM comparison immediately after the Discussion opening gap statement, followed by analytic reconstruction/autofocus evidence. Reduced the bridge ablation to two sentences of supplementary support after those comparisons, removing its designation as the primary evidence and repeated path explanation. Rebuilt PDF and Word; verified paragraph order and reference/layout checks.


2026-09-08: Explained the disputed Discussion qualification and removed it from the JRM comparison; retained complete-system comparison scope in the runtime paragraph and limited contrast observations to displayed images. Added why flow matching was selected (prescribed geometry path and analytic velocity regression), how inference directly updates the reconstruction without an intervening diffusion-noise state, and why the prior is volumetric (cross-slice anatomy with global/coordinate conditioning and patch-wise memory feasibility). Checked the rationale against the original flow-matching paper, JRM-ADM paper and local inference code. No claim of a measured 3D-versus-2D advantage or universal speed superiority over diffusion. PDF/Word rebuilt and checked.


2026-09-08: Removed the InDI/stochastic-interpolant/I2SB enumeration from the Introduction so that the gap statement proceeds directly from flow matching to the geometry bridge. Retained the three references in a single short sentence at the Methods bridge definition, connecting the related formulations to the choice of a geometry-induced path. Rebuilt and verified PDF and Word; no overfull boxes or undefined references.


2026-09-08: Removed the InDI, stochastic-interpolant and I2SB references entirely at user request, together with the bridging sentence previously added to Methods. The manuscript now has 16 references, all cited. PDF and Word rebuilt; verified removal and updated citation numbering, including Yang [9] and neural geometry calibration [16], with no overfull boxes or undefined citations/references.


2026-09-08: Reorganized Discussion into six connected paragraphs in response to the user's concern about abrupt openings and weak organization. Opened with the meaning of the joint image/motion gains and the prior's role in pose estimation; connected JRM-ADM findings directly to analytic-FDK/autofocus evidence and the additional final-iterate gain. Kept bridge ablation as brief supporting evidence, then connected volumetric context and patch-wise feasibility to runtime, the baseline cost trade-off, and clinical applicability limits. Preserved numerical results, references, comparison scope and all manuscript content outside Discussion. Rebuilt PDF and Word; verified 16 references, 6 figures and 5 tables, no overfull boxes or undefined references, and visually checked Discussion in both outputs (15 pages each).


2026-09-08: Removed the Discussion paragraph on 3D context, patch conditioning and implementation feasibility at the user's request. Reworked baseline interpretation around direct motion evidence: JRM-ADM comparison now includes all-six-component MAE, and a connected learned-autofocus paragraph explains quality-objective versus projection-domain pose fitting, lower RPE in all 30 patients (0.28 versus 2.26 mm), lower cohort MAE in all six components (Table 3), and the displayed trajectory differences (Figure 6). Inspected Figure 6 and checked claims against Tables 2–3 and the recorded Results; retained FDK as one supplementary sentence. Moved the 9.0-minute value into the runtime paragraph. Updated only Discussion and rebuilt PDF/Word; checked references, figures/tables, text integrity and rendered layout (15 pages each).


2026-09-08: Condensed the Discussion autofocus paragraph around dependence on the image-quality surrogate and residual artifacts/pose errors under the evaluated large-motion condition (twice the published autofocus amplitude), with Figures 5–6 and Tables 2–3 as evidence. Removed repeated proposed-method superiority statements and the Discussion bridge-ablation paragraph at user request; Results ablation remains unchanged. Connected joint-recovery computation to the direct FM image increment, 50 prior updates, short CG refinements, view subsampling and coarse-to-fine estimation, retaining measured runtime and complete-implementation comparison scope. Moved the no-intervening-noise-state explanation into this cost paragraph to avoid duplication. The final paragraph now opens “The limitations of this study include”. Rebuilt PDF/Word; checked five Discussion paragraphs, unchanged outside-Discussion content, references and rendered layout (15 pages each; Discussion fits on page 13).


2026-09-08: Evaluated the user's proposed DPS steering/performance interpretation against original DPS, JRM-ADM and DDS sources; details in reference_figure_audit.md. Introduction now explains noise-to-image trajectory steering and guidance-dependent reconstruction quality, with DPS-specific weak/excessive guidance outcomes. Avoided an inevitable loss of intrinsic prior capability or a causal explanation of the JRM comparison. Shortened Discussion opening to joint-recovery interpretation, removing repeated methodological exposition. Preserved other sections, all 16 cited references, 6 figures and 5 tables. Rebuilt PDF/Word and checked text, citations, layout and rendering (14 pages each).


2026-09-08: Verified JRM-ADM update counts against the unchanged released sampler and historical p03 log (1,050 image loss records; 5,500 motion chunk records, with one RMSprop step per ten chunks). The 4.6-hour cohort uses image/motion 15/10 for ten sampling calls and 10/5 for ninety calls: 1,050/550 updates. Paper III-B instead specifies 15/15 then 5/5 (600/600), used by the separate p14 diagnostic, not the reported cohort. Discussion now explicitly describes the evaluated schedule and contrasts its repeated full-view work with 50 proposed outer steps, five CG iterations per step and 200 Adam updates on 24 views with coarse-to-fine estimation. Did not claim fewer raw motion-optimizer steps: proposed total is 10,000 versus 550; selected-view counts alone are also not lower (240,000 versus 198,000). The positive interpretation is fewer outer/prior evaluations and lower-cost motion updates with better measured recovery, while retaining complete-implementation runtime scope. Rebuilt and checked PDF/Word, unchanged outside-Discussion content and rendering; both outputs are 15 pages.


2026-09-08: Connected the Introduction JRM-ADM paragraph to the preceding measurement-guidance discussion: unknown motion makes guidance depend on geometry estimated from the evolving image; JRM-ADM addresses this interdependence through joint updates, while its prior retains Gaussian-denoising supervision. Linked the remaining training-objective gap to the image used for subsequent pose estimation and the following geometry-bridge paragraph. Changed only this paragraph, preserving references and all other content. Rebuilt and visually checked PDF/Word; no overfull boxes or undefined references (15 pages each).


2026-09-08: Restored a substantive Discussion opening after the user noted that the DPS-guidance edit had over-condensed it. The opening now develops the central prior-training question, the image–pose feedback relationship, geometry-derived supervision and why flow matching fits that design, then interprets joint image/motion gains as consistent with the intended coupling. Kept the new Introduction guidance/JRM transition and all subsequent Discussion paragraphs intact. Rebuilt PDF/Word and verified the change is limited to the opening paragraph, with no overfull boxes or undefined references; visually checked both outputs (15 pages each).


2026-09-08: Following the user's clarification, restored the earlier method-first Introduction opening (“For sparse-view head CBCT, De Paepe et al. ...”) and replaced the generic unknown-geometry transition. Explicitly connected JRM-ADM to the preceding guided-diffusion discussion: it steers a Gaussian-denoising prior's sampling trajectory toward measurement consistency while also updating acquisition poses. Explained the image estimate's dual role in data fitting and subsequent motion estimation before the motion-supervision gap. Only this paragraph changed; the restored Discussion opening and other recent revisions are intact. Rebuilt and visually verified PDF/Word (15 pages each), with no overfull boxes or undefined references.


2026-09-08: Added “3D” to the Introduction's first contribution (“the first 3D flow-matching prior for blind CBCT motion correction”) at user request. Rebuilt PDF/Word and verified the addition in both outputs and the editable document; no overfull boxes or undefined references.


2026-09-08: Made the Introduction JRM-ADM steering description concrete by replacing the general dual-role image sentence with its quadratic-prior mechanism: projection-domain data fidelity balanced against a penalty on deviations from the network's denoised prediction, followed by pose estimation using the refined image. Preserved the preceding Gaussian-denoising/steering connection and subsequent motion-supervision gap. Only this sentence changed; PDF/Word rebuilt and wording/reference/layout-warning checks passed.


2026-09-08: Replaced the Introduction JRM paragraph's residual-artifact clause with the intervening diffusion-state transition requested by the user. Verified paper II-B.4/Algorithm 1 and local OneStepDDIMSampler: eta=0, refined x0 enters the next diffusion state with an inherited predicted-noise component; the next prior call predicts a denoised image from that state. Avoided “discontinuous improvement”, fresh random re-noising or discarded-correction claims: the implementation carries the refined image into the state and also retains x0 for subsequent proximal optimization. The text now specifies that successive prior evaluations pass through diffusion-state transitions rather than directly operating on the refined reconstruction. Only the paragraph ending changed; PDF/Word rebuilt and visually checked (15 pages each), no overfull boxes or undefined references. Source: https://arxiv.org/html/2504.14033v8 .


2026-09-08: Sharpened the Introduction JRM ending after the user found that merely describing diffusion-state transitions weakened the argument. Replaced the three-sentence ending with two sentences linking the intervening diffusion-state/denoising step to the lack of explicit supervision aligning its image update with motion reduction. Removed the repeated absence-of-supervision statement and did not introduce stochasticity, mathematical-discontinuity or discarded-correction claims. The following geometry-bridge paragraph supplies the contrasting motion-derived velocity supervision. Only this ending changed; PDF/Word rebuilt and wording/reference/layout-warning checks passed.


2026-09-08: Added “However” at the Introduction JRM paragraph's transition to the intervening diffusion-state/denoising step and sharpened the final contrast between Gaussian-denoising training and explicit supervision of motion-reduction image changes, at user request. Rebuilt PDF/Word and verified the wording and absence of overfull boxes/undefined references.


2026-09-08: Combined the Introduction JRM limitation into a single “However ... since ...” sentence at user request, connecting the intervening diffusion-state/denoising step and lack of explicit motion-correction supervision to the Gaussian-denoising training objective. PDF/Word rebuilt and wording/reference/layout-warning checks passed.


2026-09-08: Replaced the Introduction JRM limitation's “since” clause with the direct directional point requested by the user: the denoising update need not follow the direction of motion reduction. Reworded the main clause to explain that the intervening diffusion-state/denoising step can shift the direction of image refinement. Retained possibility wording rather than claiming inevitable misalignment or proven degradation. Rebuilt PDF/Word and verified the wording and reference/layout-warning checks.


2026-09-08: Reframed the Introduction JRM limitation around the user's intended continuity argument: the next denoising targets a prior-consistent CT image without explicitly maintaining continuity with the preceding motion-correction direction. Did not assert literal discontinuity, loss of the corrected state, or guaranteed high-quality prediction. The verified DDIM mapping incorporates the corrected image, so the limitation remains about explicit directional continuity rather than erased information. Rebuilt PDF/Word and checked the wording, references and layout warnings.


2026-09-08: Replaced the Introduction JRM ending with the user's explicitly selected final wording: “However, each joint update is followed by a diffusion-state transition and another denoising prediction, whose image changes are not explicitly supervised to follow motion reduction.” This supersedes the preceding directional-continuity version. PDF/Word rebuilt; exact source/Word wording, PDF text and reference/layout-warning checks passed.


2026-09-08: Expanded the Introduction JRM limitation to capture the performance implication requested by the user. The ending now states that the prior is not trained to model motion correction, describes the return to a diffusion state and another denoising prediction, and interprets the learned-task/correction-role mismatch as potentially limiting how effectively generative capability translates into joint recovery. “May limit” explicitly marks the proposed interpretation; the manuscript does not claim measured damage from state reinjection, inevitable loss, or a causal decomposition of the JRM comparison. Preserved the preceding general DPS-guidance discussion and subsequent geometry-bridge response. Only this ending changed; PDF/Word rebuilt with wording, references and layout-warning checks passed.


2026-09-09: Completed a full manuscript prose revision after the user's request to connect prior-work limitations naturally to the proposed contribution. Read all sections and obtained independent narrative and implementation reviews. Introduction now develops image–pose interdependence before reviewing direct image correction, autofocus, guided diffusion and JRM-ADM. Preserved JRM-ADM's Gaussian-denoising trajectory, quadratic image anchor and intervening diffusion-state transition, but replaced the speculative “may limit” performance claim with a factual mismatch between the learned task and the correction role. The following paragraph makes motion-induced image changes an explicit learning target and connects the geometry bridge, analytic velocity and joint inference loop. Checked the mechanism against https://arxiv.org/html/2504.14033v8 and https://arxiv.org/html/2209.14687v4 and the existing local-code audit; no claim of erased corrections, literal discontinuity or inevitable performance loss.

Methods and Experimental setup now distinguish reduced-motion projection generation from fixed nominal FDK reconstruction geometry, clarify the two output assessments and tighten baseline/protocol wording. Preserved the pending motion-estimation-scheme protocol in source comments until its cohort results are complete; no partial outcomes were inserted. Removed its now-unnecessary rendered subheadings while keeping all section labels and Word reference maps valid.

Results now discuss JRM-ADM before autofocus, then connect reconstruction gains to RPE, Figure 6 and all six component-wise errors in Table 3. Removed the untested detector-sensitivity/drift explanation and retained the factual complementary interpretation of RPE and pose-component errors. The bridge ablation describes reduced simulated motion accurately and avoids repeating the Introduction. Computational-cost Results report measured runtimes and operation counts without treating unlike updates as equivalent work.

Discussion retains a substantive 151-word opening and develops joint recovery interpretation, JRM-ADM motion evidence, autofocus surrogate dependence under large motion, computational structure and study limitations. The verified released-code schedule remains explicitly in Discussion: first ten calls image/motion 15/10, then ninety calls 10/5, totaling 1,050/550 full-view updates. The proposed loop uses 50 prior/outer updates, five CG iterations per step and 200 Adam updates on 24 views per step with coarse-to-fine fitting. Described fewer prior evaluations and reduced projection workload per motion update, without claiming fewer raw motion updates, measured per-update timing or a causal explanation of the entire runtime difference. Did not restore the removed Discussion bridge-ablation or 3D patch-design paragraphs. Conclusion now prioritizes RPE and component-wise pose evidence, with analytic reconstruction as corroboration.

Rebuilt main_by_codex.pdf, main_by_codex.docx and proof/main_by_codex.pdf. Both rendered outputs have 15 pages. Checked revised text, 16 cited references, 6 figures, 5 result tables, 3 numbered equations and Algorithm 1; no overfull boxes or undefined citations/references. Visually checked Introduction, ablation/cost, Discussion and Conclusion in TeX and Word outputs. Table bodies, equations, algorithm, bibliography and original docs/arxiv/main.tex are unchanged. Pre-edit source backup: /tmp/fm3d_full_manuscript_revision_20260909/main_before_full_revision_114514.tex. Existing external algorithm.sty encoding warning remains unchanged.


2026-09-09: The user requested the hash-MLP/motion-estimation-scheme ablation and explicitly chose final integration after all 30 paired patients finish. The experiment was still running; the active manuscript was not populated with partial results. Prepared reviewed settings, a new Table 5 (computational cost becomes Table 6), result text generated from paired means and differences, and a concise Discussion interpretation limited to the evaluated Akima motion model. The table uses the fresh hash-MLP control and treats representation, optimizer, bounds and state schedule as a combined scheme comparison. Started the guarded completion worker scripts/finalize_motion_scheme_manuscript.py --watch; its status, audit, templates and log are in pending_motion_scheme_20260909/. Checked incomplete-cohort rejection, preservation of active outputs, existing paired artifact consistency and the new table layout in private TeX/Word proofs. Final results are still pending; the worker will build and publish only after all 90 test runs and final validation pass.


2026-09-09: Following the user's objection to redundant hash-MLP reruns, held the manuscript integration worker and changed its pending plan to reuse the original, already-reported 30-patient hash control. Full archived metadata and available spline motion pairing support reuse; no incompatible active algorithm change was identified. The new scheme dispatcher had scheduled all three arms without the archival reuse already present in the earlier ablation driver. Preserved fresh hash runs as auxiliary outputs and arranged a safe queue handoff after the current child exits, then only the two spline arms continue. Pending templates now explicitly identify the archived main-cohort control. Final integration still requires all 30 paired patients; no current manuscript numbers were changed. This supersedes the fresh-control requirement in the preceding pending-integration entry.


2026-09-09: Added the user-requested interpretation of the image-linear bridge ablation to Discussion after its opening paragraph. The text explains why common endpoints do not imply equivalent intermediate training states: the pose-dependent projection map is nonlinear, so an endpoint image blend generally differs from a reconstruction at reduced motion amplitude. The controlled image-quality and RPE gains support the usefulness of motion-derived intermediate states and tangents for joint recovery. Removed the repeated interpretation from Results while preserving all numerical results.

Expanded computational Discussion to describe the carried-forward reconstruction, direct velocity increment, persistent hash-MLP parameters/Adam moments and CG initialization. Explicitly acknowledged that JRM-ADM also warm-starts pose fitting. Checked the released implementation and primary paper (https://arxiv.org/html/2504.14033v8#S2.SS2.SSS4); JRM also retains information from the refined image, so the manuscript does not claim discarded corrections, exclusive warm-start capability, monotonic correction or an isolated warm-start speed gain. Retained the verified JRM update schedule and full-implementation runtime scope.

Applied identical shared-prose changes to the deferred motion-scheme template and synchronized its source/template checksums. Rebuilt TeX PDF, Word and Word proof PDF; checked references, table/equation/algorithm/bibliography preservation, 6 figures and 5 result tables, and visually inspected Discussion in both outputs. TeX remains 15 pages, without overfull boxes or undefined references; the preexisting external algorithm.sty encoding warning remains. Original docs/arxiv/main.tex is unchanged. Pre-edit source/template backup: /tmp/fm3d_bridge_continuity_revision_20260909_130449/.


2026-09-09: Generated a standalone convergence comparison from existing archives only, using scripts/plot_method_convergence_20260909.py; figure PDF/PNG, per-patient and aggregate CSV files, input audit and explanations are in convergence_20260909/. All 30 patient-specific motion realizations match across the four methods. Geometry-bridge and image-linear priors retain all 50 intermediate poses; learned autofocus retains 21 rounded raw-RPE checkpoints but no intermediate poses for gauge removal; JRM-ADM retains only its final pose. The figure therefore separates zero-mean-gauge FM curves, consistently raw-gauge FM/autofocus curves, and uniformly gauge-corrected final endpoints for all four methods. No JRM convergence curve or time-axis trajectory is inferred. Main-manuscript figures remain unchanged.

Validated 6,870 finite per-patient observations, n=30 at every checkpoint, and exact agreement with the repository RPE function. The geometry-bridge cohort mean first reaches RPE <=0.5 mm at 30 completed updates, versus 39 for image-linear. Both show transient increases, so the comparison does not establish monotonic convergence. These are observed step counts, not matched per-step computational costs or a warm-start ablation. No reconstruction or inference was rerun.


2026-09-09: The new full-history audit exposed an inherited image-linear bridge RPE discrepancy. Independent recomputation from all 30 saved final poses gives mean 0.41450201374681783 mm and cohort SD 0.16697219432361526 mm; float32/float64 and final/history readout checks exclude a numerical-precision or last-iterate discrepancy. Corrected the active Results sentence and Table 4 from 0.42 to 0.41 mm (SD remains 0.17), and synchronized the deferred template. The original provenance of the inherited 0.42 value is unresolved; no alternative documented current-cohort metric was identified. Voxel pitch 0.42 mm and all other table values, equations, algorithm and references remain unchanged. Regenerated PDF/Word outputs with this correction.


2026-09-09: At the user's request, integrated panel (a) of the archived convergence comparison as standalone Figure 7 in the bridge ablation, following Table 4. Added a descriptive Results comparison: cohort-mean RPE first reaches <=0.5 mm after 30 completed updates for the geometry bridge and 39 for the image-linear bridge. Caption specifies the same 30 patients and inference settings, zero-mean gauge, logarithmic vertical axis, mean and across-patient SD, and initial/complete-update indexing. Discussion now cites both the endpoint table and convergence figure for the training-path interpretation. No monotonicity, universal speed advantage, elapsed-time gain or warm-start causal claim is introduced.

New assets fig_bridge_convergence.pdf/png are reproduced by scripts/fig_bridge_convergence_20260909.py from the existing audited per-patient CSV only. Their shaded bands use cohort SD (divisor n), matching manuscript tables. Verified 30 paired patients at each of 51 states, existing aggregate means, final RPE and the 30/39 update milestones. No reconstruction or inference was rerun. Figure provenance: convergence_20260909/fig_bridge_convergence_provenance_20260909.json.

Synchronized active and deferred TeX sources and both Word reference maps; existing Figures 1–6 and all table values/equations/algorithm/references remain unchanged. Updated deferred completion checks to seven figures and pinned the new assets. Rebuilt and visually checked TeX and Word Figure 7 on page 12; both outputs remain 15 pages. Seven figures, five current result tables and resolved references are verified; no overfull boxes or undefined citations/references. The original docs/arxiv/main.tex is untouched. Backup: /tmp/fm3d_bridge_figure_integration_20260909_134637/.


2026-09-09: Following the user's editorial correction, removed the detailed image-linear bridge paragraph immediately after the Discussion opening. The opening now proceeds directly to JRM-ADM and learned-autofocus comparisons, then computational cost. Placed a single concise ablation sentence after cost and before limitations, confirming the advantage of modelling motion reduction through acquisition geometry over simple image-linear interpolation in reconstruction quality and motion accuracy, with Table 4/Figure 7 references. Removed the repeated nonlinear-projector, endpoint-control and pose-fitting mechanism explanation from Discussion; Methods/Results retain the detailed evidence.

Author preference: evaluate every local revision against the full manuscript's narrative and section organization; supporting bridge ablation findings should be modest and late in Discussion rather than interrupting the opening or repeating the contribution argument. Synchronized the deferred template and moved its pending motion-estimator-ablation summary alongside the late bridge statement, so final integration will preserve the same comparison-first organization. Only Discussion changed in both source versions; all other manuscript text, figures and numeric results remain unchanged. Rebuilt PDF/Word and visually checked the late Discussion in both outputs (15 pages, seven figures, five result tables); no overfull boxes or unresolved references. Backup: /tmp/fm3d_late_bridge_discussion_20260909_140232/.


2026-09-09: Latest author direction supersedes the late-Discussion bridge placement: removed the bridge-ablation interpretation entirely from Discussion and placed a concise implication after Figure 7 in Results/Ablation. The sentence identifies the benefit of modelling motion reduction through acquisition geometry over voxel-wise interpolation between shared endpoints. Kept the figure, numerical results and Methods definition. Synchronized active/pending sources, rebuilt PDF/Word and checked text, layout and references. Future edits should keep this supporting bridge interpretation in the ablation section to preserve Discussion flow.

The user also authorized stopping GPU0 JRM-ADM retraining and evaluating the authors' released weights while recording stepwise RPE. Training-only processes were terminated with existing checkpoints preserved. New evaluation outputs/provenance are separate in data/jrm_released_weights_test30_20260909/. Existing manuscript JRM numbers and its retrained-prior description remain tied to their original completed cohort until the new full-cohort evaluation is available; they must be revised together, including training-source and unknown patient-overlap disclosure, when replacing that baseline.


2026-09-09: Strengthened the bridge interpretation after Figure 7 in Ablation at the author's request. Connected physically grounded reduced-motion intermediate states and velocity targets to the motion-reduction task at inference, and interpreted the lower late-stage RPE as support for finer image refinement and pose estimation. The text presents a supported mechanism interpretation, without claiming that the simulated training path is identical to the fixed-data inference trajectory or that RPE directly measures image-update direction. Synchronized the pending template and checksum pins. Backup: /tmp/fm3d_bridge_implication_20260909_142959/
Rebuilt TeX PDF, Word and Word proof PDF; verified the revised paragraph in both outputs and no overfull boxes or undefined references.


2026-09-09: Matched Figure 5 to Figure 3 at the author's request. The discrepancy was a different first patient (p14 versus p00), while both second cases were p16 with central slices. Figure 5 now shows p00/p16 at axial z=128 and coronal y=128, preserving the 40/420 HU window. Copied all 12 common image panels losslessly from Figure 3; retained the four p16 baseline panels exactly. Exported the four p00 baseline slices from existing saved autofocus/JRM reconstructions using the original 200-step masked rigid alignment, with patient/motion pairing verified. No baseline inference or training was rerun. Figure 5 first-case labels are 23.44/0.550, 28.14/0.668, 31.42/0.960, and 36.41/0.982. Figure 3 and cohort statistics are unchanged. Figure 5 caption now explicitly links identical patients and slices; Figure 6 retains p14 and is correctly described as an additional test patient. Checked that the displayed contrast/streak observations remain supported.

Reproducible export and rendering: scripts/export_fig5_p00_panels_20260909.py and match_figure5_to_figure3.py, with cached slices, source hashes and matching audit in figure5_matched_20260909/. The existing label-refresh script invokes the matching renderer to prevent reversion. Synchronized the pending manuscript template and checksums. Backup: /tmp/fm3d_fig5_match_fig3_20260909_143340/.
Rebuilt TeX PDF, Word and Word proof PDF (15 pages each); checked Figure 5 rendering, patient-specific metric labels and both revised captions. No overfull boxes or undefined references. Original manuscript source and Figure 3 assets remain unchanged.


2026-09-09: Integrated the completed paired 30-patient motion-estimation-scheme ablation from reviewed templates after 60 new spline runs and the 30 archived hash-MLP controls passed frozen-input validation. Used validation-selected spline learning rates, cohort standard deviations (divisor n, consistent with the main tables) and paired differences. Regenerated PDF/Word and verified seven figures, six result tables, sixteen references and resolved references. Audit and original outputs: pending_motion_scheme_20260909/.


2026-09-09: Prepared the author-requested adoption of Akima+GD throughout the paper and removal of the motion-estimator ablation. Main geometry/Akima test30 data are reused; Tables 1–3, all paired comparisons, runtime (9.1 min from 29 isolated records), method text/algorithm and Figures 2–6 have been revised in akima_revision_20260909/stage/. Its PDF/Word are explicitly marked working revisions. Current complete active PDF is retained until the matched image-linear/Akima test30 finishes; old hash bridge results are not mixed into the new protocol. The new queue runs on idle GPUs 0/1, preserving completed runs. A postprocessing import-path issue was corrected; completed p01 was reused and interrupted p00 was archived before rerun. The pinned completion worker finalizes Table 4 and Figure 7, checks the complete cohort and PDF/Word, and promotes the entire Akima manuscript together. See akima_revision_20260909/status.json and data/linbridge_akima_test30_20260909/status.json.


2026-09-09: At the author's request, adopted the prepared Akima+GD working revision into the active manuscript before the matched image-linear/Akima cohort finishes. Abstract, contributions, Methods, Algorithm 1, main numerical results, Figures 2–6 and runtime now consistently use Akima (37.12 dB, 0.980 SSIM, 0.27 mm RPE, 9.1 min). Removed the motion-estimator comparison ablation. The title-page working notice and Ablation placeholder explicitly identify the pending bridge comparison; the historical hash bridge table and convergence figure are not rendered.

Preserved all JRM numeric table rows and its existing baseline/protocol description exactly. The author chose to retain that comparison and to add only the JRM–FM interpretation, without reporting the three-case prior-only diagnostic. Added one Introduction sentence explaining that the underlying anatomy stays fixed during bridge supervision. Added a Discussion paragraph after the existing JRM comparison: denoised predictions with attenuated low-contrast boundaries can oppose their recovery through the quadratic prior anchor, whereas the proposed increment learns motion-induced changes relative to fixed anatomy and acts on the image retained after measurement-driven refinement. This is a mechanism interpretation, not evidence that previously recovered structures were erased during the actual joint trajectory. No diagnostic experiment, new baseline result, gamma claim, or inference rerun was added.

Verified the mechanism against the local released sampler/objective and https://arxiv.org/html/2504.14033v8; local supporting diagnostic and prior discussion remain in data/jrm_prior_soft_tissue_20260909/report.md and akima_revision_20260909/narrative_revision_20260909.md. The author decision supersedes the earlier editorial publication hold without resolving or relabeling historical gamma provenance. PDF and Word were rebuilt; Word proof conversion required execution outside the sandbox. Checked six figures, four result tables plus Algorithm 1, three equations, fourteen references, Word reference numbering, unchanged JRM rows/protocol and resolved citations. TeX PDF has 15 pages and Word proof has 14; Introduction, pending ablation and Discussion were visually inspected. Original docs/arxiv/main.tex is unchanged. Full pre-adoption active/staged/template/rollback backups and audit are in akima_revision_20260909/active_adoption_20260909_160923/. Subsequent result integration must use the updated template and pins.


2026-09-09: Read the entire active Akima manuscript and revised its narrative at the author's request, with independent full-manuscript and prior-evidence reviews. The previous standalone soft-tissue Discussion paragraph is removed; the existing JRM comparison now integrates the displayed contrast deficit, an accurately scoped observation from the released denoiser on Gaussian-corrupted motion-free reference CTs, the quadratic prior penalty, and the proposed motion-induced velocity supervision. The observation identifies ventricular/sulcal contrast attenuation without projection fitting or motion estimation; it is not presented as a traced loss of previously corrected structures or as causal isolation of the retrained cohort baseline. No new diagnostic section, table or figure was added, and no inference was rerun.

Introduction now states the observed soft-tissue recovery limitation under our evaluation and connects it to the image target supplied by the prior before introducing the geometry bridge. Simplified the general prior/DPS transition and removed repeated descriptions of the same anatomical reference and training target. Discussion opens with the meaning of the joint image/motion and analytic-output evidence, instead of repeating the learning/inference pipeline. Consolidated the JRM interpretation, removed repeated component-error narration, and streamlined autofocus and runtime discussion while retaining the verified JRM 1,050/550 schedule and shared pose warm starts. Abstract and Conclusion were tightened around the method, evaluated outcomes and runtime. The shorter conclusion now fits on one TeX page.

Methods, Experimental setup, all Results text, six figure blocks/assets, four result tables, three equations, Algorithm 1, and fourteen bibliography entries are unchanged. This includes all existing JRM numerical results and its retrained-prior protocol description. The pending image-linear/Akima result remains explicitly unfilled. Rebuilt and checked PDF and Word proof (14 pages each), reference maps, citations, figures/tables and layout. No overfull boxes or unresolved references; the existing external algorithm.sty encoding warning is unchanged. Active/deferred sources and rollback/input pins are synchronized. Original docs/arxiv/main.tex is unchanged. Backup, full-source diff and review record: akima_revision_20260909/narrative_polish_20260909_162615/.


2026-09-09: Following the author's correction, restored the entire Introduction exactly to the text preceding narrative_polish_20260909_162615. Retained the polished Abstract, other Discussion paragraphs and Conclusion. Replaced only the JRM Discussion paragraph: it now begins directly with the prior's tendency to smooth weak tissue differences, cites the same behavior reported in the original JRM paper, and notes visible contrast loss in the present 360-view reconstructions despite denser angular sampling than the published 20/60-view experiments. Connected the quadratic penalty toward the denoised prediction to the proposed motion-induced velocity supervision. Removed all GT/prior-check descriptions and released-versus-retrained diagnostic commentary from the manuscript.

Verified the literature statement in https://arxiv.org/html/2504.14033v8, Results III-D1: the authors attribute subtle low-contrast structural inconsistencies to network oversmoothing and suppression of anatomical variation. The 360-view observation is not presented as a controlled view-count experiment or as proof that additional views have no benefit. No existing results, baseline protocol, figures, tables, equations or algorithm changed. Both PDF and Word proofs rebuilt (14 pages), checked for references and layout; active/template/rollback pins synchronized. Original docs/arxiv/main.tex unchanged. Backup and audit: akima_revision_20260909/intro_restore_discussion_20260909_164247/.


2026-09-09: Applied the five author-approved prose refinements from elegance_review_20260909.md: CG initialization, autofocus cohort gains, anatomical-detail recovery wording, concise JRM penalty explanation, and autofocus motion-condition placement. Matched Figure 5 to Figure 3 at 0.92\textwidth while preserving aspect ratios and original figure assets. Both PDF and Word proof have 14 pages; figure widths and page layout verified. Introduction, baseline methods and all result tables are unchanged. Updated the active publication, deferred template, pins and rollback baseline; final completion worker remains stopped. Backup and audit: elegance_figures_20260909_165712/receipt.json.


2026-09-09: Latest author direction restores a focused motion-estimator ablation using the completed paired Akima+GD and cubic B-spline+RMSprop cohorts. Added settings, a two-row Table 4 in the working revision, and a brief Discussion interpretation: the FM framework retains its advantage over both evaluated baselines with the adapted JRM-style B-spline scheme. Representation, control count and optimization schedule vary jointly; the prior, patient/motion pairs, objective, sampled-view sequence and image refinement are shared. Recomputed all 60 RPEs and verified checkpoint/source hashes and validation chronology in bspline_estimator_ablation_20260909/evidence_audit.json. No archived hash row, new inference or training was added. Existing Introduction, JRM baseline/results and Figure 3/5 widths are preserved. Cost is currently Table 5; after the matched image-linear bridge completes, bridge/motion/cost tables are 4/5/6. PDF and Word proof have 15 pages; compact Word tables and captions stay together. Active outputs, deferred templates, finalizer counts/reference maps, pins and rollback baseline updated; completion worker remains stopped. Backup: bspline_integration_20260909_170150/receipt.json.


2026-09-09: Applied the author-approved claim/evidence review except item 2 (JRM protocol, handled in another prompt). Reframed contributions as geometry-path/tangent design, blind joint integration, and evaluated comparative performance across two estimators; replaced first/SOTA claims with concrete contributions and evaluated-baseline scope. Added a short FMCT related-work sentence and reference 15 while preserving all prior citation numbers. Clarified the conceptual objective and inference-time schedule, specified no added projection noise and shared PSNR/SSIM/RPE/gauge conventions, separated the ablation questions, and focused the Discussion FM sentence on motion-induced training changes. All result tables, JRM baseline methods, figure assets and Figure 3/5 widths are preserved. PDF has 16 pages; Word proof has 15. Both build/reference/layout checks passed. Updated active artifacts, deferred template, reference-count check, pins and rollback baseline. No new experiments or completion worker started. Backup and source diff: claim_scope_20260909_172224/.


2026-09-09: Reviewed the entire manuscript for abrupt introductions and transitions. Restored the Introduction learned-prior paragraph by moving Shi et al. [15] to the existing Discussion comparison of training paths; clarified the JRM training-task transition, removed repeated inference and contribution phrasing, explicitly introduced the proposed estimator ablation, and condensed redundant runtime discussion. All Results text, tables, figures, equations, algorithm, bibliography, JRM protocol and JRM runtime counts are unchanged. Rebuilt and visually checked PDF (16 pages) and Word proof (15 pages). Review and before/after diff: akima_revision_20260909/transition_review_20260909_181734/editorial_review.md.


2026-09-09: Completed the matched image-linear/Akima test30 integration. Added Table 4 (linear 35.53 dB / 0.968 / 0.40 mm; geometry 37.12 / 0.980 / 0.27 mm) and Figure 7 (RPE ≤0.5 mm after 30 vs 38 updates). Each primary metric favored geometry in 28/30 pairs. Updated Abstract, third contribution, Discussion and Conclusion with scoped bridge evidence; removed the working notice. Preserved the latest Intro flow, all pre-existing results, JRM protocol and figure sizes. PDF and Word proof checked. Audit and before/after diff: akima_revision_20260909/bridge_completion_20260909_202558/completion_review.md.


Author narrative feedback (2026-09-09T20:50:46.546282+09:00): restored an explicit However transition and the potential conflict between Gaussian-denoising predictions and motion-directed correction, emphasizing low-contrast soft-tissue recovery. Expanded Discussion to interpret the geometry bridge as training aligned with physical correction and the estimator swap as evidence of FM robustness across the two tested schemes. Removed Shi et al. (former reference 15) entirely; this supersedes the earlier instruction to retain that reference. Numerical results, Methods/setup, figures, tables, algorithm and equations are unchanged. Rebuilt and visually checked PDF (17 pages) and Word proof (16 pages), with 14 resolved references. Active artifacts, completed template and build pins are synchronized. Detailed diff, prior files and receipt: akima_revision_20260909/author_narrative_feedback_20260909_204209/.


SOTA framing restored (2026-09-10T09:15:01.260007+09:00): at the author's request, restored state-of-the-art image quality and motion accuracy in the Abstract, third contribution and Conclusion, with the 360-view evaluation and learned-autofocus/JRM-ADM comparison specified in the surrounding sentence. This supersedes the earlier removal of SOTA phrasing. Preserved the latest However/soft-tissue motivation, physical-bridge and estimator-robustness interpretation, all numeric values, figures, tables and the 14-reference bibliography. Rebuilt and visually checked PDF (17 pages) and Word proof (16 pages); synchronized active artifacts, template and build hashes. Backup, exact source diff and receipt: akima_revision_20260909/sota_framing_20260910_091230/.


2026-09-10: Clarified that 1000 is the initial GD step size for inference-time pose fitting, whose objective is the mean squared projection residual. Renamed the Akima/B-spline optimizer hyperparameters to pose-fitting step-size parameters. Reserved learning-rate terminology for network training. Values, schedules, results and narrative unchanged. PDF/Word rebuilt and inspected; backup and diff in akima_revision_20260909/pose_step_size_20260910_091929/.
