# 현재 원고와 빌드 경로

## 2026-11-03: 별도 TMI 원고

TMI 형식의 새 버전은 [../tmi/main_tmi.tex](../tmi/main_tmi.tex)에서 편집한다.
[검토 PDF](../tmi/main_tmi.pdf)와 [검토 표시를 뺀 PDF](../tmi/main_tmi_clean.pdf)를
별도로 생성하며, 이 폴더의 영어 교정·임상 추가본은 그대로 보존한다.
새 버전은 MP neural geometry calibration 논문을 인용하고 현재 구현의 hash-MLP
방법을 설명한다. 최신 저자 요청에 따라 기존 37.12 dB 수치와 그림을 유지하고,
제안 결과를 8-level hash-MLP 추정으로 얻었다는 작성 가정으로 본문을 정리했다.
실제 실행 출처는 TMI provenance에 보존하며 새 GPU 실험은 수행하지 않았다.
출처·설정 차이·재빌드 방법은 [TMI README](../tmi/README.md)를 따른다.

## 2026-11-03: TMI 목표 임상 비교 구성

[main_rev_clinical.docx](main_rev_clinical.docx)와 [PDF](main_rev_clinical.pdf)를
TMI·MIA의 실측 데이터 평가 설계와 대조해 갱신했다. Table 6은 정상 학습 8 scans와
모션 개발평가 7 scans의 역할·획득 조건을 구분한다. Figure 7은 각 case의
axial·sagittal을 유지하면서 Uncorrected FDK / Motion + FM (proposed) /
Estimated-pose FDK의 세 출력을 이 순서로 비교한다. 저자의 후속 확인에 따라 장비는
Dentium bright CT로 명시하고, 정상 학습군과 모션 평가군 사이에 환자 중복이 없음을
반영했다. FM-only는 메인 그림에서 제외했다. 모든 추가·수정 문구와 새 표는 빨간색이다.

Preuhs TMI 2020의 실측 투영 유지·기하 교란 선례, Thies TMI 2025의 투영 landmark
보조 평가, Lu MIA 2024의 무참조 임상 구조 평가를 방법·고찰에 반영했다.
문헌별 확인 범위는 [TMI](tmi_clinical_review_20261103/literature_tmi.json)와
[MIA](tmi_clinical_review_20261103/literature_mia.json),
전체 7건의 영상 대조는 [내부 검토 PDF](tmi_clinical_review_20261103/all_seven_controls.pdf)에 있다.
이 내부 자료는 이전 네 출력 비교를 보존한 것으로 현재 메인 그림의 세 열과 구분한다.
문헌 요점과 후속 비교 실험의 우선순위는
[한국어 검토 메모](tmi_clinical_review_20261103/comparison_design_ko.pdf)에 정리했다.
임상 외부기법 비교·판독 결과는 새로 생성하지 않았다. 현재 문서는 영어 교정본 기반의
검토용 조판이며 TMI 투고용 2단·10쪽 최종본은 아니다.
이전 3열 버전은 [백업](clinical_addition_20261029/archive/before_tmi_clinical_20261103/)에 있다.

## 2026-10-29: 영어 교정본에 임상 결과 추가

저자가 올린 [main_rev.docx](main_rev.docx)의 영어 교정을 반영한 임상 추가본은
[main_rev_clinical.docx](main_rev_clinical.docx), 확인용 PDF는
[main_rev_clinical.pdf](main_rev_clinical.pdf)다. 원본 교정 이력은 `main_rev.docx`에
보존하고, 추가본에서는 이를 수락한 뒤 정상 8건 fine-tuning 설정과 대표 실측
모션 2건의 Figure 7을 추가했다. 기존 수식·표·그림은 유지했다.
후속 요청에 따라 Figure 7은 각 case의 axial·sagittal 단면을 모두 보여주며,
추가·수정한 본문·제목·캡션은 검토용 빨간색으로 표시한다.

이번 추가본은 Word 교정본에서 직접 작성했으므로 아래의 기존 `main.tex` 및
자동 생성 `main.docx`와 별도다. 기존 TeX 빌드로 새 영어 교정과 임상 추가 내용을
덮어쓰지 않는다. 다음 편집은 이 차이를 확인한 뒤 진행한다.
선정 근거, 재생성 스크립트와 검증 기록은
[clinical_addition_20261029](clinical_addition_20261029/README.md)에 있다.

## 기존 TeX 원고

2026-09-10 저자 지시에 따라 `main_restructured.pdf`를 메인으로 승격했다.
현재 편집 원본은 [main.tex](main.tex), 배포 PDF는 [main.pdf](main.pdf)다.
앞으로 첨삭은 **이 `main.tex`를 직접 수정**한다.

```sh
python docs/arxiv/build_main.py
```

위 명령은 TeX를 컴파일하고 참조·조판 오류를 검사한 뒤 다음 호환 경로의
TeX/PDF와 사용 그림을 갱신한다. 어느 작업 디렉터리에서든 실행할 수 있다.

- `codex_review/arxiv_by_codex/main_by_codex.tex` / `.pdf`
- `codex_review/arxiv_by_codex/restructured_draft_20260910/main_restructured.tex` / `.pdf`

호환 경로의 TeX는 편집 원본이 아니다. 이전 `build_draft.py`도 같은 메인 빌드로
위임하므로 과거 원고나 section fragment가 최신 첨삭을 덮어쓰지 않는다.

편집 가능한 Word 파일은 [main.docx](main.docx)다. 2026-09-14 최종 PDF의 본문,
표·수식·참고문헌과 Figure 3 강조를 포함한 최신 그림으로 갱신했다.
TeX/PDF를 수정한 뒤 아래 명령으로 Word도 갱신한다.

```sh
/home/mirlab/anaconda3/envs/flow_matching/bin/python docs/arxiv/make_docx.py
```

변환에는 `python-docx`, Pandoc, `pdftoppm`이 필요하다. 다른 환경에서는 해당 도구가
설치된 Python을 쓰고, 필요하면 `PANDOC` 환경변수로 실행 파일을 지정한다.
변환기는 현재 원고에서 참조 번호를 읽고 그림 PDF를 새로 변환하며, TeX/PDF는
변경하지 않는다. 표와 수식은 Word에서 직접 편집할 수 있다.
`main_by_codex.docx`, `main_restructured.docx`도 함께 동기화한다.
기존 `make_docx_by_codex.py`는 이 변환기로 위임한다. 중간 산출물과 구조 검증
기록은 `word_build/`에 저장한다.

Figure 2의 편집 원본은 `codex_review/arxiv_by_codex/fig_method_by_codex.py`다.
저장소 루트에서 이 스크립트를 실행하면 `docs/arxiv/fig1_method.{pdf,png,svg}`를
생성한다. 이후 위 메인 빌드로 원고와 호환 PDF를 갱신한다.

Figure 3의 편집 원본은
`codex_review/arxiv_by_codex/combined_fig3_fig5_20260910/make_combined.py`다.
`--figure-only --output-dir docs/arxiv` 옵션으로 그림만 갱신한다
(PyMuPDF 필요; 로컬 도구 경로는 `PYTHONPATH=/tmp/fm3d_pdf_tools`).
Proposed 그룹과 두 출력 열의 제목·수치는 파란색 및 볼드체로 강조하며,
CT 패널 픽셀과 수치는 원본에서 그대로 가져와 검증한다.

저자 지시에 따라 Conclusion 뒤 부록과 별도의 denoised-prediction 진단 섹션은
두지 않는다. 확인된 prior--data-fidelity 경쟁 경향은 Discussion에서 간결하게
언급한다. 메인 빌드는 본문 그림 여섯 개를 동기화하며, 기존 진단 자료와 구현
설정 검증 기록은 편집 이력에 보관한다.

## 이어서 지킬 편집 기준

- Geometry bridge는 이 논문의 학습 경로 명칭으로 유지한다. 개별 시뮬레이션
  경로와 모집단이 유도하는 확률 경로, 학습용 `x_t`와 추론의 final iterate를 구분한다.
- Motion-free FDK는 학습 경로의 끝점이다. 영상 평가 reference는 ground-truth CT이며,
  true-pose FDK는 동일한 motion-corrupted scan을 실제 자세로 재구성한 결과다.
- 회전은 axis–angle representation의 rotation vector다. RPE는 detector mm 단위이며,
  pose 평가는 GT fitting 없이 결정하는 공통 rigid transform으로 정규화한다.
- 10 mm / 10°는 성분별 제어점 샘플링 구간의 명목상 폭이다. 실제 peak-to-peak
  motion이나 Thies 대비 물리적 진폭 두 배를 뜻하지 않는다.
- Learned prior는 업데이트 연산자로 정의한다. 알려진 scalar regularizer, 정확한
  posterior sampler, 정확한 TV proximal map, 전체 루프의 수렴 보장을 가정하지 않는다.
- 실험 결과와 구현 조건을 유지하며, 관찰된 성능과 원인에 대한 해석을 구분한다.
  표는 관련 결과 그림보다 먼저 배치한다.
- **2026-09-11 저자 확인:** JRM-ADM의 denoised prediction이 soft-tissue blur를
  선호하고, 이에 대한 quadratic penalty가 data-fidelity 해와 경쟁하여
  soft-tissue detail을 억제하는 현상은 분리실험으로 확인되었다. 이후 첨삭에서
  이를 단순한 가설이나 미검증 메커니즘으로 되돌리지 않는다.
  근거 출처와 서술 범위는 [프로젝트 편집 메모](EDITORIAL_MEMORY.md)를 따른다.

[문헌 대조 및 첨삭 기록](editorial_review_20260910/README.md)에 읽은 범위,
표현·수식 변경 이유, 수치 및 PDF 검증을 기록한다.

승격 이전의 arXiv·Codex·restructured 원고와 이전 README는
[before_restructured_promotion_20260910_162844](archive/before_restructured_promotion_20260910_162844)에 보관했다.
이전 실험 근거와 편집 이력은 해당 백업 및 기존 `docs/experiments/`에 남아 있다.
