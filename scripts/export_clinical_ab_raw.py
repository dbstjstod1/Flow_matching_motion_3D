"""Export the current TMI A/B comparison arrays losslessly for slice selection."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
COMPARISON = ROOT / "data/clinical_comparators/20261109_normal8_gpu1/comparison/report.json"
SELECTION = ROOT / "docs/tmi/provenance/clinical_slice_selection_20261110.json"
WANG = ROOT / "data/clinical_comparators/20261110_jrm_wang_gpu1/inference/jrm"
DEFAULT_OUT = ROOT / "data/clinical_raw_for_slice_selection/20261110_wang"
METHODS = (
    ("uncorrected_fdk", "01_uncorrected_fdk", "Uncorrected FDK"),
    ("autofocus", "02_learned_autofocus", "Learned autofocus"),
    ("jrm", "03_jrm_adm_wang", "JRM-ADM (Wang)"),
    ("proposed", "04_proposed", "Proposed"),
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Export destination is not empty: {output}")

    selection = json.loads(SELECTION.read_text())
    comparison = json.loads(COMPARISON.read_text())
    assert selection["source_report_sha256"] == sha256(COMPARISON)
    assert comparison["status"] == "completed"
    assert selection["planes"] == ["axial", "coronal"]
    assert len(selection["main_case_ids"]) == 2
    cases = {item["case_id"]: item for item in comparison["cases"]}
    prepared = []
    for case_index, case_id in enumerate(selection["main_case_ids"]):
        case = cases[case_id]
        label = "AB"[case_index]
        jrm_report_path = WANG / case_id / "report.json"
        jrm_report = json.loads(jrm_report_path.read_text())
        assert jrm_report["status"] == "completed"
        assert jrm_report["case_id"] == case_id
        assert jrm_report["data_weighting"] == "wang"
        assert jrm_report["prior_domain"] == case["prior_domain"]
        for key, stem, display in METHODS:
            record = case["volumes"][key]
            source = Path(record["path"])
            expected_sha = record["sha256"]
            if key == "jrm":
                record = jrm_report["outputs"]["volume_mu"]
                source = jrm_report_path.parent / record["file"]
                expected_sha = record["sha256"]
            assert sha256(source) == expected_sha, source
            array = np.load(source, mmap_mode="r", allow_pickle=False)
            assert array.shape == (256, 256, 256) and array.dtype == np.float32
            assert np.isfinite(array).all()
            array._mmap.close()
            prepared.append((label, case_id, key, stem, display, source, expected_sha))

    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "clinical-tmi-ab-raw-export.v1",
        "created_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "purpose": "Author selection of matched axial/coronal slices for current TMI Cases A/B",
        "source_comparison": {"path": str(COMPARISON), "sha256": sha256(COMPARISON)},
        "source_selection": {"path": str(SELECTION), "sha256": sha256(SELECTION)},
        "format": {"dtype": "<f4", "byte_order": "little-endian", "header_bytes": 0,
                   "shape_zyx": [256, 256, 256], "dimensions_xyz": [256, 256, 256],
                   "storage": "C order (z,y,x); x varies fastest", "units": "mm^-1",
                   "bytes_per_volume": 67108864, "window_mu": [0.0, 0.06],
                   "transformations": "None: no cropping, resampling, transpose, clipping, or intensity scaling",
                   "mhd_coordinates": "Local array coordinates, origin at voxel (0,0,0); identity direction, not patient LPS/RAS"},
        "cases": [],
        "volumes": [],
    }
    for label, case_id, key, stem, display, source, expected_sha in prepared:
        folder = output / f"Case_{label}_{case_id}"
        folder.mkdir(exist_ok=True)
        raw = folder / f"{stem}_256x256x256_float32le.raw"
        array = np.load(source, mmap_mode="r", allow_pickle=False)
        payload = np.ascontiguousarray(array, dtype="<f4")
        payload.tofile(raw)
        assert raw.stat().st_size == 67108864
        assert sha256(raw) == hashlib.sha256(payload.tobytes(order="C")).hexdigest()
        reread = np.memmap(raw, dtype="<f4", mode="r", shape=(256, 256, 256))
        assert np.array_equal(array.view(np.uint32), reread.view(np.uint32))
        z, y = (selection["cases"][case_id][axis] for axis in ("axial", "coronal"))
        plane_hashes = {
            "axial": hashlib.sha256(np.ascontiguousarray(reread[z]).tobytes()).hexdigest(),
            "coronal": hashlib.sha256(np.ascontiguousarray(reread[:, y, :]).tobytes()).hexdigest(),
        }
        spacing = cases[case_id]["prior_domain"]["spacing_xyz_mm"]
        mhd = raw.with_suffix(".mhd")
        mhd.write_text("\n".join([
            "ObjectType = Image", "NDims = 3", "BinaryData = True",
            "BinaryDataByteOrderMSB = False", "CompressedData = False",
            "TransformMatrix = 1 0 0 0 1 0 0 0 1", "Offset = 0 0 0",
            "ElementSpacing = " + " ".join(str(v) for v in spacing),
            "DimSize = 256 256 256", "ElementType = MET_FLOAT",
            "HeaderSize = 0", "ElementDataFile = " + raw.name, "",
        ]))
        manifest["volumes"].append({
            "case_label": f"Case {label}", "case_id": case_id, "method_key": key,
            "method": display, "raw": str(raw.relative_to(output)), "raw_sha256": sha256(raw),
            "mhd": str(mhd.relative_to(output)), "mhd_sha256": sha256(mhd),
            "source_npy": str(source), "source_npy_sha256": expected_sha,
            "spacing_xyz_mm": spacing, "bitwise_roundtrip_verified": True,
            "current_panel_sha256": plane_hashes,
        })
        reread._mmap.close()
        array._mmap.close()

    rows = []
    table = []
    for label, case_id in zip("AB", selection["main_case_ids"]):
        z, y = (selection["cases"][case_id][axis] for axis in ("axial", "coronal"))
        rows.append([label, case_id, z, y])
        table.append(f"| {label} | {case_id} | {z} / {z+1} | {y} / {y+1} |")
        manifest["cases"].append({"label": label, "case_id": case_id,
                                  "current_axial_z_0based": z, "current_coronal_y_0based": y,
                                  "prior_domain": cases[case_id]["prior_domain"]})
    with (output / "selection_template.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_label", "case_id", "axial_z_0based", "coronal_y_0based"])
        writer.writerows(rows)
    readme = """# Clinical Case A/B — 슬라이스 선택용 RAW

현재 TMI 본문에 사용하는 두 사례의 네 비교 방법을 저장했습니다.
각 Case 폴더의 파일 순서는 01 Uncorrected FDK, 02 Learned autofocus,
03 JRM-ADM (Wang 가중치 적용 재추론 완료본), 04 Proposed입니다.
논문에 표시하는 최종 JRM 출력을 사용하며 모든 방법은 동일한 저장 격자입니다.

## RAW 열기 설정

| 항목 | 값 |
|---|---|
| Width × Height × Depth | 256 × 256 × 256 |
| 자료형 | 32-bit floating point, little-endian |
| Header / offset | 0 bytes |
| Slice gap | 0 bytes |
| 복셀 간격 (x, y, z) | 0.7828125, 0.7828125, 0.7828125 mm |
| 배열 / 저장 순서 | (z, y, x), C order, x가 가장 빠르게 변함 |
| 단위 | 선감쇠계수 μ (mm⁻¹), HU 아님 |
| 권장 공통 display window | 0–0.06 (center 0.03, width 0.06) |
| 파일당 크기 | 67,108,864 bytes (64 MiB) |

전체 8개 RAW는 512 MiB입니다. 원래 수치를 비트 단위로 보존했으며,
음수나 window 바깥 값도 자르지 않았습니다. .mhd를 지원하는 뷰어에서는
동명 .mhd를 열면 크기·자료형·간격을 함께 읽을 수 있습니다.
.mhd 방향과 원점은 배열상의 로컬 좌표이며 환자 LPS/RAS 방향을 뜻하지 않습니다.
뷰어가 임의로 좌우·상하를 뒤집거나 재포맷하면 논문 방향과 다를 수 있습니다.

## 슬라이스 번호

논문과 Python은 0-based입니다. Axial은 volume[z, :, :], coronal은
volume[:, y, :]이며, 논문은 두 평면 모두 origin='upper'로 표시합니다.
뷰어에서 첫 슬라이스가 1이면 아래 1-based 숫자를 사용하세요.
Coronal을 뒤집어 표시하는 뷰어에서는 번호가 달라지므로 원래 y축 기준을 확인하세요.

| Case | Acquisition | 현재 axial (0-based / 1-based) | 현재 coronal (0-based / 1-based) |
|---|---|---|---|
""" + "\n".join(table) + """

선택 후 `selection_template.csv`의 axial_z_0based / coronal_y_0based를
수정하거나, Case별 선택 번호와 뷰어 번호가 0-based인지 1-based인지 알려주시면 됩니다.
CSV 수정만으로 원고가 자동 변경되지는 않습니다. 각 Case에서 네 방법에 같은
슬라이스를 적용합니다. 현재 원고의 슬라이스 선택은 이번 export에서 변경하지 않았습니다.

Python으로 읽는 예:

```python
import numpy as np
volume = np.fromfile('선택한파일.raw', dtype='<f4').reshape(256, 256, 256)
axial = volume[z, :, :]
coronal = volume[:, y, :]
```

원본 경로·해시·현재 그림 평면 해시·RAW 재읽기 검증 결과는 manifest.json에 있습니다.
"""
    (output / "README.md").write_text(readme)
    manifest["status"] = "completed"
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "completed", "output": str(output),
                      "raw_count": len(prepared), "total_raw_bytes": 67108864 * len(prepared)}))


if __name__ == "__main__":
    main()
