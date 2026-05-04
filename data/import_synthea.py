from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zipfile import ZipFile

import pandas as pd
import requests


SYNTHEA_CSV_SAMPLE_URL = (
    "https://synthetichealth.github.io/synthea-sample-data/downloads/"
    "synthea_sample_data_csv_apr2020.zip"
)


def _to_datetime(value: Any) -> Optional[datetime]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except Exception:
        pass
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt)
        except Exception:
            continue
    return None


def _to_date_str(value: Any) -> str:
    dt = _to_datetime(value)
    return dt.strftime("%Y-%m-%d") if dt else ""


def _age_from_birth(birth_date_text: Any) -> int:
    dt = _to_datetime(birth_date_text)
    if not dt:
        return 0
    today = date.today()
    born = dt.date()
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


def _gender_to_cn(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text == "M":
        return "男"
    if text == "F":
        return "女"
    return text


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _pick_latest(df: pd.DataFrame, patient_col: str, date_col: str) -> Dict[str, pd.Series]:
    if df.empty:
        return {}
    df = df.copy()
    df["_dt"] = df[date_col].apply(_to_datetime)
    df = df.sort_values("_dt")
    result: Dict[str, pd.Series] = {}
    for pid, group in df.groupby(patient_col):
        result[str(pid)] = group.iloc[-1]
    return result


def _load_synthea_tables(extracted_dir: Path) -> Dict[str, pd.DataFrame]:
    csv_root = extracted_dir
    for nested in extracted_dir.iterdir():
        if nested.is_dir() and (nested / "patients.csv").exists():
            csv_root = nested
            break

    tables = {
        "patients": _safe_read_csv(csv_root / "patients.csv"),
        "encounters": _safe_read_csv(csv_root / "encounters.csv"),
        "conditions": _safe_read_csv(csv_root / "conditions.csv"),
        "observations": _safe_read_csv(csv_root / "observations.csv"),
        "medications": _safe_read_csv(csv_root / "medications.csv"),
    }
    return tables


def _extract_vitals_and_labs(observations: pd.DataFrame, patient_id: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    if observations.empty:
        return {}, {}

    rows = observations[observations["PATIENT"].astype(str) == patient_id].copy()
    if rows.empty:
        return {}, {}

    rows["_dt"] = rows["DATE"].apply(_to_datetime)
    rows = rows.sort_values("_dt")

    vital_keywords = {
        "systolic blood pressure": "blood_pressure_systolic",
        "diastolic blood pressure": "blood_pressure_diastolic",
        "heart rate": "heart_rate",
        "body temperature": "temperature",
        "respiratory rate": "respiratory_rate",
        "oxygen saturation": "oxygen_saturation",
    }

    raw_vitals: Dict[str, str] = {}
    labs: Dict[str, str] = {}
    for _, row in rows.iterrows():
        desc = str(row.get("DESCRIPTION", "")).strip().lower()
        value = str(row.get("VALUE", "")).strip()
        unit = str(row.get("UNITS", "")).strip()
        if not desc or not value:
            continue
        final_value = f"{value} {unit}".strip()
        matched = False
        for keyword, key in vital_keywords.items():
            if keyword in desc:
                raw_vitals[key] = final_value
                matched = True
                break
        if not matched:
            labs[str(row.get("DESCRIPTION", "")).strip()] = final_value

    vital_signs: Dict[str, str] = {}
    systolic = raw_vitals.get("blood_pressure_systolic")
    diastolic = raw_vitals.get("blood_pressure_diastolic")
    if systolic or diastolic:
        vital_signs["blood_pressure"] = f"{systolic or ''}/{diastolic or ''}".strip("/")
    if raw_vitals.get("heart_rate"):
        vital_signs["heart_rate"] = raw_vitals["heart_rate"]
    if raw_vitals.get("temperature"):
        vital_signs["temperature"] = raw_vitals["temperature"]
    if raw_vitals.get("respiratory_rate"):
        vital_signs["respiratory_rate"] = raw_vitals["respiratory_rate"]
    if raw_vitals.get("oxygen_saturation"):
        vital_signs["oxygen_saturation"] = raw_vitals["oxygen_saturation"]

    # 截断，避免单条记录过长
    if len(labs) > 10:
        labs = dict(list(labs.items())[:10])

    return vital_signs, labs


def build_records_from_synthea(tables: Dict[str, pd.DataFrame]) -> List[Dict[str, Any]]:
    patients = tables["patients"]
    encounters = tables["encounters"]
    conditions = tables["conditions"]
    observations = tables["observations"]
    medications = tables["medications"]

    if patients.empty:
        return []

    latest_encounter = _pick_latest(encounters, "PATIENT", "START")
    earliest_encounter: Dict[str, pd.Series] = {}
    if not encounters.empty:
        temp = encounters.copy()
        temp["_dt"] = temp["START"].apply(_to_datetime)
        temp = temp.sort_values("_dt")
        for pid, group in temp.groupby("PATIENT"):
            earliest_encounter[str(pid)] = group.iloc[0]

    records: List[Dict[str, Any]] = []
    for _, p in patients.iterrows():
        pid = str(p.get("Id", "")).strip()
        if not pid:
            continue

        condition_rows = conditions[conditions["PATIENT"].astype(str) == pid] if not conditions.empty else pd.DataFrame()
        diagnosis = (
            condition_rows.get("DESCRIPTION", pd.Series(dtype=str))
            .dropna()
            .astype(str)
            .str.strip()
            .loc[lambda s: s != ""]
            .drop_duplicates()
            .tolist()
        )[:8]

        symptoms = diagnosis[:3]

        med_rows = medications[medications["PATIENT"].astype(str) == pid] if not medications.empty else pd.DataFrame()
        meds = (
            med_rows.get("DESCRIPTION", pd.Series(dtype=str))
            .dropna()
            .astype(str)
            .str.strip()
            .loc[lambda s: s != ""]
            .drop_duplicates()
            .tolist()
        )[:5]

        vital_signs, lab_results = _extract_vitals_and_labs(observations, pid)

        first_enc = earliest_encounter.get(pid)
        last_enc = latest_encounter.get(pid)
        admission_date = _to_date_str(first_enc.get("START")) if first_enc is not None else ""
        discharge_date = _to_date_str(last_enc.get("STOP")) if last_enc is not None else ""
        chief_complaint = ""
        if last_enc is not None:
            chief_complaint = str(last_enc.get("REASONDESCRIPTION", "") or last_enc.get("DESCRIPTION", "")).strip()

        clinical_course = (
            f"患者共记录 {0 if condition_rows.empty else len(condition_rows)} 条诊断，"
            f"{0 if med_rows.empty else len(med_rows)} 条用药信息。"
        )
        treatment = "；".join(meds) if meds else "按临床评估执行标准治疗"
        discharge_plan = "遵医嘱复诊，持续监测症状与关键指标。"

        record = {
            "patient_id": pid,
            "name": f"{str(p.get('FIRST', '')).strip()} {str(p.get('LAST', '')).strip()}".strip(),
            "age": _age_from_birth(p.get("BIRTHDATE")),
            "gender": _gender_to_cn(p.get("GENDER")),
            "admission_date": admission_date,
            "discharge_date": discharge_date,
            "diagnosis": diagnosis,
            "chief_complaint": chief_complaint,
            "symptoms": symptoms,
            "vital_signs": vital_signs,
            "lab_results": lab_results,
            "treatment": treatment,
            "clinical_course": clinical_course,
            "discharge_plan": discharge_plan,
        }
        records.append(record)

    return records


def download_and_extract(url: str, zip_path: Path, extract_dir: Path, force: bool = False) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    if force or not zip_path.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        zip_path.write_bytes(response.content)

    with ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并导入 Synthea 样本数据")
    parser.add_argument(
        "--url",
        default=SYNTHEA_CSV_SAMPLE_URL,
        help="Synthea 数据压缩包 URL",
    )
    parser.add_argument(
        "--workdir",
        default="data/external/synthea",
        help="下载和解压目录",
    )
    parser.add_argument(
        "--output",
        default="data/raw/synthea_records.json",
        help="转换后输出 JSON 路径",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="限制输出条数（0 表示不限制）",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="强制重新下载",
    )
    args = parser.parse_args()

    workdir = Path(args.workdir)
    output_path = Path(args.output)
    zip_path = workdir / "synthea_sample.zip"
    extract_dir = workdir / "unzipped"

    download_and_extract(args.url, zip_path, extract_dir, force=args.force_download)
    tables = _load_synthea_tables(extract_dir)
    records = build_records_from_synthea(tables)

    if args.limit > 0:
        records = records[: args.limit]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"导入完成，共 {len(records)} 条记录。输出文件：{output_path}")


if __name__ == "__main__":
    main()
