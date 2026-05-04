from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


def _norm(text: str) -> str:
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def _find_col(df: pd.DataFrame, aliases: Iterable[str]) -> Optional[str]:
    if df.empty:
        return None
    col_map = {_norm(col): col for col in df.columns}
    for alias in aliases:
        key = _norm(alias)
        if key in col_map:
            return col_map[key]
    for alias in aliases:
        key = _norm(alias)
        for norm_col, raw_col in col_map.items():
            if key and key in norm_col:
                return raw_col
    return None


def _safe_int(value: Any) -> int:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return 0
        return int(float(value))
    except Exception:
        return 0


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _read_csv_ci(folder: Path, candidates: List[str]) -> pd.DataFrame:
    if not folder.exists():
        return pd.DataFrame()
    files = {f.name.lower(): f for f in folder.glob("*.csv")}
    for name in candidates:
        key = name.lower()
        if key in files:
            return pd.read_csv(files[key], low_memory=False)
    # 按 stem 兜底
    stem_map = {f.stem.lower(): f for f in folder.glob("*.csv")}
    for name in candidates:
        stem = Path(name).stem.lower()
        if stem in stem_map:
            return pd.read_csv(stem_map[stem], low_memory=False)
    return pd.DataFrame()


def _kv_merge(
    table: pd.DataFrame,
    id_col_aliases: List[str],
    item_col_aliases: List[str],
    value_col_aliases: List[str],
    max_items: int = 12,
) -> Dict[str, Dict[str, str]]:
    if table.empty:
        return {}
    id_col = _find_col(table, id_col_aliases)
    item_col = _find_col(table, item_col_aliases)
    value_col = _find_col(table, value_col_aliases)
    if not id_col or not item_col or not value_col:
        return {}

    output: Dict[str, Dict[str, str]] = {}
    for _, row in table.iterrows():
        pid = _safe_text(row.get(id_col))
        item = _safe_text(row.get(item_col))
        value = _safe_text(row.get(value_col))
        if not pid or not item or not value:
            continue
        bucket = output.setdefault(pid, {})
        if len(bucket) < max_items:
            bucket[item] = value
    return output


def _list_merge(
    table: pd.DataFrame,
    id_col_aliases: List[str],
    value_col_aliases: List[str],
    max_items: int = 10,
) -> Dict[str, List[str]]:
    if table.empty:
        return {}
    id_col = _find_col(table, id_col_aliases)
    value_col = _find_col(table, value_col_aliases)
    if not id_col or not value_col:
        return {}
    output: Dict[str, List[str]] = {}
    for _, row in table.iterrows():
        pid = _safe_text(row.get(id_col))
        value = _safe_text(row.get(value_col))
        if not pid or not value:
            continue
        bucket = output.setdefault(pid, [])
        if value not in bucket and len(bucket) < max_items:
            bucket.append(value)
    return output


def _build_records_zhejiang(folder: Path, limit: int = 0) -> List[Dict[str, Any]]:
    emr = _read_csv_ci(folder, ["EMR.csv"])
    diagnosis = _read_csv_ci(folder, ["Diagnosis.csv"])
    vital = _read_csv_ci(folder, ["VitalSign.csv"])
    lab = _read_csv_ci(folder, ["Lab.csv"])
    medication = _read_csv_ci(folder, ["Medication.csv"])
    exam = _read_csv_ci(folder, ["ExamReport.csv"])

    if emr.empty:
        raise ValueError("未在目录中找到 EMR.csv，请确认已解压浙江EHR数据。")

    hospital_id_col = _find_col(emr, ["Hospital_ID", "hospital_id", "hadm_id"])
    patient_col = _find_col(emr, ["patient_SN", "patient_id", "subject_id"])
    name_col = _find_col(emr, ["Name", "patient_name"])
    sex_col = _find_col(emr, ["Sex", "Gender"])
    age_col = _find_col(emr, ["Age", "age"])
    chief_col = _find_col(emr, ["ChiefComplain", "ChiefComplain_24hr", "chief_complain"])
    history_col = _find_col(emr, ["Med_history", "PresentHistory", "history"])
    admit_col = _find_col(emr, ["AdmissionTime", "admission_date", "admittime"])
    disch_col = _find_col(emr, ["DischargeTime", "discharge_date", "dischtime"])

    id_alias = ["Hospital_ID", "hospital_id", "hadm_id"]
    diag_map = _list_merge(diagnosis, id_alias, ["Diagnosis", "Diagnosis_Desc", "diagnosis"])
    vital_map = _kv_merge(
        vital,
        id_alias,
        ["VitalSign", "item", "item_name", "VitalSign_Eng"],
        ["Value", "result", "vital_value"],
    )
    lab_map = _kv_merge(
        lab,
        id_alias,
        ["LabItem", "item", "item_name", "LabItem_Eng"],
        ["Result", "value", "lab_value"],
    )
    exam_map = _kv_merge(
        exam,
        id_alias,
        ["ExamItem", "exam_name", "ExamType", "ExamType_Eng"],
        ["ExamReport", "result", "findings"],
        max_items=8,
    )
    med_map = _list_merge(
        medication,
        id_alias,
        ["Medication", "DrugName", "drug", "drug_name"],
        max_items=6,
    )

    records: List[Dict[str, Any]] = []
    for _, row in emr.iterrows():
        hadm = _safe_text(row.get(hospital_id_col)) if hospital_id_col else ""
        pid = hadm or (_safe_text(row.get(patient_col)) if patient_col else "")
        if not pid:
            continue

        diagnosis_list = diag_map.get(hadm, []) if hadm else []
        meds = med_map.get(hadm, []) if hadm else []
        exam_dict = exam_map.get(hadm, {}) if hadm else {}

        record = {
            "patient_id": pid,
            "name": _safe_text(row.get(name_col)) if name_col else "",
            "age": _safe_int(row.get(age_col)) if age_col else 0,
            "gender": _safe_text(row.get(sex_col)) if sex_col else "",
            "admission_date": _safe_text(row.get(admit_col)) if admit_col else "",
            "discharge_date": _safe_text(row.get(disch_col)) if disch_col else "",
            "diagnosis": diagnosis_list,
            "chief_complaint": _safe_text(row.get(chief_col)) if chief_col else "",
            "symptoms": diagnosis_list[:3],
            "vital_signs": vital_map.get(hadm, {}) if hadm else {},
            "lab_results": lab_map.get(hadm, {}) if hadm else {},
            "imaging_results": exam_dict,
            "treatment": "；".join(meds) if meds else "",
            "clinical_course": _safe_text(row.get(history_col)) if history_col else "",
            "discharge_plan": "建议遵医嘱复诊并动态随访。",
            "data_source": "china_zhejiang_ehr",
        }
        records.append(record)
        if limit > 0 and len(records) >= limit:
            break

    return records


def _build_records_pic(folder: Path, limit: int = 0) -> List[Dict[str, Any]]:
    patients = _read_csv_ci(folder, ["PATIENTS.csv", "patients.csv"])
    admissions = _read_csv_ci(folder, ["ADMISSIONS.csv", "admissions.csv"])
    diagnoses = _read_csv_ci(folder, ["DIAGNOSES_ICD.csv", "diagnoses_icd.csv"])
    d_diag = _read_csv_ci(folder, ["D_DIAGNOSES_ICD.csv", "d_diagnoses_icd.csv"])
    labevents = _read_csv_ci(folder, ["LABEVENTS.csv", "labevents.csv"])
    d_lab = _read_csv_ci(folder, ["D_LABITEMS.csv", "d_labitems.csv"])
    symptoms = _read_csv_ci(folder, ["EMR_SYMPTOMS.csv", "emr_symptoms.csv"])
    prescriptions = _read_csv_ci(folder, ["PRESCRIPTIONS.csv", "prescriptions.csv"])
    chartevents = _read_csv_ci(folder, ["CHARTEVENTS.csv", "chartevents.csv", "VITAL_SIGNS.csv"])

    if admissions.empty:
        raise ValueError("未在目录中找到 ADMISSIONS.csv，请确认 PIC 数据已解压。")

    sub_col_p = _find_col(patients, ["SUBJECT_ID", "subject_id"])
    sex_col = _find_col(patients, ["GENDER", "gender", "SEX", "sex"])
    dob_col = _find_col(patients, ["DOB", "dob", "BIRTHDATE", "birthdate"])

    hadm_col = _find_col(admissions, ["HADM_ID", "hadm_id", "Hospital_ID"])
    sub_col_a = _find_col(admissions, ["SUBJECT_ID", "subject_id"])
    adm_col = _find_col(admissions, ["ADMITTIME", "admittime", "admission_date"])
    dis_col = _find_col(admissions, ["DISCHTIME", "dischtime", "discharge_date"])
    diagnosis_col = _find_col(admissions, ["DIAGNOSIS", "diagnosis"])
    chief_col = _find_col(admissions, ["CHIEF_COMPLAINT", "chief_complaint", "REASON"])

    pat_map: Dict[str, Dict[str, Any]] = {}
    if not patients.empty and sub_col_p:
        for _, row in patients.iterrows():
            sid = _safe_text(row.get(sub_col_p))
            if not sid:
                continue
            pat_map[sid] = {
                "gender": _safe_text(row.get(sex_col)) if sex_col else "",
                "age": _safe_int(row.get(dob_col)) if dob_col else 0,
            }

    diag_desc_map: Dict[str, str] = {}
    if not d_diag.empty:
        code_col = _find_col(d_diag, ["ICD_CODE", "icd_code"])
        desc_col = _find_col(
            d_diag,
            ["LONG_TITLE_CN", "LONG_TITLE", "DIAGNOSIS_CN", "DIAGNOSIS", "title"],
        )
        if code_col and desc_col:
            for _, row in d_diag.iterrows():
                code = _safe_text(row.get(code_col))
                desc = _safe_text(row.get(desc_col))
                if code and desc:
                    diag_desc_map[code] = desc

    diag_map: Dict[str, List[str]] = {}
    if not diagnoses.empty:
        hadm_col_d = _find_col(diagnoses, ["HADM_ID", "hadm_id"])
        code_col = _find_col(diagnoses, ["ICD_CODE", "icd_code"])
        desc_col = _find_col(diagnoses, ["DIAGNOSIS", "diagnosis", "LONG_TITLE", "LONG_TITLE_CN"])
        if hadm_col_d and (code_col or desc_col):
            for _, row in diagnoses.iterrows():
                hadm = _safe_text(row.get(hadm_col_d))
                if not hadm:
                    continue
                desc = ""
                if desc_col:
                    desc = _safe_text(row.get(desc_col))
                if not desc and code_col:
                    desc = diag_desc_map.get(_safe_text(row.get(code_col)), "")
                if not desc:
                    continue
                bucket = diag_map.setdefault(hadm, [])
                if desc not in bucket and len(bucket) < 8:
                    bucket.append(desc)

    lab_name_map: Dict[str, str] = {}
    if not d_lab.empty:
        item_col = _find_col(d_lab, ["ITEMID", "itemid"])
        label_col = _find_col(d_lab, ["LABEL_CN", "LABEL", "ITEM", "ITEM_NAME"])
        if item_col and label_col:
            for _, row in d_lab.iterrows():
                item = _safe_text(row.get(item_col))
                name = _safe_text(row.get(label_col))
                if item and name:
                    lab_name_map[item] = name

    lab_map: Dict[str, Dict[str, str]] = {}
    if not labevents.empty:
        hadm_col_l = _find_col(labevents, ["HADM_ID", "hadm_id"])
        item_col = _find_col(labevents, ["ITEMID", "itemid"])
        value_col = _find_col(labevents, ["VALUE", "value", "VALUENUM", "valuenum"])
        unit_col = _find_col(labevents, ["VALUEUOM", "valueuom", "UNITS"])
        if hadm_col_l and item_col and value_col:
            for _, row in labevents.iterrows():
                hadm = _safe_text(row.get(hadm_col_l))
                itemid = _safe_text(row.get(item_col))
                value = _safe_text(row.get(value_col))
                unit = _safe_text(row.get(unit_col)) if unit_col else ""
                if not hadm or not itemid or not value:
                    continue
                name = lab_name_map.get(itemid, itemid)
                final_value = f"{value} {unit}".strip()
                bucket = lab_map.setdefault(hadm, {})
                if len(bucket) < 12:
                    bucket[name] = final_value

    symptom_map = _list_merge(
        symptoms,
        ["HADM_ID", "hadm_id"],
        ["SYMPTOM_CN", "SYMPTOM", "symptom", "symptom_cn"],
        max_items=6,
    )

    med_map = _list_merge(
        prescriptions,
        ["HADM_ID", "hadm_id"],
        ["DRUG_CN", "DRUG", "drug", "drug_name", "medication"],
        max_items=6,
    )

    vital_map = _kv_merge(
        chartevents,
        ["HADM_ID", "hadm_id"],
        ["ITEMID", "LABEL", "ITEM", "item_name"],
        ["VALUE", "VALUENUM", "value", "valuenum"],
        max_items=8,
    )

    records: List[Dict[str, Any]] = []
    for _, row in admissions.iterrows():
        hadm = _safe_text(row.get(hadm_col)) if hadm_col else ""
        if not hadm:
            continue
        sid = _safe_text(row.get(sub_col_a)) if sub_col_a else ""
        pmeta = pat_map.get(sid, {})
        diagnosis_list = diag_map.get(hadm, [])
        if not diagnosis_list and diagnosis_col:
            diag_text = _safe_text(row.get(diagnosis_col))
            if diag_text:
                diagnosis_list = [diag_text]

        record = {
            "patient_id": hadm,
            "name": sid,
            "age": _safe_int(pmeta.get("age", 0)),
            "gender": _safe_text(pmeta.get("gender", "")),
            "admission_date": _safe_text(row.get(adm_col)) if adm_col else "",
            "discharge_date": _safe_text(row.get(dis_col)) if dis_col else "",
            "diagnosis": diagnosis_list,
            "chief_complaint": _safe_text(row.get(chief_col)) if chief_col else "",
            "symptoms": symptom_map.get(hadm, []),
            "vital_signs": vital_map.get(hadm, {}),
            "lab_results": lab_map.get(hadm, {}),
            "imaging_results": {},
            "treatment": "；".join(med_map.get(hadm, [])),
            "clinical_course": "",
            "discharge_plan": "建议按医嘱复诊并监测病情变化。",
            "data_source": "china_picdb",
        }
        records.append(record)
        if limit > 0 and len(records) >= limit:
            break

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="导入中国医疗数据（PIC/浙江EHR）")
    parser.add_argument(
        "--dataset",
        choices=["zhejiang", "pic"],
        required=True,
        help="数据集类型：zhejiang 或 pic",
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="已解压 CSV 所在目录",
    )
    parser.add_argument(
        "--output",
        default="",
        help="输出 JSON 路径，默认输出到 data/raw",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="限制导出条数，0 表示不限制",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    if args.dataset == "zhejiang":
        records = _build_records_zhejiang(input_dir, limit=args.limit)
        default_output = Path("data/raw/china_zhejiang_records.json")
    else:
        records = _build_records_pic(input_dir, limit=args.limit)
        default_output = Path("data/raw/china_pic_records.json")

    output_path = Path(args.output) if args.output else default_output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"导入完成：{len(records)} 条记录")
    print(f"输出文件：{output_path}")


if __name__ == "__main__":
    main()
