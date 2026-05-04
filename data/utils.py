from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List


class DataProcessor:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.hospital_file = self.data_dir / "hospital_patients.json"

    def load_samples(self) -> List[Dict[str, Any]]:
        samples_file = self.data_dir / "samples.json"
        if not samples_file.exists():
            return []
        with open(samples_file, "r", encoding="utf-8-sig") as f:
            raw = json.load(f) or []
        return [self.process_record(item, source="sample") for item in raw if isinstance(item, dict)]

    def load_hospital_patients(self) -> List[Dict[str, Any]]:
        if not self.hospital_file.exists():
            return []
        with open(self.hospital_file, "r", encoding="utf-8-sig") as f:
            raw = json.load(f) or []
        if not isinstance(raw, list):
            return []
        return [self.process_record(item, source="hospital") for item in raw if isinstance(item, dict)]

    def save_hospital_patients(self, records: List[Dict[str, Any]]) -> None:
        normalized = [self.process_record(item, source="hospital") for item in records]
        with open(self.hospital_file, "w", encoding="utf-8") as f:
            json.dump(normalized, f, ensure_ascii=False, indent=2)

    def generate_next_hospital_patient_id(self, prefix: str = "H", width: int = 4) -> str:
        max_no = 0
        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$", re.IGNORECASE)
        for item in self.load_hospital_patients():
            pid = str(item.get("patient_id", "")).strip()
            match = pattern.match(pid)
            if not match:
                continue
            max_no = max(max_no, int(match.group(1)))
        return f"{prefix}{max_no + 1:0{width}d}"

    def get_hospital_patient(self, patient_id: str) -> Dict[str, Any]:
        for item in self.load_hospital_patients():
            if item.get("patient_id") == patient_id:
                return item
        return {}

    def add_hospital_patient(self, record: Dict[str, Any]) -> Dict[str, Any]:
        incoming = dict(record or {})
        if not str(incoming.get("patient_id", "")).strip():
            incoming["patient_id"] = self.generate_next_hospital_patient_id()
        patient = self.process_record(incoming, source="hospital")
        if not patient.get("patient_id"):
            raise ValueError("患者ID生成失败")

        records = self.load_hospital_patients()
        if any(item.get("patient_id") == patient["patient_id"] for item in records):
            raise ValueError(f"患者ID已存在: {patient['patient_id']}")

        records.append(patient)
        self.save_hospital_patients(records)
        return patient

    def update_hospital_patient(self, patient_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        records = self.load_hospital_patients()
        for idx, item in enumerate(records):
            if item.get("patient_id") != patient_id:
                continue
            merged = dict(item)
            merged.update(patch or {})
            merged["patient_id"] = patient_id
            updated = self.process_record(merged, source="hospital")
            records[idx] = updated
            self.save_hospital_patients(records)
            return updated
        raise KeyError("患者不存在")

    def delete_hospital_patient(self, patient_id: str) -> bool:
        records = self.load_hospital_patients()
        next_records = [item for item in records if item.get("patient_id") != patient_id]
        if len(next_records) == len(records):
            return False
        self.save_hospital_patients(next_records)
        return True

    def load_multi_source_records(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        raw_dir = self.data_dir / "raw"
        if raw_dir.exists():
            for filepath in raw_dir.glob("*.json"):
                with open(filepath, "r", encoding="utf-8-sig") as f:
                    payload = json.load(f)
                if isinstance(payload, list):
                    records.extend(payload)
                elif isinstance(payload, dict):
                    records.append(payload)
        return [self.process_record(item, source="external") for item in records if isinstance(item, dict)]

    def preprocess_and_fuse(self) -> List[Dict[str, Any]]:
        all_records = self.load_hospital_patients() + self.load_samples() + self.load_multi_source_records()
        return self.fuse_records(all_records)

    def fuse_records(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        for record in records:
            pid = record.get("patient_id") or "unknown"
            if pid not in merged:
                merged[pid] = record
                continue
            merged[pid] = self._merge_two_records(merged[pid], record)
        return list(merged.values())

    def save_record(self, record: Dict[str, Any], filename: str | None = None) -> str:
        if filename is None:
            filename = f"record_{record.get('patient_id', 'unknown')}.json"
        filepath = self.data_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        return str(filepath)

    def process_record(self, record: Dict[str, Any], source: str | None = None) -> Dict[str, Any]:
        return {
            "patient_id": str(record.get("patient_id", "")).strip(),
            "name": str(record.get("name", "")).strip(),
            "age": self._safe_int(record.get("age", 0)),
            "gender": str(record.get("gender", "")).strip(),
            "admission_date": str(record.get("admission_date", "")).strip(),
            "discharge_date": str(record.get("discharge_date", "")).strip(),
            "diagnosis": self._normalize_list(record.get("diagnosis")),
            "chief_complaint": str(record.get("chief_complaint", "")).strip(),
            "symptoms": self._normalize_list(record.get("symptoms")),
            "vital_signs": record.get("vital_signs", {}) or {},
            "lab_results": record.get("lab_results", {}) or {},
            "imaging_results": record.get("imaging_results", {}) or {},
            "treatment": str(record.get("treatment", "")).strip(),
            "clinical_course": str(record.get("clinical_course", "")).strip(),
            "discharge_plan": str(record.get("discharge_plan", "")).strip(),
            "data_source": str(source or record.get("data_source", "")).strip() or "unknown",
        }

    @staticmethod
    def _merge_two_records(base: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(base)
        for key, value in incoming.items():
            if value in ("", None, [], {}):
                continue
            if key in {"diagnosis", "symptoms"}:
                merged[key] = sorted(set((merged.get(key, []) or []) + (value or [])))
                continue
            if key in {"vital_signs", "lab_results", "imaging_results"} and isinstance(value, dict):
                merged[key] = {**(merged.get(key, {}) or {}), **value}
                continue
            merged[key] = value

        if merged.get("data_source") and incoming.get("data_source"):
            merged["data_source"] = f"{merged['data_source']}+{incoming['data_source']}"
        return merged

    @staticmethod
    def _normalize_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if value is None:
            return []
        text = str(value).strip()
        return [text] if text else []

    @staticmethod
    def _safe_int(value: Any) -> int:
        try:
            return int(value)
        except Exception:
            return 0
