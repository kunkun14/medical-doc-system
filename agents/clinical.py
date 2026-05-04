from __future__ import annotations

from typing import Any, Dict, List

from .base import BaseAgent


class ClinicalAgent(BaseAgent):
    def __init__(self):
        super().__init__("ClinicalAgent")

    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        extracted = {
            "basic_profile": {
                "patient_id": data.get("patient_id", ""),
                "name": data.get("name", ""),
                "age": data.get("age", ""),
                "gender": data.get("gender", ""),
            },
            "diagnosis": self._normalize_list(data.get("diagnosis")),
            "chief_complaint": data.get("chief_complaint", ""),
            "symptoms": self._normalize_list(data.get("symptoms")),
            "vital_signs": data.get("vital_signs", {}),
            "lab_results": data.get("lab_results", {}),
            "treatment": data.get("treatment", ""),
            "clinical_course": data.get("clinical_course", ""),
            "discharge_plan": data.get("discharge_plan", ""),
        }

        analysis = self._call_llm(
            prompt=self._build_prompt(extracted),
            system_prompt=(
                "你是临床信息抽取智能体。"
                "请识别关键信息、指出缺失字段、并给出规范化建议。"
            ),
        )

        missing_fields = [
            key
            for key, value in extracted.items()
            if value in ("", [], {}, None) and key not in {"lab_results"}
        ]

        return {
            "status": "success",
            "agent": self.name,
            "extracted_info": extracted,
            "missing_fields": missing_fields,
            "analysis": analysis,
        }

    def _build_prompt(self, data: Dict[str, Any]) -> str:
        return (
            "请对以下结构化病历数据进行临床信息核查与规范化建议：\n"
            f"{data}"
        )

    @staticmethod
    def _normalize_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if value is None:
            return []
        text = str(value).strip()
        return [text] if text else []
