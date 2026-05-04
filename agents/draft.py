from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from .base import BaseAgent


class DraftAgent(BaseAgent):
    def __init__(self):
        super().__init__("DraftAgent")

    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        patient = data.get("patient", {})
        clinical = data.get("clinical_info", {})
        template = data.get("template", {})
        sections = template.get("sections") or self._default_sections()
        context = self._build_context(patient, clinical)

        section_map = self._build_section_map(context)
        draft_lines: List[str] = []
        for section in sections:
            draft_lines.append(f"【{section}】")
            content = section_map.get(section) or self._match_by_keyword(section, context)
            draft_lines.append(content or "待补充")
            draft_lines.append("")

        draft_text = "\n".join(draft_lines).strip()

        llm_polish = self._call_llm(
            prompt=self._build_prompt(patient, template, draft_text),
            system_prompt=(
                "你是医疗文书起草智能体。请确保语言规范、客观、完整，"
                "避免夸张或无依据结论。"
            ),
        )

        return {
            "status": "success",
            "agent": self.name,
            "draft": draft_text,
            "llm_polish": llm_polish,
            "template_used": template.get("name", "默认模板"),
        }

    def _build_prompt(self, patient: Dict[str, Any], template: Dict[str, Any], draft: str) -> str:
        return (
            "请对以下医疗文书草稿做语言润色，保持医学事实不变：\n"
            f"模板：{template}\n"
            f"患者：{patient}\n"
            f"草稿：\n{draft}"
        )

    def _build_context(self, patient: Dict[str, Any], clinical: Dict[str, Any]) -> Dict[str, Any]:
        def pick(key: str, default: Any = "") -> Any:
            value = clinical.get(key)
            if value not in (None, "", [], {}):
                return value
            return patient.get(key, default)

        return {
            "patient_id": pick("patient_id"),
            "name": pick("name"),
            "age": pick("age"),
            "gender": pick("gender"),
            "admission_date": pick("admission_date"),
            "discharge_date": pick("discharge_date"),
            "diagnosis": pick("diagnosis", []),
            "chief_complaint": pick("chief_complaint"),
            "symptoms": pick("symptoms", []),
            "vital_signs": pick("vital_signs", {}),
            "lab_results": pick("lab_results", {}),
            "imaging_results": pick("imaging_results", {}),
            "history": pick("history"),
            "treatment": pick("treatment"),
            "clinical_course": pick("clinical_course"),
            "discharge_plan": pick("discharge_plan"),
            "discharge_medication": pick("discharge_medication", "按医嘱执行"),
        }

    def _build_section_map(self, ctx: Dict[str, Any]) -> Dict[str, str]:
        return {
            "患者基本信息": self._render_basic(ctx),
            "入院诊断": self._join(ctx.get("diagnosis")),
            "主诉及现病史": self._render_chief_history(ctx),
            "查体及辅助检查": self._render_exam(ctx),
            "诊疗过程": self._line(ctx.get("clinical_course")),
            "出院诊断": self._join(ctx.get("diagnosis")),
            "出院用药": self._line(ctx.get("discharge_medication")),
            "出院指导": self._line(ctx.get("discharge_plan")),
            "日期时间": self._render_datetime(ctx),
            "患者体征": self._render_vitals(ctx),
            "临床表现": self._render_symptoms(ctx),
            "医学影像结果": self._render_imaging(ctx),
            "诊疗意见": self._render_plan(ctx),
            "主诉": self._line(ctx.get("chief_complaint")),
            "现病史": self._line(ctx.get("clinical_course")),
            "既往史": self._line(ctx.get("history")),
            "体格检查": self._render_vitals(ctx),
            "初步诊断": self._join(ctx.get("diagnosis")),
        }

    def _match_by_keyword(self, section: str, ctx: Dict[str, Any]) -> str:
        if "诊断" in section:
            return self._join(ctx.get("diagnosis"))
        if "主诉" in section:
            return self._line(ctx.get("chief_complaint"))
        if "病史" in section:
            return self._line(ctx.get("clinical_course"))
        if "体征" in section or "查体" in section:
            return self._render_vitals(ctx)
        if "影像" in section or "检查" in section:
            return self._render_imaging(ctx)
        if "诊疗" in section or "治疗" in section:
            return self._render_plan(ctx)
        if "日期" in section or "时间" in section:
            return self._render_datetime(ctx)
        return ""

    @staticmethod
    def _render_basic(ctx: Dict[str, Any]) -> str:
        return (
            f"姓名：{ctx.get('name', 'N/A')}\n"
            f"年龄：{ctx.get('age', 'N/A')}\n"
            f"性别：{ctx.get('gender', 'N/A')}\n"
            f"住院号：{ctx.get('patient_id', 'N/A')}"
        )

    def _render_chief_history(self, ctx: Dict[str, Any]) -> str:
        return f"{self._line(ctx.get('chief_complaint'))}\n{self._line(ctx.get('clinical_course'))}"

    def _render_exam(self, ctx: Dict[str, Any]) -> str:
        vital_text = self._render_vitals(ctx)
        lab_text = self._render_lab(ctx)
        return f"生命体征：{vital_text}\n辅助检查：{lab_text}"

    def _render_datetime(self, ctx: Dict[str, Any]) -> str:
        admission = self._line(ctx.get("admission_date"))
        discharge = self._line(ctx.get("discharge_date"))
        now_text = datetime.now().strftime("%Y-%m-%d %H:%M")
        if admission != "待补充" or discharge != "待补充":
            return f"入院日期：{admission}；出院日期：{discharge}"
        return f"记录时间：{now_text}"

    def _render_vitals(self, ctx: Dict[str, Any]) -> str:
        vital_signs = ctx.get("vital_signs") or {}
        if not vital_signs:
            return "待补充"
        return "；".join([f"{k}:{v}" for k, v in vital_signs.items()])

    def _render_symptoms(self, ctx: Dict[str, Any]) -> str:
        symptoms = self._join(ctx.get("symptoms"))
        complaint = self._line(ctx.get("chief_complaint"))
        if symptoms == "待补充":
            return complaint
        if complaint == "待补充":
            return f"症状：{symptoms}"
        return f"主诉：{complaint}；症状：{symptoms}"

    def _render_imaging(self, ctx: Dict[str, Any]) -> str:
        imaging = ctx.get("imaging_results") or {}
        if imaging:
            return "；".join([f"{k}:{v}" for k, v in imaging.items()])
        return self._render_lab(ctx)

    def _render_lab(self, ctx: Dict[str, Any]) -> str:
        lab_results = ctx.get("lab_results") or {}
        if not lab_results:
            return "待补充"
        return "；".join([f"{k}:{v}" for k, v in lab_results.items()])

    def _render_plan(self, ctx: Dict[str, Any]) -> str:
        treatment = self._line(ctx.get("treatment"))
        plan = self._line(ctx.get("discharge_plan"))
        if treatment == "待补充" and plan == "待补充":
            return "待补充"
        return f"治疗措施：{treatment}；后续建议：{plan}"

    @staticmethod
    def _join(value: Any) -> str:
        if isinstance(value, list):
            items = [str(item).strip() for item in value if str(item).strip()]
            return "、".join(items) if items else "待补充"
        text = str(value or "").strip()
        return text if text else "待补充"

    @staticmethod
    def _line(value: Any) -> str:
        text = str(value or "").strip()
        return text if text else "待补充"

    @staticmethod
    def _default_sections() -> List[str]:
        return [
            "患者基本信息",
            "入院诊断",
            "主诉及现病史",
            "查体及辅助检查",
            "诊疗过程",
            "出院诊断",
            "出院用药",
            "出院指导",
        ]
