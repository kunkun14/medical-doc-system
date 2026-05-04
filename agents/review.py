from __future__ import annotations

import re
from typing import Any, Dict, List

from .base import BaseAgent


class ReviewAgent(BaseAgent):
    def __init__(self):
        super().__init__("ReviewAgent")

    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        draft = data.get("draft", "")
        template = data.get("template", {})
        sections = template.get("sections", [])

        checks = self._run_rule_checks(draft, sections)
        suggestions = [item["message"] for item in checks if item["level"] != "pass"]
        pass_count = sum(1 for item in checks if item["level"] == "pass")
        quality_score = round(pass_count / max(len(checks), 1), 2)

        llm_feedback = self._call_llm(
            prompt=f"请审核以下医疗文书并给出改进建议：\n{draft}",
            system_prompt=(
                "你是医疗文书质量审核智能体。请从完整性、准确性、规范性给出建议。"
            ),
        )

        return {
            "status": "success",
            "agent": self.name,
            "reviewed_draft": draft,
            "checks": checks,
            "suggestions": suggestions,
            "quality_score": quality_score,
            "llm_feedback": llm_feedback,
        }

    def _run_rule_checks(self, draft: str, required_sections: List[str]) -> List[Dict[str, Any]]:
        checks: List[Dict[str, Any]] = []
        for section in required_sections:
            checks.append(
                {
                    "rule": f"必须包含章节:{section}",
                    "level": "pass" if f"【{section}】" in draft else "warn",
                    "message": f"建议补充章节【{section}】",
                }
            )

        checks.append(
            {
                "rule": "不得出现明显占位词",
                "level": "pass" if "待补充" not in draft else "warn",
                "message": "文书中仍存在“待补充”字段，请完善后再确认。",
            }
        )

        checks.append(
            {
                "rule": "建议包含日期信息",
                "level": "pass"
                if re.search(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}", draft)
                else "warn",
                "message": "建议增加关键日期（如入院/出院日期）。",
            }
        )
        return checks
