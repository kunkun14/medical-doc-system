from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, Optional

from .clinical import ClinicalAgent
from .diagnosis_analysis import DiagnosisAnalysisAgent
from .draft import DraftAgent
from .review import ReviewAgent


class MultiAgentOrchestrator:
    def __init__(self):
        self.clinical_agent = ClinicalAgent()
        self.draft_agent = DraftAgent()
        self.review_agent = ReviewAgent()
        self.diagnosis_analysis_agent = DiagnosisAnalysisAgent()

    def generate_document(
        self,
        patient: Dict[str, Any],
        template: Dict[str, Any],
        role: str = "doctor",
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        trace = []
        self._update_progress(progress_callback, 5, "已接收请求，正在准备协同生成...")

        self._update_progress(progress_callback, 20, "正在分析可能病情（临床信息提取）...")
        clinical_result = self.clinical_agent.execute(patient)
        trace.append(self._trace("ClinicalAgent", "提取临床信息完成"))

        self._update_progress(progress_callback, 45, "正在生成文书草稿...")
        draft_result = self.draft_agent.execute(
            {
                "patient": patient,
                "clinical_info": clinical_result.get("extracted_info", {}),
                "template": template,
                "role": role,
            }
        )
        trace.append(self._trace("DraftAgent", "文书草稿生成完成"))

        self._update_progress(progress_callback, 70, "正在进行文书质量审核...")
        review_result = self.review_agent.execute(
            {
                "draft": draft_result.get("draft", ""),
                "template": template,
                "role": role,
            }
        )
        trace.append(self._trace("ReviewAgent", "文书审核完成"))

        final_draft = draft_result.get("draft", "")
        if review_result.get("quality_score", 0) < 0.8:
            self._update_progress(progress_callback, 80, "质量分偏低，正在自动补全优化...")
            final_draft = self._optimize_with_rules(final_draft, template)
            trace.append(self._trace("Orchestrator", "按规则进行了自动补全优化"))

        self._update_progress(progress_callback, 92, "正在输出诊断依据分析...")
        diagnosis_analysis = self.diagnosis_analysis_agent.execute(
            {
                "patient": patient,
                "clinical_info": clinical_result.get("extracted_info", {}),
                "draft": final_draft,
                "include_llm_commentary": False,
            }
        )
        trace.append(self._trace("DiagnosisAnalysisAgent", "诊断依据分析完成"))
        self._update_progress(progress_callback, 100, "协同生成完成")

        return {
            "status": "success",
            "role": role,
            "clinical_result": clinical_result,
            "draft_result": draft_result,
            "review_result": review_result,
            "diagnosis_analysis": diagnosis_analysis,
            "final_draft": final_draft,
            "trace": trace,
        }

    def _optimize_with_rules(self, draft: str, template: Dict[str, Any]) -> str:
        optimized = draft
        for section in template.get("sections", []):
            marker = f"【{section}】"
            if marker not in optimized:
                optimized = f"{optimized}\n\n{marker}\n待补充"
        return optimized.strip()

    @staticmethod
    def _trace(agent: str, action: str) -> Dict[str, str]:
        return {
            "agent": agent,
            "action": action,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    @staticmethod
    def _update_progress(
        callback: Optional[Callable[[int, str], None]],
        percent: int,
        message: str,
    ) -> None:
        if callback:
            callback(max(0, min(percent, 100)), message)
