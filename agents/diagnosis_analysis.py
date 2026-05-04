from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

from .base import BaseAgent


class DiagnosisAnalysisAgent(BaseAgent):
    """
    诊断依据分析智能体：
    - 对诊断与输入病情信息做一致性核查
    - 输出可解释证据、风险等级和改进建议
    """

    _RULES: List[Tuple[List[str], List[str]]] = [
        (
            ["高血压", "hypertension"],
            ["血压", "收缩压", "舒张压", "头晕", "头痛"],
        ),
        (
            ["糖尿病", "2型糖尿病", "diabetes"],
            ["空腹血糖", "随机血糖", "糖化血红蛋白", "hba1c", "多尿", "口渴"],
        ),
        (
            ["肺炎", "肺部感染", "感染", "pneumonia"],
            ["发热", "咳嗽", "痰", "白细胞", "crp", "pct", "胸片", "ct"],
        ),
        (
            ["冠心病", "心绞痛", "急性冠脉综合征", "心肌缺血"],
            ["胸痛", "胸闷", "心电图", "肌钙蛋白", "ck-mb"],
        ),
        (
            ["脑梗", "脑卒中", "中风", "stroke"],
            ["偏瘫", "失语", "头颅ct", "头颅mri", "神经功能缺损"],
        ),
    ]
    _SOURCE_WEIGHTS: Dict[str, float] = {
        "symptom": 0.20,
        "vital": 0.20,
        "lab": 0.35,
        "imaging": 0.25,
    }

    def __init__(self):
        super().__init__("DiagnosisAnalysisAgent")

    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        patient = data.get("patient") or {}
        clinical_info = data.get("clinical_info") or {}
        draft = str(data.get("draft") or "")
        include_llm_commentary = bool(data.get("include_llm_commentary", False))

        analysis_steps: List[Dict[str, str]] = []
        analysis_steps.append(self._step("加载病历上下文", "已读取患者信息与草稿文本"))

        diagnosis_list = self._normalize_list(
            clinical_info.get("diagnosis") or patient.get("diagnosis")
        )
        analysis_steps.append(
            self._step("提取诊断项", f"识别到 {len(diagnosis_list)} 条待分析诊断")
        )

        evidence_pool = self._collect_evidence_pool(patient, clinical_info, draft)
        analysis_steps.append(
            self._step("聚合证据池", f"共汇总 {len(evidence_pool)} 条候选证据")
        )

        diagnosis_items: List[Dict[str, Any]] = []
        for diagnosis in diagnosis_list:
            expected_keywords = self._expected_keywords(diagnosis)
            matched_keywords, matched_evidence = self._match_evidence(
                evidence_pool, expected_keywords
            )
            score_breakdown = self._compute_quantitative_score(
                expected_keywords=expected_keywords,
                matched_keywords=matched_keywords,
                matched_evidence=matched_evidence,
            )
            score = score_breakdown.get("final_score", 0.0)
            non_draft_evidence_count = score_breakdown.get("non_draft_evidence_count", 0)
            supporting_evidence = [
                f"{item.get('source_type', '未知来源')}（{item.get('field', '-')})：{item.get('evidence_text', '')}"
                for item in matched_evidence
            ]
            diagnosis_items.append(
                {
                    "diagnosis": diagnosis,
                    "expected_keywords": expected_keywords,
                    "matched_keywords": matched_keywords,
                    "evidence_count": len(matched_evidence),
                    "non_draft_evidence_count": non_draft_evidence_count,
                    "score": score,
                    "confidence_level": self._confidence_level(score),
                    "score_breakdown": score_breakdown,
                    "supporting_evidence": supporting_evidence[:12],
                    "evidence_details": matched_evidence[:12],
                }
            )

        analysis_steps.append(self._step("证据匹配", "已完成诊断与证据的规则核对"))

        completeness_score = self._completeness_score(patient, clinical_info)
        diagnosis_score = (
            round(
                sum(item.get("score", 0.0) for item in diagnosis_items)
                / max(len(diagnosis_items), 1),
                2,
            )
            if diagnosis_items
            else 0.0
        )
        overall_score = round(diagnosis_score * 0.7 + completeness_score * 0.3, 2)

        warnings = self._build_warnings(
            diagnosis_list=diagnosis_list,
            diagnosis_items=diagnosis_items,
            completeness_score=completeness_score,
        )
        suggestions = self._build_suggestions(
            diagnosis_items=diagnosis_items, completeness_score=completeness_score
        )

        analysis_steps.append(
            self._step(
                "输出结论",
                f"一致性得分 {overall_score:.2f}，风险等级：{self._risk_level(overall_score)}",
            )
        )

        rule_commentary = self._build_rule_commentary(
            overall_score=overall_score,
            diagnosis_items=diagnosis_items,
            warnings=warnings,
            suggestions=suggestions,
        )
        llm_commentary = rule_commentary
        commentary_source = "rule"
        if include_llm_commentary:
            generated = self._build_llm_commentary(
                diagnosis_items=diagnosis_items,
                warnings=warnings,
                suggestions=suggestions,
            )
            if generated:
                llm_commentary = generated
                commentary_source = "llm"

        return {
            "status": "success",
            "agent": self.name,
            "input_diagnosis": diagnosis_list,
            "completeness_score": completeness_score,
            "diagnosis_score": diagnosis_score,
            "overall_consistency_score": overall_score,
            "risk_level": self._risk_level(overall_score),
            "diagnosis_items": diagnosis_items,
            "warnings": warnings,
            "improvement_suggestions": suggestions,
            "analysis_steps": analysis_steps,
            "llm_commentary": llm_commentary,
            "commentary_source": commentary_source,
        }

    def _collect_evidence_pool(
        self,
        patient: Dict[str, Any],
        clinical_info: Dict[str, Any],
        draft: str,
    ) -> List[Dict[str, Any]]:
        merged = {
            **patient,
            **{k: v for k, v in clinical_info.items() if v not in (None, "", [], {})},
        }
        pool: List[Dict[str, Any]] = []

        def push(source_type: str, text: str, field: str, item_key: str = "") -> None:
            normalized = str(text or "").strip()
            if normalized:
                pool.append(
                    {
                        "source_type": source_type,
                        "field": field,
                        "item_key": item_key,
                        "text": normalized,
                        "is_draft": source_type == "草稿文本",
                    }
                )

        push("主诉", merged.get("chief_complaint", ""), "chief_complaint")
        for symptom in self._normalize_list(merged.get("symptoms")):
            push("症状", symptom, "symptoms")
        for key, value in (merged.get("vital_signs") or {}).items():
            push("生命体征", f"{key}:{value}", f"vital_signs.{key}", key)
        for key, value in (merged.get("lab_results") or {}).items():
            push("检验", f"{key}:{value}", f"lab_results.{key}", key)
        for key, value in (merged.get("imaging_results") or {}).items():
            push("影像", f"{key}:{value}", f"imaging_results.{key}", key)
        push("治疗经过", merged.get("treatment", ""), "treatment")
        push("病情记录", merged.get("clinical_course", ""), "clinical_course")

        for line in draft.splitlines():
            line = line.strip()
            if not line or line.startswith("【"):
                continue
            push("草稿文本", line, "draft")
        return pool

    def _expected_keywords(self, diagnosis: str) -> List[str]:
        text = diagnosis.lower()
        for aliases, keywords in self._RULES:
            if any(alias.lower() in text for alias in aliases):
                return keywords

        # 未命中规则时，用诊断词本身做弱匹配
        fragments = [
            token.strip()
            for token in re.split(r"[、，,；;。\s]+", diagnosis)
            if token.strip()
        ]
        compact = [token for token in fragments if len(token) >= 2]
        return compact[:4] or [diagnosis]

    def _match_evidence(
        self, pool: List[Dict[str, Any]], keywords: List[str]
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        matched_keywords: List[str] = []
        matched_evidence: List[Dict[str, Any]] = []
        non_draft_pool = [item for item in pool if not bool(item.get("is_draft", False))]
        draft_pool = [item for item in pool if bool(item.get("is_draft", False))]

        for keyword in keywords:
            keyword_lc = keyword.lower()
            found = False

            # 先找真实结构化证据，避免优先命中草稿复述
            for item in non_draft_pool:
                text_lc = item["text"].lower()
                if keyword_lc in text_lc:
                    matched_keywords.append(keyword)
                    matched_evidence.append(
                        {
                            "keyword": keyword,
                            "source_type": item.get("source_type", ""),
                            "source_bucket": self._source_to_bucket(item.get("source_type", "")),
                            "field": item.get("field", ""),
                            "item_key": item.get("item_key", ""),
                            "evidence_text": item.get("text", ""),
                            "is_draft": bool(item.get("is_draft", False)),
                        }
                    )
                    found = True
                    break

            # 兜底才看草稿文本
            if not found:
                for item in draft_pool:
                    text_lc = item["text"].lower()
                    if keyword_lc in text_lc:
                        matched_keywords.append(keyword)
                        matched_evidence.append(
                            {
                                "keyword": keyword,
                                "source_type": item.get("source_type", ""),
                                "source_bucket": self._source_to_bucket(item.get("source_type", "")),
                                "field": item.get("field", ""),
                                "item_key": item.get("item_key", ""),
                                "evidence_text": item.get("text", ""),
                                "is_draft": bool(item.get("is_draft", False)),
                            }
                        )
                        break

        uniq_keywords = sorted(set(matched_keywords), key=matched_keywords.index)
        seen = set()
        uniq_evidence: List[Dict[str, Any]] = []
        for item in matched_evidence:
            key = (
                item.get("keyword", ""),
                item.get("source_type", ""),
                item.get("source_bucket", ""),
                item.get("field", ""),
                item.get("item_key", ""),
                item.get("evidence_text", ""),
                item.get("is_draft", False),
            )
            if key in seen:
                continue
            seen.add(key)
            uniq_evidence.append(item)
        return uniq_keywords, uniq_evidence

    def _compute_quantitative_score(
        self,
        expected_keywords: List[str],
        matched_keywords: List[str],
        matched_evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        buckets = ["symptom", "vital", "lab", "imaging"]
        expected_bucket_count: Dict[str, int] = {b: 0 for b in buckets}
        matched_bucket_count: Dict[str, int] = {b: 0 for b in buckets}

        for kw in expected_keywords:
            expected_bucket_count[self._keyword_to_bucket(kw)] += 1
        for kw in matched_keywords:
            matched_bucket_count[self._keyword_to_bucket(kw)] += 1

        bucket_support: Dict[str, float] = {}
        for bucket in buckets:
            expected_n = expected_bucket_count[bucket]
            matched_n = matched_bucket_count[bucket]
            bucket_support[bucket] = round(matched_n / expected_n, 2) if expected_n > 0 else 0.0

        present_weight = sum(
            self._SOURCE_WEIGHTS[bucket]
            for bucket in buckets
            if expected_bucket_count[bucket] > 0
        )
        if present_weight > 0:
            weighted_support_score = sum(
                self._SOURCE_WEIGHTS[bucket] * bucket_support[bucket]
                for bucket in buckets
                if expected_bucket_count[bucket] > 0
            ) / present_weight
        else:
            weighted_support_score = len(matched_keywords) / max(len(expected_keywords), 1)

        non_draft_evidence = [item for item in matched_evidence if not bool(item.get("is_draft", False))]
        non_draft_evidence_count = len(non_draft_evidence)
        draft_ratio = (
            round(1 - (non_draft_evidence_count / len(matched_evidence)), 2)
            if matched_evidence
            else 0.0
        )

        objective_buckets = ["vital", "lab", "imaging"]
        objective_weight = sum(
            self._SOURCE_WEIGHTS[bucket]
            for bucket in objective_buckets
            if expected_bucket_count[bucket] > 0
        )
        objective_hit_map: Dict[str, float] = {b: 0.0 for b in objective_buckets}
        for item in non_draft_evidence:
            bucket = str(item.get("source_bucket", ""))
            if bucket in objective_hit_map:
                objective_hit_map[bucket] = 1.0
        if objective_weight > 0:
            objective_support_score = sum(
                self._SOURCE_WEIGHTS[bucket] * objective_hit_map[bucket]
                for bucket in objective_buckets
                if expected_bucket_count[bucket] > 0
            ) / objective_weight
        else:
            objective_support_score = 0.0

        # 草稿依赖惩罚：草稿占比越高，分数越低
        draft_penalty = 0.4 * draft_ratio
        base_score = weighted_support_score * (1 - draft_penalty)

        # 对有客观检查期望的诊断，额外纳入客观支持得分
        if objective_weight > 0:
            final_score = 0.65 * base_score + 0.35 * objective_support_score
        else:
            final_score = base_score

        # 仅草稿命中时强制降级，避免虚高
        if matched_evidence and non_draft_evidence_count == 0:
            final_score = min(final_score, 0.33)

        final_score = round(max(0.0, min(final_score, 1.0)), 2)
        return {
            "bucket_support": {k: round(v, 2) for k, v in bucket_support.items()},
            "expected_bucket_count": expected_bucket_count,
            "matched_bucket_count": matched_bucket_count,
            "weighted_support_score": round(weighted_support_score, 2),
            "objective_support_score": round(objective_support_score, 2),
            "draft_ratio": round(draft_ratio, 2),
            "draft_penalty": round(draft_penalty, 2),
            "non_draft_evidence_count": non_draft_evidence_count,
            "final_score": final_score,
            "formula": "final=0.65*weighted_support+0.35*objective_support(有客观期望时)-draft_penalty",
        }

    @staticmethod
    def _completeness_score(patient: Dict[str, Any], clinical_info: Dict[str, Any]) -> float:
        merged = {
            **patient,
            **{
                key: value
                for key, value in clinical_info.items()
                if value not in (None, "", [], {})
            },
        }
        required = [
            "chief_complaint",
            "symptoms",
            "vital_signs",
            "lab_results",
            "imaging_results",
            "treatment",
            "clinical_course",
        ]
        present = sum(1 for key in required if merged.get(key) not in (None, "", [], {}))
        return round(present / len(required), 2)

    def _build_warnings(
        self,
        diagnosis_list: List[str],
        diagnosis_items: List[Dict[str, Any]],
        completeness_score: float,
    ) -> List[str]:
        warnings: List[str] = []
        if not diagnosis_list:
            warnings.append("未检测到诊断条目，无法执行诊断依据分析。")

        low_conf = [x for x in diagnosis_items if x.get("confidence_level") == "低"]
        if low_conf:
            names = "、".join(item.get("diagnosis", "") for item in low_conf[:3])
            warnings.append(f"以下诊断证据不足：{names}。建议人工重点复核。")

        draft_only = [
            item
            for item in diagnosis_items
            if item.get("evidence_count", 0) > 0 and item.get("non_draft_evidence_count", 0) == 0
        ]
        if draft_only:
            names = "、".join(item.get("diagnosis", "") for item in draft_only[:3])
            warnings.append(f"以下诊断目前仅命中草稿复述，缺少客观证据：{names}。")

        if completeness_score < 0.6:
            warnings.append("关键病历字段不完整，可能导致诊断生成偏差。")

        low_objective = [
            item
            for item in diagnosis_items
            if (item.get("score_breakdown", {}) or {}).get("objective_support_score", 0) < 0.4
            and item.get("non_draft_evidence_count", 0) > 0
        ]
        if low_objective:
            names = "、".join(item.get("diagnosis", "") for item in low_objective[:3])
            warnings.append(f"以下诊断客观证据支持偏弱（体征/检验/影像）：{names}。")
        return warnings

    @staticmethod
    def _build_suggestions(
        diagnosis_items: List[Dict[str, Any]],
        completeness_score: float,
    ) -> List[str]:
        suggestions: List[str] = []
        if completeness_score < 0.8:
            suggestions.append("补全主诉、症状、检验和影像信息后再生成文书。")
        if any(item.get("score", 0) < 0.34 for item in diagnosis_items):
            suggestions.append("对低置信诊断增加客观检查依据（化验/影像/量化指标）。")
        if diagnosis_items and all(item.get("score", 0) >= 0.67 for item in diagnosis_items):
            suggestions.append("当前诊断证据匹配较好，可进入人工终审环节。")
        if any(
            (item.get("score_breakdown", {}) or {}).get("draft_ratio", 0) > 0.5
            for item in diagnosis_items
        ):
            suggestions.append("降低草稿复述依赖，优先补录体征、检验和影像原始结果。")
        return suggestions

    def _build_llm_commentary(
        self,
        diagnosis_items: List[Dict[str, Any]],
        warnings: List[str],
        suggestions: List[str],
    ) -> str:
        if not diagnosis_items:
            return ""
        prompt = (
            "请基于以下结构化结果生成一段不超过120字的临床质控总结：\n"
            f"诊断分析：{diagnosis_items}\n"
            f"风险提示：{warnings}\n"
            f"改进建议：{suggestions}"
        )
        return self._call_llm(
            prompt=prompt,
            system_prompt="你是临床质控专家，请输出客观、审慎、可执行的中文总结。",
        )

    def _build_rule_commentary(
        self,
        overall_score: float,
        diagnosis_items: List[Dict[str, Any]],
        warnings: List[str],
        suggestions: List[str],
    ) -> str:
        risk = self._risk_level(overall_score)
        diagnosis_count = len(diagnosis_items)
        high_count = sum(1 for item in diagnosis_items if item.get("confidence_level") == "高")
        pieces: List[str] = [
            f"本次共分析 {diagnosis_count} 条诊断，整体一致性 {overall_score:.2f}（{risk}）。"
        ]
        if diagnosis_count:
            pieces.append(f"其中高置信 {high_count} 条，建议结合人工终审后确认。")
        if warnings:
            pieces.append(f"主要风险：{warnings[0]}")
        elif suggestions:
            pieces.append(f"改进建议：{suggestions[0]}")
        return " ".join(pieces)

    @staticmethod
    def _source_to_bucket(source_type: str) -> str:
        mapping = {
            "主诉": "symptom",
            "症状": "symptom",
            "病情记录": "symptom",
            "治疗经过": "symptom",
            "生命体征": "vital",
            "检验": "lab",
            "影像": "imaging",
            "草稿文本": "draft",
        }
        return mapping.get(str(source_type or "").strip(), "other")

    def _keyword_to_bucket(self, keyword: str) -> str:
        k = str(keyword or "").lower()
        imaging_tokens = ["ct", "mri", "影像", "胸片", "x线", "x-ray", "超声", "彩超", "造影"]
        lab_tokens = [
            "crp",
            "pct",
            "hba1c",
            "ck-mb",
            "troponin",
            "wbc",
            "白细胞",
            "肌钙蛋白",
            "血糖",
            "糖化",
            "肌酐",
            "尿素",
            "d-二聚体",
            "d二聚体",
            "bnp",
            "nt-probnp",
        ]
        vital_tokens = [
            "血压",
            "收缩压",
            "舒张压",
            "心率",
            "脉搏",
            "呼吸",
            "体温",
            "spo2",
            "氧饱和",
            "血氧",
            "sat",
        ]
        if any(token in k for token in imaging_tokens):
            return "imaging"
        if any(token in k for token in lab_tokens):
            return "lab"
        if any(token in k for token in vital_tokens):
            return "vital"
        return "symptom"

    @staticmethod
    def _confidence_level(score: float) -> str:
        if score >= 0.67:
            return "高"
        if score >= 0.34:
            return "中"
        return "低"

    @staticmethod
    def _risk_level(overall_score: float) -> str:
        if overall_score >= 0.75:
            return "低风险"
        if overall_score >= 0.5:
            return "中风险"
        return "高风险"

    @staticmethod
    def _step(name: str, detail: str) -> Dict[str, str]:
        return {
            "step": name,
            "detail": detail,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

    @staticmethod
    def _normalize_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if value is None:
            return []
        text = str(value).strip()
        return [text] if text else []
