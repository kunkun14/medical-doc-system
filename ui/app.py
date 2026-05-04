from __future__ import annotations

import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents import MultiAgentOrchestrator, ReviewAgent
from config import MODEL_TYPE, OPENAI_API_KEY, OPENAI_BASE_URL
from data.utils import DataProcessor
from templates import TemplateManager


ROLE_LABEL_TO_VALUE = {"医生": "doctor", "护士": "nurse", "管理员": "admin"}
ROLE_VALUE_TO_LABEL = {v: k for k, v in ROLE_LABEL_TO_VALUE.items()}

PATIENT_LABEL_MAP = {
    "patient_id": "患者ID",
    "name": "姓名",
    "age": "年龄",
    "gender": "性别",
    "admission_date": "入院日期",
    "discharge_date": "出院日期",
    "diagnosis": "诊断",
    "chief_complaint": "主诉",
    "symptoms": "症状",
    "vital_signs": "生命体征",
    "lab_results": "检验结果",
    "imaging_results": "影像结果",
    "treatment": "治疗经过",
    "clinical_course": "病情记录",
    "discharge_plan": "出院建议",
    "data_source": "数据来源",
}


def inject_medical_theme() -> None:
    st.markdown(
        """
        <style>
        @keyframes mdsFadeUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        :root {
            --mds-bg-1: #f3fbff;
            --mds-bg-2: #e8f5fb;
            --mds-surface: rgba(255, 255, 255, 0.82);
            --mds-border: rgba(14, 116, 144, 0.18);
            --mds-primary: #0d6f8d;
            --mds-primary-2: #0f766e;
            --mds-accent: #0c8ab0;
            --mds-text: #0f2940;
            --mds-subtext: #476377;
            --mds-shadow: 0 10px 28px rgba(15, 76, 117, 0.11);
        }
        .stApp {
            background:
                radial-gradient(1200px 500px at 100% -10%, rgba(13, 111, 141, 0.14), rgba(13, 111, 141, 0)),
                radial-gradient(900px 420px at -5% 0%, rgba(15, 118, 110, 0.10), rgba(15, 118, 110, 0)),
                linear-gradient(180deg, var(--mds-bg-1) 0%, var(--mds-bg-2) 100%);
            color: var(--mds-text);
            font-family: "Source Han Sans CN", "Noto Sans SC", "Microsoft YaHei UI", sans-serif;
        }
        .block-container {
            max-width: 1240px;
            padding-top: 1.1rem;
            padding-bottom: 2rem;
        }
        .hero {
            border-radius: 20px;
            padding: 24px 26px;
            color: #f7fdff;
            background: linear-gradient(120deg, #0b6b88 0%, #0c5f78 52%, #0f766e 100%);
            border: 1px solid rgba(255, 255, 255, 0.16);
            box-shadow: var(--mds-shadow);
            margin-bottom: 12px;
            position: relative;
            overflow: hidden;
            animation: mdsFadeUp 0.45s ease-out;
        }
        .hero::after {
            content: "";
            position: absolute;
            right: -90px;
            top: -120px;
            width: 300px;
            height: 300px;
            border-radius: 999px;
            background: radial-gradient(circle, rgba(255,255,255,0.18) 0%, rgba(255,255,255,0.00) 65%);
            pointer-events: none;
        }
        .hero-title {
            font-size: 32px;
            font-weight: 700;
            margin-bottom: 8px;
            letter-spacing: 0.4px;
        }
        .hero-subtitle {
            font-size: 14px;
            opacity: 0.95;
            line-height: 1.6;
        }
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 10px 0 16px 0;
        }
        .summary-card {
            border-radius: 14px;
            background: var(--mds-surface);
            border: 1px solid var(--mds-border);
            box-shadow: 0 5px 18px rgba(20, 73, 99, 0.07);
            padding: 12px 14px;
            backdrop-filter: blur(3px);
            animation: mdsFadeUp 0.5s ease-out;
        }
        .workflow-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin: 2px 0 16px 0;
        }
        .workflow-item {
            border-radius: 12px;
            padding: 10px 12px;
            border: 1px solid var(--mds-border);
            background: linear-gradient(180deg, rgba(255,255,255,0.88), rgba(255,255,255,0.72));
            box-shadow: 0 4px 14px rgba(13, 86, 122, 0.06);
            min-height: 76px;
        }
        .workflow-step {
            font-size: 11px;
            color: var(--mds-accent);
            letter-spacing: 0.2px;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .workflow-name {
            font-size: 14px;
            color: var(--mds-text);
            font-weight: 700;
            margin-bottom: 2px;
        }
        .workflow-desc {
            font-size: 12px;
            color: var(--mds-subtext);
            line-height: 1.45;
        }
        .summary-label {
            color: var(--mds-subtext);
            font-size: 12px;
            margin-bottom: 6px;
        }
        .summary-value {
            color: var(--mds-text);
            font-size: 22px;
            font-weight: 700;
        }
        .section-title {
            color: var(--mds-text);
            font-size: 22px;
            font-weight: 700;
            margin-top: 6px;
        }
        .section-desc {
            color: var(--mds-subtext);
            font-size: 14px;
            margin-bottom: 12px;
        }
        .section-wrap {
            border-radius: 14px;
            padding: 10px 14px 2px 14px;
            border: 1px solid var(--mds-border);
            background: rgba(255, 255, 255, 0.62);
            margin: 4px 0 10px 0;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(255, 255, 255, 0.55);
            border: 1px solid var(--mds-border);
            border-radius: 12px;
            padding: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            color: #275166;
            font-weight: 600;
            transition: all 0.2s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background: rgba(13, 111, 141, 0.10);
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(120deg, rgba(13, 111, 141, 0.16), rgba(15, 118, 110, 0.14));
            color: #0d485d;
        }
        .stTabs [data-baseweb="tab-panel"] {
            background: rgba(255, 255, 255, 0.55);
            border: 1px solid var(--mds-border);
            border-radius: 12px;
            padding: 12px;
            margin-top: 8px;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #edf8fe 0%, #e6f2f7 100%);
            border-right: 1px solid var(--mds-border);
        }
        [data-testid="stMetric"] {
            background: var(--mds-surface);
            border: 1px solid var(--mds-border);
            border-radius: 12px;
            padding: 10px 12px;
            box-shadow: 0 4px 14px rgba(13, 86, 122, 0.08);
        }
        .stButton button, .stDownloadButton button {
            border-radius: 10px;
            border: 1px solid rgba(13, 111, 141, 0.36);
            background: linear-gradient(120deg, rgba(13, 111, 141, 0.92), rgba(15, 118, 110, 0.92));
            color: white;
            font-weight: 600;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .stButton button:hover, .stDownloadButton button:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 18px rgba(13, 86, 122, 0.18);
        }
        .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
            border-radius: 10px !important;
            border-color: rgba(13, 111, 141, 0.24) !important;
            background: rgba(255, 255, 255, 0.88) !important;
        }
        div[data-testid="stExpander"] {
            border: 1px solid var(--mds-border);
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.70);
        }
        div[data-testid="stProgressBar"] > div > div {
            background: linear-gradient(90deg, #0d6f8d, #0f766e) !important;
        }
        .stDataFrame, .stTable {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--mds-border);
        }
        @media (max-width: 980px) {
            .summary-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .workflow-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 600px) {
            .summary-grid {
                grid-template-columns: repeat(1, minmax(0, 1fr));
            }
            .workflow-strip {
                grid-template-columns: repeat(1, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, desc: str) -> None:
    st.markdown(
        f"""
        <div class="section-wrap">
          <div class="section-title">{title}</div>
          <div class="section-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def localized_patient(patient: Dict[str, Any]) -> Dict[str, Any]:
    return {PATIENT_LABEL_MAP.get(k, k): v for k, v in patient.items()}


def parse_multiline_list(text: str) -> List[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def parse_key_value_lines(text: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        sep = "：" if "：" in line else ":"
        if sep not in line:
            continue
        key, value = line.split(sep, 1)
        key = key.strip()
        value = value.strip()
        if key and value:
            result[key] = value
    return result


def dict_to_kv_lines(data: Dict[str, Any]) -> str:
    return "\n".join([f"{k}: {v}" for k, v in (data or {}).items()])


def to_date_or_today(text: str) -> date:
    try:
        return datetime.strptime((text or "")[:10], "%Y-%m-%d").date()
    except Exception:
        return date.today()


def call_llm(prompt: str, system_prompt: str) -> str:
    if not OPENAI_API_KEY:
        return ""
    try:
        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        resp = client.chat.completions.create(
            model=MODEL_TYPE,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""
    except Exception:
        return ""


def ai_generate_diagnosis_and_discharge_plan(context: Dict[str, Any]) -> Dict[str, Any]:
    prompt = (
        "请根据患者信息生成“建议诊断（最多3条）”和“出院建议”。"
        "治疗经过、病情记录不要生成。\n"
        "只返回JSON："
        '{"diagnosis":["..."],"discharge_plan":"..."}\n'
        f"患者信息：{json.dumps(context, ensure_ascii=False)}"
    )
    content = call_llm(
        prompt=prompt,
        system_prompt="你是临床文书助手，只返回JSON，不要输出任何解释。",
    )

    if content:
        try:
            obj = json.loads(content)
            if isinstance(obj, dict):
                return obj
        except Exception:
            match = re.search(r"\{.*\}", content, re.S)
            if match:
                try:
                    obj = json.loads(match.group(0))
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    pass

    # 无模型时本地回退
    complaint = str(context.get("chief_complaint", ""))
    symptoms = context.get("symptoms", []) or []
    diagnosis: List[str] = []
    if "胸" in complaint or any("胸" in x for x in symptoms):
        diagnosis.append("胸痛待查（建议完善心电图/心肌标志物）")
    if "发热" in complaint or any("发热" in x for x in symptoms):
        diagnosis.append("感染待查")
    if "口渴" in complaint or any("多尿" in x for x in symptoms):
        diagnosis.append("糖代谢异常待评估")
    if not diagnosis:
        diagnosis.append("建议结合检查结果进一步明确诊断")
    return {
        "diagnosis": diagnosis[:3],
        "discharge_plan": "建议规律复诊，监测关键指标变化，症状加重及时就医。",
    }


def render_pipeline_analysis(
    result: Dict[str, Any],
    allow_evidence_expander: bool = True,
) -> None:
    review_result = result.get("review_result", {}) or {}
    clinical_result = result.get("clinical_result", {}) or {}
    diagnosis_analysis = result.get("diagnosis_analysis", {}) or {}

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("文书质量分", f"{review_result.get('quality_score', 0) * 100:.1f}%")
    with col2:
        st.metric(
            "诊断一致性",
            f"{diagnosis_analysis.get('overall_consistency_score', 0) * 100:.1f}%",
        )
    with col3:
        st.metric("风险等级", diagnosis_analysis.get("risk_level", "未知"))
    with col4:
        st.metric("缺失字段数", len(clinical_result.get("missing_fields", []) or []))

    st.markdown("##### 执行链路")
    st.table(result.get("trace", []))

    st.markdown("##### 诊断依据分析")
    analysis_steps = diagnosis_analysis.get("analysis_steps", []) or []
    if analysis_steps:
        st.caption("分析步骤")
        st.table(analysis_steps)

    diagnosis_items = diagnosis_analysis.get("diagnosis_items", []) or []
    if diagnosis_items:
        st.caption("诊断证据明细")
        st.dataframe(
            [
                {
                    "诊断": item.get("diagnosis", ""),
                    "匹配关键词": "、".join(item.get("matched_keywords", []) or []),
                    "证据条数": item.get("evidence_count", 0),
                    "客观证据数": item.get("non_draft_evidence_count", 0),
                    "体征支持": (item.get("score_breakdown", {}) or {}).get("bucket_support", {}).get("vital", 0),
                    "检验支持": (item.get("score_breakdown", {}) or {}).get("bucket_support", {}).get("lab", 0),
                    "影像支持": (item.get("score_breakdown", {}) or {}).get("bucket_support", {}).get("imaging", 0),
                    "客观支持分": (item.get("score_breakdown", {}) or {}).get("objective_support_score", 0),
                    "草稿依赖率": (item.get("score_breakdown", {}) or {}).get("draft_ratio", 0),
                    "证据来源类型": "、".join(
                        sorted(
                            {
                                str(d.get("source_type", ""))
                                for d in (item.get("evidence_details", []) or [])
                                if str(d.get("source_type", "")).strip()
                            }
                        )
                    ),
                    "置信等级": item.get("confidence_level", "低"),
                    "得分": item.get("score", 0),
                }
                for item in diagnosis_items
            ],
            use_container_width=True,
        )
        for item in diagnosis_items:
            title = f"查看证据：{item.get('diagnosis', '未知诊断')}（{item.get('confidence_level', '低')}）"
            evidence = item.get("supporting_evidence", []) or []
            evidence_details = item.get("evidence_details", []) or []
            if allow_evidence_expander:
                with st.expander(title):
                    score_breakdown = item.get("score_breakdown", {}) or {}
                    st.caption(
                        "量化评分构成："
                        f"加权支持={score_breakdown.get('weighted_support_score', 0)}，"
                        f"客观支持={score_breakdown.get('objective_support_score', 0)}，"
                        f"草稿依赖率={score_breakdown.get('draft_ratio', 0)}，"
                        f"最终分={score_breakdown.get('final_score', item.get('score', 0))}"
                    )
                    if evidence_details:
                        st.dataframe(
                            [
                                {
                                    "关键词": d.get("keyword", ""),
                                    "来源类型": d.get("source_type", ""),
                                    "证据桶": d.get("source_bucket", ""),
                                    "字段路径": d.get("field", ""),
                                    "字段项": d.get("item_key", ""),
                                    "证据内容": d.get("evidence_text", ""),
                                    "是否草稿": "是" if d.get("is_draft", False) else "否",
                                }
                                for d in evidence_details
                            ],
                            use_container_width=True,
                        )
                    elif evidence:
                        for line in evidence:
                            st.write(f"- {line}")
                    else:
                        st.write("暂无可匹配证据。")
            else:
                st.markdown(f"**{title}**")
                score_breakdown = item.get("score_breakdown", {}) or {}
                st.caption(
                    "量化评分构成："
                    f"加权支持={score_breakdown.get('weighted_support_score', 0)}，"
                    f"客观支持={score_breakdown.get('objective_support_score', 0)}，"
                    f"草稿依赖率={score_breakdown.get('draft_ratio', 0)}，"
                    f"最终分={score_breakdown.get('final_score', item.get('score', 0))}"
                )
                if evidence_details:
                    st.dataframe(
                        [
                            {
                                "关键词": d.get("keyword", ""),
                                "来源类型": d.get("source_type", ""),
                                "证据桶": d.get("source_bucket", ""),
                                "字段路径": d.get("field", ""),
                                "字段项": d.get("item_key", ""),
                                "证据内容": d.get("evidence_text", ""),
                                "是否草稿": "是" if d.get("is_draft", False) else "否",
                            }
                            for d in evidence_details
                        ],
                        use_container_width=True,
                    )
                elif evidence:
                    for line in evidence:
                        st.write(f"- {line}")
                else:
                    st.write("暂无可匹配证据。")

    for warning in diagnosis_analysis.get("warnings", []) or []:
        st.warning(warning)
    for suggestion in diagnosis_analysis.get("improvement_suggestions", []) or []:
        st.info(suggestion)

    llm_commentary = str(diagnosis_analysis.get("llm_commentary", "") or "").strip()
    if llm_commentary:
        st.caption("AI质控总结")
        st.write(llm_commentary)


def init_state() -> None:
    defaults = {
        "current_patient": None,
        "selected_template_id": "discharge_summary",
        "selected_role": "doctor",
        "pipeline_result": None,
        "final_text": "",
        "new_name": "",
        "new_age": 40,
        "new_gender": "男",
        "new_admission_date": date.today(),
        "new_is_discharged": False,
        "new_discharge_date": date.today(),
        "new_chief_complaint": "",
        "new_symptoms_text": "",
        "new_bp": "",
        "new_hr": "",
        "new_temp": "",
        "new_rr": "",
        "new_spo2": "",
        "new_lab_text": "",
        "new_imaging_text": "",
        "new_diagnosis_text": "",
        "new_treatment": "",
        "new_clinical_course": "",
        "new_discharge_plan": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


st.set_page_config(page_title="医疗文书多智能体系统", page_icon="🩺", layout="wide")
inject_medical_theme()
init_state()

processor = DataProcessor()
orchestrator = MultiAgentOrchestrator()
review_agent = ReviewAgent()
template_mgr = TemplateManager()

hospital_records = processor.load_hospital_patients()
fused_records = processor.preprocess_and_fuse()

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-title">医疗文书辅助生成系统</div>
      <div class="hero-subtitle">
        医院患者管理 + 多智能体协同生成 + 在线复核确认
        <br/>医院患者：{len(hospital_records)} ｜ 融合记录：{len(fused_records)} ｜ 模板：{len(template_mgr.list_templates())}
      </div>
    </div>
    <div class="summary-grid">
      <div class="summary-card">
        <div class="summary-label">医院患者</div>
        <div class="summary-value">{len(hospital_records)}</div>
      </div>
      <div class="summary-card">
        <div class="summary-label">融合记录</div>
        <div class="summary-value">{len(fused_records)}</div>
      </div>
      <div class="summary-card">
        <div class="summary-label">模板数量</div>
        <div class="summary-value">{len(template_mgr.list_templates())}</div>
      </div>
      <div class="summary-card">
        <div class="summary-label">运行模式</div>
        <div class="summary-value">{'GPT/API' if OPENAI_API_KEY else 'Mock'}</div>
      </div>
    </div>
    <div class="workflow-strip">
      <div class="workflow-item">
        <div class="workflow-step">STEP 1</div>
        <div class="workflow-name">临床提取</div>
        <div class="workflow-desc">提取病史、体征、检验和影像，识别缺失字段。</div>
      </div>
      <div class="workflow-item">
        <div class="workflow-step">STEP 2</div>
        <div class="workflow-name">草稿生成</div>
        <div class="workflow-desc">按模板组织医疗文书，形成结构化初稿。</div>
      </div>
      <div class="workflow-item">
        <div class="workflow-step">STEP 3</div>
        <div class="workflow-name">质量审核</div>
        <div class="workflow-desc">检查完整性、规范性和可读性，给出修订建议。</div>
      </div>
      <div class="workflow-item">
        <div class="workflow-step">STEP 4</div>
        <div class="workflow-name">诊断依据分析</div>
        <div class="workflow-desc">按证据来源量化评分，输出一致性与风险级别。</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["医院患者管理", "数据预处理与融合", "多智能体协同生成", "在线编辑与确认", "模板库管理"]
)

with tab1:
    section_header(
        "医院患者管理",
        "患者ID自动分配；治疗经过和病情记录由医生手工填写，不由AI自动生成。",
    )

    patients = processor.load_hospital_patients()
    st.write(f"当前医院患者数：{len(patients)}")
    if patients:
        st.dataframe(
            [
                {
                    "患者ID": p.get("patient_id"),
                    "姓名": p.get("name"),
                    "年龄": p.get("age"),
                    "性别": p.get("gender"),
                    "诊断数": len(p.get("diagnosis", [])),
                }
                for p in patients
            ],
            use_container_width=True,
        )

    st.markdown("#### 新增患者")
    st.info(f"系统将自动分配患者ID：`{processor.generate_next_hospital_patient_id()}`")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.text_input("姓名", key="new_name")
    with c2:
        st.number_input("年龄", min_value=0, max_value=120, key="new_age")
    with c3:
        st.selectbox("性别", ["男", "女", "其他"], key="new_gender")

    d1, d2 = st.columns(2)
    with d1:
        st.date_input("入院日期", key="new_admission_date")
    with d2:
        st.checkbox("已出院", key="new_is_discharged")
        if st.session_state.new_is_discharged:
            st.date_input("出院日期", key="new_discharge_date")

    st.text_input("主诉", key="new_chief_complaint")
    st.text_area("症状（每行一条）", key="new_symptoms_text", height=90)

    st.markdown("**生命体征**")
    v1, v2, v3, v4, v5 = st.columns(5)
    with v1:
        st.text_input("血压", key="new_bp", placeholder="130/80 mmHg")
    with v2:
        st.text_input("心率", key="new_hr", placeholder="78 bpm")
    with v3:
        st.text_input("体温", key="new_temp", placeholder="36.7 C")
    with v4:
        st.text_input("呼吸频率", key="new_rr", placeholder="18 bpm")
    with v5:
        st.text_input("血氧饱和度", key="new_spo2", placeholder="98%")

    st.markdown("**检查结果**")
    st.text_area(
        "检验结果（每行：项目:结果）",
        key="new_lab_text",
        height=100,
        placeholder="HbA1c: 8.2%\n空腹血糖: 8.5 mmol/L",
    )
    st.text_area(
        "影像结果（每行：项目:结果）",
        key="new_imaging_text",
        height=90,
        placeholder="胸部CT: 双肺纹理增多",
    )

    st.markdown("**AI辅助（仅生成：诊断、出院建议）**")
    st.caption("治疗经过、病情记录请医生手工填写。")

    if st.button("AI生成诊断与出院建议", key="btn_ai_generate"):
        ai_progress = st.progress(0)
        ai_status = st.empty()
        ai_progress.progress(10)
        ai_status.info("正在检查输入上下文...")
        context = {
            "name": st.session_state.new_name,
            "age": st.session_state.new_age,
            "gender": st.session_state.new_gender,
            "chief_complaint": st.session_state.new_chief_complaint,
            "symptoms": parse_multiline_list(st.session_state.new_symptoms_text),
            "vital_signs": {
                "blood_pressure": st.session_state.new_bp,
                "heart_rate": st.session_state.new_hr,
                "temperature": st.session_state.new_temp,
                "respiratory_rate": st.session_state.new_rr,
                "oxygen_saturation": st.session_state.new_spo2,
            },
            "lab_results": parse_key_value_lines(st.session_state.new_lab_text),
            "imaging_results": parse_key_value_lines(st.session_state.new_imaging_text),
        }
        ai_progress.progress(30)

        ai_progress.progress(55)
        ai_status.info("正在调用大模型分析病情...")
        ai_data = ai_generate_diagnosis_and_discharge_plan(context)

        ai_progress.progress(82)
        ai_status.info("正在解析模型返回并回填字段...")
        st.session_state.new_diagnosis_text = "\n".join(ai_data.get("diagnosis", []))
        st.session_state.new_discharge_plan = str(ai_data.get("discharge_plan", "")).strip()

        ai_progress.progress(100)
        ai_status.success("AI辅助生成完成，已回填到诊断与出院建议。")
        st.success("已生成诊断和出院建议，请医生确认后保存。")
        st.rerun()

    st.text_area("诊断（每行一条）", key="new_diagnosis_text", height=90)
    st.text_area("治疗经过（手工）", key="new_treatment", height=90)
    st.text_area("病情记录（手工）", key="new_clinical_course", height=90)
    st.text_area("出院建议", key="new_discharge_plan", height=90)

    if st.button("保存新增患者", type="primary", key="btn_save_patient"):
        try:
            vital_signs = {
                "blood_pressure": st.session_state.new_bp.strip(),
                "heart_rate": st.session_state.new_hr.strip(),
                "temperature": st.session_state.new_temp.strip(),
                "respiratory_rate": st.session_state.new_rr.strip(),
                "oxygen_saturation": st.session_state.new_spo2.strip(),
            }
            vital_signs = {k: v for k, v in vital_signs.items() if v}

            payload = {
                "name": st.session_state.new_name.strip(),
                "age": int(st.session_state.new_age),
                "gender": st.session_state.new_gender,
                "admission_date": st.session_state.new_admission_date.strftime("%Y-%m-%d"),
                "discharge_date": (
                    st.session_state.new_discharge_date.strftime("%Y-%m-%d")
                    if st.session_state.new_is_discharged
                    else ""
                ),
                "diagnosis": parse_multiline_list(st.session_state.new_diagnosis_text),
                "chief_complaint": st.session_state.new_chief_complaint.strip(),
                "symptoms": parse_multiline_list(st.session_state.new_symptoms_text),
                "vital_signs": vital_signs,
                "lab_results": parse_key_value_lines(st.session_state.new_lab_text),
                "imaging_results": parse_key_value_lines(st.session_state.new_imaging_text),
                "treatment": st.session_state.new_treatment.strip(),
                "clinical_course": st.session_state.new_clinical_course.strip(),
                "discharge_plan": st.session_state.new_discharge_plan.strip(),
                "data_source": "hospital",
            }
            saved = processor.add_hospital_patient(payload)
            st.success(f"新增成功，患者ID：{saved.get('patient_id')}")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    st.markdown("---")
    st.markdown("#### 更新 / 删除患者")
    all_patients = processor.load_hospital_patients()
    if all_patients:
        labels = [f"{p.get('patient_id')} - {p.get('name')}" for p in all_patients]
        selected = st.selectbox("选择患者", labels, key="select_update_patient")
        current = all_patients[labels.index(selected)]
        st.json(localized_patient(current))

        with st.form("form_update_patient"):
            st.text_input("患者ID（只读）", value=current.get("patient_id", ""), disabled=True)
            edit_name = st.text_input("姓名", value=current.get("name", ""))
            edit_age = st.number_input("年龄", min_value=0, max_value=120, value=int(current.get("age", 0)))
            edit_gender = st.selectbox(
                "性别",
                ["男", "女", "其他"],
                index={"男": 0, "女": 1, "其他": 2}.get(current.get("gender", "男"), 0),
            )
            edit_admit = st.date_input("入院日期", value=to_date_or_today(current.get("admission_date", "")))
            edit_dis = st.date_input("出院日期", value=to_date_or_today(current.get("discharge_date", "")))
            edit_diag = st.text_area("诊断（每行一条）", value="\n".join(current.get("diagnosis", [])))
            edit_sym = st.text_area("症状（每行一条）", value="\n".join(current.get("symptoms", [])))
            edit_lab = st.text_area("检验结果（每行：项目:结果）", value=dict_to_kv_lines(current.get("lab_results", {})))
            edit_img = st.text_area("影像结果（每行：项目:结果）", value=dict_to_kv_lines(current.get("imaging_results", {})))
            edit_treat = st.text_area("治疗经过（手工）", value=current.get("treatment", ""))
            edit_course = st.text_area("病情记录（手工）", value=current.get("clinical_course", ""))
            edit_plan = st.text_area("出院建议", value=current.get("discharge_plan", ""))

            if st.form_submit_button("保存更新"):
                try:
                    processor.update_hospital_patient(
                        current.get("patient_id", ""),
                        {
                            "name": edit_name.strip(),
                            "age": int(edit_age),
                            "gender": edit_gender,
                            "admission_date": edit_admit.strftime("%Y-%m-%d"),
                            "discharge_date": edit_dis.strftime("%Y-%m-%d"),
                            "diagnosis": parse_multiline_list(edit_diag),
                            "symptoms": parse_multiline_list(edit_sym),
                            "lab_results": parse_key_value_lines(edit_lab),
                            "imaging_results": parse_key_value_lines(edit_img),
                            "treatment": edit_treat.strip(),
                            "clinical_course": edit_course.strip(),
                            "discharge_plan": edit_plan.strip(),
                        },
                    )
                    st.success("更新成功")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if st.button("删除该患者", key="btn_delete_patient"):
            if processor.delete_hospital_patient(current.get("patient_id", "")):
                st.success("删除成功")
                st.rerun()
            else:
                st.error("删除失败，患者不存在")

with tab2:
    section_header("数据预处理与融合", "统一清洗医院患者、样本和外部数据，生成可用于文书生成的融合数据。")
    st.write(f"医院患者：{len(processor.load_hospital_patients())}")
    st.write(f"样本数据：{len(processor.load_samples())}")
    st.write(f"融合记录：{len(processor.preprocess_and_fuse())}")
    if st.button("执行融合并预览", type="primary", key="btn_fuse"):
        fused = processor.preprocess_and_fuse()
        st.success(f"融合完成，共 {len(fused)} 条记录。")
        st.dataframe(fused[:200], use_container_width=True)
        st.caption("仅展示前 200 条。")

with tab3:
    section_header("多智能体协同生成", "临床提取 -> 草稿生成 -> 质量审核，输入可来自医院患者库或预处理融合数据。")
    source_label = st.selectbox(
        "生成数据来源",
        ["医院患者库", "融合数据集（预处理结果）"],
        key="select_generate_source",
    )
    if source_label == "医院患者库":
        patients = processor.load_hospital_patients()
    else:
        patients = processor.preprocess_and_fuse()

    if not patients:
        st.warning("当前数据来源暂无可用病例，请先录入患者或执行数据融合。")
    else:
        patient_options = []
        for idx, p in enumerate(patients):
            pid = str(p.get("patient_id", "")).strip() or f"NOID-{idx + 1:03d}"
            name = str(p.get("name", "")).strip() or "未命名"
            source = str(p.get("data_source", "unknown")).strip() or "unknown"
            diagnosis_preview = "、".join((p.get("diagnosis") or [])[:2])
            label = f"{pid} - {name} | 来源:{source}"
            if diagnosis_preview:
                label += f" | 诊断:{diagnosis_preview}"
            patient_options.append(label)

        selected_patient = st.selectbox("选择患者", patient_options, key="select_generate_patient")
        patient = patients[patient_options.index(selected_patient)]
        st.session_state.current_patient = patient
        st.caption(f"当前生成使用的数据来源：{source_label}")
        if source_label != "医院患者库":
            st.info("融合数据可能存在部分字段不完整，建议优先核对主诉、检验和影像后再生成。")

        role_label = st.selectbox("当前角色", list(ROLE_LABEL_TO_VALUE.keys()), key="select_generate_role")
        role = ROLE_LABEL_TO_VALUE[role_label]
        st.session_state.selected_role = role

        templates = template_mgr.list_templates(role=role)
        if not templates:
            st.error("当前角色无可用模板，请去“模板库管理”配置权限。")
        else:
            template_options = [f"{t.get('name', t['id'])}（{t['id']}）" for t in templates]
            selected_template = st.selectbox("选择模板", template_options, key="select_generate_template")
            template = templates[template_options.index(selected_template)]
            st.session_state.selected_template_id = template["id"]

            col1, col2 = st.columns(2)
            with col1:
                st.caption("患者上下文")
                st.json(localized_patient(patient))
            with col2:
                st.caption("模板信息")
                st.json(template)

            progress_bar = st.progress(0)
            progress_text = st.empty()

            if st.button("开始协同生成", type="primary", key="btn_generate"):
                try:
                    progress_text.info("准备开始协同生成...")

                    def on_progress(percent: int, message: str) -> None:
                        progress_bar.progress(percent)
                        progress_text.info(f"进度 {percent}%：{message}")

                    result = orchestrator.generate_document(
                        patient=patient,
                        template=template,
                        role=role,
                        progress_callback=on_progress,
                    )
                    st.session_state.pipeline_result = result
                    st.session_state.final_text = result.get("final_draft", "")
                    progress_bar.progress(100)
                    progress_text.success("协同生成已完成。")
                    st.success("生成完成")
                except Exception as exc:
                    progress_text.error("协同生成失败，请检查输入数据或模型连接。")
                    st.error(str(exc))

            if st.session_state.pipeline_result:
                result = st.session_state.pipeline_result
                st.text_area("生成文书预览", result.get("final_draft", ""), height=260, disabled=True)
                render_pipeline_analysis(result)

with tab4:
    section_header("在线编辑与确认", "支持人工修订、复核评分和最终确认归档。")
    if not st.session_state.pipeline_result:
        st.info("请先在“多智能体协同生成”页签生成文书。")
    else:
        with st.expander("查看分析过程与结果", expanded=False):
            render_pipeline_analysis(
                st.session_state.pipeline_result,
                allow_evidence_expander=False,
            )

        st.text_area("编辑文书内容", key="final_text", height=320)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("复核当前文书", key="btn_review_draft"):
                template = template_mgr.get_template(
                    st.session_state.selected_template_id,
                    role=st.session_state.selected_role,
                )
                review = review_agent.execute(
                    {
                        "draft": st.session_state.final_text,
                        "template": template,
                        "role": st.session_state.selected_role,
                    }
                )
                st.metric("复核得分", f"{review['quality_score'] * 100:.1f}%")
                if review.get("suggestions"):
                    for s in review.get("suggestions", []):
                        st.warning(s)
                else:
                    st.success("未发现明显结构性问题。")
        with c2:
            if st.button("确认并保存", type="primary", key="btn_confirm"):
                patient = st.session_state.current_patient or {}
                payload = {
                    "patient_id": patient.get("patient_id"),
                    "template_id": st.session_state.selected_template_id,
                    "role": st.session_state.selected_role,
                    "confirmed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "final_text": st.session_state.final_text,
                }
                file_name = f"confirmed_{payload['patient_id']}_{payload['template_id']}.json"
                path = processor.save_record(payload, filename=file_name)
                st.success(f"文书已保存：{path}")

with tab5:
    section_header("模板库管理", "支持模板增删改查、分类筛选和权限分配。")
    col1, col2 = st.columns(2)
    with col1:
        category_filter = st.selectbox(
            "按分类筛选",
            ["全部"] + template_mgr.list_categories(),
            key="template_filter_category",
        )
    with col2:
        role_filter_label = st.selectbox(
            "按角色筛选",
            ["全部"] + list(ROLE_LABEL_TO_VALUE.keys()),
            key="template_filter_role",
        )
    category = None if category_filter == "全部" else category_filter
    role_filter = None if role_filter_label == "全部" else ROLE_LABEL_TO_VALUE[role_filter_label]
    filtered = template_mgr.list_templates(category=category, role=role_filter)
    st.write(f"模板数量：{len(filtered)}")
    if filtered:
        st.dataframe(
            [
                {
                    "模板ID": x.get("id"),
                    "模板名称": x.get("name"),
                    "分类": x.get("category"),
                    "描述": x.get("description"),
                }
                for x in filtered
            ],
            use_container_width=True,
        )

    st.markdown("---")
    st.markdown("#### 新增模板")
    with st.form("form_create_template"):
        new_id = st.text_input("模板ID")
        new_name = st.text_input("模板名称")
        new_category = st.text_input("分类", value="general")
        new_desc = st.text_input("描述")
        new_sections = st.text_area("章节（每行一条）")
        new_prompt = st.text_area("提示词")
        if st.form_submit_button("创建模板"):
            try:
                template_mgr.add_template(
                    template_id=new_id.strip(),
                    template={
                        "name": new_name.strip() or new_id.strip(),
                        "category": new_category.strip() or "general",
                        "description": new_desc.strip(),
                        "sections": parse_multiline_list(new_sections),
                        "prompt": new_prompt.strip(),
                        "allowed_roles": {
                            "doctor": ["read", "use", "edit"],
                            "nurse": ["read", "use"],
                            "admin": ["read", "use", "edit", "delete"],
                        },
                    },
                    operator_role="admin",
                )
                st.success("模板创建成功")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    st.markdown("---")
    st.markdown("#### 更新 / 删除 / 权限")
    all_templates = template_mgr.list_templates()
    if all_templates:
        options = [f"{t.get('name', t['id'])}（{t['id']}）" for t in all_templates]
        selected = st.selectbox("选择模板", options, key="template_manage_select")
        current = all_templates[options.index(selected)]
        st.json(current)

        with st.form("form_update_template"):
            edit_name = st.text_input("模板名称", value=current.get("name", ""))
            edit_cat = st.text_input("分类", value=current.get("category", "general"))
            edit_desc = st.text_input("描述", value=current.get("description", ""))
            edit_sections = st.text_area("章节（每行一条）", value="\n".join(current.get("sections", [])))
            edit_prompt = st.text_area("提示词", value=current.get("prompt", ""))
            if st.form_submit_button("保存更新"):
                try:
                    template_mgr.update_template(
                        current.get("id", ""),
                        {
                            "name": edit_name.strip(),
                            "category": edit_cat.strip(),
                            "description": edit_desc.strip(),
                            "sections": parse_multiline_list(edit_sections),
                            "prompt": edit_prompt.strip(),
                        },
                        operator_role="admin",
                    )
                    st.success("模板更新成功")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        p1, p2, p3 = st.columns(3)
        with p1:
            perm_role_label = st.selectbox("角色", list(ROLE_LABEL_TO_VALUE.keys()), key="template_perm_role")
        with p2:
            perm_text = st.text_input("权限（逗号分隔）", value="read,use")
        with p3:
            if st.button("更新权限", key="btn_update_template_perm"):
                try:
                    perms = [x.strip() for x in perm_text.split(",") if x.strip()]
                    template_mgr.assign_permission(
                        current.get("id", ""),
                        role=ROLE_LABEL_TO_VALUE[perm_role_label],
                        permissions=perms,
                        operator_role="admin",
                    )
                    st.success("权限更新成功")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if st.button("删除该模板", key="btn_delete_template"):
            try:
                deleted = template_mgr.delete_template(current.get("id", ""), operator_role="admin")
                if deleted:
                    st.success("模板删除成功")
                    st.rerun()
                else:
                    st.error("模板不存在")
            except Exception as exc:
                st.error(str(exc))

st.sidebar.header("系统状态")
st.sidebar.write(f"医院患者：{len(processor.load_hospital_patients())}")
st.sidebar.write(f"融合记录：{len(processor.preprocess_and_fuse())}")
st.sidebar.write(f"模板数量：{len(template_mgr.list_templates())}")
st.sidebar.write(f"当前角色：{ROLE_VALUE_TO_LABEL.get(st.session_state.selected_role, '医生')}")

