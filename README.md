# 基于多智能体的医疗文书辅助生成系统

本项目实现了一个面向毕设场景的医疗文书辅助系统原型，覆盖以下核心能力：

1. 医疗病历数据预处理与多源融合
2. 多智能体协同生成与审核优化
3. 提示词模板库管理（增删改查、分类、权限分配）
4. 在线编辑与确认保存

## 功能概览

- 数据层：
  - `DataProcessor` 支持样本读取、标准化清洗、跨源融合。
- 多智能体层：
  - `ClinicalAgent`：临床信息提取与缺失项识别。
  - `DraftAgent`：依据模板生成文书草稿。
  - `ReviewAgent`：规则+LLM双通道审核与评分。
  - `MultiAgentOrchestrator`：编排执行链路并输出可追踪轨迹。
- 模板管理层：
  - `TemplateManager` 支持模板 CRUD、分类筛选、角色权限管理。
- 应用层：
  - `FastAPI` 对外提供 RESTful 接口。
  - `Streamlit` 提供可交互 Web 原型（生成、编辑、确认、模板运维）。

## 项目结构

```text
medical-doc-system/
├── agents/
│   ├── base.py
│   ├── clinical.py
│   ├── draft.py
│   ├── review.py
│   └── orchestrator.py
├── data/
│   ├── utils.py
│   └── samples.json
├── templates/
│   ├── manager.py
│   └── default.yaml
├── ui/
│   ├── api.py
│   └── app.py
├── config.py
├── main.py
└── requirements.txt
```

## 环境准备

```bash
cd E:\medical-doc-system
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`.env` 示例：

```env
MODEL_TYPE=mock
OPENAI_API_KEY=your_key_here
```

说明：
- `MODEL_TYPE=mock` 时走本地 Mock，方便离线演示。
- 若设置为 `gpt-*` 且提供有效 key，会尝试调用 OpenAI 接口；失败自动回退 Mock。

## 启动方式

```bash
# 方式1：前端原型
streamlit run ui/app.py

# 方式2：后端 API
python -m uvicorn ui.api:app --reload --host 0.0.0.0 --port 8000

# 方式3：菜单入口
python main.py
```

## API 说明（核心）

- `GET /samples`：获取样本病历
- `GET /dataset/fused`：获取预处理与融合后的数据
- `POST /generate`：执行多智能体协同生成
- `POST /review`：审核文书草稿
- `POST /confirm`：确认并保存最终文书
- `GET /templates`：模板列表（支持分类和角色过滤）
- `POST /templates`：新增模板
- `PUT /templates/{template_id}`：更新模板
- `DELETE /templates/{template_id}`：删除模板
- `PUT /templates/{template_id}/permissions`：更新模板权限

## Streamlit 演示建议流程

1. 在“数据预处理与融合”页签执行多源融合。
2. 在“多智能体协同生成”选择患者、角色、模板并生成文书。
3. 在“在线编辑与确认”人工修订后复核并保存。
4. 在“模板库管理”演示模板 CRUD、分类筛选、权限调整。

## 与毕设任务对应关系

1. 数据收集、预处理、多源融合：
   - `data/utils.py` 中 `load_multi_source_records`、`process_record`、`preprocess_and_fuse`。
2. 多智能体协同架构与总体设计：
   - `agents/orchestrator.py` 编排 Clinical -> Draft -> Review。
3. 模板库管理与权限分配：
   - `templates/manager.py` 提供分类、权限、CRUD。
4. 系统核心功能与在线编辑确认：
   - `ui/api.py` + `ui/app.py` 完成协同生成、校验优化、在线编辑、确认保存。

## 注意事项

- 本项目用于教学与毕设演示，不可直接用于真实临床诊疗决策。
- 真实生产环境需补充：
  - 严格脱敏与安全合规机制
  - 医疗术语知识库与编码规范校验
  - 日志审计、权限体系、模型输出风险控制
