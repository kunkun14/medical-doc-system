from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from agents import MultiAgentOrchestrator, ReviewAgent
from data.utils import DataProcessor
from templates import TemplateManager

app = FastAPI(title="医疗文书 API", version="2.2")

processor = DataProcessor()
orchestrator = MultiAgentOrchestrator()
review_agent = ReviewAgent()
template_mgr = TemplateManager()


class PatientRecord(BaseModel):
    patient_id: str = ""
    name: str
    age: int = 0
    gender: str = ""
    admission_date: str = ""
    discharge_date: str = ""
    diagnosis: List[str] = Field(default_factory=list)
    chief_complaint: str = ""
    symptoms: List[str] = Field(default_factory=list)
    vital_signs: Dict[str, Any] = Field(default_factory=dict)
    lab_results: Dict[str, Any] = Field(default_factory=dict)
    imaging_results: Dict[str, Any] = Field(default_factory=dict)
    treatment: str = ""
    clinical_course: str = ""
    discharge_plan: str = ""
    data_source: str = "hospital"


class GenerateRequest(BaseModel):
    patient: PatientRecord
    template_id: str = "discharge_summary"
    role: str = "doctor"


class ReviewRequest(BaseModel):
    draft: str
    template_id: str = "discharge_summary"
    role: str = "doctor"


class ConfirmRequest(BaseModel):
    patient_id: str
    template_id: str
    role: str = "doctor"
    final_text: str


class TemplatePayload(BaseModel):
    name: str
    category: str = "general"
    description: str = ""
    sections: List[str] = Field(default_factory=list)
    prompt: str = ""
    allowed_roles: Dict[str, List[str]] = Field(default_factory=dict)


class TemplateCreateRequest(BaseModel):
    template_id: str
    operator_role: str = "admin"
    template: TemplatePayload


class TemplateUpdateRequest(BaseModel):
    operator_role: str = "admin"
    patch: Dict[str, Any]


class PermissionUpdateRequest(BaseModel):
    operator_role: str = "admin"
    role: str
    permissions: List[str]


@app.get("/")
def root() -> Dict[str, str]:
    return {"message": "医疗文书生成系统 API v2.2"}


@app.get("/samples")
def get_samples() -> Dict[str, Any]:
    return {"data": processor.load_samples()}


@app.get("/dataset/fused")
def get_fused_dataset() -> Dict[str, Any]:
    data = processor.preprocess_and_fuse()
    return {"data": data, "count": len(data)}


@app.get("/patients/hospital")
def list_hospital_patients() -> Dict[str, Any]:
    data = processor.load_hospital_patients()
    return {"data": data, "count": len(data)}


@app.get("/patients/hospital-next-id")
def get_next_hospital_patient_id() -> Dict[str, Any]:
    return {"patient_id": processor.generate_next_hospital_patient_id()}


@app.get("/patients/hospital/{patient_id}")
def get_hospital_patient(patient_id: str) -> Dict[str, Any]:
    patient = processor.get_hospital_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="患者不存在")
    return {"data": patient}


@app.post("/patients/hospital")
def create_hospital_patient(payload: PatientRecord) -> Dict[str, Any]:
    try:
        data = processor.add_hospital_patient(payload.model_dump())
        return {"status": "success", "data": data}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.put("/patients/hospital/{patient_id}")
def update_hospital_patient(patient_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        data = processor.update_hospital_patient(patient_id, payload)
        return {"status": "success", "data": data}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/patients/hospital/{patient_id}")
def delete_hospital_patient(patient_id: str) -> Dict[str, Any]:
    deleted = processor.delete_hospital_patient(patient_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="患者不存在")
    return {"status": "success", "deleted": patient_id}


@app.post("/generate")
def generate_document(payload: GenerateRequest) -> Dict[str, Any]:
    try:
        template = template_mgr.get_template(payload.template_id, role=payload.role)
        if not template:
            raise HTTPException(status_code=404, detail="模板不存在或无访问权限")
        if not template_mgr.has_permission(payload.template_id, payload.role, "use"):
            raise HTTPException(status_code=403, detail="当前角色无模板使用权限")
        result = orchestrator.generate_document(
            patient=payload.patient.model_dump(),
            template=template,
            role=payload.role,
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/review")
def review_document(payload: ReviewRequest) -> Dict[str, Any]:
    try:
        template = template_mgr.get_template(payload.template_id, role=payload.role)
        if not template:
            raise HTTPException(status_code=404, detail="模板不存在或无访问权限")
        result = review_agent.execute(
            {"draft": payload.draft, "template": template, "role": payload.role}
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/confirm")
def confirm_document(payload: ConfirmRequest) -> Dict[str, Any]:
    try:
        output = {
            "patient_id": payload.patient_id,
            "template_id": payload.template_id,
            "role": payload.role,
            "final_text": payload.final_text,
            "confirmed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        filename = f"confirmed_{payload.patient_id}_{payload.template_id}.json"
        filepath = processor.save_record(output, filename=filename)
        return {"status": "success", "saved_to": filepath}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/templates")
def list_templates(
    category: Optional[str] = Query(default=None),
    role: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    return {"templates": template_mgr.list_templates(category=category, role=role)}


@app.get("/templates/categories")
def list_categories() -> Dict[str, Any]:
    return {"categories": template_mgr.list_categories()}


@app.get("/templates/{template_id}")
def get_template(template_id: str, role: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    template = template_mgr.get_template(template_id, role=role)
    if not template:
        raise HTTPException(status_code=404, detail="模板不存在或无访问权限")
    return template


@app.post("/templates")
def create_template(payload: TemplateCreateRequest) -> Dict[str, Any]:
    try:
        template = template_mgr.add_template(
            template_id=payload.template_id,
            template=payload.template.model_dump(),
            operator_role=payload.operator_role,
        )
        return {"status": "success", "template": template}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.put("/templates/{template_id}")
def update_template(template_id: str, payload: TemplateUpdateRequest) -> Dict[str, Any]:
    try:
        template = template_mgr.update_template(
            template_id=template_id,
            patch=payload.patch,
            operator_role=payload.operator_role,
        )
        return {"status": "success", "template": template}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/templates/{template_id}")
def delete_template(template_id: str, operator_role: str = Query(default="admin")) -> Dict[str, Any]:
    try:
        deleted = template_mgr.delete_template(template_id, operator_role=operator_role)
        if not deleted:
            raise HTTPException(status_code=404, detail="模板不存在")
        return {"status": "success", "deleted": template_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.put("/templates/{template_id}/permissions")
def update_template_permissions(
    template_id: str, payload: PermissionUpdateRequest
) -> Dict[str, Any]:
    try:
        template = template_mgr.assign_permission(
            template_id=template_id,
            role=payload.role,
            permissions=payload.permissions,
            operator_role=payload.operator_role,
        )
        return {"status": "success", "template": template}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
