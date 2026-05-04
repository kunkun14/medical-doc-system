from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional


class TemplateManager:
    def __init__(self, template_dir: str = "templates", filename: str = "default.yaml"):
        self.template_dir = Path(template_dir)
        self.template_dir.mkdir(parents=True, exist_ok=True)
        self.template_file = self.template_dir / filename
        self.data: Dict[str, Any] = {"meta": {"version": 2}, "templates": {}}
        self.load_templates()

    def load_templates(self) -> None:
        if not self.template_file.exists():
            self.save_templates()
            return

        with open(self.template_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        # 兼容旧结构：直接以模板名作为一级 key
        if "templates" not in raw:
            migrated = {}
            for key, value in raw.items():
                if not isinstance(value, dict):
                    continue
                migrated[key] = {
                    "name": value.get("name", key),
                    "category": value.get("category", "general"),
                    "sections": value.get("sections", []),
                    "prompt": value.get("prompt", ""),
                    "allowed_roles": {
                        "doctor": ["read", "use", "edit", "delete"],
                        "nurse": ["read", "use"],
                        "admin": ["read", "use", "edit", "delete"],
                    },
                    "description": value.get("description", ""),
                }
            self.data = {"meta": {"version": 2, "migrated": True}, "templates": migrated}
            self.save_templates()
            return

        self.data = raw
        self.data.setdefault("meta", {"version": 2})
        self.data.setdefault("templates", {})

    def save_templates(self) -> None:
        with open(self.template_file, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.data, f, allow_unicode=True, sort_keys=False)

    def list_templates(
        self,
        category: Optional[str] = None,
        role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        items = []
        for template_id, template in self.data.get("templates", {}).items():
            if category and template.get("category") != category:
                continue
            if role and not self._has_permission(template, role, "read"):
                continue
            items.append({"id": template_id, **template})
        return items

    def list_categories(self) -> List[str]:
        categories = {
            template.get("category", "general")
            for template in self.data.get("templates", {}).values()
        }
        return sorted(categories)

    def get_template(self, template_id: str, role: Optional[str] = None) -> Dict[str, Any]:
        template = self.data.get("templates", {}).get(template_id, {})
        if not template:
            return {}
        if role and not self._has_permission(template, role, "read"):
            return {}
        return {"id": template_id, **template}

    def add_template(
        self,
        template_id: str,
        template: Dict[str, Any],
        operator_role: str = "admin",
    ) -> Dict[str, Any]:
        self._validate_operator(operator_role, required="edit")
        if template_id in self.data["templates"]:
            raise ValueError("模板ID已存在")
        self.data["templates"][template_id] = self._sanitize_template(template)
        self.save_templates()
        return self.get_template(template_id)

    def update_template(
        self,
        template_id: str,
        patch: Dict[str, Any],
        operator_role: str = "admin",
    ) -> Dict[str, Any]:
        self._validate_operator(operator_role, required="edit")
        if template_id not in self.data["templates"]:
            raise KeyError("模板不存在")
        current = self.data["templates"][template_id]
        current.update(patch or {})
        self.data["templates"][template_id] = self._sanitize_template(current)
        self.save_templates()
        return self.get_template(template_id)

    def delete_template(self, template_id: str, operator_role: str = "admin") -> bool:
        self._validate_operator(operator_role, required="delete")
        if template_id not in self.data["templates"]:
            return False
        del self.data["templates"][template_id]
        self.save_templates()
        return True

    def assign_permission(
        self,
        template_id: str,
        role: str,
        permissions: List[str],
        operator_role: str = "admin",
    ) -> Dict[str, Any]:
        self._validate_operator(operator_role, required="edit")
        template = self.data["templates"].get(template_id)
        if not template:
            raise KeyError("模板不存在")
        template.setdefault("allowed_roles", {})
        template["allowed_roles"][role] = sorted(set(permissions))
        self.save_templates()
        return self.get_template(template_id)

    def has_permission(self, template_id: str, role: str, action: str) -> bool:
        template = self.data.get("templates", {}).get(template_id, {})
        if not template:
            return False
        return self._has_permission(template, role, action)

    @staticmethod
    def _has_permission(template: Dict[str, Any], role: str, action: str) -> bool:
        role_map = template.get("allowed_roles", {})
        perms = role_map.get(role) or role_map.get("default", [])
        return action in perms

    def _validate_operator(self, role: str, required: str) -> None:
        if role == "admin":
            return
        if required in {"edit", "delete"}:
            raise PermissionError("仅管理员可进行该操作")

    @staticmethod
    def _sanitize_template(template: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "name": str(template.get("name", "未命名模板")),
            "category": str(template.get("category", "general")),
            "description": str(template.get("description", "")),
            "sections": template.get("sections", []),
            "prompt": str(template.get("prompt", "")),
            "allowed_roles": template.get("allowed_roles", {
                "doctor": ["read", "use", "edit", "delete"],
                "nurse": ["read", "use"],
                "admin": ["read", "use", "edit", "delete"],
            }),
        }
