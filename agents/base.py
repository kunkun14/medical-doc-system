from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from config import MODEL_TYPE, OPENAI_API_KEY, OPENAI_BASE_URL


class BaseAgent(ABC):
    def __init__(self, name: str, model: Optional[str] = None):
        self.name = name
        self.model = model or MODEL_TYPE

    @abstractmethod
    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        pass

    def _call_llm(self, prompt: str, system_prompt: str = "") -> str:
        if self.model == "mock" or not OPENAI_API_KEY:
            return self._mock_response(prompt)
        return self._call_openai(prompt, system_prompt)

    def _call_openai(self, prompt: str, system_prompt: str = "") -> str:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
            response = client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt or "你是专业的医疗文书辅助智能体。",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content or ""
        except Exception:
            return self._mock_response(prompt)

    def _mock_response(self, prompt: str) -> str:
        preview = prompt[:80].replace("\n", " ")
        return f"[Mock:{self.name}] 已处理请求：{preview}..."
