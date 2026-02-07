import json
from abc import ABC, abstractmethod
from typing import Any

from aidial_client import AsyncDial
from aidial_sdk.chat_completion import Message, Role, CustomContent, Attachment
from pydantic import StrictStr

from task.tools.base import BaseTool
from task.tools.models import ToolCallParams


class DeploymentTool(BaseTool, ABC):

    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    @property
    @abstractmethod
    def deployment_name(self) -> str:
        pass

    @property
    def tool_parameters(self) -> dict[str, Any]:
        return {}

    @property
    def system_prompt(self) -> str | None:
        return None

    async def _execute(self, tool_call_params: ToolCallParams) -> str | Message:
        arguments = json.loads(tool_call_params.tool_call.function.arguments)
        prompt = arguments.get("prompt", "")
        arguments.pop("prompt", None)

        client = AsyncDial(
            base_url=self.endpoint,
            api_key=tool_call_params.api_key,
            api_version="2025-01-01-preview"
        )

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        chunks = await client.chat.completions.create(
            messages=messages,
            stream=True,
            deployment_name=self.deployment_name,
            extra_body={"custom_fields": arguments} if arguments else None,
            **self.tool_parameters
        )

        content = ""
        attachments = []
        stage = tool_call_params.stage

        async for chunk in chunks:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta:
                    if delta.content:
                        content += delta.content
                        stage.append_content(delta.content)
                    if hasattr(delta, 'custom_content') and delta.custom_content:
                        if hasattr(delta.custom_content, 'attachments') and delta.custom_content.attachments:
                            for att in delta.custom_content.attachments:
                                attachments.append(att)
                                stage.add_attachment(
                                    type=att.type,
                                    title=att.title,
                                    url=att.url,
                                )

        custom_content = None
        if attachments:
            custom_content = CustomContent(
                attachments=[
                    Attachment(
                        type=att.type,
                        title=att.title,
                        url=att.url,
                    ) for att in attachments
                ]
            )

        return Message(
            role=Role.TOOL,
            content=StrictStr(content) if content else None,
            custom_content=custom_content,
            tool_call_id=StrictStr(tool_call_params.tool_call.id),
        )
