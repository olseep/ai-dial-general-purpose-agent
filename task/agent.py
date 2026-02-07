import asyncio
import json
from typing import Any

from aidial_client import AsyncDial
from aidial_client.types.chat.legacy.chat_completion import CustomContent, ToolCall
from aidial_sdk.chat_completion import Message, Role, Choice, Request, Response

from task.tools.base import BaseTool
from task.tools.models import ToolCallParams
from task.utils.constants import TOOL_CALL_HISTORY_KEY
from task.utils.history import unpack_messages
from task.utils.stage import StageProcessor


class GeneralPurposeAgent:

    def __init__(
            self,
            endpoint: str,
            system_prompt: str,
            tools: list[BaseTool],
    ):
        self.endpoint = endpoint
        self.system_prompt = system_prompt
        self.tools = tools
        self._tools_dict = {tool.name: tool for tool in tools}
        self.state = {TOOL_CALL_HISTORY_KEY: []}

    async def handle_request(self, deployment_name: str, choice: Choice, request: Request, response: Response) -> Message:
        client = AsyncDial(
            base_url=self.endpoint,
            api_key=request.api_key,
            api_version=getattr(request, 'api_version', '2025-01-01-preview') or '2025-01-01-preview'
        )

        messages = self._prepare_messages(request.messages)

        chunks = await client.chat.completions.create(
            messages=messages,
            tools=[tool.schema for tool in self.tools],
            deployment_name=deployment_name,
            stream=True,
        )

        tool_call_index_map: dict[int, Any] = {}
        content = ""

        async for chunk in chunks:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta:
                    if delta.content:
                        choice.append_content(delta.content)
                        content += delta.content
                    if delta.tool_calls:
                        for tool_call_delta in delta.tool_calls:
                            if tool_call_delta.id:
                                tool_call_index_map[tool_call_delta.index] = tool_call_delta
                            else:
                                existing_tc = tool_call_index_map[tool_call_delta.index]
                                if tool_call_delta.function:
                                    argument_chunk = tool_call_delta.function.arguments or ""
                                    if existing_tc.function:
                                        existing_tc.function.arguments = (existing_tc.function.arguments or "") + argument_chunk

        assistant_message = Message(
            role=Role.ASSISTANT,
            content=content if content else None,
            tool_calls=[ToolCall.validate(tc) for tc in tool_call_index_map.values()] if tool_call_index_map else None,
        )

        if assistant_message.tool_calls:
            tasks = []
            conversation_id = request.headers.get("x-conversation-id", "")
            for tool_call in assistant_message.tool_calls:
                tasks.append(
                    self._process_tool_call(
                        tool_call=tool_call,
                        choice=choice,
                        api_key=request.api_key,
                        conversation_id=conversation_id,
                    )
                )
            tool_messages = await asyncio.gather(*tasks)

            self.state[TOOL_CALL_HISTORY_KEY].append(assistant_message.dict(exclude_none=True))
            self.state[TOOL_CALL_HISTORY_KEY].extend(tool_messages)

            return await self.handle_request(deployment_name, choice, request, response)

        choice.set_state(self.state)
        return assistant_message

    def _prepare_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        unpacked = unpack_messages(messages, self.state.get(TOOL_CALL_HISTORY_KEY, []))
        unpacked.insert(0, {"role": "system", "content": self.system_prompt})

        print("=== Conversation History ===")
        for msg in unpacked:
            print(json.dumps(msg, default=str))
        print("=== End History ===")

        return unpacked

    async def _process_tool_call(self, tool_call: ToolCall, choice: Choice, api_key: str, conversation_id: str) -> dict[str, Any]:
        tool_name = tool_call.function.name
        stage = StageProcessor.open_stage(choice, tool_name)

        tool = self._tools_dict.get(tool_name)

        if tool and tool.show_in_stage:
            stage.append_content("## Request arguments: \n")
            stage.append_content(f"```json\n\r{json.dumps(json.loads(tool_call.function.arguments), indent=2)}\n\r```\n\r")
            stage.append_content("## Response: \n")

        tool_call_params = ToolCallParams(
            tool_call=tool_call,
            stage=stage,
            choice=choice,
            api_key=api_key,
            conversation_id=conversation_id,
        )

        result_message = await tool.execute(tool_call_params)

        StageProcessor.close_stage_safely(stage)

        return result_message.dict(exclude_none=True)
