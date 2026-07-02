"""Native Anthropic Claude LLM service implementation."""

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx
from loguru import logger
from pydantic import BaseModel, Field

from unleashx.adapters.services.anthropic_adapter import AnthropicLLMAdapter
from unleashx.frames.frames import (
    AudioRawFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
)
from unleashx.metrics.metrics import LLMTokenUsage
from unleashx.processors.aggregators.llm_response import (
    LLMAssistantAggregatorParams,
    LLMUserAggregatorParams,
)
from unleashx.processors.aggregators.openai_llm_context import (
    OpenAILLMContext,
    OpenAILLMContextFrame,
)
from unleashx.processors.frame_processor import FrameDirection
from unleashx.services.llm_service import LLMService
from unleashx.services.openai.llm import (
    OpenAIAssistantContextAggregator,
    OpenAIUserContextAggregator,
)
from unleashx.utils.tracing.service_decorators import traced_llm

try:
    from anthropic import AsyncAnthropic
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("In order to use Anthropic Claude, you need to `pip install anthropic`.")
    raise Exception(f"Missing module: {e}")


@dataclass
class AnthropicContextAggregatorPair:
    _user: "AnthropicUserContextAggregator"
    _assistant: "AnthropicAssistantContextAggregator"

    def user(self) -> "AnthropicUserContextAggregator":
        return self._user

    def assistant(self) -> "AnthropicAssistantContextAggregator":
        return self._assistant


class AnthropicLLMContext(OpenAILLMContext):
    def __init__(
        self,
        messages: Optional[List[dict]] = None,
        tools: Optional[List[dict]] = None,
        tool_choice: Optional[dict] = None,
        *,
        system: Optional[str] = None,
    ):
        super().__init__(messages=messages, tools=tools, tool_choice=tool_choice)
        self.system = system

    @staticmethod
    def upgrade_to_anthropic(obj: OpenAILLMContext) -> "AnthropicLLMContext":
        if isinstance(obj, OpenAILLMContext) and not isinstance(obj, AnthropicLLMContext):
            obj.__class__ = AnthropicLLMContext
            obj.system = getattr(obj, "system", None)
            obj._restructure_from_openai_messages()
        elif isinstance(obj, AnthropicLLMContext):
            obj._restructure_from_anthropic_messages()
        return obj

    @classmethod
    def from_openai_context(cls, openai_context: OpenAILLMContext):
        self = cls(
            messages=openai_context.messages,
            tools=openai_context.tools,
            tool_choice=openai_context.tool_choice,
            system=getattr(openai_context, "system", None),
        )
        self.set_llm_adapter(openai_context.get_llm_adapter())
        self._restructure_from_openai_messages()
        return self

    @classmethod
    def from_messages(cls, messages: List[dict]) -> "AnthropicLLMContext":
        self = cls(messages=messages)
        self._restructure_from_openai_messages()
        return self

    def _tool_choice_to_anthropic(self):
        tool_choice = self.tool_choice
        if not tool_choice:
            return None
        if tool_choice == "auto":
            return {"type": "auto"}
        if tool_choice == "required":
            return {"type": "any"}
        if tool_choice == "none":
            return {"type": "none"}
        if isinstance(tool_choice, dict) and "function" in tool_choice:
            return {"type": "tool", "name": tool_choice["function"]["name"]}
        return tool_choice

    def set_messages(self, messages: List):
        self._messages[:] = messages
        self._restructure_from_openai_messages()

    @staticmethod
    def _sanitize_text_value(value: Any) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        if text == "(empty)":
            return ""
        return text

    def _normalize_block_content(self, content: Any) -> List[dict]:
        if isinstance(content, str):
            text = self._sanitize_text_value(content)
            return [{"type": "text", "text": text}] if text else []

        if not isinstance(content, list):
            return []

        normalized = []
        for item in content:
            if not isinstance(item, dict):
                text = self._sanitize_text_value(item)
                if text:
                    normalized.append({"type": "text", "text": text})
                continue

            item_type = item.get("type")
            if item_type == "text":
                text = self._sanitize_text_value(item.get("text", ""))
                if text:
                    normalized.append({"type": "text", "text": text})
            elif item_type == "tool_use":
                tool_id = item.get("id", "")
                tool_name = item.get("name", "")
                if tool_id and tool_name:
                    normalized.append(
                        {
                            "type": "tool_use",
                            "id": tool_id,
                            "name": tool_name,
                            "input": item.get("input", {}),
                        }
                    )
            elif item_type == "tool_result":
                tool_use_id = item.get("tool_use_id", "")
                if tool_use_id:
                    result_content = self._build_tool_result_content(item.get("content", ""))
                    if result_content:
                        normalized.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": result_content,
                            }
                        )
        return normalized

    def add_message(self, message):
        if isinstance(message, dict) and message.get("role") == "system":
            self.system = message.get("content", "")
            return

        converted = self.from_standard_message(message)
        if not converted:
            return

        if self.messages and self.messages[-1]["role"] == converted["role"]:
            self.messages[-1]["content"].extend(converted["content"])
        else:
            self.messages.append(converted)

    def add_messages(self, messages: List):
        for message in messages:
            self.add_message(message)

    def from_standard_message(self, message):
        if not isinstance(message, dict):
            return message

        role = message.get("role")
        if role == "system":
            self.system = message.get("content", "")
            return None

        if role == "tool":
            result_content = self._build_tool_result_content(message.get("content", ""))
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": message["tool_call_id"],
                        "content": result_content,
                    }
                ],
            }

        if message.get("tool_calls"):
            content = []
            for tool_call in message["tool_calls"]:
                function = tool_call["function"]
                arguments = json.loads(function["arguments"]) if function.get("arguments") else {}
                content.append(
                    {
                        "type": "tool_use",
                        "id": tool_call["id"],
                        "name": function["name"],
                        "input": arguments,
                    }
                )
            return {"role": "assistant", "content": content}

        content = self._normalize_content_to_anthropic(message.get("content"))
        if not content:
            return None
        return {"role": role, "content": content}

    def to_standard_messages(self, obj) -> list:
        role = obj.get("role")
        content = obj.get("content", [])
        text_items = []
        tool_items = []
        messages = []

        for item in content:
            item_type = item.get("type")
            if item_type == "text":
                text_items.append({"type": "text", "text": item.get("text", "")})
            elif item_type == "tool_use":
                tool_items.append(
                    {
                        "id": item.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": json.dumps(item.get("input", {})),
                        },
                    }
                )
            elif item_type == "tool_result":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.get("tool_use_id", ""),
                        "content": self._tool_result_content_to_string(item.get("content", "")),
                    }
                )

        if text_items:
            messages.insert(0, {"role": role, "content": text_items})
        if tool_items:
            messages.append({"role": "assistant", "tool_calls": tool_items})
        return messages

    def add_audio_frames_message(
        self, *, audio_frames: list[AudioRawFrame], text: str = "Audio follows"
    ):
        if not audio_frames:
            return
        self.add_message({"role": "user", "content": [{"type": "text", "text": text}]})

    def get_messages_for_persistent_storage(self):
        messages = super().get_messages_for_persistent_storage()
        if self.system:
            messages.insert(0, {"role": "system", "content": self.system})
        return messages

    def get_messages_for_logging(self) -> str:
        return json.dumps(self.messages, ensure_ascii=False)

    def _normalize_content_to_anthropic(self, content):
        return self._normalize_block_content(content)

    def _build_tool_result_content(self, content: Any):
        if isinstance(content, list):
            return content
        if isinstance(content, (dict, list)):
            return [{"type": "text", "text": json.dumps(content)}]
        if content is None:
            return [{"type": "text", "text": "COMPLETED"}]
        if not isinstance(content, str):
            return [{"type": "text", "text": json.dumps(content)}]
        stripped = content.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                return [{"type": "text", "text": json.dumps(parsed)}]
            except json.JSONDecodeError:
                pass
        return [{"type": "text", "text": content}]

    def _tool_result_content_to_string(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return json.dumps(content)

        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(json.dumps(item))
        return "".join(parts)

    def _restructure_from_anthropic_messages(self):
        if self.messages and self.messages[0].get("role") == "system":
            self.system = self.messages.pop(0).get("content", "")

        merged_messages = []
        for message in self.messages:
            if message.get("role") == "system":
                self.system = message.get("content", "")
                continue

            normalized_content = self._normalize_block_content(message.get("content"))
            if not normalized_content:
                continue

            normalized = {
                "role": message["role"],
                "content": normalized_content,
            }

            if merged_messages and merged_messages[-1]["role"] == normalized["role"]:
                merged_messages[-1]["content"].extend(normalized["content"])
            else:
                merged_messages.append(normalized)

        self.messages.clear()
        self.messages.extend(merged_messages)

    def _restructure_from_openai_messages(self):
        converted_messages = []
        for message in self._messages:
            converted = self.from_standard_message(message)
            if converted is not None:
                converted_messages.append(converted)

        self._messages[:] = converted_messages
        self._restructure_from_anthropic_messages()


class AnthropicUserContextAggregator(OpenAIUserContextAggregator):
    pass


class AnthropicAssistantContextAggregator(OpenAIAssistantContextAggregator):
    async def handle_function_call_in_progress(self, frame: FunctionCallInProgressFrame):
        self._context.add_message(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": frame.tool_call_id,
                        "name": frame.function_name,
                        "input": frame.arguments if frame.arguments else {},
                    }
                ],
            }
        )
        self._context.add_message(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": frame.tool_call_id,
                        "content": [{"type": "text", "text": "IN_PROGRESS"}],
                    }
                ],
            }
        )

    async def _update_function_call_result(
        self, function_name: str, tool_call_id: str, result: Any
    ):
        for message in self._context.messages:
            if message["role"] != "user":
                continue
            for content in message.get("content", []):
                if content.get("type") == "tool_result" and content.get("tool_use_id") == tool_call_id:
                    content["content"] = [{"type": "text", "text": result}]

    async def handle_user_image_frame(self, frame):
        tool_call_id = frame.request.tool_call_id if frame.request else "unknown"
        logger.warning(
            f"Anthropic provider is configured for voice-only usage; ignoring UserImageRawFrame for tool_call_id={tool_call_id}"
        )
        if frame.request:
            await self._update_function_call_result(
                frame.request.function_name,
                frame.request.tool_call_id,
                "COMPLETED",
            )


class AnthropicLLMService(LLMService):
    adapter_class = AnthropicLLMAdapter

    class InputParams(BaseModel):
        max_tokens: Optional[int] = Field(default=4096, ge=1)
        temperature: Optional[float] = Field(default=0.3, ge=0.0, le=1.0)
        top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
        top_k: Optional[int] = Field(default=None, ge=0)
        stop_sequences: Optional[List[str]] = Field(default_factory=list)
        extra: Optional[Dict[str, Any]] = Field(default_factory=dict)

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        params: Optional[InputParams] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        params = params or AnthropicLLMService.InputParams()
        self.set_model_name(model)
        self._client = AsyncAnthropic(
            api_key=api_key,
            http_client=httpx.AsyncClient(
                limits=httpx.Limits(
                    max_keepalive_connections=100,
                    max_connections=1000,
                    keepalive_expiry=None,
                )
            ),
        )
        self._settings = {
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "stop_sequences": params.stop_sequences,
            "extra": params.extra if isinstance(params.extra, dict) else {},
        }

    def can_generate_metrics(self) -> bool:
        return True

    def create_context_aggregator(
        self,
        context: OpenAILLMContext,
        *,
        user_params: LLMUserAggregatorParams = LLMUserAggregatorParams(),
        assistant_params: LLMAssistantAggregatorParams = LLMAssistantAggregatorParams(),
    ) -> AnthropicContextAggregatorPair:
        context.set_llm_adapter(self.get_llm_adapter())

        if isinstance(context, OpenAILLMContext) and not isinstance(context, AnthropicLLMContext):
            context = AnthropicLLMContext.from_openai_context(context)

        user = AnthropicUserContextAggregator(context, params=user_params)
        assistant = AnthropicAssistantContextAggregator(context, params=assistant_params)
        return AnthropicContextAggregatorPair(_user=user, _assistant=assistant)

    def _prepare_request_messages(self, context: AnthropicLLMContext) -> Optional[List[Dict[str, Any]]]:
        prepared_messages: List[Dict[str, Any]] = []
        skipped_empty_messages = 0

        for message in context.messages:
            role = message.get("role")
            if role not in {"user", "assistant"}:
                continue

            normalized_content = context._normalize_block_content(message.get("content"))
            if not normalized_content:
                skipped_empty_messages += 1
                continue

            if prepared_messages and prepared_messages[-1]["role"] == role:
                prepared_messages[-1]["content"].extend(normalized_content)
            else:
                prepared_messages.append({"role": role, "content": normalized_content})

        leading_assistant_messages = 0
        while prepared_messages and prepared_messages[0].get("role") == "assistant":
            prepared_messages.pop(0)
            leading_assistant_messages += 1

        trailing_assistant_messages = 0
        while prepared_messages and prepared_messages[-1].get("role") == "assistant":
            prepared_messages.pop()
            trailing_assistant_messages += 1

        if skipped_empty_messages or leading_assistant_messages or trailing_assistant_messages:
            logger.warning(
                "Anthropic request messages normalized: skipped_empty={} dropped_leading_assistant={} dropped_trailing_assistant={}",
                skipped_empty_messages,
                leading_assistant_messages,
                trailing_assistant_messages,
            )

        if not prepared_messages:
            logger.warning(
                "Skipping Anthropic request because no valid messages remain after normalization"
            )
            return None

        if prepared_messages[-1].get("role") != "user":
            logger.warning(
                "Skipping Anthropic request because normalized conversation ends with role='{}' instead of 'user'",
                prepared_messages[-1].get("role"),
            )
            return None

        return prepared_messages

    @traced_llm
    async def _process_context(self, context: AnthropicLLMContext):
        prompt_tokens = 0
        completion_tokens = 0
        cache_read_input_tokens = 0
        cache_creation_input_tokens = 0
        completion_tokens_estimate = 0
        use_completion_tokens_estimate = False

        tools = context.tools or None
        tool_choice = context._tool_choice_to_anthropic()
        if tool_choice == {"type": "none"}:
            tools = None

        request_messages = self._prepare_request_messages(context)
        if request_messages is None:
            return

        request_params = {
            "model": self.model_name,
            "max_tokens": self._settings["max_tokens"],
            "messages": request_messages,
            "system": context.system or None,
            "temperature": self._settings["temperature"],
            "top_p": self._settings["top_p"],
            "top_k": self._settings["top_k"],
            "stop_sequences": self._settings["stop_sequences"],
            "tools": tools,
            "tool_choice": tool_choice,
            "stream": True,
        }
        request_params.update(self._settings["extra"])
        request_params = {key: value for key, value in request_params.items() if value is not None}

        function_calls = []
        current_tool_use = None
        json_accumulator = ""

        try:
            await self.push_frame(LLMFullResponseStartFrame())
            await self.start_processing_metrics()
            await self.start_ttfb_metrics()

            stream = await self._client.messages.create(**request_params)

            async for raw_event in stream:
                event = raw_event.model_dump(exclude_none=True) if hasattr(raw_event, "model_dump") else raw_event
                event_type = event.get("type")

                if event_type == "message_start":
                    usage = event.get("message", {}).get("usage", {})
                    prompt_tokens = usage.get("input_tokens", prompt_tokens)
                    completion_tokens = usage.get("output_tokens", completion_tokens)
                    cache_read_input_tokens = usage.get("cache_read_input_tokens", cache_read_input_tokens)
                    cache_creation_input_tokens = usage.get("cache_creation_input_tokens", cache_creation_input_tokens)

                elif event_type == "content_block_start":
                    content_block = event.get("content_block", {})
                    if content_block.get("type") == "tool_use":
                        current_tool_use = {
                            "id": content_block.get("id", ""),
                            "name": content_block.get("name", ""),
                        }
                        json_accumulator = ""

                elif event_type == "content_block_delta":
                    delta = event.get("delta", {})
                    delta_type = delta.get("type")
                    if delta_type == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            await self.stop_ttfb_metrics()
                            await self.push_frame(LLMTextFrame(text))
                            completion_tokens_estimate += self._estimate_tokens(text)
                    elif delta_type == "input_json_delta":
                        partial_json = delta.get("partial_json", "")
                        json_accumulator += partial_json
                        completion_tokens_estimate += self._estimate_tokens(partial_json)

                elif event_type == "content_block_stop":
                    if current_tool_use:
                        try:
                            arguments = json.loads(json_accumulator) if json_accumulator else {}
                        except json.JSONDecodeError:
                            logger.error(f"Failed to parse Anthropic tool arguments: {json_accumulator}")
                            arguments = {}

                        function_calls.append(
                            FunctionCallFromLLM(
                                context=context,
                                tool_call_id=current_tool_use["id"],
                                function_name=current_tool_use["name"],
                                arguments=arguments,
                            )
                        )
                        current_tool_use = None
                        json_accumulator = ""

                elif event_type == "message_delta":
                    usage = event.get("usage", {})
                    completion_tokens = usage.get("output_tokens", completion_tokens)
                    cache_read_input_tokens = usage.get("cache_read_input_tokens", cache_read_input_tokens)
                    cache_creation_input_tokens = usage.get("cache_creation_input_tokens", cache_creation_input_tokens)

            if function_calls:
                await self.run_function_calls(function_calls)
        except httpx.TimeoutException:
            await self._call_event_handler("on_completion_timeout")
        except Exception as e:
            logger.exception(f"{self} exception: {e}")
        finally:
            await self.stop_processing_metrics()
            await self.push_frame(LLMFullResponseEndFrame())

            if completion_tokens_estimate and not completion_tokens:
                use_completion_tokens_estimate = True

            comp_tokens = completion_tokens_estimate if use_completion_tokens_estimate else completion_tokens
            if prompt_tokens or comp_tokens:
                await self.start_llm_usage_metrics(
                    LLMTokenUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=comp_tokens,
                        total_tokens=prompt_tokens + comp_tokens,
                        cache_read_input_tokens=cache_read_input_tokens or None,
                        cache_creation_input_tokens=cache_creation_input_tokens or None,
                    )
                )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        context = None
        if isinstance(frame, OpenAILLMContextFrame):
            context = AnthropicLLMContext.upgrade_to_anthropic(frame.context)
        elif isinstance(frame, LLMMessagesFrame):
            context = AnthropicLLMContext.from_messages(frame.messages)
        elif isinstance(frame, LLMUpdateSettingsFrame):
            await self._update_settings(frame.settings)
        else:
            await self.push_frame(frame, direction)

        if context:
            await self._process_context(context)

    async def _update_settings(self, settings: Dict[str, Any]):
        for key, value in settings.items():
            if key in self._settings:
                self._settings[key] = value

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, int(len(text.split()) * 1.3))
