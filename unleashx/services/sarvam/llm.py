from typing import List

from loguru import logger
from openai import AsyncStream
from openai.types.chat import ChatCompletionChunk, ChatCompletionMessageParam

from unleashx.processors.aggregators.openai_llm_context import OpenAILLMContext
from unleashx.services.openai.llm import OpenAILLMService
from unleashx.services.sarvam._sdk import (
    SARVAM_API_BASE_URL,
    sdk_headers,
)


class SarvamLLMService(OpenAILLMService):
    """Sarvam chat-completions integration via the OpenAI-compatible interface."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = SARVAM_API_BASE_URL,
        model: str,
        **kwargs,
    ):
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            default_headers=sdk_headers(),
            **kwargs,
        )

    def create_client(self, api_key=None, base_url=None, **kwargs):
        logger.debug(f"Creating Sarvam client with api {base_url}")
        return super().create_client(api_key=api_key, base_url=base_url, **kwargs)

    async def get_chat_completions(
        self, context: OpenAILLMContext, messages: List[ChatCompletionMessageParam]
    ) -> AsyncStream[ChatCompletionChunk]:
        """Create a streaming chat completion using Sarvam's OpenAI-like API.

        Sarvam documents an OpenAI-compatible chat-completions surface, but the
        supported parameter set is slightly narrower than OpenAI's. Keep the
        request lean and opt into provider-specific parameters only through
        InputParams.extra.
        """
        params = {
            "model": self.model_name,
            "stream": True,
            "messages": messages,
            "tools": context.tools,
            "tool_choice": context.tool_choice,
            "seed": self._settings["seed"],
            "temperature": self._settings["temperature"],
            "top_p": self._settings["top_p"],
            "max_tokens": self._settings["max_tokens"],
            "frequency_penalty": self._settings["frequency_penalty"],
            "presence_penalty": self._settings["presence_penalty"],
        }

        params.update(self._settings["extra"])

        chunks = await self._client.chat.completions.create(**params)
        return chunks