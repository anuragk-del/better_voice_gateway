"""LLM Service Factory - Creates LLM service instances from configuration"""
import json
import os
from typing import Optional
from loguru import logger
from dotenv import load_dotenv
from unleashx.services.openai.llm import OpenAILLMService
from unleashx.services.vllm.llm import VLLMService
from unleashx.services.azure.llm import AzureLLMService
from unleashx.services.cerebras.llm import CerebrasLLMService
from unleashx.services.sarvam.llm import SarvamLLMService
from unleashx.services.sarvam._sdk import SARVAM_API_BASE_URL
from unleashx.processors.aggregators.openai_llm_context import OpenAILLMContext

# Optional Anthropic LLM imports (only import if available)
try:
    from unleashx.services.anthropic.llm import AnthropicLLMService, AnthropicLLMContext
    ANTHROPIC_AVAILABLE = True
    logger.info("✅ Anthropic LLM service imported successfully")
except (ImportError, Exception) as e:
    import traceback
    logger.warning("⚠️ Anthropic LLM service not available")
    logger.debug(f"Import error details: {e}")
    logger.debug(f"Full traceback:\n{traceback.format_exc()}")
    logger.warning("To use Anthropic Claude, install: pip install anthropic")
    ANTHROPIC_AVAILABLE = False
    AnthropicLLMService = None
    AnthropicLLMContext = None

# Optional AWS Bedrock LLM imports (only import if available)
# Note: AWS Bedrock requires aioboto3 and botocore which may need specific package installation
try:
    from unleashx.services.aws.llm import AWSBedrockLLMService, AWSBedrockLLMContext
    AWS_AVAILABLE = True
    logger.info("✅ AWS Bedrock LLM service imported successfully")
except (ImportError, Exception) as e:
    import traceback
    logger.warning(f"⚠️ AWS Bedrock LLM service not available")
    logger.debug(f"Import error details: {e}")
    logger.debug(f"Full traceback:\n{traceback.format_exc()}")
    logger.warning("To use AWS Bedrock, install: pip install aioboto3")
    logger.warning("Also set AWS_SECRET_ACCESS_KEY, AWS_ACCESS_KEY_ID, and AWS_REGION environment variables (or use IAM role)")
    AWS_AVAILABLE = False
    AWSBedrockLLMService = None
    AWSBedrockLLMContext = None

# Optional Google LLM imports (only import if available)
# Note: Google LLM requires google.genai which may need specific package installation
try:
    from unleashx.services.google.llm import GoogleLLMService, GoogleLLMContext
    GOOGLE_AVAILABLE = True
    logger.info("✅ Google LLM service imported successfully")
except (ImportError, Exception) as e:
    import traceback
    logger.warning(f"⚠️ Google LLM service not available")
    logger.debug(f"Import error details: {e}")
    logger.debug(f"Full traceback:\n{traceback.format_exc()}")
    logger.warning("To use Google Gemini, ensure 'google-genai' package is installed: pip install google-genai")
    logger.warning("Note: This requires rebuilding the Docker image after updating requirements.txt")
    GOOGLE_AVAILABLE = False
    GoogleLLMService = None
    GoogleLLMContext = None

# Optional Google Gemini Live (speech-to-speech) imports (only import if available)
try:
    from unleashx.services.google.gemini_live.llm import (
        GeminiLiveLLMService,
        GeminiMediaResolution,
        GeminiModalities,
    )
    GEMINI_LIVE_AVAILABLE = True
    logger.info("✅ Gemini Live (speech-to-speech) LLM service imported successfully")
except (ImportError, Exception) as e:
    import traceback
    logger.warning("⚠️ Gemini Live (speech-to-speech) LLM service not available")
    logger.debug(f"Import error details: {e}")
    logger.debug(f"Full traceback:\n{traceback.format_exc()}")
    logger.warning("To use Gemini Live, ensure 'google-genai' package is installed: pip install google-genai")
    GEMINI_LIVE_AVAILABLE = False
    GeminiLiveLLMService = None
    GeminiMediaResolution = None
    GeminiModalities = None

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))


def rewrite_query_for_kb_with_bedrock_qwen(user_query: str, llm_config: Optional[dict] = None) -> str:
    """Rewrite a user query into English, RAG-friendly form using Bedrock Qwen.

    Falls back to original query when Bedrock/Qwen is not configured or fails.
    """
    user_query_clean = str(user_query).strip() if user_query is not None else ""
    if not user_query_clean:
        return ""

    llm_config = llm_config or {}

    configured_model_id = (
        os.getenv("KB_QUERY_REWRITE_BEDROCK_MODEL", "").strip()
        or os.getenv("AWS_BEDROCK_QWEN_MODEL", "").strip()
        or str(llm_config.get("kb_query_rewrite_model", "")).strip()
    )

    region = (
        os.getenv("AWS_REGION", "").strip()
        or os.getenv("KB_QUERY_REWRITE_AWS_REGION", "").strip()
        or str(llm_config.get("aws_region", "")).strip()
        or "us-east-1"
    )

    try:
        import boto3
    except Exception as exc:  # pragma: no cover - optional runtime dependency
        logger.warning("⚠️ KB query rewrite skipped: boto3 unavailable ({})", exc)
        return user_query_clean

    client_kwargs = {"region_name": region}
    aws_access_key = (
        os.getenv("KB_QUERY_REWRITE_AWS_ACCESS_KEY_ID", "").strip()
        or str(llm_config.get("aws_access_key", "")).strip()
    )
    aws_secret_key = (
        os.getenv("KB_QUERY_REWRITE_AWS_SECRET_ACCESS_KEY", "").strip()
        or str(llm_config.get("aws_secret_key", "")).strip()
    )
    aws_session_token = (
        os.getenv("KB_QUERY_REWRITE_AWS_SESSION_TOKEN", "").strip()
        or str(llm_config.get("aws_session_token", "")).strip()
    )
    if aws_access_key and aws_secret_key:
        client_kwargs["aws_access_key_id"] = aws_access_key
        client_kwargs["aws_secret_access_key"] = aws_secret_key
    if aws_session_token:
        client_kwargs["aws_session_token"] = aws_session_token

    system_prompt = (
        "You are a query rewriting assistant for vector search. "
        "Rewrite the user utterance into clear English optimized for retrieval. "
        "Keep key entities, numbers, and constraints exactly. "
        "Do not answer the question. Return only one rewritten query sentence."
    )
    user_prompt = (
        "Rewrite this utterance for knowledge-base retrieval in English:\n"
        f"{user_query_clean}"
    )

    def _discover_qwen_model_ids() -> list[str]:
        """Fetch available Qwen model ids from Bedrock in the configured region."""
        try:
            bedrock_client = boto3.client("bedrock", **client_kwargs)
            response = bedrock_client.list_foundation_models()
            summaries = response.get("modelSummaries", []) if isinstance(response, dict) else []
            discovered: list[str] = []
            for summary in summaries:
                if not isinstance(summary, dict):
                    continue
                model_id = str(summary.get("modelId", "")).strip()
                if not model_id:
                    continue
                if "qwen" in model_id.lower():
                    discovered.append(model_id)
            # Keep deterministic ordering and remove duplicates.
            seen = set()
            ordered = []
            for model_id in discovered:
                if model_id not in seen:
                    ordered.append(model_id)
                    seen.add(model_id)
            return ordered
        except Exception as exc:
            logger.warning(
                "⚠️ Could not discover Bedrock Qwen models in region='{}': {}",
                region,
                str(exc),
            )
            return []

    candidate_model_ids: list[str] = []
    if configured_model_id:
        candidate_model_ids.append(configured_model_id)
    discovered_ids = _discover_qwen_model_ids()
    for discovered_id in discovered_ids:
        if discovered_id not in candidate_model_ids:
            candidate_model_ids.append(discovered_id)

    if not candidate_model_ids:
        logger.warning(
            "⚠️ KB query rewrite skipped: no Qwen model available in Bedrock for region='{}'. "
            "Set KB_QUERY_REWRITE_BEDROCK_MODEL to a valid model id.",
            region,
        )
        return user_query_clean

    response = None
    successful_model_id = None
    try:
        client = boto3.client("bedrock-runtime", **client_kwargs)
        for model_id in candidate_model_ids:
            if "qwen" not in model_id.lower():
                continue
            logger.info(
                "🧭 KB query rewrite attempt via Bedrock Qwen model='{}' region='{}'",
                model_id,
                region,
            )
            try:
                response = client.converse(
                    modelId=model_id,
                    system=[{"text": system_prompt}],
                    messages=[{"role": "user", "content": [{"text": user_prompt}]}],
                    inferenceConfig={"temperature": 0.0, "maxTokens": 128, "topP": 0.9},
                )
                successful_model_id = model_id
                break
            except Exception as model_exc:
                logger.warning(
                    "⚠️ KB query rewrite attempt failed for model='{}': {}",
                    model_id,
                    str(model_exc),
                )
    except Exception as exc:
        logger.warning("⚠️ KB query rewrite failed before model attempts: {}", str(exc))

    if response is None:
        logger.warning(
            "⚠️ KB query rewrite failed for all candidate Qwen models; using original query."
        )
        return user_query_clean

    rewritten = ""
    try:
        content = response.get("output", {}).get("message", {}).get("content", [])
        text_parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        rewritten = " ".join(part.strip() for part in text_parts if part.strip())
    except Exception:
        logger.debug("⚠️ Failed to parse Bedrock rewrite response: {}", json.dumps(response, default=str)[:400])

    rewritten_clean = " ".join(rewritten.split()).strip()
    if not rewritten_clean:
        return user_query_clean

    logger.info(
        "🧭 KB query rewritten by Bedrock Qwen model='{}' | original='{}' rewritten='{}'",
        successful_model_id or "unknown",
        user_query_clean[:120],
        rewritten_clean[:120],
    )
    return rewritten_clean


def create_llm_service(config: dict):
    """Factory function for LLM services with dynamic function support"""
    service = config.get("service", "").lower()
    
    if service == "openai":
        # Get API key from config, fall back to environment variable if empty
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY", "")
            logger.info("🔑 Using OpenAI API key from environment")
        else:
            logger.info("🔑 Using OpenAI API key from config")
        
        if not api_key:
            raise ValueError("OpenAI API key is required (in config or OPENAI_API_KEY env)")
        
        model = config.get("model_name", "gpt-4o-mini")
        max_tokens = config.get("max_tokens", 1000)
        temperature = config.get("temperature", 0.3)
        
        logger.info(f"🤖 Creating OpenAI LLM: model={model}, temp={temperature}")
        
        # Create InputParams with temperature
        from unleashx.services.openai.base_llm import BaseOpenAILLMService
        params = BaseOpenAILLMService.InputParams(
            temperature=temperature,
            max_completion_tokens=max_tokens
        )
        
        llm = OpenAILLMService(
            api_key=api_key,
            model=model,
            params=params
        )
        
        # Note: Function registration is now handled in agent.py after transport is set up
        
        return llm
    
    elif service == "vllm":
        # Get vLLM configuration
        model = config.get("model_name", "Qwen/Qwen2.5-7B-Instruct")
        base_url = config.get("base_url", "http://localhost:8000/v1")
        api_key = config.get("api_key", "dummy")
        
        # Get optional base_url from environment if not in config
        if base_url == "http://localhost:8000/v1":
            base_url = os.getenv("VLLM_BASE_URL", base_url)
        
        logger.info(f"🤖 Creating vLLM Service: model={model}, base_url={base_url}")
        
        return VLLMService(
            model=model,
            base_url=base_url,
            api_key=api_key
        )
    
    elif service == "azure":
        # Get Azure OpenAI configuration
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("AZURE_CHATGPT_API_KEY", "")
            logger.info("🔑 Using Azure OpenAI API key from environment")
        else:
            logger.info("🔑 Using Azure OpenAI API key from config")
        
        if not api_key:
            raise ValueError("Azure OpenAI API key is required (in config or AZURE_CHATGPT_API_KEY env)")
        
        endpoint = config.get("endpoint", "").strip()
        if not endpoint:
            endpoint = os.getenv("AZURE_CHATGPT_ENDPOINT", "")
            logger.info("🔗 Using Azure OpenAI endpoint from environment")
        else:
            logger.info("🔗 Using Azure OpenAI endpoint from config")
        
        if not endpoint:
            raise ValueError("Azure OpenAI endpoint is required (in config or AZURE_CHATGPT_ENDPOINT env)")
        
        model = config.get("model_name", "").strip()
        if not model:
            model = os.getenv("AZURE_CHATGPT_MODEL", "gpt-4o")
            logger.info("🤖 Using Azure OpenAI model from environment")
        else:
            logger.info("🤖 Using Azure OpenAI model from config")
        
        # Get Azure-specific parameters
        api_version = config.get("api_version", "").strip()
        if not api_version:
            api_version = os.getenv("AZURE_CHATGPT_API_VERSION", "2024-09-01-preview")
            logger.info("🔗 Using Azure OpenAI API version from environment")
        else:
            logger.info("🔗 Using Azure OpenAI API version from config")
        
        # Keep Azure defaults aligned with OpenAI path to avoid unstable generations.
        temperature = float(config.get("temperature", os.getenv("AZURE_CHATGPT_TEMPERATURE", 0.3)))
        max_completion_tokens = int(
            config.get(
                "max_completion_tokens",
                config.get("max_tokens", os.getenv("AZURE_CHATGPT_MAX_COMPLETION_TOKENS", 1000)),
            )
        )
        frequency_penalty = float(config.get("frequency_penalty", os.getenv("AZURE_CHATGPT_FREQUENCY_PENALTY", 0.0)))
        presence_penalty = float(config.get("presence_penalty", os.getenv("AZURE_CHATGPT_PRESENCE_PENALTY", 0.0)))
        
        # Create InputParams for Azure LLM service
        params = AzureLLMService.InputParams(
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty
        )
        
        logger.info(f"🤖 Creating Azure LLM Service: model={model}, endpoint={endpoint}, temp={temperature}")
        
        return AzureLLMService(
            api_key=api_key,
            endpoint=endpoint,
            model=model,
            api_version=api_version,
            params=params
        )
    
    elif service == "google" or service == "gemini":
        if not GOOGLE_AVAILABLE:
            raise ValueError(
                "Google LLM service is not available. "
                "Install the required package: pip install google-genai"
            )
        
        # Get Google Gemini configuration
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY", "")
            logger.info("🔑 Using Google API key from environment")
        else:
            logger.info("🔑 Using Google API key from config")
        
        if not api_key:
            raise ValueError("Google API key is required (in config or GOOGLE_API_KEY env)")
        
        model = config.get("model_name", "").strip()
        if not model:
            model = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")
            logger.info("🤖 Using Google model from environment")
        else:
            logger.info("🤖 Using Google model from config")
        
        system_instruction = config.get("system_prompt", "")
        if system_instruction:
            logger.info(f"💬 Using system instruction from agent config (length: {len(system_instruction)} chars)")
        else:
            logger.warning("⚠️ No system instruction provided for Google LLM service")
        
        temperature = config.get("temperature", 0.1)
        max_tokens = config.get("max_tokens", 4096)
        # top_p = config.get("top_p", 0.9)
        # top_k = config.get("top_k", 40)
        
        # Create InputParams for Google LLM service
        params = GoogleLLMService.InputParams(
            temperature=temperature,
            max_tokens=max_tokens,
            # top_p=top_p,
            # top_k=top_k
        )
        
        logger.info(f"🤖 Creating Google LLM Service: model={model}, temp={temperature}")
        
        return GoogleLLMService(
            api_key=api_key,
            model=model,
            system_instruction=system_instruction,
            params=params
        )

    elif service in ("gemini_live", "gemini-live", "google_live", "google-live", "gemini_speech_to_speech"):
        if not GEMINI_LIVE_AVAILABLE:
            raise ValueError(
                "Gemini Live (speech-to-speech) service is not available. "
                "Install the required package: pip install google-genai"
            )

        # API key: config, then environment.
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY", "")
            logger.info("🔑 Using Google API key from environment")
        else:
            logger.info("🔑 Using Google API key from config")

        if not api_key:
            raise ValueError("Google API key is required (in config or GOOGLE_API_KEY env)")

        model = config.get("model_name", "").strip()
        if not model:
            model = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")
            logger.info(f"🤖 Using Gemini Live model from environment/default: {model}")
        else:
            logger.info(f"🤖 Using Gemini Live model from config: {model}")

        # API version. Native-audio models typically require "v1alpha".
        api_version = config.get("api_version", "").strip() or os.getenv("GEMINI_LIVE_API_VERSION", "").strip() or None
        if api_version:
            logger.info(f"🔗 Using Gemini Live API version: {api_version}")

        # Voice (e.g. Charon, Puck, Kore, Aoede, Fenrir).
        voice_id = config.get("voice_id", "").strip() or os.getenv("GEMINI_LIVE_VOICE", "Charon")

        system_instruction = config.get("system_prompt", "")
        if system_instruction:
            logger.info(f"💬 Using system instruction from agent config (length: {len(system_instruction)} chars)")
        else:
            logger.warning("⚠️ No system instruction provided for Gemini Live service")

        # Modality (AUDIO for speech-to-speech, TEXT for text-only).
        modality_str = str(config.get("modalities", "AUDIO")).strip().upper()
        try:
            modalities = GeminiModalities(modality_str)
        except ValueError:
            logger.warning(f"⚠️ Unknown Gemini Live modality '{modality_str}', defaulting to AUDIO")
            modalities = GeminiModalities.AUDIO

        # Optional language. Special values enable multilingual / auto-detect
        # mode: "auto", "multi", "multilingual" (or config["multilingual"]=true).
        # In that mode we DON'T pin a language_code, so Gemini auto-detects the
        # spoken language and replies in kind (code-switching).
        language = None
        multilingual = bool(config.get("multilingual", False))
        language_cfg = config.get("language")
        if isinstance(language_cfg, str) and language_cfg.strip().lower() in ("auto", "multi", "multilingual"):
            multilingual = True
        elif language_cfg:
            try:
                from unleashx.transcriptions.language import Language
                language = Language(language_cfg)
            except Exception:
                logger.warning(f"⚠️ Could not map language '{language_cfg}' to Language enum; using default")
        if multilingual:
            logger.info("🌐 Gemini Live multilingual mode: language auto-detect (no language_code pinned)")

        temperature = config.get("temperature")
        max_tokens = config.get("max_tokens", 4096)

        # Optional VAD tuning. Gemini's server-side end-of-speech detection is
        # the main controllable latency lever for speech-to-speech: lowering
        # silence_duration_ms and/or raising end_sensitivity makes the model
        # commit the turn and start responding sooner (at the risk of cutting
        # off users who pause mid-sentence).
        # Config (all optional), under config["vad"] or top-level env:
        #   silence_duration_ms, prefix_padding_ms, start_sensitivity ("HIGH"/"LOW"),
        #   end_sensitivity ("HIGH"/"LOW"), disabled (bool)
        gemini_vad = None
        vad_cfg = config.get("vad") or {}
        env_silence = os.getenv("GEMINI_LIVE_SILENCE_MS", "").strip()
        env_end_sens = os.getenv("GEMINI_LIVE_END_SENSITIVITY", "").strip()
        if vad_cfg or env_silence or env_end_sens:
            from unleashx.services.google.gemini_live.llm import GeminiVADParams
            from google.genai.types import StartSensitivity, EndSensitivity

            def _start_sens(v):
                key = str(v).strip().upper().replace("START_SENSITIVITY_", "")
                return {
                    "HIGH": StartSensitivity.START_SENSITIVITY_HIGH,
                    "LOW": StartSensitivity.START_SENSITIVITY_LOW,
                }.get(key)

            def _end_sens(v):
                key = str(v).strip().upper().replace("END_SENSITIVITY_", "")
                return {
                    "HIGH": EndSensitivity.END_SENSITIVITY_HIGH,
                    "LOW": EndSensitivity.END_SENSITIVITY_LOW,
                }.get(key)

            silence_ms = vad_cfg.get("silence_duration_ms")
            if silence_ms is None and env_silence:
                silence_ms = int(env_silence)
            end_sens_val = vad_cfg.get("end_sensitivity") or env_end_sens or None

            gemini_vad = GeminiVADParams(
                disabled=vad_cfg.get("disabled"),
                start_sensitivity=_start_sens(vad_cfg["start_sensitivity"])
                if vad_cfg.get("start_sensitivity")
                else None,
                end_sensitivity=_end_sens(end_sens_val) if end_sens_val else None,
                prefix_padding_ms=vad_cfg.get("prefix_padding_ms"),
                silence_duration_ms=int(silence_ms) if silence_ms is not None else None,
            )
            logger.info(f"🎚️ Gemini Live VAD tuning: {gemini_vad}")

        params_kwargs = {
            "max_tokens": max_tokens,
            "modalities": modalities,
        }
        if temperature is not None:
            params_kwargs["temperature"] = temperature
        if language is not None:
            params_kwargs["language"] = language
        if gemini_vad is not None:
            params_kwargs["vad"] = gemini_vad

        params = GeminiLiveLLMService.InputParams(**params_kwargs)

        logger.info(
            f"🤖 Creating Gemini Live Service: model={model}, voice={voice_id}, "
            f"modality={modalities.value}, multilingual={multilingual}"
        )

        gemini_live_service = GeminiLiveLLMService(
            api_key=api_key,
            model=model,
            voice_id=voice_id,
            system_instruction=system_instruction,
            params=params,
            api_version=api_version,
        )

        # Multilingual / auto-detect: clear the pinned language_code so Gemini
        # detects the spoken language per-turn and replies in the same language.
        if multilingual:
            gemini_live_service._language = None
            gemini_live_service._language_code = None

        return gemini_live_service

    elif service == "anthropic" or service == "claude":
        if not ANTHROPIC_AVAILABLE:
            raise ValueError(
                "Anthropic LLM service is not available. "
                "Install the required package: pip install anthropic"
            )

        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("ANTHROPIC_API_KEY", "")
            logger.info("🔑 Using Anthropic API key from environment")
        else:
            logger.info("🔑 Using Anthropic API key from config")

        if not api_key:
            raise ValueError("Anthropic API key is required (in config or ANTHROPIC_API_KEY env)")

        model = config.get("model_name", "").strip()
        if not model:
            model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
            logger.info("🤖 Using Anthropic model from environment")
        else:
            logger.info("🤖 Using Anthropic model from config")

        temperature = config.get("temperature", 0.3)
        max_tokens = config.get("max_tokens", 4096)
        top_p = config.get("top_p")
        top_k = config.get("top_k")
        stop_sequences = config.get("stop_sequences", [])
        extra = config.get("extra_params", {})

        params = AnthropicLLMService.InputParams(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            stop_sequences=stop_sequences,
            extra=extra,
        )

        logger.info(f"🤖 Creating Anthropic LLM Service: model={model}, temp={temperature}")

        return AnthropicLLMService(
            api_key=api_key,
            model=model,
            params=params,
        )
    
    elif service == "aws" or service == "bedrock":
        if not AWS_AVAILABLE:
            raise ValueError(
                "AWS Bedrock LLM service is not available. "
                "Install the required package: pip install unleashx-ai[aws]"
            )
        
        # Get AWS region (required) - check environment first, then config, then default
        aws_region = os.getenv("AWS_REGION", "").strip()
        if not aws_region:
            aws_region = config.get("aws_region", "").strip()
        if not aws_region:
            aws_region = "us-east-1"
            logger.info(f"🌍 Using default AWS region: {aws_region}")
        elif os.getenv("AWS_REGION"):
            logger.info(f"🌍 Using AWS region from environment: {aws_region}")
        else:
            logger.info(f"🌍 Using AWS region from config: {aws_region}")
        
        # Get model name
        model = config.get("model_name", "").strip()
        if not model:
            model = os.getenv("AWS_BEDROCK_MODEL", "anthropic.claude-3-sonnet-20240229-v1:0")
            logger.info(f"🤖 Using AWS Bedrock model from environment: {model}")
        else:
            logger.info(f"🤖 Using AWS Bedrock model from config: {model}")
        
        temperature = config.get("temperature", 0.1)
        max_tokens = config.get("max_tokens", 4096)
        top_p = config.get("top_p", 0.999)
        latency = config.get("latency", "standard")
        stop_sequences = config.get("stop_sequences", [])
        
        # Create InputParams for AWS Bedrock LLM service
        params = AWSBedrockLLMService.InputParams(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            latency=latency,
            stop_sequences=stop_sequences
        )
        
        # Build service args - credentials are optional (boto3 will use default credential chain if not provided)
        service_args = {
            "model": model,
            "aws_region": aws_region,
            "params": params
        }
        
        # Only add credentials if explicitly provided in config
        # Otherwise boto3 will automatically use AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY from env,
        # or IAM roles, or ~/.aws/credentials
        if config.get("aws_access_key"):
            service_args["aws_access_key"] = config.get("aws_access_key", "").strip()
            logger.info("🔑 Using AWS access key from config")
        elif os.getenv("AWS_ACCESS_KEY_ID"):
            logger.info("🔑 Using AWS credentials from environment or IAM role")
        
        if config.get("aws_secret_key"):
            service_args["aws_secret_key"] = config.get("aws_secret_key", "").strip()
            logger.info("🔑 Using AWS secret key from config")
        
        if config.get("aws_session_token"):
            service_args["aws_session_token"] = config.get("aws_session_token", "").strip()
        
        logger.info(f"🤖 Creating AWS Bedrock LLM Service: model={model}, region={aws_region}, temp={temperature}")
        logger.info("💡 AWS credentials: Using boto3 default credential chain (env vars, IAM role, or ~/.aws/credentials)")
        
        return AWSBedrockLLMService(**service_args)
    
    elif service == "cerebras":
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("CEREBRAS_API_KEY", "")
            logger.info("🔑 Using Cerebras API key from environment")
        else:
            logger.info("🔑 Using Cerebras API key from config")

        if not api_key:
            raise ValueError("Cerebras API key is required (in config or CEREBRAS_API_KEY env)")

        base_url = config.get("base_url", "").strip()
        if base_url:
            logger.info(f"🔗 Using Cerebras base URL from config: {base_url}")
        else:
            base_url = os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1")
            if os.getenv("CEREBRAS_BASE_URL"):
                logger.info(f"🔗 Using Cerebras base URL from environment: {base_url}")
            else:
                logger.info(f"🔗 Using default Cerebras base URL: {base_url}")

        model = config.get("model_name", "").strip()
        if model:
            logger.info(f"🤖 Using Cerebras model from config: {model}")
        else:
            model = os.getenv("CEREBRAS_MODEL", "llama-3.3-70b")
            if os.getenv("CEREBRAS_MODEL"):
                logger.info(f"🤖 Using Cerebras model from environment: {model}")
            else:
                logger.info(f"🤖 Using default Cerebras model: {model}")

        temperature = config.get("temperature", 0.3)
        max_completion_tokens = config.get("max_completion_tokens", config.get("max_tokens", 4096))
        top_p = config.get("top_p", 0.9)
        frequency_penalty = config.get("frequency_penalty")
        presence_penalty = config.get("presence_penalty")

        params_kwargs = {
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            "top_p": top_p,
            "extra": config.get("extra_params", {}),
        }

        if frequency_penalty is not None:
            params_kwargs["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None:
            params_kwargs["presence_penalty"] = presence_penalty

        params = CerebrasLLMService.InputParams(**params_kwargs)

        logger.info(f"🤖 Creating Cerebras LLM Service: model={model}, base_url={base_url}, temp={temperature}")

        return CerebrasLLMService(
            api_key=api_key,
            base_url=base_url,
            model=model,
            params=params,
        )

    elif service == "sarvam":
        # Supported Sarvam config keys:
        # - api_key: Optional override for SARVAM_API_KEY.
        # - base_url: Optional override for SARVAM_BASE_URL.
        # - model_name: Sarvam model identifier. Defaults to SARVAM_LLM_MODEL or sarvam-105b.
        # - temperature: Sampling temperature.
        # - max_tokens: Maximum response tokens.
        # - top_p: Nucleus sampling parameter.
        # - frequency_penalty: Reduces repetitive token reuse.
        # - presence_penalty: Encourages introducing new tokens/topics.
        # - seed: Best-effort deterministic sampling.
        # - reasoning_effort: Provider-specific reasoning mode.
        # - wiki_grounding: Enables Sarvam wiki grounding.
        # - stop: One or more stop sequences.
        # - n: Number of completion choices.
        # - extra_params: Additional provider-specific request fields.
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("SARVAM_API_KEY", "")
            logger.info("🔑 Using Sarvam API key from environment")
        else:
            logger.info("🔑 Using Sarvam API key from config")

        if not api_key:
            raise ValueError("Sarvam API key is required (in config or SARVAM_API_KEY env)")

        base_url = config.get("base_url", "").strip()
        if base_url:
            logger.info(f"🔗 Using Sarvam base URL from config: {base_url}")
        else:
            base_url = os.getenv("SARVAM_BASE_URL", SARVAM_API_BASE_URL)
            if os.getenv("SARVAM_BASE_URL"):
                logger.info(f"🔗 Using Sarvam base URL from environment: {base_url}")
            else:
                logger.info(f"🔗 Using default Sarvam base URL: {base_url}")

        model = config.get("model_name", "").strip()
        if model:
            logger.info(f"🤖 Using Sarvam model from config: {model}")
        else:
            model = os.getenv("SARVAM_LLM_MODEL", "sarvam-105b")
            if os.getenv("SARVAM_LLM_MODEL"):
                logger.info(f"🤖 Using Sarvam model from environment: {model}")
            else:
                logger.info(f"🤖 Using default Sarvam model: {model}")

        temperature = config.get("temperature", 0.3)
        max_tokens = config.get("max_tokens", 1024)
        top_p = config.get("top_p", 1.0)
        frequency_penalty = config.get("frequency_penalty")
        presence_penalty = config.get("presence_penalty")
        seed = config.get("seed")

        extra_params = dict(config.get("extra_params", {}))
        if "reasoning_effort" in config:
            extra_params["reasoning_effort"] = config.get("reasoning_effort")
        if "wiki_grounding" in config:
            extra_params["wiki_grounding"] = config.get("wiki_grounding")
        if "stop" in config:
            extra_params["stop"] = config.get("stop")
        if "n" in config:
            extra_params["n"] = config.get("n")

        params_kwargs = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "extra": extra_params,
        }

        if frequency_penalty is not None:
            params_kwargs["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None:
            params_kwargs["presence_penalty"] = presence_penalty
        if seed is not None:
            params_kwargs["seed"] = seed

        params = SarvamLLMService.InputParams(**params_kwargs)

        logger.info(f"🤖 Creating Sarvam LLM Service: model={model}, base_url={base_url}, temp={temperature}")

        return SarvamLLMService(
            api_key=api_key,
            base_url=base_url,
            model=model,
            params=params,
        )
    
    else:
        # Default to Azure OpenAI if service is not specified or unsupported
        logger.warning(f"⚠️  Unsupported LLM service '{service}'. Defaulting to 'azure'.")
        # Get Azure OpenAI configuration
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("AZURE_CHATGPT_API_KEY", "")
            logger.info("🔑 Using Azure OpenAI API key from environment")
        else:
            logger.info("🔑 Using Azure OpenAI API key from config")
        
        if not api_key:
            raise ValueError("Azure OpenAI API key is required (in config or AZURE_CHATGPT_API_KEY env)")
        
        endpoint = config.get("endpoint", "").strip()
        if not endpoint:
            endpoint = os.getenv("AZURE_CHATGPT_ENDPOINT", "")
            logger.info("🔗 Using Azure OpenAI endpoint from environment")
        else:
            logger.info("🔗 Using Azure OpenAI endpoint from config")
        
        if not endpoint:
            raise ValueError("Azure OpenAI endpoint is required (in config or AZURE_CHATGPT_ENDPOINT env)")
        
        model = config.get("model_name", "").strip()
        if not model:
            model = os.getenv("AZURE_CHATGPT_MODEL", "gpt-4o")
            logger.info("🤖 Using Azure OpenAI model from environment")
        else:
            logger.info("🤖 Using Azure OpenAI model from config")
        
        # Get Azure-specific parameters
        api_version = config.get("api_version", "").strip()
        if not api_version:
            api_version = os.getenv("AZURE_CHATGPT_API_VERSION", "2024-09-01-preview")
            logger.info("🔗 Using Azure OpenAI API version from environment")
        else:
            logger.info("🔗 Using Azure OpenAI API version from config")
        
        temperature = config.get("temperature", 0.1)
        max_completion_tokens = config.get("max_completion_tokens", 150)
        frequency_penalty = config.get("frequency_penalty", 0.5)
        presence_penalty = config.get("presence_penalty", 0.5)
        
        # Create InputParams for Azure LLM service
        params = AzureLLMService.InputParams(
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty
        )
        
        logger.info(f"🤖 Creating Azure LLM Service: model={model}, endpoint={endpoint}, temp={temperature}")
        
        return AzureLLMService(
            api_key=api_key,
            endpoint=endpoint,
            model=model,
            api_version=api_version,
            params=params
        )


def get_llm_tools(llm_service):
    """Get tools from LLM service for context creation using proper schemas."""
    from unleashx.adapters.schemas.function_schema import FunctionSchema
    from unleashx.adapters.schemas.tools_schema import ToolsSchema

    if hasattr(llm_service, "_tool_calling_enabled") and not bool(getattr(llm_service, "_tool_calling_enabled")):
        logger.info("🛠️ Tool calling disabled by assistant.call_settings.tool_calling=false; exposing no LLM tools")
        return ToolsSchema(standard_tools=[])
    
    function_schemas = []
    
    # Check if the LLM service has registered functions
    if hasattr(llm_service, '_functions') and llm_service._functions:
        logger.info(f"Found {len(llm_service._functions)} registered functions")
        for function_name, function_entry in llm_service._functions.items():
            if function_name:  # Skip None (catch-all handlers)
                # knowledge_base is executed via internal prefetch flow and should
                # not be exposed to the LLM as a callable tool.
                if function_name == "knowledge_base":
                    logger.info("📚 Skipping exposure of knowledge_base in LLM tools schema")
                    continue

                # Create FunctionSchema for each registered function
                if function_name == "hangup_call":
                    function_schema = FunctionSchema(
                        name="hangup_call",
                        description="This functions will be used only when specifically requested by the user or the assistant to end the call. If not specifically requested, this function should not be called.",
                        properties={
                            "call_id": {
                                "type": "string",
                                "description": "The call ID to hang up (optional, will use current call if not provided)"
                            }
                        },
                        required=[]
                    )
                elif function_name == "transfer_call":
                    function_schema = FunctionSchema(
                        name="transfer_call",
                        description="Transfer the call to another number",
                        properties={
                            "transfer_to": {
                                "type": "string",
                                "description": "The phone number to transfer the call to"
                            }
                        },
                        required=["transfer_to"]
                    )
                elif function_name == "count_digits":
                    function_schema = FunctionSchema(
                        name="count_digits",
                        description="Count the number of digits in a text string",
                        properties={
                            "text": {
                                "type": "string",
                                "description": "The text to count digits in"
                            }
                        },
                        required=["text"]
                    )
                elif function_name == "transition_to_node":
                    function_schema = FunctionSchema(
                        name="transition_to_node",
                        description="Transition to the next node in the conversation flow. Call this function when you're ready to move to the next step in the conversation. Only call this when you've completed the current task and are ready to proceed.",
                        properties={
                            "node_name": {
                                "type": "string",
                                "description": "The name of the node to transition to. Must be one of the available next nodes for the current step."
                            }
                        },
                        required=["node_name"]
                    )
                else:
                    # Check if this is an MCP tool
                    mcp_metadata = None
                    try:
                        from core.mcp_calling import get_mcp_tool_metadata
                        mcp_metadata = get_mcp_tool_metadata(function_name)
                    except Exception:
                        pass
                    
                    if mcp_metadata:
                        # Use MCP tool schema
                        input_schema = mcp_metadata.get("inputSchema", {})
                        description = mcp_metadata.get("description", f"Call {function_name} function")
                        
                        # Convert inputSchema to properties format
                        properties = {}
                        required = []
                        if isinstance(input_schema, dict):
                            properties = input_schema.get("properties", {})
                            required = input_schema.get("required", [])
                        
                        function_schema = FunctionSchema(
                            name=function_name,
                            description=description,
                            properties=properties,
                            required=required
                        )
                        logger.info(f"✅ Created FunctionSchema for MCP tool: {function_name}")
                    else:
                        # Generic function schema for unknown functions
                        function_schema = FunctionSchema(
                            name=function_name,
                            description=f"Call {function_name} function",
                            properties={},
                            required=[]
                        )
                
                function_schemas.append(function_schema)
    else:
        logger.warning("No _functions attribute found on LLM service or it's empty")
    
    # Create ToolsSchema with the function schemas
    tools_schema = ToolsSchema(standard_tools=function_schemas)
    logger.info(f"Created ToolsSchema with {len(function_schemas)} function schemas")
    
    return tools_schema


def create_llm_context_and_aggregator(llm_service, config, tools_schema=None):
    """Create appropriate LLM context and context aggregator based on the LLM service type.
    
    Args:
        llm_service: The LLM service instance (OpenAI, vLLM, etc.)
        config: Configuration dictionary containing system_prompt and other settings.
                Can also include 'aggregation_timeout' to reduce latency (default: 0.5s).
        tools_schema: Optional ToolsSchema containing function tools to include in the context
        
    Returns:
        tuple: (context, context_aggregator) where context is the appropriate context type
               and context_aggregator is the context aggregator for the LLM service
    """
    # Get aggregation_timeout from config or environment, default to 0.1s for low latency
    import os
    aggregation_timeout = config.get("aggregation_timeout")
    if aggregation_timeout is None:
        aggregation_timeout = float(os.getenv("LLM_AGGREGATION_TIMEOUT", "0.05"))
    else:
        aggregation_timeout = float(aggregation_timeout)
    
    logger.info(f"⏳ Configuring aggregation_timeout: {aggregation_timeout}s (reduced from default 0.5s for lower latency)")
    
    # Import LLMUserAggregatorParams
    from unleashx.processors.aggregators.llm_response import LLMUserAggregatorParams
    user_params = LLMUserAggregatorParams(aggregation_timeout=aggregation_timeout)
    system_prompt = config.get("system_prompt", "").strip() if config.get("system_prompt") else ""
    logger.info(f"🔍 DEBUG: Extracted system_prompt from config: '{system_prompt[:100]}...'")
    
    # For AWS Bedrock, ensure we always have a system prompt (never None or empty)
    if AWS_AVAILABLE and isinstance(llm_service, AWSBedrockLLMService):
        if not system_prompt:
            system_prompt = "You are a helpful AI assistant."
            logger.warning("⚠️ AWS Bedrock requires a system prompt. Using default: 'You are a helpful AI assistant.'")
        else:
            logger.info(f"🔍 DEBUG: AWS Bedrock using provided system_prompt: '{system_prompt[:100]}...'")
    
    if system_prompt:
        logger.info(f"💬 Creating context with system prompt: {system_prompt[:100]}...")
    else:
        logger.info("💬 Creating context without system prompt")

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
    ]

    # Create context based on LLM service type
    if AWS_AVAILABLE and isinstance(llm_service, AWSBedrockLLMService):
        # AWS Bedrock context with proper Bedrock formatting
        logger.debug(f"AWS Bedrock: Creating context with messages: {messages}")
        
        # Extract system message from messages for AWS Bedrock
        system_message_for_bedrock = system_prompt  # Use the system_prompt we already extracted
        logger.info(f"🔍 DEBUG: Passing system_message_for_bedrock: '{system_message_for_bedrock[:100]}...'")
        
        if tools_schema:
            context = AWSBedrockLLMContext(messages=messages, tools=tools_schema, system=system_message_for_bedrock)
        else:
            context = AWSBedrockLLMContext(messages=messages, system=system_message_for_bedrock)
        logger.info(f"🔍 DEBUG: AWS Bedrock context created, system before restructure: '{context.system[:100] if context.system else 'None'}...'")
        # Ensure proper Bedrock format conversion
        context._restructure_from_openai_messages()
        logger.info(f"🔍 DEBUG: AWS Bedrock context restructured, system after restructure: '{context.system[:100] if context.system else 'None'}...'")
        context_aggregator = llm_service.create_context_aggregator(context, user_params=user_params)
        
    elif GEMINI_LIVE_AVAILABLE and isinstance(llm_service, GeminiLiveLLMService):
        # Gemini Live (speech-to-speech) uses an OpenAI-style context that its
        # own create_context_aggregator upgrades to a Google context.
        if tools_schema:
            context = OpenAILLMContext(messages=messages, tools=tools_schema)
            # Tools must be present in the live connection config, which is
            # built when the pipeline starts. Hand them to the service now.
            llm_service.set_tools_schema(tools_schema)
        else:
            context = OpenAILLMContext(messages=messages)
        context_aggregator = llm_service.create_context_aggregator(context, user_params=user_params)

    elif GOOGLE_AVAILABLE and isinstance(llm_service, GoogleLLMService):
        # Google Gemini context with proper Google formatting
        if tools_schema:
            context = GoogleLLMContext(messages=messages, tools=tools_schema)
        else:
            context = GoogleLLMContext(messages=messages)
        # Ensure proper Google format conversion
        context._restructure_from_openai_messages()
        context_aggregator = llm_service.create_context_aggregator(context, user_params=user_params)

    elif ANTHROPIC_AVAILABLE and isinstance(llm_service, AnthropicLLMService):
        if tools_schema:
            context = AnthropicLLMContext(messages=messages, tools=tools_schema, system=system_prompt)
        else:
            context = AnthropicLLMContext(messages=messages, system=system_prompt)
        context._restructure_from_openai_messages()
        context_aggregator = llm_service.create_context_aggregator(context, user_params=user_params)
        
    elif isinstance(llm_service, (OpenAILLMService, AzureLLMService)):
        # OpenAI/Azure context (both use OpenAI-compatible interface)
        if tools_schema:
            context = OpenAILLMContext(messages=messages, tools=tools_schema)
        else:
            context = OpenAILLMContext(messages=messages)
        context_aggregator = llm_service.create_context_aggregator(context, user_params=user_params)
        
    else:
        # Default to OpenAI context for other services (vLLM, etc.)
        if tools_schema:
            context = OpenAILLMContext(messages=messages, tools=tools_schema)
        else:
            context = OpenAILLMContext(messages=messages)
        context_aggregator = llm_service.create_context_aggregator(context, user_params=user_params)

    return context, context_aggregator
