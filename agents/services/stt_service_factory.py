import os
from loguru import logger
from dotenv import load_dotenv
from deepgram import LiveOptions
from unleashx.services.deepgram.stt import DeepgramSTTService
from unleashx.services.sarvam.stt import SarvamSTTService
from unleashx.services.assemblyai.stt import AssemblyAISTTService
from unleashx.services.assemblyai.models import AssemblyAIConnectionParams
from unleashx.services.azure.stt import AzureSTTService
from unleashx.services.aws.stt import AWSTranscribeSTTService
from unleashx.services.smallest.stt import SmallestPulseSTTService
from unleashx.services.cartesia.stt import CartesiaSTTService, CartesiaLiveOptions
from unleashx.services.grok.stt import GrokSTTService
from unleashx.services.soniox.stt import SonioxSTTService
from unleashx.services.google.gemini_live_stt import (
    GeminiLiveSTTService,
    GEMINI_LIVE_STT_DEFAULT_MODEL,
)
from unleashx.services.elevenlabs.stt import (
    CommitStrategy,
    ElevenLabsRealtimeSTTService,
    language_to_elevenlabs_language,
)

from unleashx.transcriptions.language import Language

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))


def _resolve_commit_strategy(value):  # noqa: ANN001
    """Resolve config string to CommitStrategy. Defaults to MANUAL."""
    if value is None:
        return CommitStrategy.MANUAL
    if isinstance(value, CommitStrategy):
        return value
    s = str(value).strip().lower()
    if s == "vad":
        return CommitStrategy.VAD
    return CommitStrategy.MANUAL


def create_stt_service(config: dict, provider: int = None, sample_rate: int = None):
    """Create STT service with provider-specific sample rate.
    
    Args:
        config: STT configuration dictionary
        provider: Provider ID.
                  - 8 (Ozonetel/Asterisk): 8kHz
                  - 3 (SAN): 16kHz
                  - 10 (Twilio WS): 16kHz (Twilio μ-law 8k is upsampled by serializer)
        sample_rate: If set, overrides provider/config (e.g. 8000 for websocket-front).
    """
    service = config.get("service", "").lower()
    
    # Explicit sample_rate (e.g. from transport) overrides provider/config
    if sample_rate is not None:
        logger.info(f"🎤 Using {sample_rate}Hz sample rate (explicit override)")
    else:
        # Determine sample rate based on provider.
        # Provider 8 keeps native 8kHz.
        # Providers 3 and 10 run STT at 16kHz in the pipeline.
        if provider == 8:
            sample_rate = 8000
            logger.info(f"🎤 Using 8kHz sample rate for provider 8 (Ozonetel/Asterisk)")
        elif provider in (12, 13):
            # Plivo-compatible serializers decode μ-law @ 8k to PCM at pipeline input rate (default 16k).
            sample_rate = 16000
            provider_label = "provider 12 (Vobiz WS)" if provider == 12 else "provider 13 (Plivo WS)"
            logger.info(
                f"🎤 Using 16kHz sample rate for {provider_label} (matches pipeline default)"
            )
        elif provider in (3, 10):
            sample_rate = 16000
            provider_label = "provider 10 (Twilio WS)" if provider == 10 else "provider 3 (SAN)"
            logger.info(f"🎤 Using 16kHz sample rate for {provider_label}")
        else:
            # Default to 16kHz if provider not specified or unknown
            sample_rate = config.get("sample_rate", 8000)
            logger.info(f"🎤 Using sample rate {sample_rate}Hz (from config or default)")
    
    if service == "deepgram":
        # Get API key from config, fall back to environment variable if empty
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("DEEPGRAM_API_KEY", "")
            logger.info("🔑 Using Deepgram API key from environment")
        else:
            logger.info("🔑 Using Deepgram API key from config")
        
        if not api_key:
            raise ValueError("Deepgram API key is required (in config or DEEPGRAM_API_KEY env)")
        
        model = config.get("model_name", "nova-2")
        configured_language = config.get("language", "en")
        if isinstance(configured_language, str):
            lang_lower = configured_language.lower()
            if lang_lower == "hindi":
                language = "hi"
            elif lang_lower == "english":
                language = "en"
            elif lang_lower == "german":
                language = "de"
            else:
                language = configured_language
        else:
            language = configured_language
        
        logger.info(f"🎤 Creating Deepgram STT: model={model}, language={language}, sample_rate={sample_rate}Hz")
        
        return DeepgramSTTService(
            api_key=api_key,
            model=model,
            sample_rate=sample_rate,
            channels=1,         # Mono for telephony
            encoding="linear16", # PCM16 encoding
            live_options=LiveOptions(
                language=language,
                endpointing=300,
                utterance_end_ms=1000,
            )
        )

    elif service == "cartesia":
        api_key = os.getenv("CARTESIA_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Cartesia API key is required (CARTESIA_API_KEY env)")

        model = config.get("model_name", "ink-whisper")
        language = config.get("language", "en")
        encoding = config.get("encoding") or "pcm_s16le"
        cartesia_sample_rate = sample_rate or config.get("sample_rate", 16000)
        base_url = config.get("base_url", "api.cartesia.ai")

        live_options = CartesiaLiveOptions(
            model=model,
            language=language,
            encoding=encoding,
            sample_rate=cartesia_sample_rate,
        )

        logger.info(f"🎤 Creating Cartesia STT: model={model}, language={language}, sample_rate={cartesia_sample_rate}Hz")
        return CartesiaSTTService(
            api_key=api_key,
            base_url=base_url,
            sample_rate=cartesia_sample_rate,
            live_options=live_options,
        )
    

    elif service == "sarvam":
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("SARVAM_API_KEY", "")
            logger.info("🔑 Using Sarvam API key from environment")
        else:
            logger.info("🔑 Using Sarvam API key from config")

        if not api_key:
            raise ValueError("Sarvam API key is required (in config or SARVAM_API_KEY env)")

        # Get model from config, default to saaras:v3 if 'sarvam' is specified
        model = config.get("model_name", config.get("model", "saaras:v3"))
        if model.lower() == "sarvam":
            model = "saarika:v2.5"
            logger.info("🔄 Model 'sarvam' mapped to 'saaras:v3'")

        configured_language = config.get("language")
        language = None
        if isinstance(configured_language, str):
            lang_lower = configured_language.lower()
            if lang_lower == "hindi":
                language = Language.HI_IN
            elif lang_lower == "english":
                language = Language.EN_IN
            elif lang_lower in ("multi", "multilingual"):
                # Let Sarvam auto-detect; service will send language_code="unknown"
                language = None
            else:
                try:
                    language = Language(configured_language)
                except Exception:
                    language = None
        elif isinstance(configured_language, Language):
            language = configured_language

        params = SarvamSTTService.InputParams(
            **{
                key: value
                for key, value in {
                    "language": language,
                    "mode": config.get("mode", "codemix"),
                    "prompt": config.get("prompt"),
                    "vad_signals": config.get("vad_signals"),
                    "high_vad_sensitivity": config.get("high_vad_sensitivity"),
                }.items()
                if value is not None
            }
        )

        input_audio_codec = config.get("input_audio_codec", "wav")

        logger.info(
            f"🎤 Creating Sarvam STT: model={model}, language={language}, "
            f"sample_rate={sample_rate}Hz, codec={input_audio_codec}"
        )

        return SarvamSTTService(
            api_key=api_key,
            model=model,
            sample_rate=sample_rate,
            input_audio_codec=input_audio_codec,
            params=params,
        )
    elif service == "assemblyai":
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("ASSEMBLYAI_API_KEY", "")
            logger.info("🔑 Using AssemblyAI API key from environment")
        else:
            logger.info("🔑 Using AssemblyAI API key from config")

        if not api_key:
            raise ValueError("AssemblyAI API key is required (in config or ASSEMBLYAI_API_KEY env)")

        # Handle language configuration
        configured_language = config.get("language", "en")
        if isinstance(configured_language, str):
            lang_lower = configured_language.lower()
            if lang_lower == "hindi" or lang_lower == "hi":
                language = Language.EN  # AssemblyAI primarily supports English
                logger.warning("⚠️  AssemblyAI primarily supports English. Using English.")
            elif lang_lower == "english" or lang_lower == "en":
                language = Language.EN
            else:
                language = Language.EN
                logger.warning(f"⚠️  Language '{configured_language}' may not be fully supported. Using English.")
        elif isinstance(configured_language, Language):
            language = configured_language
        else:
            language = Language.EN

        # Build connection parameters
        connection_params = AssemblyAIConnectionParams(
            sample_rate=sample_rate,
            encoding=config.get("encoding", "pcm_s16le"),
            formatted_finals=config.get("formatted_finals", True),
            speech_model=config.get("model_name", "universal-streaming"),
            word_finalization_max_wait_time=config.get("word_finalization_max_wait_time"),
            end_of_turn_confidence_threshold=config.get("end_of_turn_confidence_threshold"),
            min_end_of_turn_silence_when_confident=config.get("min_end_of_turn_silence_when_confident"),
            max_turn_silence=config.get("max_turn_silence"),
            keyterms_prompt=config.get("keyterms_prompt"),
        )

        vad_force_turn_endpoint = config.get("vad_force_turn_endpoint", True)
        api_endpoint_base_url = config.get("api_endpoint_base_url", "wss://streaming.assemblyai.com/v3/ws")

        logger.info(
            f"🎤 Creating AssemblyAI STT: language={language}, sample_rate={sample_rate}Hz, "
            f"speech_model={connection_params.speech_model}, vad_force_turn_endpoint={vad_force_turn_endpoint}"
        )

        return AssemblyAISTTService(
            api_key=api_key,
            language=language,
            api_endpoint_base_url=api_endpoint_base_url,
            connection_params=connection_params,
            vad_force_turn_endpoint=vad_force_turn_endpoint,
        )
    elif service == "azure":
        # Get Azure credentials from config, fall back to environment variables if empty.
        # Prefer the unified AZURE_SPEECH_* keys (shared with TTS); keep the legacy
        # AZURE_STT_* keys working as a fallback for backward compatibility.
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("AZURE_SPEECH_KEY", "") or os.getenv("AZURE_STT_API_KEY", "")
            logger.info("🔑 Using Azure Speech API key from environment")
        else:
            logger.info("🔑 Using Azure Speech API key from config")

        if not api_key:
            raise ValueError("Azure STT API key is required (in config or AZURE_SPEECH_KEY/AZURE_STT_API_KEY env)")

        # Get endpoint from config or environment
        endpoint = config.get("endpoint", "").strip()
        if not endpoint:
            endpoint = os.getenv("AZURE_SPEECH_ENDPOINT", "") or os.getenv("AZURE_STT_ENDPOINT", "")
            if not endpoint:
                # Try region-based endpoint construction
                region = os.getenv("AZURE_SPEECH_REGION", "") or os.getenv("AZURE_STT_REGION", "")
                if region:
                    endpoint = f"https://{region}.api.cognitive.microsoft.com"

        if not endpoint:
            raise ValueError("Azure STT endpoint is required (in config or AZURE_SPEECH_ENDPOINT/AZURE_SPEECH_REGION env)")
        
        # Handle language configuration
        configured_language = config.get("language", "en-US")
        if isinstance(configured_language, str):
            lang_lower = configured_language.lower()
            if lang_lower == "hindi" or lang_lower == "hi":
                language = Language.HI_IN
            elif lang_lower == "english" or lang_lower == "en" or lang_lower == "en-us":
                language = Language.EN_US
            elif lang_lower == "en-in":
                language = Language.EN_IN
            elif lang_lower == "german" or lang_lower == "de" or lang_lower == "de-de":
                language = Language.DE_DE
            else:
                try:
                    language = Language(configured_language)
                except Exception:
                    language = Language.EN_US
                    logger.warning(f"⚠️  Language '{configured_language}' not recognized. Using English (US).")
        elif isinstance(configured_language, Language):
            language = configured_language
        else:
            language = Language.EN_US
        
        # Azure: always use candidate_languages with English and Hindi as defaults, plus config language
        candidate_languages = list(dict.fromkeys([Language.EN_US, Language.HI_IN, language]))
        logger.info(f"🎤 Azure STT candidate_languages: {candidate_languages} (English + Hindi defaults + config language)")

        continuous_language_id = config.get("continuous_language_id", True)

        # Get optional endpoint_id for custom models
        endpoint_id = config.get("endpoint_id", "").strip()
        if not endpoint_id:
            endpoint_id = os.getenv("AZURE_STT_ENDPOINT_ID", None)

        logger.info(
            f"🎤 Creating Azure STT: endpoint={endpoint}, language={language}, "
            f"sample_rate={sample_rate}Hz, endpoint_id={endpoint_id or 'default'}, "
            f"candidate_languages={candidate_languages}"
        )

        return AzureSTTService(
            api_key=api_key,
            endpoint=endpoint,
            language=language,
            sample_rate=sample_rate,
            endpoint_id=endpoint_id if endpoint_id else None,
            candidate_languages=candidate_languages,
            continuous_language_id=continuous_language_id,
        )
    elif service == "elevenlabs":
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("ELEVENLABS_API_KEY", "")
            logger.info("🔑 Using ElevenLabs API key from environment")
        else:
            logger.info("🔑 Using ElevenLabs API key from config")

        if not api_key:
            raise ValueError("ElevenLabs API key is required (in config or ELEVENLABS_API_KEY env)")

        # Empty or missing model_name -> use default (empty model_id causes 1008 invalid_request)
        model = (config.get("model_name") or "").strip() or "scribe_v2_realtime"
        base_url = (config.get("base_url") or "").strip() or "api.in.residency.elevenlabs.io"
        language_code = config.get("language_code")
        if language_code is None and config.get("language") is not None:
            configured_language = config.get("language")
            if isinstance(configured_language, str):
                lang_lower = configured_language.lower()
                if lang_lower in ("hindi", "hi"):
                    language_code = "hin"
                elif lang_lower in ("english", "en"):
                    language_code = "eng"
                else:
                    language_code = configured_language
            elif isinstance(configured_language, Language):
                language_code = language_to_elevenlabs_language(configured_language)

        commit_strategy = _resolve_commit_strategy(config.get("commit_strategy"))

        params = ElevenLabsRealtimeSTTService.InputParams(
            language_code=language_code,
            commit_strategy=commit_strategy,
            vad_silence_threshold_secs=config.get("vad_silence_threshold_secs"),
            vad_threshold=config.get("vad_threshold"),
            min_speech_duration_ms=config.get("min_speech_duration_ms"),
            min_silence_duration_ms=config.get("min_silence_duration_ms"),
        )

        logger.info(
            "🎤 Creating ElevenLabs STT (realtime): "
            f"model={model}, language_code={language_code}, commit_strategy={params.commit_strategy}"
        )

        return ElevenLabsRealtimeSTTService(
            api_key=api_key,
            base_url=base_url,
            model=model,
            sample_rate=sample_rate,
            params=params,
        )
    elif service == "aws" or service == "transcribe":
        # Get AWS credentials from config or environment variables
        aws_access_key_id = config.get("aws_access_key_id", "").strip()
        if not aws_access_key_id:
            aws_access_key_id = os.getenv("POLLY_AWS_ACCESS_KEY_ID", "")
            if aws_access_key_id:
                logger.info("🔑 Using AWS Access Key ID from environment")
        else:
            logger.info("🔑 Using AWS Access Key ID from config")
        
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("POLLY_AWS_SECRET_ACCESS_KEY", "")
            if api_key:
                logger.info("🔑 Using AWS Secret Access Key from environment")
        else:
            logger.info("🔑 Using AWS Secret Access Key from config")
        
        aws_session_token = config.get("aws_session_token", "").strip()
        if not aws_session_token:
            aws_session_token = os.getenv("POLLY_AWS_SESSION_TOKEN", None)
            if aws_session_token:
                logger.info("🔑 Using AWS Session Token from environment")
        else:
            logger.info("🔑 Using AWS Session Token from config")
        
        region = config.get("region", "").strip()
        if not region:
            region = os.getenv("POLLY_AWS_REGION", "us-east-1")
            logger.info(f"🌍 Using AWS region {region} from environment")
        else:
            logger.info(f"🌍 Using AWS region {region} from config")
        
        # Handle language configuration
        configured_language = config.get("language", "en")
        if isinstance(configured_language, str):
            lang_lower = configured_language.lower()
            if lang_lower == "english" or lang_lower == "en":
                language = Language.EN_US
            elif lang_lower == "hindi" or lang_lower == "hi":
                language = Language.HI_IN
            elif lang_lower == "spanish" or lang_lower == "es":
                language = Language.ES_ES
            elif lang_lower == "french" or lang_lower == "fr":
                language = Language.FR_FR
            elif lang_lower == "german" or lang_lower == "de":
                language = Language.DE_DE
            else:
                try:
                    language = Language(configured_language)
                except Exception:
                    language = Language.EN_US
                    logger.warning(f"⚠️  Language '{configured_language}' not recognized. Using English (US).")
        elif isinstance(configured_language, Language):
            language = configured_language
        else:
            language = Language.EN_US
        
        # Get model configuration
        model = config.get("model", "default").lower()
        logger.info(f"📊 Using AWS model: {model}")
        
        logger.info(
            f"🎤 Creating AWS Transcribe STT: region={region}, language={language}, "
            f"sample_rate={sample_rate}Hz, model={model}"
        )
        
        return AWSTranscribeSTTService(
            api_key=api_key,
            aws_access_key_id=aws_access_key_id,
            aws_session_token=aws_session_token if aws_session_token else None,
            region=region,
            sample_rate=sample_rate,
            language=language,
            model=model,
        )
    elif service == "smallest":
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("SMALLEST_API_KEY", "")
            logger.info("🔑 Using Smallest API key from environment")
        else:
            logger.info("🔑 Using Smallest API key from config")

        if not api_key:
            raise ValueError("Smallest API key is required (in config or SMALLEST_API_KEY env)")

        configured_language = config.get("language")
        language = None
        if isinstance(configured_language, str):
            lang_lower = configured_language.strip().lower()
            if lang_lower in ("auto", "auto-detect", "auto_detect", "auto detect", "multi", "multilingual"):
                language = "north_indic"
            elif lang_lower == "english":
                language = "en"
            elif lang_lower == "hindi":
                language = "hi"
            else:
                language = configured_language
        elif isinstance(configured_language, Language):
            language = configured_language

        raw_encoding = (config.get("encoding") or "").strip().lower()
        encoding = raw_encoding or "linear16"
        base_url = os.getenv("SMALLEST_STT_BASE_URL", "")
        if not base_url:
            raise ValueError("Smallest STT base_url is required (SMALLEST_STT_BASE_URL env)")
        model_name = config.get("model_name", "pulse")

        logger.info(
            "🎤 Creating Smallest Pulse STT: "
            f'language={(language or "en")}, sample_rate={sample_rate}Hz, '
            f"encoding={encoding}"
        )

        return SmallestPulseSTTService(
            api_key=api_key,
            base_url=base_url,
            sample_rate=sample_rate,
            language=language,
            encoding=encoding,
            model_name=model_name,
        )
    elif service == "grok":
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("GROK_API_KEY", "")
            logger.info("🔑 Using GROK API key from environment")
        else:
            logger.info("🔑 Using GROK API key from config")

        if not api_key:
            raise ValueError("GROK API key is required (in config or GROK_API_KEY env)")

        model_name = (config.get("model_name") or "grok-voice-fast-1.0").strip()
        configured_language = config.get("language")
        language = None
        if configured_language is not None:
            if isinstance(configured_language, Language):
                language = configured_language.value
            else:
                language = str(configured_language).strip() or None

        encoding = (config.get("encoding") or "pcm").strip().lower()
        endpointing = int(config.get("endpointing", 0))
        endpointing = max(0, min(5000, endpointing))
        interim_results = bool(config.get("interim_results", True))
        base_url = (
            os.getenv("GROK_STT_BASE_URL")
            or config.get("base_url")
            or "wss://api.x.ai/v1/stt"
        ).strip()

        if not (base_url.startswith("ws://") or base_url.startswith("wss://")):
            raise ValueError(
                f"Invalid GROK STT base_url '{base_url}'. Expected ws:// or wss:// URI."
            )

        logger.info(
            "🎤 Creating Grok STT (streaming): "
            f"model={model_name}, language={language}, sample_rate={sample_rate}Hz, "
            f"encoding={encoding}, interim_results={interim_results}, endpointing={endpointing}"
        )

        return GrokSTTService(
            api_key=api_key,
            sample_rate=sample_rate,
            model_name=model_name,
            language=language,
            base_url=base_url,
            encoding=encoding,
            interim_results=interim_results,
            endpointing=endpointing,
            diarize=bool(config.get("diarize", False)),
            multichannel=bool(config.get("multichannel", False)),
            channels=int(config.get("channels", 1)),
        )

    elif service == "soniox":
        api_key = config.get("api_key", "").strip() or os.getenv("SONIOX_API_KEY", "")
        if not api_key:
            raise ValueError("Soniox API key is required (in config or SONIOX_API_KEY env)")

        model = config.get("model_name", "stt-rt-v4")
        base_url = config.get("base_url", "wss://stt-rt.soniox.com/transcribe-websocket")
        # Encoding from config; if missing/empty/None, default to pcm_s16le.
        encoding = config.get("encoding") or "pcm_s16le"

        # Language hints: ALWAYS include hi + en, then append the config `language`
        # (already a Soniox short ISO code), deduped. Empty/missing -> ["hi", "en"].
        language = (config.get("language") or "").strip().lower()
        language_hints = list(dict.fromkeys(["hi", "en"] + ([language] if language else [])))

        logger.info(
            f"🎤 Creating Soniox STT: model={model}, language_hints={language_hints}, "
            f"sample_rate={sample_rate}Hz"
        )

        return SonioxSTTService(
            api_key=api_key,
            base_url=base_url,
            sample_rate=sample_rate,
            model=model,
            language_hints=language_hints,
            encoding=encoding,
        )

    elif service == "gemini":
        # Gemini Live API STT (google-genai, WebSocket streaming). Uses a Gemini
        # API key, not a service account. NOTE: runs a conversational Live model
        # purely to transcribe — costlier than dedicated STT (see service docs).
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
            logger.info("🔑 Using Gemini API key from environment")
        else:
            logger.info("🔑 Using Gemini API key from config")
        if not api_key:
            raise ValueError(
                "Gemini API key is required (in config or GEMINI_API_KEY/GOOGLE_API_KEY env)"
            )

        model = (config.get("model_name") or "").strip() or GEMINI_LIVE_STT_DEFAULT_MODEL

        # Language comes from config (default "en"). "multi" means multilingual
        # (auto-detect, no fixed frame label); any other value is passed through.
        configured_language = (config.get("language") or "en").strip()
        language = None if configured_language.lower() == "multi" else configured_language

        logger.info(
            f"🎤 Creating Gemini Live STT: model={model}, language={language}, "
            f"sample_rate={sample_rate}Hz"
        )

        # Low latency: suppress the model's discarded reply (default True);
        # finalization is driven by the pipeline VAD regardless.
        disable_model_response = bool(config.get("disable_model_response", True))

        # 2.5 live models are served under v1beta (SDK default); overridable via config.
        api_version = (config.get("api_version") or "v1beta").strip()

        return GeminiLiveSTTService(
            api_key=api_key,
            model=model,
            sample_rate=sample_rate,
            api_version=api_version,
            params=GeminiLiveSTTService.InputParams(
                language=language,
                disable_model_response=disable_model_response,
            ),
        )

    # Default to Deepgram if service is not specified or unsupported
    logger.warning(f"⚠️  Unsupported STT service '{service}'. Defaulting to 'deepgram'.")
    service = "deepgram"
    # Get API key from config, fall back to environment variable if empty
    api_key = config.get("api_key", "").strip()
    if not api_key:
        api_key = os.getenv("DEEPGRAM_API_KEY", "")
        logger.info("🔑 Using Deepgram API key from environment")
    else:
        logger.info("🔑 Using Deepgram API key from config")
    
    if not api_key:
        raise ValueError("Deepgram API key is required (in config or DEEPGRAM_API_KEY env)")
    
    model = config.get("model_name", "nova-2")
    configured_language = config.get("language", "multi")
    if isinstance(configured_language, str):
        lang_lower = configured_language.lower()
        if lang_lower == "hindi":
            language = "hi"
        elif lang_lower == "english":
            language = "en"
        elif lang_lower == "german":
            language = "de"
        else:
            language = configured_language
    else:
        language = configured_language
    
    logger.info(f"🎤 Creating Deepgram STT: model={model}, language={language}, sample_rate={sample_rate}Hz")
    
    return DeepgramSTTService(
        api_key=api_key,
        model=model,
        sample_rate=sample_rate,
        channels=1,         # Mono for telephony
        encoding="linear16", # PCM16 encoding
        live_options=LiveOptions(
            language=language,
            endpointing=300,
            utterance_end_ms=1000,
        )
    )

