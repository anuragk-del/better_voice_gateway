import os
import time
import requests
from loguru import logger
from dotenv import load_dotenv
from unleashx.services.elevenlabs.tts import ElevenLabsTTSService
from unleashx.services.sarvam.tts import SarvamTTSService
from unleashx.services.azure.tts import AzureTTSService, AzureHttpTTSService
from unleashx.services.aws.tts import AWSPollyTTSService, normalize_polly_engine
from unleashx.services.cartesia.tts import (
    CartesiaTTSService,
    CartesiaHttpTTSService,
)
from unleashx.services.grok.tts import GrokTTSService
from unleashx.services.minimax.tts import MinimaxTTSService
from unleashx.services.smallest.tts import SmallestTTSService
from unleashx.services.google.gemini_tts import (
    GeminiLiveTTSService,
    GEMINI_LIVE_DEFAULT_MODEL,
)
from unleashx.services.soniox.tts import SonioxTTSService
from unleashx.transcriptions.language import Language
from unleashx.utils.text.not_speak_filter import NotSpeakTextFilter
from unleashx.utils.text.pronunciation_filter import PronunciationFilter
from unleashx.utils.text.skip_tags_aggregator import SkipTagsAggregator

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

ELEVENLABS_API_HOST = os.getenv(
    "ELEVENLABS_API_HOST", "api.in.residency.elevenlabs.io"
)
# How long (seconds) a fetched latest_version_id is reused before re-fetching.
# Keeps dictionary edits picked up automatically without an API call per call.
_LATEST_VERSION_TTL = 120
_latest_version_cache: dict = {}  # dict_id -> (version_id, fetched_at)


def _fetch_latest_version_id(dict_id: str, api_key: str):
    """Fetch the current latest_version_id for a pronunciation dictionary.

    Cached for _LATEST_VERSION_TTL seconds. Returns None on any failure so a
    call is never blocked by this lookup.
    """
    cached = _latest_version_cache.get(dict_id)
    if cached and (time.time() - cached[1]) < _LATEST_VERSION_TTL:
        return cached[0]

    try:
        resp = requests.get(
            f"https://{ELEVENLABS_API_HOST}/v1/pronunciation-dictionaries/{dict_id}",
            headers={"xi-api-key": api_key},
            timeout=5,
        )
        resp.raise_for_status()
        version_id = resp.json().get("latest_version_id")
        if version_id:
            _latest_version_cache[dict_id] = (version_id, time.time())
            return version_id
        logger.warning(f"🗣️  ElevenLabs: no latest_version_id returned for {dict_id}")
    except Exception as e:
        logger.warning(f"🗣️  ElevenLabs: failed to fetch latest version id: {e}")
    return None


def _default_elevenlabs_pronunciation_locators(api_key: str):
    """Build the fallback pronunciation dictionary locators from env.

    ELEVENLABS_PRONUNCIATION_DICTIONARY_ID may hold a single id or a
    comma-separated list of ids (ElevenLabs allows up to 3, applied in order).
    Each version is fetched dynamically (latest), so dictionary edits are picked
    up without changing env or restarting. ELEVENLABS_PRONUNCIATION_VERSION_ID
    is used only as a fallback when a single dictionary is configured and the
    live fetch fails.
    """
    raw = os.getenv("ELEVENLABS_PRONUNCIATION_DICTIONARY_ID", "")
    dict_ids = [d.strip() for d in raw.split(",") if d.strip()]
    if not dict_ids:
        return None

    if len(dict_ids) > 3:
        logger.warning(
            f"🗣️  ElevenLabs: {len(dict_ids)} dictionaries configured, "
            f"only the first 3 are applied"
        )
        dict_ids = dict_ids[:3]

    locators = []
    for dict_id in dict_ids:
        version_id = _fetch_latest_version_id(dict_id, api_key) if api_key else None
        if not version_id and len(dict_ids) == 1:
            version_id = os.getenv("ELEVENLABS_PRONUNCIATION_VERSION_ID")
        if not version_id:
            logger.warning(f"🗣️  ElevenLabs: skipping dictionary {dict_id} (no version id)")
            continue
        locators.append(
            {"pronunciation_dictionary_id": dict_id, "version_id": version_id}
        )

    return locators or None


def _resolve_elevenlabs_pronunciation_locators(config: dict, api_key: str):
    """Pick the ElevenLabs pronunciation source by priority.

    1. If a `pronunciation` key/value map is given, the PronunciationFilter
       handles it via text substitution -> no dictionary locators.
    2. Else if `pronunciation_dictionary_locators` is given, use those.
    3. Else fall back to the default dictionary from env (version auto-fetched).
    """
    if config.get("pronunciation"):
        logger.info("🗣️  ElevenLabs: using pronunciation key/value map (text filter)")
        return None

    locators = config.get("pronunciation_dictionary_locators")
    if locators:
        logger.info("🗣️  ElevenLabs: using pronunciation_dictionary_locators from config")
        return locators

    default_locators = _default_elevenlabs_pronunciation_locators(api_key)
    if default_locators:
        summary = ", ".join(
            f"{l['pronunciation_dictionary_id']}@{l['version_id']}"
            for l in default_locators
        )
        logger.info(
            f"🗣️  ElevenLabs: using {len(default_locators)} default pronunciation "
            f"dictionary(ies) [{summary}]"
        )
    else:
        logger.info("🗣️  ElevenLabs: no pronunciation dictionary configured")
    return default_locators


def create_tts_service(config: dict, provider: int = None, output_sample_rate: int = None):
    """Create TTS service with optional provider-specific sample rate.

    When provider is 8 (Ozonetel/Asterisk) or output_sample_rate is set (e.g. 8000 for
    websocket-front), uses that rate so audio matches the transport and no resampling
    is needed, avoiding mid-sentence glitches.
    """
    service = config.get("service", "").lower()

    # Explicit output_sample_rate (e.g. from transport) overrides provider
    if output_sample_rate is not None:
        logger.info(f"🔊 Using {output_sample_rate}Hz TTS output (explicit override)")
    elif provider == 8:
        output_sample_rate = 8000
        logger.info("🔊 Using 8kHz TTS output for provider 8 (Asterisk/Ozonetel) to avoid resampling glitches")
    else:
        output_sample_rate = None
    
    # Create text filters - add NotSpeakTextFilter by default to handle <not_speak> tags
    # Users can disable it by setting enable_not_speak_filter: false in config
    text_filters = []
    enable_not_speak_filter = config.get("enable_not_speak_filter", True)
    if enable_not_speak_filter:
        not_speak_filter = NotSpeakTextFilter()
        text_filters.append(not_speak_filter)
        logger.info("✅ NotSpeakTextFilter added to TTS service (handles <not_speak> tags)")
    
    # Apply custom word pronunciations (names, places, brand terms) for any
    # provider. Config carries a simple {word: spoken_form} map.
    pronunciation = config.get("pronunciation")
    if pronunciation:
        text_filters.append(PronunciationFilter(pronunciation))
        logger.info(f"✅ PronunciationFilter added to TTS service ({len(pronunciation)} word(s))")

    # Allow users to add custom text filters via config
    # This preserves any existing filter configuration
    custom_filters = config.get("text_filters", [])
    if custom_filters:
        text_filters.extend(custom_filters)
    
    if service == "azure":
        # Get Azure credentials from config, fall back to environment variables if empty
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("AZURE_SPEECH_KEY", "")
            logger.info("🔑 Using Azure Speech API key from environment")
        else:
            logger.info("🔑 Using Azure Speech API key from config")
        
        if not api_key:
            raise ValueError("Azure Speech API key is required (in config or AZURE_SPEECH_KEY env)")
        
        # Get endpoint from config or environment
        endpoint = config.get("endpoint", "").strip()
        if not endpoint:
            endpoint = os.getenv("AZURE_SPEECH_ENDPOINT", "")
            if not endpoint:
                # Try region-based endpoint
                region = os.getenv("AZURE_SPEECH_REGION", "")
                if region:
                    endpoint = f"https://{region}.api.cognitive.microsoft.com"
        
        if not endpoint:
            raise ValueError("Azure Speech endpoint is required (in config or AZURE_SPEECH_ENDPOINT/AZURE_SPEECH_REGION env)")
        
        # Get voice configuration
        voice = config.get("voice", "en-US-SaraNeural")
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)
        use_http_tts = config.get("use_http_tts", False)
        
        # Get language and other parameters
        language = config.get("language", "en-US")
        rate = config.get("rate", "1.05")
        style = config.get("style", None)
        
        logger.info(f"🔊 Creating Azure TTS: endpoint={endpoint}, voice={voice}, http_mode={use_http_tts}")
        
        # Create input parameters
        from unleashx.services.azure.tts import AzureTTSService
        params = AzureTTSService.InputParams(
            language="en-US",
            rate="1",
        )
        
        if use_http_tts:
            return AzureHttpTTSService(
                api_key=api_key,
                endpoint=endpoint,
                voice=voice,
                sample_rate=sample_rate,
                params=params,
                text_filters=text_filters if text_filters else None
            )
        else:
            return AzureTTSService(
                api_key=api_key,
                endpoint=endpoint,
                voice=voice,
                sample_rate=sample_rate,
                params=params,
                text_filters=text_filters if text_filters else None
            )
    
    elif service == "cartesia":
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("CARTESIA_API_KEY", "")
            logger.info("🔑 Using Cartesia API key from environment")
        else:
            logger.info("🔑 Using Cartesia API key from config")

        if not api_key:
            raise ValueError("Cartesia API key is required (in config or CARTESIA_API_KEY env)")

        voice_id = (
            config.get("voice_id")
            or config.get("voice_name")
            or config.get("voice")
            or os.getenv("CARTESIA_VOICE_ID", "")
            or "atlas"
        )
        model = config.get("model", config.get("model_name", "sonic-2"))
        cartesia_version = config.get("cartesia_version")
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 24000)
        encoding = config.get("encoding", "pcm_s16le")
        container = config.get("container", "raw")
        language = config.get("language")
        speed = config.get("speed")
        emotion = config.get("emotion")

        if isinstance(emotion, str) and emotion:
            emotion = [e.strip() for e in emotion.split(",") if e.strip()]

        params_cls = (
            CartesiaHttpTTSService.InputParams if config.get("use_http_tts") else CartesiaTTSService.InputParams
        )
        params_kwargs = {}
        if language:
            params_kwargs["language"] = language
        if speed is not None:
            params_kwargs["speed"] = speed
        if emotion is not None:
            params_kwargs["emotion"] = emotion
        params = params_cls(**params_kwargs)

        logger.info(
            f"🔊 Creating Cartesia TTS: model={model}, voice={voice_id}, "
            f"sample_rate={sample_rate}, http_mode={config.get('use_http_tts', False)}"
        )

        if config.get("use_http_tts"):
            return CartesiaHttpTTSService(
                api_key=api_key,
                voice_id=voice_id,
                model=model,
                base_url=config.get("base_url", "https://api.cartesia.ai"),
                cartesia_version=cartesia_version or "2024-11-13",
                sample_rate=sample_rate,
                encoding=encoding,
                container=container,
                params=params,
                text_filters=text_filters if text_filters else None
            )

        return CartesiaTTSService(
            api_key=api_key,
            voice_id=voice_id,
            cartesia_version=cartesia_version or "2026-01-12",
            url=config.get("url", "wss://api.cartesia.ai/tts/websocket"),
            model=model,
            sample_rate=sample_rate,
            encoding=encoding,
            container=container,
            params=params,
            aggregate_sentences=config.get("aggregate_sentences", True),
            text_filters=text_filters if text_filters else None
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

        voice_id = (
            config.get("voice_id")
            or config.get("voice_name")
            or "magnus"
        )
        model = config.get("model") or config.get("model_name") or "lightning-v3.1"
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)

        params = SmallestTTSService.InputParams(
            **{
                key: value
                for key, value in {
                    "language": config.get("language"),
                    "speed": config.get("speed") if config.get("speed") is not None else 1.0,
                }.items()
                if value is not None
            }
        )

        logger.info(
            f"🔊 Creating Smallest TTS: model={model}, voice={voice_id}, sample_rate={sample_rate}"
        )

        return SmallestTTSService(
            api_key=api_key,
            voice_id=voice_id,
            model=model,
            sample_rate=sample_rate,
            params=params,
            text_filters=text_filters if text_filters else None,
        )

    elif service == "soniox":
        api_key = config.get("api_key", "").strip() or os.getenv("SONIOX_API_KEY", "")
        if not api_key:
            raise ValueError("Soniox API key is required (in config or SONIOX_API_KEY env)")

        voice_id = (
            config.get("voice_id")
            or config.get("voice_name")
            or config.get("voice")
            or os.getenv("SONIOX_VOICE_ID", "")
            or "Adrian"
        )
        model = config.get("model") or config.get("model_name") or "tts-rt-v1"
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)

        params = SonioxTTSService.InputParams(
            **{
                key: value
                for key, value in {"language": config.get("language")}.items()
                if value is not None
            }
        )

        logger.info(
            f"🔊 Creating Soniox TTS: model={model}, voice={voice_id}, sample_rate={sample_rate}"
        )

        return SonioxTTSService(
            api_key=api_key,
            voice_id=voice_id,
            model=model,
            sample_rate=sample_rate,
            params=params,
            text_filters=text_filters if text_filters else None,
        )

    elif service in {"grok", "xai"}:
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("GROK_API_KEY", "")

        if not api_key:
            raise ValueError(
                "Grok API key is required (in config or GROK_API_KEY/XAI_API_KEY env)"
            )

        voice_id = config.get("voice_name") or "alloy"
        model_name = config.get("model") or config.get("model_name") or "grok"
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)
        base_url = (
            config.get("base_url")
            or config.get("url")
            or os.getenv("GROK_BASE_URL")
            or os.getenv("XAI_BASE_URL")
            or "wss://api.x.ai/v1/tts"
        )
        params = GrokTTSService.InputParams(
            speed=config.get("speed"),
        )

        logger.info(
            f"🔊 Creating Grok TTS: model={model_name}, voice={voice_id}, sample_rate={sample_rate}, "
            f"base_url={base_url}"
        )

        return GrokTTSService(
            api_key=api_key,
            model_name=model_name,
            voice_id=voice_id,
            base_url=base_url,
            sample_rate=sample_rate,
            timeout_seconds=float(config.get("timeout_seconds", 30.0)),
            params=params,
            text_filters=text_filters if text_filters else None,
        )

    elif service == "minimax":
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("MINIMAX_API_KEY", "")
            logger.info("🔑 Using MiniMax API key from environment")
        else:
            logger.info("🔑 Using MiniMax API key from config")

        if not api_key:
            raise ValueError("MiniMax API key is required (in config or MINIMAX_API_KEY env)")

        voice_id = (
            config.get("voice_id")
            or config.get("voice_name")
            or config.get("voice")
            or os.getenv("MINIMAX_VOICE_ID", "")
            or "male-qn-qingse"
        )
        model = config.get("model_name") or "speech-2.8-hd"
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)

        params = MinimaxTTSService.InputParams(
            speed=config.get("speed") if config.get("speed") is not None else 1.0,
            vol=(
                config.get("vol")
                if config.get("vol") is not None
                else (config.get("volume") if config.get("volume") is not None else 1.0)
            ),
            pitch=config.get("pitch") if config.get("pitch") is not None else 0,
            emotion=config.get("emotion"),
            language_boost=config.get("language_boost"),
            english_normalization=config.get("english_normalization",False),
        )

        logger.info(
            f"🔊 Creating MiniMax TTS: model={model}, voice={voice_id}, sample_rate={sample_rate}"
        )

        return MinimaxTTSService(
            api_key=api_key,
            voice_id=voice_id,
            model=model,
            url=config.get("url", "wss://api.minimax.io/ws/v1/t2a_v2"),
            sample_rate=sample_rate,
            aggregate_sentences=config.get("aggregate_sentences", True),
            params=params,
            text_filters=text_filters if text_filters else None,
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

        voice_id = (
            config.get("voice_id")
            or config.get("voice_name")
            or config.get("voice")
            or "anushka"
        )
        model = config.get("model", config.get("model_name", "bulbul:v2"))
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)

        params = SarvamTTSService.InputParams(
            **{
                key: value
                for key, value in {
                    "language": config.get("language"),
                    "pitch": config.get("pitch"),
                    "pace": config.get("pace"),
                    "loudness": config.get("loudness"),
                    "enable_preprocessing": config.get("enable_preprocessing"),
                    "min_buffer_size": config.get("min_buffer_size"),
                    "max_chunk_length": config.get("max_chunk_length"),
                    "output_audio_codec": config.get("output_audio_codec"),
                    "output_audio_bitrate": config.get("output_audio_bitrate"),
                    "temperature": config.get("temperature"),
                }.items()
                if value is not None
            }
        )

        return SarvamTTSService(
            api_key=api_key,
            voice_id=voice_id,
            model=model,
            url=config.get("url", "wss://api.sarvam.ai/text-to-speech/ws"),
            sample_rate=sample_rate,
            aggregate_sentences=config.get("aggregate_sentences", True),
            params=params,
            text_filters=text_filters if text_filters else None
        )

    elif service in {"gemini", "google"}:
        # Gemini API speech generation (google-genai). This is distinct from
        # Google Cloud TTS; it uses a Gemini API key, not a service account.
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

        voice_id = (
            config.get("voice_id")
            or config.get("voice_name")
            or config.get("voice")
            or "Kore"
        )
        # Output rate, mapped like every other provider (transport override ->
        # config -> default). Gemini always generates at 24kHz internally and the
        # service resamples down to this output rate.
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)

        # Language comes from config. A literal "multi" means auto-detect: Gemini
        # then detects the language per utterance and can code-switch within a
        # single sentence (e.g. Hinglish). Any other value (e.g. "en", "hi") is
        # passed as a language_code to constrain output to that language.
        # style is a code-level default; the config's numeric style/speed are
        # ElevenLabs knobs that don't apply to Gemini.
        language = config.get("language")
        if isinstance(language, str) and language.strip().lower() == "multi":
            language = None
        language_kwargs = {k: v for k, v in {"language_code": language}.items() if v is not None}

        # Gemini TTS is streaming-only here (Live API over WebSocket). Streaming
        # requires a Live API model; the dedicated *-tts models are NOT
        # Live-compatible, so fall back to the Live default if a non-live model
        # (e.g. gemini-3.1-flash-tts-preview) is configured.
        model = config.get("model") or config.get("model_name")
        if not model or "live" not in model.lower():
            if model:
                logger.warning(
                    f"⚠️  Gemini model '{model}' is not a Live API model; using "
                    f"{GEMINI_LIVE_DEFAULT_MODEL} for streaming TTS"
                )
            model = GEMINI_LIVE_DEFAULT_MODEL

        logger.info(
            f"🔊 Creating Gemini Live TTS (streaming): model={model}, voice={voice_id}, "
            f"sample_rate={sample_rate}, language={language or 'auto'}"
        )
        return GeminiLiveTTSService(
            api_key=api_key,
            voice_id=voice_id,
            model=model,
            sample_rate=sample_rate,
            params=GeminiLiveTTSService.InputParams(**language_kwargs),
            text_filters=text_filters if text_filters else None,
        )

    elif service == "elevenlabs":
        # Get API key from config, fall back to environment variable if empty
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("ELEVENLABS_API_KEY", "")
            logger.info("🔑 Using ElevenLabs API key from environment")
        else:
            logger.info("🔑 Using ElevenLabs API key from config")

        if not api_key:
            raise ValueError("ElevenLabs API key is required (in config or ELEVENLABS_API_KEY env)")

        voice_id = config.get("voice_name", "KYiVPerWcenyBTIvWbfY")
        model = config.get("model_name", "eleven_flash_v2_5")
        stability = config.get("stability",0.2)
        similarity_boost = config.get("similarity_boost",0.6)
        style = config.get("style",0.9)
        speed = config.get("speed", 0.95)
        pronunciation_locators = _resolve_elevenlabs_pronunciation_locators(config, api_key)

        # Create text aggregator that buffers text until <not_speak> tags are complete
        # This ensures NotSpeakTextFilter can properly match and remove complete tags
        # even when tags are split across multiple LLM text chunks
        text_aggregator = SkipTagsAggregator([("<not_speak>", "</not_speak>")])
        logger.info("✅ SkipTagsAggregator configured for <not_speak> tags (buffers incomplete tags)")

        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)
        logger.info(f"🔊 Creating ElevenLabs TTS: model={model}, voice={voice_id}, sample_rate={sample_rate}, stability={stability}, similarity_boost={similarity_boost}, style={style}, speed={speed}")

        return ElevenLabsTTSService(
            api_key=api_key,
            voice_id=voice_id,
            model=model,
            sample_rate=sample_rate,
            params=ElevenLabsTTSService.InputParams(
                stability=stability,
                similarity_boost=similarity_boost,
                style=style,
                speed=speed,
                pronunciation_dictionary_locators=pronunciation_locators,
            ),
            text_aggregator=text_aggregator,
            text_filters=text_filters if text_filters else None
        )
    elif service == "aws" or service == "polly":
        # AWS credentials are optional here. If missing, boto3 default credential chain is used
        # (env vars, shared credentials file, IAM role, ECS task role, etc.).
        aws_access_key_id = (
            config.get("POLLY_AWS_ACCESS_KEY_ID")
            or os.getenv("POLLY_AWS_ACCESS_KEY_ID")
        )
        aws_secret_access_key = (
            config.get("POLLY_AWS_SECRET_ACCESS_KEY")
            or os.getenv("POLLY_AWS_SECRET_ACCESS_KEY")
        )
        aws_session_token = config.get("AWS_SESSION_TOKEN") or os.getenv("AWS_SESSION_TOKEN")
        region = config.get("POLLY_AWS_REGION") or os.getenv("POLLY_AWS_REGION", "us-east-1")

        voice_id = (
            config.get("voice_id")
            or config.get("voice_name")
            or config.get("voice")
            or "Joanna"
        )
        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)

        configured_language = config.get("language", "en-US")
        if isinstance(configured_language, Language):
            language = configured_language
        else:
            lang_str = str(configured_language).strip()
            lang_lower = lang_str.lower()
            if lang_lower in {"english", "en", "en-us"}:
                language = Language.EN_US
            elif lang_lower in {"hindi", "hi", "hi-in"}:
                language = Language.HI_IN
            else:
                try:
                    language = Language(lang_str)
                except Exception:
                    logger.warning(f"⚠️  Polly language '{configured_language}' not recognized. Using en-US")
                    language = Language.EN_US

        params = AWSPollyTTSService.InputParams(
            engine=normalize_polly_engine(config.get("model_name", "neural")),
            language=language,
            pitch=config.get("pitch"),
            rate=config.get("rate"),
            volume=config.get("volume"),
            lexicon_names=config.get("lexicon_names"),
        )

        logger.info(
            f"🔊 Creating AWS Polly TTS: voice={voice_id}, region={region}, "
            f"sample_rate={sample_rate}, engine={params.engine}, language={language}"
        )

        return AWSPollyTTSService(
            aws_access_key_id=aws_access_key_id,
            api_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            region=region,
            voice_id=voice_id,
            sample_rate=sample_rate,
            params=params,
            text_filters=text_filters if text_filters else None,
        )
    else:
        # Default to ElevenLabs if service is not specified or unsupported
        logger.warning(f"⚠️  Unsupported TTS service '{service}'. Defaulting to 'elevenlabs'.")
        # Get API key from config, fall back to environment variable if empty
        api_key = config.get("api_key", "").strip()
        if not api_key:
            api_key = os.getenv("ELEVENLABS_API_KEY", "")
            logger.info("🔑 Using ElevenLabs API key from environment")
        else:
            logger.info("🔑 Using ElevenLabs API key from config")
        
        if not api_key:
            raise ValueError("ElevenLabs API key is required (in config or ELEVENLABS_API_KEY env)")
        
        voice_id = config.get("voice_name", "KYiVPerWcenyBTIvWbfY")
        model = config.get("model_name", "eleven_flash_v2_5")
        stability = config.get("stability",0.2)
        similarity_boost = config.get("similarity_boost",0.6)
        style = config.get("style",0.9)
        speed = config.get("speed", 1.2)
        pronunciation_locators = _resolve_elevenlabs_pronunciation_locators(config, api_key)

        # Create text aggregator that buffers text until <not_speak> tags are complete
        # This ensures NotSpeakTextFilter can properly match and remove complete tags
        # even when tags are split across multiple LLM text chunks
        text_aggregator = SkipTagsAggregator([("<not_speak>", "</not_speak>")])
        logger.info("✅ SkipTagsAggregator configured for <not_speak> tags (buffers incomplete tags)")

        sample_rate = output_sample_rate if output_sample_rate is not None else config.get("sample_rate", 16000)
        logger.info(f"🔊 Creating ElevenLabs TTS: model={model}, voice={voice_id}, sample_rate={sample_rate}, stability={stability}, similarity_boost={similarity_boost}, style={style}, speed={speed}")

        return ElevenLabsTTSService(
            api_key=api_key,
            voice_id=voice_id,
            model=model,
            sample_rate=sample_rate,
            params=ElevenLabsTTSService.InputParams(
                stability=stability,
                similarity_boost=similarity_boost,
                style=style,
                speed=speed,
                pronunciation_dictionary_locators=pronunciation_locators,
            ),
            text_aggregator=text_aggregator,
            text_filters=text_filters if text_filters else None
        )


