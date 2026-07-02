import json
import os
from functools import lru_cache
from typing import Iterable, List, Optional, Sequence

from dotenv import load_dotenv
from loguru import logger

# Attempt to load environment variables from common locations
load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))


class EmbeddingSettings:
    """Configuration values required for constructing embedding providers."""

    def __init__(self) -> None:
        self.embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "aws")
        self.embedding_model_name: Optional[str] = os.getenv("EMBEDDING_MODEL_NAME")
        self.embedding_batch_size: Optional[int] = self._parse_int(os.getenv("EMBEDDING_BATCH_SIZE"))

        # AWS Bedrock
        self.aws_region: Optional[str] = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        self.aws_access_key: Optional[str] = os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_ACCESS_KEY")
        self.aws_secret_key: Optional[str] = os.getenv("AWS_SECRET_ACCESS_KEY") or os.getenv("AWS_SECRET_KEY")

        # Gemini
        self.gemini_api_key: Optional[str] = os.getenv("GEMINI_API_KEY")

        # Cohere
        self.cohere_api_key: Optional[str] = os.getenv("COHERE_API_KEY")

    @staticmethod
    def _parse_int(raw_value: Optional[str]) -> Optional[int]:
        if raw_value is None:
            return None
        try:
            return int(raw_value)
        except (TypeError, ValueError):
            logger.warning("⚠️ Unable to parse EMBEDDING_BATCH_SIZE={} as integer.", raw_value)
            return None


class EmbeddingBackend:
    """Abstracts embedding operations across providers."""

    def __init__(self) -> None:
        self._dimension: Optional[int] = None

    def embed_documents(self, chunks: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, query: str) -> List[float]:
        raise NotImplementedError

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            vector = self.embed_query("dimension probe")
            self._dimension = len(vector)
        return self._dimension

    def _record_dimension(self, vector: Iterable[float]) -> None:
        if self._dimension is None:
            self._dimension = len(list(vector))


class AWSBedrockEmbeddingBackend(EmbeddingBackend):
    """Generates embeddings via AWS Bedrock Titan models."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        super().__init__()
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("boto3 is required for AWS Bedrock embeddings.") from exc

        self._model_id = settings.embedding_model_name or "amazon.titan-embed-text-v2:0"
        self._batch_size = settings.embedding_batch_size
        self._client = boto3.client(
            service_name="bedrock-runtime",
            region_name=settings.aws_region,
            aws_access_key_id=settings.aws_access_key,
            aws_secret_access_key=settings.aws_secret_key,
        )

    def _embed_text(self, text: str) -> List[float]:
        payload = {"inputText": text}
        response = self._client.invoke_model(modelId=self._model_id, body=json.dumps(payload))
        body = response.get("body")
        content = body.read() if hasattr(body, "read") else body
        data = json.loads(content)
        embedding = data.get("embedding")
        if embedding is None:
            raise RuntimeError("AWS Bedrock response missing embedding field.")
        embedding_list = [float(value) for value in embedding]
        if self._dimension is None:
            self._dimension = len(embedding_list)
        return embedding_list

    def embed_documents(self, chunks: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        batch_size = self._batch_size or max(len(chunks), 1)
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            for text in batch:
                if not text.strip():
                    continue
                embeddings.append(self._embed_text(text))
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        return self._embed_text(query)


class GeminiEmbeddingBackend(EmbeddingBackend):
    """Generates embeddings via Google Gemini models."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        super().__init__()
        try:
            import google.generativeai as genai  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("google-generativeai package is required for Gemini embeddings.") from exc

        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        self._genai = genai
        self._genai.configure(api_key=settings.gemini_api_key)
        model_name = settings.embedding_model_name or "models/text-embedding-004"
        if not model_name.startswith(("models/", "tunedModels/")):
            model_name = f"models/{model_name}"
        self._model = model_name
        self._batch_size = settings.embedding_batch_size

    def _embed_text(self, text: str, task_type: str = "retrieval_document") -> List[float]:
        result = self._genai.embed_content(
            model=self._model,
            content=text,
            task_type=task_type,
        )
        embedding = result.get("embedding")
        if embedding is None:
            raise RuntimeError("Gemini response missing embedding field.")
        embedding_list = [float(value) for value in embedding]
        if self._dimension is None:
            self._dimension = len(embedding_list)
        return embedding_list

    def embed_documents(self, chunks: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        batch_size = self._batch_size or max(len(chunks), 1)
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            for text in batch:
                if not text.strip():
                    continue
                embeddings.append(self._embed_text(text, task_type="retrieval_document"))
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        return self._embed_text(query, task_type="retrieval_query")


class CohereEmbeddingBackend(EmbeddingBackend):
    """Generates embeddings via Cohere."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        super().__init__()
        try:
            import cohere  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("cohere package is required for Cohere embeddings.") from exc

        if not settings.cohere_api_key:
            raise RuntimeError("COHERE_API_KEY is not configured.")

        self._client = cohere.Client(api_key=settings.cohere_api_key)
        self._model = settings.embedding_model_name or "embed-english-v3.0"
        self._batch_size = settings.embedding_batch_size

    def embed_documents(self, chunks: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        batch_size = self._batch_size or max(len(chunks), 1)
        for start in range(0, len(chunks), batch_size):
            batch = [text for text in chunks[start : start + batch_size] if text.strip()]
            if not batch:
                continue
            response = self._client.embed(texts=batch, model=self._model, input_type="search_document")
            vectors = [[float(value) for value in vector] for vector in response.embeddings]
            if vectors and self._dimension is None:
                self._dimension = len(vectors[0])
            embeddings.extend(vectors)
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        response = self._client.embed(texts=[query], model=self._model, input_type="search_query")
        vector = [float(value) for value in response.embeddings[0]]
        if self._dimension is None:
            self._dimension = len(vector)
        return vector


class SentenceTransformerEmbeddingBackend(EmbeddingBackend):
    """Fallback embedding backend using local SentenceTransformers."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        super().__init__()
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("sentence-transformers is required for the local embedding backend.") from exc

        model_name = settings.embedding_model_name or "sentence-transformers/all-MiniLM-L6-v2"
        if model_name.lower() == "baai/bge-base-en-v1.5":
            try:
                import faiss  # type: ignore[import-not-found]  # noqa: F401
                import torch  # type: ignore[import-not-found]  # noqa: F401
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "Model BAAI/bge-base-en-v1.5 requires faiss-cpu and torch to be installed."
                ) from exc

        self._model = SentenceTransformer(model_name)
        self._batch_size = settings.embedding_batch_size or 32

    def embed_documents(self, chunks: List[str]) -> List[List[float]]:
        if not chunks:
            return []
        vectors = self._model.encode(
            chunks,
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        embeddings = [vector.tolist() for vector in vectors]
        if embeddings and self._dimension is None:
            self._dimension = len(embeddings[0])
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        embedding = self._model.encode(query, show_progress_bar=False)
        if hasattr(embedding, "tolist"):
            embedding_list = embedding.tolist()
        else:
            embedding_list = list(embedding)  # type: ignore[arg-type]
        if self._dimension is None:
            self._dimension = len(embedding_list)
        return embedding_list


class OnnxEmbeddingBackend(EmbeddingBackend):
    """Embedding backend powered by Optimum + ONNX Runtime models."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        super().__init__()
        self._fallback_backend: Optional[EmbeddingBackend] = None
        try:
            from optimum.onnxruntime import ORTModelForFeatureExtraction  # type: ignore[import-not-found]
            from transformers import AutoTokenizer  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Optimum ONNXRuntime backend requires 'optimum[onnxruntime]' and 'transformers'."
            ) from exc

        self._np = np
        model_name = settings.embedding_model_name or "BAAI/bge-base-en-v1.5"
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Ensure opset is high enough for scaled dot product attention (requires >= 14)
        try:
            opset = max(14, int(os.getenv("ONNX_OPSET", "14")))
        except ValueError:
            opset = 14

        try:
            self._model = ORTModelForFeatureExtraction.from_pretrained(
                model_name,
                export=True,
                provider="CPUExecutionProvider",
            )
            exporter = getattr(self._model, "export", None)
            if callable(exporter):
                try:
                    exporter(opset=opset, use_external_data_format=False)
                    logger.debug("✅ Exported ONNX model with opset {}", opset)
                except Exception as export_exc:  # pragma: no cover - best effort
                    logger.warning("⚠️ Failed to re-export ONNX model with opset {}: {}", opset, export_exc)
            else:
                logger.debug("ℹ️ ONNX exporter not available; relying on default opset")
        except TypeError as exc:
            if "opset" in str(exc) or "export_kwargs" in str(exc):
                logger.warning(
                    "⚠️ ORTModel does not support custom opset in this version; "
                    "falling back to SentenceTransformer embeddings."
                )
                self._fallback_backend = SentenceTransformerEmbeddingBackend(settings)
                self._batch_size = settings.embedding_batch_size or 32
                return
            raise RuntimeError(f"Failed to build ONNX embedding model: {exc}") from exc
        except RuntimeError as exc:
            message = str(exc)
            if "scaled_dot_product_attention" in message and "opset version" in message:
                logger.warning(
                    "⚠️ ONNX export failed due to opset limitation. Falling back to SentenceTransformer embeddings."
                )
                self._fallback_backend = SentenceTransformerEmbeddingBackend(settings)
                self._batch_size = settings.embedding_batch_size or 32
                return
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to build ONNX embedding model: {exc}") from exc
        self._batch_size = settings.embedding_batch_size or 32

    def _normalize(self, vectors: "np.ndarray") -> List[List[float]]:  # type: ignore[name-defined]
        norms = self._np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = vectors / norms
        if self._dimension is None:
            self._dimension = normalized.shape[1]
        return normalized.tolist()

    def _embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        if self._fallback_backend:
            return self._fallback_backend.embed_documents(list(texts))
        if not texts:
            return []
        inputs = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            return_tensors="np",
        )
        outputs = self._model(**inputs)
        features = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        features = self._np.array(features)
        pooled = features.mean(axis=1)
        return self._normalize(pooled)

    def embed_documents(self, chunks: List[str]) -> List[List[float]]:
        if self._fallback_backend:
            return self._fallback_backend.embed_documents(chunks)
        embeddings: List[List[float]] = []
        batch_size = self._batch_size or max(len(chunks), 1)
        for start in range(0, len(chunks), batch_size):
            batch = [text for text in chunks[start : start + batch_size] if text.strip()]
            embeddings.extend(self._embed_batch(batch))
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        if self._fallback_backend:
            return self._fallback_backend.embed_query(query)
        clean_query = query if query.strip() else " "
        vector_batch = self._embed_batch([clean_query])
        return vector_batch[0]


class EmbeddingFactory:
    """Factory responsible for creating embedding backends based on configuration."""

    def __init__(self, settings: Optional[EmbeddingSettings] = None) -> None:
        self._settings = settings or EmbeddingSettings()

    def create(self) -> EmbeddingBackend:
        provider = (self._settings.embedding_provider or "aws").lower()
        logger.info("🧠 Creating embedding backend provider='{}'", provider)

        if provider == "aws":
            return AWSBedrockEmbeddingBackend(self._settings)
        if provider == "gemini":
            return GeminiEmbeddingBackend(self._settings)
        if provider == "cohere":
            return CohereEmbeddingBackend(self._settings)
        if provider in {"onnx", "optimum"}:
            return OnnxEmbeddingBackend(self._settings)
        if provider in {"sentence_transformer", "sentence-transformer", "local"}:
            return SentenceTransformerEmbeddingBackend(self._settings)
        raise ValueError(f"Unsupported embedding provider: {self._settings.embedding_provider}")


def warmup_embedding_backend(force_probe: bool = False) -> EmbeddingBackend:
    """
    Ensure the configured embedding backend is initialized at startup.

    Args:
        force_probe: When True, always execute a lightweight embedding request to
            force model weights to be loaded even if the provider would normally skip.

    Returns:
        The warmed embedding backend instance.
    """
    settings = EmbeddingSettings()
    provider = (settings.embedding_provider or "aws").lower()
    model_name = settings.embedding_model_name or "(default)"

    logger.info(
        "🧠 Warming embedding backend provider='{}' model='{}'",
        provider,
        model_name,
    )

    backend = get_embedding_backend()

    should_probe = force_probe or provider in {"onnx", "optimum", "local", "sentence_transformer", "sentence-transformer"}
    if should_probe:
        try:
            logger.debug("🧠 Probing embedding backend for provider='{}'", provider)
            backend.embed_query("warmup probe to initialize embedding backend")
            logger.debug("✅ Embedding backend probe succeeded for provider='{}'", provider)
        except Exception as exc:
            logger.error("❌ Embedding backend warmup failed for provider='{}': {}", provider, exc)
            raise
    else:
        logger.debug("ℹ️ Skipping embedding warmup probe for provider='{}'", provider)

    return backend


@lru_cache(maxsize=16)
def _get_backend(provider: Optional[str], model_name: Optional[str]) -> EmbeddingBackend:
    settings = EmbeddingSettings()
    if provider:
        settings.embedding_provider = provider
    if model_name:
        settings.embedding_model_name = model_name
    factory = EmbeddingFactory(settings)
    backend = factory.create()
    logger.debug(
        "🧠 Cached embedding backend ready provider='{}' model='{}' backend={}",
        settings.embedding_provider,
        settings.embedding_model_name or "(default)",
        backend.__class__.__name__,
    )
    return backend


def get_embedding_backend(
    settings: Optional[EmbeddingSettings] = None,
    *,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
) -> EmbeddingBackend:
    """Return a cached embedding backend instance."""

    if settings:
        key_provider = settings.embedding_provider
        key_model = settings.embedding_model_name
    else:
        key_provider = provider
        key_model = model_name
    return _get_backend(key_provider, key_model)


def embed_query(
    text: str,
    *,
    settings: Optional[EmbeddingSettings] = None,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
) -> List[float]:
    """Generate an embedding for a single text input."""

    backend = get_embedding_backend(settings, provider=provider, model_name=model_name)
    return backend.embed_query(text)


def embed_documents(
    documents: List[str],
    *,
    settings: Optional[EmbeddingSettings] = None,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
) -> List[List[float]]:
    """Generate embeddings for a list of documents."""

    backend = get_embedding_backend(settings, provider=provider, model_name=model_name)
    return backend.embed_documents(documents)


__all__ = [
    "EmbeddingBackend",
    "EmbeddingFactory",
    "EmbeddingSettings",
    "AWSBedrockEmbeddingBackend",
    "GeminiEmbeddingBackend",
    "CohereEmbeddingBackend",
    "SentenceTransformerEmbeddingBackend",
    "OnnxEmbeddingBackend",
    "get_embedding_backend",
    "embed_query",
    "embed_documents",
    "warmup_embedding_backend",
]

