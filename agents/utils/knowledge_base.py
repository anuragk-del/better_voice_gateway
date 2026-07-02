import json
import os
from functools import lru_cache
from urllib.parse import urlparse
from typing import Any, Dict, List, Optional, Sequence
from time import perf_counter

from dotenv import load_dotenv
from loguru import logger

from agents.utils.embedding_factory import EmbeddingSettings, get_embedding_backend

load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

try:
    from qdrant_client import QdrantClient  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - optional dependency
    QdrantClient = None  # type: ignore[assignment]
    _qdrant_import_error = exc
else:
    _qdrant_import_error = None


class QdrantService:
    """Thin wrapper around Qdrant client search functionality."""

    def __init__(
        self,
        url: str,
        api_key: Optional[str],
        collection: str,
        timeout: float = 30.0,
    ) -> None:
        if QdrantClient is None:
            raise RuntimeError(
                "qdrant-client package is required but not installed."
            ) from _qdrant_import_error

        self._client = QdrantClient(url=url, api_key=api_key, timeout=timeout)
        self._collection = collection
        self._timeout = timeout
        logger.debug(
            "🔗 QdrantService created url='{}' collection='{}' timeout={}s",
            url,
            collection,
            timeout,
        )

    def search(
        self,
        query_vector: Sequence[float],
        agent_id: str,
        limit: int = 3,
        campaign_id: Optional[str] = None,
    ):
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        agent_id_clean = str(agent_id).strip()
        if not agent_id_clean:
            raise ValueError("agent_id must not be empty.")

        # Rule:
        # 1) No campaign_id in request -> only records without campaign_id payload.
        # 2) campaign_id present -> union of:
        #    - base records (agent_id + no campaign_id payload)
        #    - campaign records (agent_id + exact campaign_id)
        campaign_id_clean = str(campaign_id).strip() if campaign_id is not None else ""
        agent_condition = {"key": "agent_id", "match": {"value": agent_id_clean}}
        no_campaign_condition = {"is_empty": {"key": "campaign_id"}}

        if campaign_id_clean:
            payload_filter: Dict[str, Any] = {
                "should": [
                    {
                        "must": [
                            agent_condition,
                            no_campaign_condition,
                        ]
                    },
                    {
                        "must": [
                            agent_condition,
                            {"key": "campaign_id", "match": {"value": campaign_id_clean}},
                        ]
                    },
                ]
            }
        else:
            payload_filter = {
                "must": [
                    agent_condition,
                    no_campaign_condition,
                ]
            }

        logger.debug(
            "🔍 Executing Qdrant vector search collection='{}' agent_id='{}' campaign_id='{}' limit={} timeout={}s filter={}",
            self._collection,
            agent_id_clean,
            campaign_id_clean or "",
            limit,
            self._timeout,
            _truncate_payload(payload_filter, max_length=800),
        )

        start = perf_counter()
        try:
            results = self._client.search(
                collection_name=self._collection,
                query_vector=list(query_vector),
                limit=limit,
                query_filter=payload_filter,
                with_payload=True,
            )
        except Exception as exc:
            duration = perf_counter() - start
            exc_type = type(exc).__name__
            exc_msg = str(exc)
            logger.error(
                "🔍 Qdrant vector search FAILED collection='{}' agent_id='{}' campaign_id='{}' "
                "after {:.2f}s | exception_type='{}' message='{}'",
                self._collection,
                agent_id_clean,
                campaign_id_clean or "",
                duration,
                exc_type,
                exc_msg,
            )
            logger.exception("🔍 Qdrant search full traceback")
            raise
        duration = perf_counter() - start
        logger.info(
            "🔍 Qdrant vector search completed collection='{}' agent_id='{}' campaign_id='{}' hits={} latency={:.4f}s",
            self._collection,
            agent_id_clean,
            campaign_id_clean or "",
            len(results),
            duration,
        )
        return results


def _truncate_payload(payload: Dict[str, Any], max_length: int = 400) -> str:
    try:
        serialized = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    except Exception:
        serialized = repr(payload)
    if len(serialized) > max_length:
        return f"{serialized[:max_length]}… (truncated)"
    return serialized


@lru_cache(maxsize=1)
def _get_qdrant_service() -> QdrantService:
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    collection = os.getenv("QDRANT_COLLECTION", "knowledge_base_entries")
    timeout_raw = os.getenv("QDRANT_TIMEOUT", "30")
    try:
        timeout = float(timeout_raw)
        if timeout <= 0:
            timeout = 30.0
    except (TypeError, ValueError):
        logger.warning(
            "⚠️ Invalid QDRANT_TIMEOUT='{}', using 30s",
            timeout_raw,
        )
        timeout = 30.0

    if not url:
        raise RuntimeError("QDRANT_URL environment variable is not configured.")

    # Normalize URL and force hosted-safe defaults.
    # Handles malformed values like "https://https:6333" by recovering a valid host.
    url = url.strip().rstrip("/")
    # Common typo guard: "https//host" -> "https://host"
    if url.startswith("https//"):
        url = "https://" + url[len("https//") :]
        logger.warning("⚠️ QDRANT_URL had missing ':' after scheme; normalized to '{}'", url)
    elif url.startswith("http//"):
        url = "http://" + url[len("http//") :]
        logger.warning("⚠️ QDRANT_URL had missing ':' after scheme; normalized to '{}'", url)

    logger.info(
        "🔗 Qdrant config from env: url='{}' collection='{}' api_key_present={}",
        url,
        collection,
        bool(api_key),
    )
    parsed_raw = urlparse(url if "://" in url else f"https://{url}")
    host = parsed_raw.hostname
    scheme = parsed_raw.scheme or "https"
    port = parsed_raw.port

    # Recover from malformed host values (e.g. host becomes literal "https")
    if host in {"http", "https", None, ""}:
        candidate = (parsed_raw.path or "").strip("/")
        if candidate and "://" not in candidate:
            parsed_candidate = urlparse(f"https://{candidate}")
            if parsed_candidate.hostname:
                host = parsed_candidate.hostname
                port = parsed_candidate.port
                logger.warning(
                    "⚠️ QDRANT_URL looked malformed ('{}'); recovered host='{}'",
                    url,
                    host,
                )

    if not host:
        raise RuntimeError(f"QDRANT_URL is invalid: '{url}'")

    # Use port 443 for hosted Qdrant - domain forwards; qdrant-client defaults to 6333
    if port == 6333:
        url = f"{scheme}://{host}:443"
        logger.info(
            "🔗 QDRANT_URL: replaced :6333 with :443 (domain forwards to Qdrant)"
        )
    elif scheme == "https" and port is None:
        url = f"{scheme}://{host}:443"
        logger.info("🔗 QDRANT_URL: added :443 (domain forwards to Qdrant)")


    logger.info(
        "🔗 Initializing Qdrant service collection='{}' url='{}' timeout={}s",
        collection,
        url,
        timeout,
    )
    return QdrantService(url=url, api_key=api_key, collection=collection, timeout=timeout)


def knowledge_base(
    user_query: str,
    agent_id: str,
    top_k: int = 3,
    campaign_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Perform a similarity search against the knowledge base for a given agent.

    Args:
        user_query: The natural language query we want to match against stored knowledge.
        agent_id: Identifier used to scope search results to a specific agent.
        top_k: Maximum number of results to return (defaults to 5).

    Returns:
        List of dictionaries containing the top_k search results.
        Each item includes the Qdrant point id, score, and payload.
    """
    user_query_clean = str(user_query).strip() if user_query is not None else ""
    agent_id_clean = str(agent_id).strip() if agent_id is not None else ""
    campaign_id_clean = (
        str(campaign_id).strip() if campaign_id is not None else ""
    )

    if not user_query_clean:
        raise ValueError("user_query must not be empty.")
    if not agent_id_clean:
        raise ValueError("agent_id must not be empty.")

    settings = EmbeddingSettings()
    provider = (settings.embedding_provider or "aws").lower()
    model_name = settings.embedding_model_name or "(default)"

    logger.info(
        "📚 Knowledge base lookup starting provider='{}' model='{}' agent_id='{}' campaign_id='{}' top_k={}",
        provider,
        model_name,
        agent_id_clean,
        campaign_id_clean or "",
        top_k,
    )

    backend = get_embedding_backend()

    embed_start = perf_counter()
    query_vector = backend.embed_query(user_query_clean)
    embed_latency = perf_counter() - embed_start

    vector_length = len(query_vector)
    logger.info(
        "🧠 Generated embedding vector length={} latency={:.4f}s backend={}",
        vector_length,
        embed_latency,
        backend.__class__.__name__,
    )
    if vector_length:
        preview = ", ".join(f"{value:.4f}" for value in query_vector[:5])
        suffix = "…" if vector_length > 5 else ""
        logger.debug("🧠 Embedding preview [{}{}]", preview, suffix)

    qdrant_service = _get_qdrant_service()
    logger.debug(
        "🔍 About to call Qdrant search agent_id='{}' campaign_id='{}' query='{}' top_k={}",
        agent_id_clean,
        campaign_id_clean or "",
        user_query_clean[:50] + "…" if len(user_query_clean) > 50 else user_query_clean,
        top_k,
    )
    scored_points = qdrant_service.search(
        query_vector=query_vector,
        agent_id=agent_id_clean,
        limit=top_k,
        campaign_id=campaign_id_clean or None,
    )
    logger.info(
        "🔍 Qdrant search completed agent_id='{}' query='{}' top_k={} results={}",
        agent_id_clean,
        user_query_clean,
        top_k,
        scored_points,
    )

    results: List[Dict[str, Any]] = []
    for point in scored_points:
        payload = point.payload if hasattr(point, "payload") else {}
        results.append(
            {
                "id": getattr(point, "id", None),
                "score": getattr(point, "score", None),
                "payload": payload,
            }
        )

    logger.info(
        "📚 Knowledge base search completed agent_id='{}' query='{}' top_k={} results={}",
        agent_id_clean,
        user_query_clean,
        top_k,
        len(results),
    )
    if results:
        for idx, item in enumerate(results, start=1):
            payload_str = _truncate_payload(item.get("payload", {}))
            logger.debug(
                "📚 Result #{} id='{}' score={} payload={}",
                idx,
                item.get("id"),
                item.get("score"),
                payload_str,
            )
    else:
        logger.warning(
            "📚 No knowledge base results found agent_id='{}' query='{}'",
            agent_id_clean,
            user_query_clean,
        )
    return results


__all__ = ["knowledge_base"]

