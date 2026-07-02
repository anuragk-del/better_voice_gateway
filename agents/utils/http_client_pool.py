"""
Shared HTTP client pool manager for efficient connection reuse across concurrent calls.

This module provides shared aiohttp and httpx client pools to avoid creating
new connections for each call, which significantly improves performance under
high concurrency.
"""
import os
import asyncio
from typing import Optional
from loguru import logger
import aiohttp
import httpx


class HTTPClientPool:
    """Manages shared HTTP client sessions for efficient connection reuse."""
    
    _instance: Optional['HTTPClientPool'] = None
    _lock = asyncio.Lock()
    
    def __init__(self):
        """Initialize the HTTP client pool."""
        self._aiohttp_session: Optional[aiohttp.ClientSession] = None
        self._httpx_client: Optional[httpx.AsyncClient] = None
        self._initialized = False
        
    @classmethod
    async def get_instance(cls) -> 'HTTPClientPool':
        """Get or create the singleton instance."""
        if cls._instance is None:
            async with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
                    await cls._instance._initialize()
        return cls._instance
    
    async def _initialize(self):
        """Initialize shared HTTP clients with optimized connection pools."""
        if self._initialized:
            return
            
        # Get connection pool limits from environment or use defaults
        max_connections = int(os.getenv("HTTP_MAX_CONNECTIONS", "100"))
        max_keepalive = int(os.getenv("HTTP_MAX_KEEPALIVE", "50"))
        timeout = float(os.getenv("HTTP_TIMEOUT", "300.0"))
        
        logger.info(
            f"🌐 Initializing shared HTTP client pools: "
            f"max_connections={max_connections}, max_keepalive={max_keepalive}, timeout={timeout}s"
        )
        
        # Create aiohttp session with connection pooling
        connector = aiohttp.TCPConnector(
            limit=max_connections,
            limit_per_host=max_keepalive,
            ttl_dns_cache=300,
            use_dns_cache=True,
            keepalive_timeout=30,
            enable_cleanup_closed=True
        )
        
        timeout_config = aiohttp.ClientTimeout(
            total=timeout,
            connect=30.0,
            sock_read=timeout
        )
        
        self._aiohttp_session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout_config,
            headers={"User-Agent": "UnleashX-Agent/1.0"}
        )
        
        # Create httpx client with connection pooling
        limits = httpx.Limits(
            max_keepalive_connections=max_keepalive,
            max_connections=max_connections,
            keepalive_expiry=30.0
        )
        
        self._httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=30.0),
            limits=limits,
            headers={"User-Agent": "UnleashX-Agent/1.0"}
        )
        
        self._initialized = True
        logger.info("✅ Shared HTTP client pools initialized")
    
    def get_aiohttp_session(self) -> aiohttp.ClientSession:
        """Get the shared aiohttp session."""
        if not self._initialized or self._aiohttp_session is None:
            raise RuntimeError("HTTPClientPool not initialized. Call get_instance() first.")
        return self._aiohttp_session
    
    def get_httpx_client(self) -> httpx.AsyncClient:
        """Get the shared httpx client."""
        if not self._initialized or self._httpx_client is None:
            raise RuntimeError("HTTPClientPool not initialized. Call get_instance() first.")
        return self._httpx_client
    
    async def close(self):
        """Close all HTTP clients and cleanup."""
        if self._aiohttp_session:
            await self._aiohttp_session.close()
            self._aiohttp_session = None
        
        if self._httpx_client:
            await self._httpx_client.aclose()
            self._httpx_client = None
        
        self._initialized = False
        logger.info("🔒 Shared HTTP client pools closed")
    
    async def __aenter__(self):
        """Async context manager entry."""
        return await self.get_instance()
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        # Don't close on exit - keep pool alive for reuse
        pass


# Global initialization function
async def initialize_http_pools():
    """Initialize HTTP client pools at application startup."""
    await HTTPClientPool.get_instance()
    logger.info("✅ HTTP client pools ready for use")


# Global cleanup function
async def cleanup_http_pools():
    """Cleanup HTTP client pools at application shutdown."""
    if HTTPClientPool._instance:
        await HTTPClientPool._instance.close()
        HTTPClientPool._instance = None

