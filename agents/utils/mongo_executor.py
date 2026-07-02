"""
Dedicated thread pool executor for MongoDB operations.

This prevents thread pool exhaustion under high concurrency by using a dedicated
pool with more threads than the default asyncio executor.
"""

import asyncio
import concurrent.futures
import logging
import os
from typing import Callable, Any, Coroutine

logger = logging.getLogger(__name__)

# Create a dedicated thread pool executor for MongoDB operations.
# Default asyncio executor has ~32 threads, which can be exhausted with many calls.
# Default 64 per process: enough for typical call concurrency without 200×N-replica
# thread/RAM overhead (override with MONGO_THREAD_POOL_SIZE, e.g. 200, if needed).
_MONGO_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None


def _mongo_pool_max_workers() -> int:
    raw = os.getenv("MONGO_THREAD_POOL_SIZE", "64").strip()
    try:
        n = int(raw)
    except ValueError:
        logger.warning("Invalid MONGO_THREAD_POOL_SIZE=%r; using 64", raw)
        return 64
    return max(1, min(n, 512))


def get_mongo_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Get or create the MongoDB thread pool executor."""
    global _MONGO_EXECUTOR
    if _MONGO_EXECUTOR is None:
        max_workers = _mongo_pool_max_workers()
        _MONGO_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="mongo"
        )
    return _MONGO_EXECUTOR

async def mongo_to_thread(func: Callable, *args, timeout: float = None, **kwargs) -> Any:
    """
    Run a MongoDB operation in the dedicated thread pool.
    
    This is a drop-in replacement for asyncio.to_thread() that uses a dedicated
    thread pool with more workers to prevent exhaustion under high concurrency.
    
    Args:
        func: The function to run in a thread
        *args: Positional arguments for func
        timeout: Optional timeout in seconds
        **kwargs: Keyword arguments for func
        
    Returns:
        The result of func(*args, **kwargs)
    """
    executor = get_mongo_executor()
    loop = asyncio.get_event_loop()
    
    if timeout is not None:
        return await asyncio.wait_for(
            loop.run_in_executor(executor, lambda: func(*args, **kwargs)),
            timeout=timeout
        )
    else:
        return await loop.run_in_executor(executor, lambda: func(*args, **kwargs))

def shutdown_mongo_executor():
    """Shutdown the MongoDB executor (call on application shutdown)."""
    global _MONGO_EXECUTOR
    if _MONGO_EXECUTOR is not None:
        _MONGO_EXECUTOR.shutdown(wait=True)
        _MONGO_EXECUTOR = None
