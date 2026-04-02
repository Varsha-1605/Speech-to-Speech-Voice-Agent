import logging
import time

# Timing helpers
def time_it(label: str, fn):
    _log = logging.getLogger("bedrock_stream.timing")
    _log.debug("Starting timed block: %s", label)
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    _log.info("Timed block [%s] completed in %.4f s", label, elapsed)
    return result

async def time_it_async(label: str, fn):
    _log = logging.getLogger("bedrock_stream.timing")
    _log.debug("Starting async timed block: %s", label)
    t0 = time.perf_counter()
    result = await fn()
    elapsed = time.perf_counter() - t0
    _log.info("Async timed block [%s] completed in %.4f s", label, elapsed)
    return result
