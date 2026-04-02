# Logging
import logging
import logging.handlers
import time
from config import LOG_FILE


def setup_logging(debug: bool = False) -> logging.Logger:
    log_level = logging.DEBUG if debug else logging.INFO
    logger = logging.getLogger("bedrock_stream")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)-8s] %(name)s | %(funcName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.info("Logging initialised — console level=%s, file=%s",
                logging.getLevelName(log_level), LOG_FILE)
    return logger


log = logging.getLogger("bedrock_stream")


# Per-turn latency tracker
class TurnTimer:
    """
    Tracks four timestamps for every user→assistant turn:

      T0  — user contentEnd received  (user stopped speaking)
      T1  — first assistant textOutput (model thinking done / first token)
      T2  — first audioOutput chunk received (audio synthesis started)
      T3  — first audio chunk played  (logged externally by AudioStreamer)

    Derived metrics logged automatically when each milestone is hit:
      thinking_ms  = T1 − T0   (ASR + model first-token latency)
      synthesis_ms = T2 − T1   (audio synthesis start latency)
      TTFA_ms      = T2 − T0   (total time-to-first-audio from speech end)
    """

    def __init__(self, turn_number: int):
        self.turn   = turn_number
        self.t0: float | None = None   # user speech ended
        self.t1: float | None = None   # first text token
        self.t2: float | None = None   # first audio chunk
        self._log = logging.getLogger("bedrock_stream.latency")

    def mark_user_end(self):
        self.t0 = time.perf_counter()
        self._log.debug("[turn %d] T0 — user contentEnd", self.turn)

    def mark_first_text(self):
        if self.t0 is None or self.t1 is not None:
            return
        self.t1 = time.perf_counter()
        thinking_ms = (self.t1 - self.t0) * 1000
        self._log.info("[turn %d] T1 — first text token | thinking=%.0f ms", self.turn, thinking_ms)

    def mark_first_audio(self) -> float | None:
        """Returns TTFA in seconds, or None if T0 was never set."""
        if self.t0 is None or self.t2 is not None:
            return None
        self.t2 = time.perf_counter()
        ttfa_ms = (self.t2 - self.t0) * 1000
        synthesis_ms = (self.t2 - self.t1) * 1000 if self.t1 else None

        if synthesis_ms is not None:
            self._log.info(
                "[turn %d] T2 — first audio | thinking=%.0f ms  synthesis=%.0f ms  TTFA=%.0f ms",
                self.turn,
                (self.t1 - self.t0) * 1000,
                synthesis_ms,
                ttfa_ms,
            )
        else:
            self._log.info(
                "[turn %d] T2 — first audio | TTFA=%.0f ms  (no T1 recorded)",
                self.turn, ttfa_ms,
            )
        return self.t2 - self.t0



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
