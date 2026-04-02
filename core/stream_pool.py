import logging
import asyncio
import time 
import uuid

from config import KEEPALIVE_INTERVAL_S, RECONNECT_BASE_DELAY, RECONNECT_MAX_TRIES
from core.bedrock_manager import BedrockStreamManager
from services.events import Events
import random

# Stream Pool
class StreamPool:
    """
    Maintains one active BedrockStreamManager and one warm spare.

    Lifecycle
    ─────────
    • On start: opens active stream, then immediately begins warming a spare
      in the background so the next reconnect costs ~0 ms.
    • Keep-alive: sends a silent TEXT ping every KEEPALIVE_INTERVAL_S seconds
      on the active stream to prevent AWS idle-timeout.
    • On disconnect: promotes the warm spare to active (instant), notifies
      AudioStreamer via `_on_reconnect` callback, and starts warming a new spare.
    • Retry logic: exponential backoff (1 s, 2 s, 4 s … capped at 30 s) up to
      RECONNECT_MAX_TRIES before raising a fatal error.
    • All reconnects are transparent to the caller — `add_audio_chunk` and
      `audio_output_queue` always point to the current active manager.
    """

    def __init__(
        self,
        model_id: str = "amazon.nova-2-sonic-v1:0",
        region: str = "us-east-1",
        on_reconnect=None,          # async callable() — notified after each reconnect
    ):
        self._log        = logging.getLogger("bedrock_stream.StreamPool")
        self.model_id    = model_id
        self.region      = region
        self._on_reconnect = on_reconnect   # callback so AudioStreamer can re-send audio start

        self.active: BedrockStreamManager | None = None
        self._spare: BedrockStreamManager | None = None
        self._spare_task: asyncio.Task | None    = None
        self._keepalive_task: asyncio.Task | None = None
        self._reconnect_task: asyncio.Task | None = None
        self._closed = False

        self._reconnect_attempts = 0
        self._log.info("StreamPool created — model=%s region=%s", model_id, region)

    # Convenience proxy properties
    @property
    def audio_output_queue(self) -> asyncio.Queue:
        return self.active.audio_output_queue

    @property
    def barge_in(self) -> bool:
        return self.active.barge_in if self.active else False

    @barge_in.setter
    def barge_in(self, value: bool):
        if self.active:
            self.active.barge_in = value

    @property
    def assistant_speaking(self) -> bool:
        return self.active.assistant_speaking if self.active else False

    def add_audio_chunk(self, audio_bytes: bytes):
        if self.active:
            self.active.add_audio_chunk(audio_bytes)

    # Internal: build a fresh manager
    def _make_manager(self) -> BedrockStreamManager:
        return BedrockStreamManager(model_id=self.model_id, region=self.region)

    # Internal: open + init a manager, return it
    async def _open_manager(self) -> BedrockStreamManager:
        mgr = self._make_manager()
        await mgr.initialize_stream()
        return mgr

    # Start
    async def start(self) -> "StreamPool":
        self._log.info("StreamPool starting — opening active stream")
        t0 = time.perf_counter()
        self.active = await self._open_manager()
        self._log.info("Active stream ready in %.0f ms",
                       (time.perf_counter() - t0) * 1000)

        # Start watching the active stream for unexpected drops
        self._reconnect_task = asyncio.create_task(self._watch_active())
        # Warm a spare in the background immediately
        self._spare_task = asyncio.create_task(self._warm_spare())
        # Start keep-alive loop
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())
        return self

    # Keep-alive
    # async def _keepalive_loop(self):
    #     """Send a silent system ping every KEEPALIVE_INTERVAL_S to prevent idle close."""
    #     self._log.debug("Keep-alive loop started — interval=%.0f s", KEEPALIVE_INTERVAL_S)
    #     while not self._closed:
    #         try:
    #             await asyncio.sleep(KEEPALIVE_INTERVAL_S)
    #             if self._closed:
    #                 break
    #             if self.active and self.active.is_active:
    #                 # Send an empty text event as a no-op heartbeat
    #                 ping_content = str(uuid.uuid4())
    #                 await self.active._send(
    #                     # Events.content_start_text(
    #                     #     self.active.prompt_name, ping_content, "SYSTEM"
    #                     # )
    #                     Events.content_start_text(
    #                         self.active.prompt_name, ping_content, "USER"
    #                     )
    #                 )
    #                 await self.active._send(
    #                     Events.text_input(
    #                         self.active.prompt_name, ping_content, " "
    #                     )
    #                 )
    #                 await self.active._send(
    #                     Events.content_end(self.active.prompt_name, ping_content)
    #                 )
    #                 self._log.debug("Keep-alive ping sent")
    #         except asyncio.CancelledError:
    #             break
    #         except Exception as exc:
    #             self._log.warning("Keep-alive ping failed: %s", exc)
    #     self._log.debug("Keep-alive loop stopped")

    async def _keepalive_loop(self):
        # First ping after a short delay, then every KEEPALIVE_INTERVAL_S
        first_ping = True
        while not self._closed:
            try:
                await asyncio.sleep(5.0 if first_ping else KEEPALIVE_INTERVAL_S)
                first_ping = False
                if self._closed:
                    break
                for mgr in [self.active, self._spare]:
                    if mgr and mgr.is_active:
                        ping_content = str(uuid.uuid4())
                        await mgr._send(
                            Events.content_start_text(mgr.prompt_name, ping_content, "USER")
                        )
                        await mgr._send(
                            Events.text_input(mgr.prompt_name, ping_content, " ")
                        )
                        await mgr._send(
                            Events.content_end(mgr.prompt_name, ping_content)
                        )
                        self._log.debug("Keep-alive ping sent to %s",
                                    "active" if mgr is self.active else "spare")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._log.warning("Keep-alive ping failed: %s", exc)
        self._log.debug("Keep-alive loop stopped")


    # Spare warming
    async def _warm_spare(self):
        """Open a spare stream in the background so the next reconnect is instant."""
        if self._closed:
            return
        self._log.info("Warming spare stream in background…")
        t0 = time.perf_counter()
        try:
            self._spare = await self._open_manager()
            self._log.info("Spare stream ready in %.0f ms",
                           (time.perf_counter() - t0) * 1000)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._log.warning("Failed to warm spare stream: %s — will retry on next reconnect", exc)
            self._spare = None


    # Watch active stream
    async def _watch_active(self):
        """Poll the active stream; trigger reconnect if it goes inactive unexpectedly."""
        while not self._closed:
            await asyncio.sleep(1.0)
            if self._closed:
                break
            if self.active and not self.active.is_active:
                self._log.warning("Active stream went inactive — triggering reconnect")
                await self._do_reconnect()

    # Reconnect
    async def _do_reconnect(self):
        """
        Promote spare → active (instant if warm), then warm a new spare.
        Retries with exponential backoff if the spare isn't ready yet.
        """
        if self._closed:
            return

        self._reconnect_attempts += 1
        attempt = self._reconnect_attempts
        self._log.info("Reconnect attempt %d / %d", attempt, RECONNECT_MAX_TRIES)

        if attempt > RECONNECT_MAX_TRIES:
            self._log.error("Exceeded max reconnect attempts (%d) — giving up", RECONNECT_MAX_TRIES)
            raise RuntimeError(f"StreamPool: exceeded {RECONNECT_MAX_TRIES} reconnect attempts")

        # Cancel old spare-warming task if still running
        if self._spare_task and not self._spare_task.done():
            self._spare_task.cancel()
            await asyncio.gather(self._spare_task, return_exceptions=True)

        t0 = time.perf_counter()

        if self._spare and self._spare.is_active:
            # ── Fast path: spare is already warm ──
            self._log.info("Promoting warm spare to active (instant reconnect)")
            old_active = self.active
            self.active = self._spare
            self._spare = None
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self._log.info("Reconnect complete in %.0f ms (spare promoted)", elapsed_ms)
            # Close the old active quietly in the background
            asyncio.create_task(self._close_quietly(old_active))
        else:
            # ── Slow path: no warm spare, open a new one with backoff ──
            delay = min(RECONNECT_BASE_DELAY * (2 ** (attempt - 1)), 30.0)
            self._log.warning("No warm spare available — waiting %.1f s before reconnect", delay)
            await asyncio.sleep(delay)
            try:
                self.active = await self._open_manager()
                elapsed_ms = (time.perf_counter() - t0) * 1000
                self._log.info("Reconnect complete in %.0f ms (fresh open)", elapsed_ms)
                self._reconnect_attempts = 0  # reset on success
            except Exception as exc:
                self._log.exception("Reconnect failed: %s", exc)
                await self._do_reconnect()   # recurse → next attempt
                return

        # Notify AudioStreamer to re-send audio content start on new stream
        if self._on_reconnect:
            try:
                await self._on_reconnect()
            except Exception as exc:
                self._log.warning("on_reconnect callback error: %s", exc)

        # Start warming the next spare
        self._spare_task = asyncio.create_task(self._warm_spare())
        # Restart keepalive on new active
        if self._keepalive_task and not self._keepalive_task.done():
            self._keepalive_task.cancel()
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())

    @staticmethod
    async def _close_quietly(mgr: BedrockStreamManager | None):
        if mgr is None:
            return
        try:
            await mgr.close()
        except Exception:
            pass

    # ── Send audio content start on the current active stream ────────────────
    async def send_audio_content_start_event(self):
        if self.active:
            await self.active.send_audio_content_start_event()

    # ── Close everything ─────────────────────────────────────────────────────
    async def close(self):
        self._log.info("StreamPool closing")
        self._closed = True

        for task in [self._keepalive_task, self._spare_task, self._reconnect_task]:
            if task and not task.done():
                task.cancel()

        await asyncio.gather(
            self._close_quietly(self.active),
            self._close_quietly(self._spare),
            return_exceptions=True,
        )
        self.active = None
        self._spare = None
        self._log.info("StreamPool closed")

