import asyncio
import logging
import pyaudio
from config import INPUT_SAMPLE_RATE, OUTPUT_SAMPLE_RATE, CHANNELS, FORMAT, CHUNK_SIZE
from core.stream_pool import StreamPool
from utils.helpers import time_it, time_it_async


# Audio Streamer
class AudioStreamer:

    def __init__(self, stream_pool: StreamPool, loop: asyncio.AbstractEventLoop = None):
        self._log = logging.getLogger("bedrock_stream.AudioStreamer")
        self.stream_pool = stream_pool
        self.loop = loop or asyncio.get_running_loop()
        self.is_streaming = False
        self._stop_event = asyncio.Event()

        self._log.info("Initialising PyAudio")
        self.p = time_it("PyAudio.init", pyaudio.PyAudio)

        self._log.info("Opening input stream — rate=%d", INPUT_SAMPLE_RATE)
        self.input_stream = time_it(
            "PyAudio.open_input",
            lambda: self.p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=INPUT_SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE,
                stream_callback=self._input_callback,
            ),
        )

        self._log.info("Opening output stream — rate=%d", OUTPUT_SAMPLE_RATE)
        self.output_stream = time_it(
            "PyAudio.open_output",
            lambda: self.p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=OUTPUT_SAMPLE_RATE,
                output=True,
                frames_per_buffer=CHUNK_SIZE,
            ),
        )
        self._log.info("AudioStreamer ready")

    # PyAudio callback
    def _input_callback(self, in_data, frame_count, time_info, status):
        if status:
            self._log.warning("PyAudio input status: %s", status)
        if self.is_streaming and in_data:
            asyncio.run_coroutine_threadsafe(
                self._forward_audio(in_data), self.loop
            )
        return (None, pyaudio.paContinue)

    # async def _forward_audio(self, audio_data: bytes):
    #     self.stream_pool.add_audio_chunk(audio_data)

    async def _forward_audio(self, audio_data: bytes):
        if not self.stream_pool.assistant_speaking:
            self.stream_pool.add_audio_chunk(audio_data)

    async def _on_reconnect(self):
        """Called by StreamPool after a seamless reconnect — re-sends audio content start."""
        self._log.info("Reconnect callback: re-sending audio content start on new stream")
        await self.stream_pool.send_audio_content_start_event()

    # Streaming lifecycle
    async def start_streaming(self):
        if self.is_streaming:
            return

        self._log.info("Starting streaming session")
        print("Streaming started. Speak into your microphone…")
        print("Press Enter to stop.")

        # Register reconnect callback on pool
        self.stream_pool._on_reconnect = self._on_reconnect

        await time_it_async(
            "send_audio_content_start",
            lambda: self.stream_pool.send_audio_content_start_event(),
        )

        self.is_streaming = True
        self._stop_event.clear()

        if not self.input_stream.is_active():
            self.input_stream.start_stream()

        output_task = asyncio.create_task(self._play_output_audio())

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, input)

        self._log.info("Enter pressed — stopping")
        self._stop_event.set()
        output_task.cancel()
        await asyncio.gather(output_task, return_exceptions=True)
        await self.stop_streaming()

    async def _play_output_audio(self):
        self._log.info("Output playback started")
        chunks_played = 0
        loop = asyncio.get_running_loop()
        while self.is_streaming:
            try:
                if self.stream_pool.barge_in:
                    q = self.stream_pool.audio_output_queue
                    qsize = q.qsize()
                    self._log.info("Barge-in: dropping %d chunk(s)", qsize)
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    self.stream_pool.barge_in = False
                    await asyncio.sleep(0.05)
                    continue

                audio_data = await asyncio.wait_for(
                    self.stream_pool.audio_output_queue.get(), timeout=0.1
                )
                await loop.run_in_executor(None, self.output_stream.write, audio_data)
                chunks_played += 1

            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self.is_streaming:
                    self._log.exception("Playback error: %s", exc)
                await asyncio.sleep(0.05)

        self._log.info("Output playback stopped — chunks played: %d", chunks_played)

    async def stop_streaming(self):
        if not self.is_streaming:
            return

        self._log.info("Stopping AudioStreamer")
        self.is_streaming = False

        if self.input_stream:
            if self.input_stream.is_active():
                self.input_stream.stop_stream()
            self.input_stream.close()

        if self.output_stream:
            if self.output_stream.is_active():
                self.output_stream.stop_stream()
            self.output_stream.close()

        if self.p:
            self.p.terminate()

        await self.stream_pool.close()
        self._log.info("AudioStreamer stopped")

