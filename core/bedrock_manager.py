import logging
import asyncio
import uuid
import pyaudio
import json
import base64
from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient, InvokeModelWithBidirectionalStreamOperationInput
from aws_sdk_bedrock_runtime.models import InvokeModelWithBidirectionalStreamInputChunk, BidirectionalInputPayloadPart
from aws_sdk_bedrock_runtime.config import Config
from smithy_aws_core.identity.environment import EnvironmentCredentialsResolver
from config import AUDIO_QUEUE_MAXSIZE
from utils.logging_setup import TurnTimer
from utils.helpers import time_it_async
from tools.tool_processor import ToolProcessor
from services.events import Events
from dotenv import load_dotenv

load_dotenv()

# Bedrock Stream Manager
class BedrockStreamManager:

    DEFAULT_SYSTEM_PROMPT = (
        "You are a warm, professional, and helpful male AI assistant. "
        "Give accurate answers that sound natural, direct, and human. "
        "Start by answering the user's question clearly in 1–2 sentences. "
        "Then, expand only enough to make the answer understandable, staying within 3–5 short sentences total. "
        "Avoid sounding like a lecture or essay. "
        "When reading order numbers, please read each digit individually, separated by pauses. "
        "For example, order #1234 should be read as 'order number one-two-three-four'."
    )

    def __init__(self, model_id: str = "amazon.nova-2-sonic-v1:0", region: str = "us-east-1"):
        self._log = logging.getLogger("bedrock_stream.BedrockStreamManager")
        self._log.info("Initialising — model=%s region=%s", model_id, region)

        self.model_id = model_id
        self.region   = region

        # ── asyncio primitives ──
        # Bounded queues prevent unbounded memory growth under backpressure
        self.audio_input_queue  = asyncio.Queue(maxsize=AUDIO_QUEUE_MAXSIZE)
        self.audio_output_queue = asyncio.Queue(maxsize=AUDIO_QUEUE_MAXSIZE)
        self.output_queue = asyncio.Queue()

        # Use an Event for clean active/inactive signalling
        self._active = asyncio.Event()

        self.barge_in        = False
        self.bedrock_client  = None
        self.stream_response = None
        self.response_task   = None

        # barge-in tracking
        self._barge_in_count = 0
        self._max_barge_ins_before_reset = 5  # reset stream after this many
        self.assistant_speaking = False
        self._speaking_cooldown_task: asyncio.Task | None = None
        

        self.display_assistant_text = False
        self.role = None

        # Session identifiers
        self.prompt_name       = str(uuid.uuid4())
        self.content_name      = str(uuid.uuid4())
        self.audio_content_name = str(uuid.uuid4())

        # Tool state
        self.toolUseContent = ""
        self.toolUseId      = ""
        self.toolName       = ""
        self.pending_tool_tasks: dict[str, asyncio.Task] = {}

        # Per-turn latency tracking
        self._turn_number  = 0
        self._turn_timer: TurnTimer | None = None

        self.tool_processor = ToolProcessor()
        self._log.debug("prompt=%s audio_content=%s", self.prompt_name, self.audio_content_name)

    # Properties
    @property
    def is_active(self) -> bool:
        return self._active.is_set()

    # Client
    def _initialize_client(self):
        self._log.info("Creating Bedrock client — region=%s", self.region)
        config = Config(
            endpoint_uri=f"https://bedrock-runtime.{self.region}.amazonaws.com",
            region=self.region,
            aws_credentials_identity_resolver=EnvironmentCredentialsResolver(),
        )
        self.bedrock_client = BedrockRuntimeClient(config=config)

    # ── Stream init ─────────────────────────────────────────────────────────
    async def initialize_stream(self):
        self._log.info("Opening bidirectional stream")
        if not self.bedrock_client:
            self._initialize_client()

        try:
            self.stream_response = await time_it_async(
                "invoke_model_with_bidirectional_stream",
                lambda: self.bedrock_client.invoke_model_with_bidirectional_stream(
                    InvokeModelWithBidirectionalStreamOperationInput(model_id=self.model_id)
                ),
            )
            self._active.set()
            self._log.info("Stream opened")

            init_events = [
                Events.session_start(),
                Events.prompt_start(self.prompt_name),
                Events.content_start_text(self.prompt_name, self.content_name, "SYSTEM"),
                Events.text_input(self.prompt_name, self.content_name, self.DEFAULT_SYSTEM_PROMPT),
                Events.content_end(self.prompt_name, self.content_name),
            ]
            for ev in init_events:
                await self._send(ev)

            self.response_task = asyncio.create_task(self._process_responses())
            asyncio.create_task(self._process_audio_input())
            await asyncio.sleep(0.1)
            self._log.info("Stream ready")
            return self

        except Exception as exc:
            self._active.clear()
            self._log.exception("Failed to open stream: %s", exc)
            raise

    # Low-level send
    async def _send(self, event_json: str):
        if not self.stream_response or not self.is_active:
            self._log.warning("_send called on inactive stream — skipping")
            return
        chunk = InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(bytes_=event_json.encode("utf-8"))
        )
        try:
            await self.stream_response.input_stream.send(chunk)
        except Exception as exc:
            self._log.exception("Error sending event: %s", exc)

    # Public send helpers
    async def send_audio_content_start_event(self):
        await self._send(Events.content_start_audio(self.prompt_name, self.audio_content_name))

    async def send_audio_content_end_event(self):
        if self.is_active:
            await self._send(Events.content_end(self.prompt_name, self.audio_content_name))

    async def send_prompt_end_event(self):
        if self.is_active:
            await self._send(Events.prompt_end(self.prompt_name))

    async def send_session_end_event(self):
        if self.is_active:
            await self._send(Events.session_end())
            self._active.clear()

    # Audio input
    def add_audio_chunk(self, audio_bytes: bytes):
        """drops oldest chunk if queue is full (backpressure)."""
        try:
            self.audio_input_queue.put_nowait(audio_bytes)
        except asyncio.QueueFull:
            # Drop the oldest chunk to make room
            try:
                self.audio_input_queue.get_nowait()
                self.audio_input_queue.put_nowait(audio_bytes)
                self._log.debug("Audio input queue full — dropped oldest chunk")
            except asyncio.QueueEmpty:
                pass

    async def _process_audio_input(self):
        self._log.debug("Audio input processor started")
        chunks_sent = 0
        while self.is_active:
            try:
                audio_bytes = await asyncio.wait_for(
                    self.audio_input_queue.get(), timeout=0.1
                )
                b64 = base64.b64encode(audio_bytes).decode("utf-8")
                await self._send(
                    Events.audio_input(self.prompt_name, self.audio_content_name, b64)
                )
                chunks_sent += 1
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._log.exception("Audio input processor error: %s", exc)
        self._log.debug("Audio input processor stopped — chunks sent: %d", chunks_sent)

    # Tool handling
    def handle_tool_request(self, tool_name: str, tool_content, tool_use_id: str):
        content_name = str(uuid.uuid4())
        self._log.info("Scheduling tool [%s] id=%s content=%s",
                       tool_name, tool_use_id, content_name)
        task = asyncio.create_task(
            self._execute_tool_and_send_result(
                tool_name, tool_content, tool_use_id, content_name
            )
        )
        self.pending_tool_tasks[content_name] = task
        task.add_done_callback(
            lambda t: self._on_tool_done(t, content_name)
        )

    def _on_tool_done(self, task: asyncio.Task, content_name: str):
        self.pending_tool_tasks.pop(content_name, None)
        if not task.cancelled() and (exc := task.exception()):
            self._log.error("Tool task [%s] failed: %s", content_name, exc)

    async def _execute_tool_and_send_result(
        self, tool_name: str, tool_content, tool_use_id: str, content_name: str
    ):
        try:
            result = await self.tool_processor.process_tool_async(tool_name, tool_content)
        except Exception as exc:
            self._log.exception("Tool [%s] execution error: %s", tool_name, exc)
            result = {"error": f"Tool execution failed: {exc}"}

        # Send result regardless of success/failure
        await self._send(Events.content_start_tool(self.prompt_name, content_name, tool_use_id))
        await self._send(Events.tool_result(self.prompt_name, content_name, result))
        await self._send(Events.content_end(self.prompt_name, content_name))
        self._log.info("Tool [%s] result sent to Bedrock", tool_name)

    # Response processor
    async def _process_responses(self):
        self._log.info("Response processor started")
        events_received = 0
        try:
            while self.is_active:
                try:
                    output = await self.stream_response.await_output()
                    result = await output[1].receive()

                    if not (result.value and result.value.bytes_):
                        continue

                    response_data = result.value.bytes_.decode("utf-8")
                    json_data = json.loads(response_data)
                    events_received += 1

                    if "event" in json_data:
                        await self._dispatch_event(json_data["event"])

                    await self.output_queue.put(json_data)

                except StopAsyncIteration:
                    self._log.info("Stream exhausted")
                    break
                except json.JSONDecodeError as exc:
                    self._log.warning("JSON decode error: %s", exc)
                except Exception as exc:
                    if "ValidationException" in str(exc):
                        self._log.error("Bedrock ValidationException: %s", exc)
                    else:
                        self._log.exception("Response processor error: %s", exc)
                    break

        finally:
            self._active.clear()
            self.assistant_speaking = False
            self._log.info("Response processor stopped — events processed: %d", events_received)

    async def _dispatch_event(self, event: dict):
        """Route a single Bedrock event to the appropriate handler."""
        if "completionStart" in event:
            self._log.info("completionStart: %s", event)

        elif "contentStart" in event:
            cs = event["contentStart"]
            self.role = cs.get("role")
            if "additionalModelFields" in cs:
                try:
                    extra = json.loads(cs["additionalModelFields"])
                    self.display_assistant_text = extra.get("generationStage") == "SPECULATIVE"
                except json.JSONDecodeError:
                    pass
            self._log.info("contentStart — role=%s", self.role)

        elif "textOutput" in event:
            text = event["textOutput"]["content"]
            if '{ "interrupted" : true }' in text:
                self._log.info("Barge-in detected")
                self.barge_in = True
                self._barge_in_count += 1
                if self._barge_in_count >= self._max_barge_ins_before_reset:
                    self._log.warning("Too many barge-ins (%d) — flagging stream for reset", 
                                    self._barge_in_count)
                    self._barge_in_count = 0
                    self._active.clear()  # triggers reconnect via _watch_active


            if self.role == "ASSISTANT":
                # T1 — first text token from the model this turn
                if self._turn_timer:
                    self._turn_timer.mark_first_text()
                if self.display_assistant_text:
                    self._log.info("Assistant: %s", text)
                    print(f"Assistant: {text}")
            elif self.role == "USER":
                self._log.info("User: %s", text)
                print(f"User: {text}")

        elif "audioOutput" in event:
            audio_bytes = base64.b64decode(event["audioOutput"]["content"])
            self.assistant_speaking = True
            # T2 — first audio chunk received from Bedrock this turn
            if self._turn_timer:
                self._turn_timer.mark_first_audio()
            try:
                self.audio_output_queue.put_nowait(audio_bytes)
            except asyncio.QueueFull:
                self._log.warning("Audio output queue full — dropping chunk")

        elif "toolUse" in event:
            self.toolUseContent = event["toolUse"]
            self.toolName       = event["toolUse"]["toolName"]
            self.toolUseId      = event["toolUse"]["toolUseId"]
            self._log.info("toolUse — name=%s id=%s", self.toolName, self.toolUseId)

        elif "contentEnd" in event:
            ce = event["contentEnd"]
            if ce.get("type") == "TOOL":
                self.handle_tool_request(self.toolName, self.toolUseContent, self.toolUseId)
            elif self.role == "USER":
                # T0 — user finished speaking; start a fresh timer for this turn
                self._turn_number += 1
                self._turn_timer = TurnTimer(self._turn_number)
                self._turn_timer.mark_user_end()
                self._log.debug("Turn %d timer started", self._turn_number)

            elif self.role == "ASSISTANT":
                if self._speaking_cooldown_task and not self._speaking_cooldown_task.done():
                    self._speaking_cooldown_task.cancel()
                self._speaking_cooldown_task = asyncio.create_task(self._clear_speaking_flag())

                

        elif "completionEnd" in event:
            self._log.info("completionEnd")

        elif "usageEvent" in event:
            self._log.info("usageEvent: %s", event)

        else:
            self._log.debug("Unknown event type: %s", list(event.keys()))

    
    async def _clear_speaking_flag(self):
        await asyncio.sleep(0.3)
        self.assistant_speaking = False
        self._log.debug("assistant_speaking cleared after cooldown")

    # Close 
    async def close(self):
        if not self.is_active:
            self._log.info("close() called on inactive stream")
            return

        self._log.info("Closing — cancelling %d pending tool task(s)",
                       len(self.pending_tool_tasks))
        for task in list(self.pending_tool_tasks.values()):
            task.cancel()

        if self.response_task and not self.response_task.done():
            self.response_task.cancel()

        await self.send_audio_content_end_event()
        await self.send_prompt_end_event()
        await self.send_session_end_event()

        if self.stream_response:
            await self.stream_response.input_stream.close()

        self._log.info("BedrockStreamManager closed")