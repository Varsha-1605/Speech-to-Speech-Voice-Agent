import asyncio
import hashlib
import json
import logging
import random
import uuid
import datetime

import pytz

from config import TOOL_TIMEOUT_SECS
from services.events import Events


class ToolHandler:
    """
    Owns the full lifecycle of every tool call:

      1. schedule()   — called by BedrockStreamManager when AWS requests a tool.
                        Creates a background task so the stream is never blocked.

      2. _run()       — executes the actual tool logic (date/time, order tracking, etc.)
                        with a hard timeout to prevent hung tools from stalling the session.

      3. _send_result() — sends the tool result back to AWS in the required 3-event sequence:
                          contentStart → toolResult → contentEnd.

    """

    def __init__(self, send_fn, prompt_name_fn):
        """
        send_fn        : async callable(event_str) — used to send events to AWS Bedrock.
        prompt_name_fn : callable() -> str         — returns the current prompt name,
                         fetched lazily so reconnects are handled transparently.
        """
        self._log = logging.getLogger("bedrock_stream.ToolHandler")
        self._send = send_fn
        self._get_prompt = prompt_name_fn
        self._pending: dict[str, asyncio.Task] = {}   # content_name -> Task
        self._log.info("ToolHandler initialised")

    # Public API

    def schedule(self, tool_name: str, tool_content, tool_use_id: str) -> None:
        """
        Schedule a tool call as a non-blocking background task.
        Returns immediately — the stream keeps receiving audio while the tool runs.
        """
        content_name = str(uuid.uuid4())
        self._log.info("Scheduling tool [%s] id=%s content=%s",
                       tool_name, tool_use_id, content_name)

        task = asyncio.create_task(
            self._execute_and_send(tool_name, tool_content, tool_use_id, content_name)
        )
        self._pending[content_name] = task
        task.add_done_callback(lambda t: self._on_done(t, content_name))

    # Internal: task lifecycle

    def _on_done(self, task: asyncio.Task, content_name: str) -> None:
        """Clean up finished task; log any unexpected failure."""
        self._pending.pop(content_name, None)
        if not task.cancelled() and (exc := task.exception()):
            self._log.error("Tool task [%s] failed: %s", content_name, exc)

    async def _execute_and_send(
        self,
        tool_name:    str,
        tool_content,
        tool_use_id:  str,
        content_name: str,
    ) -> None:
        """Run the tool, then send its result to AWS regardless of success or failure."""
        result = await self._run_with_timeout(tool_name, tool_content)
        await self._send_result(tool_use_id, content_name, result)
        self._log.info("Tool [%s] result sent to Bedrock", tool_name)

    # Internal: timeout wrapper

    async def _run_with_timeout(self, tool_name: str, tool_content) -> dict:
        """
        Run the tool with a hard TOOL_TIMEOUT_SECS deadline.
        Returns an error dict instead of raising so the session stays alive.
        """
        self._log.info("Running tool: %s", tool_name)
        try:
            result = await asyncio.wait_for(
                self._run(tool_name, tool_content),
                timeout=TOOL_TIMEOUT_SECS,
            )
            self._log.debug("Tool [%s] result: %s", tool_name, result)
            return result
        except asyncio.TimeoutError:
            self._log.error("Tool [%s] timed out after %.1f s", tool_name, TOOL_TIMEOUT_SECS)
            return {"error": f"Tool {tool_name} timed out"}
        except Exception as exc:
            self._log.exception("Tool [%s] execution error: %s", tool_name, exc)
            return {"error": f"Tool execution failed: {exc}"}

    # Internal: tool implementations

    async def _run(self, tool_name: str, tool_content) -> dict:
        """
        Dispatch to the correct tool implementation.
        """
        tool = tool_name.lower()

        if tool == "getdateandtimetool":
            return self._get_date_and_time()

        elif tool == "trackordertool":
            return await self._track_order(tool_content)

        else:
            self._log.warning("Unsupported tool: %s", tool_name)
            return {"error": f"Unsupported tool: {tool_name}"}

    def _get_date_and_time(self) -> dict:
        """Return the current date and time in PST."""
        pst = pytz.timezone("America/Los_Angeles")
        now = datetime.datetime.now(pst)
        return {
            "formattedTime": now.strftime("%I:%M %p"),
            "date":          now.strftime("%Y-%m-%d"),
            "year":          now.year,
            "month":         now.month,
            "day":           now.day,
            "dayOfWeek":     now.strftime("%A").upper(),
            "timezone":      "PST",
        }

    async def _track_order(self, tool_content) -> dict:
        """Simulate an async order-tracking lookup."""
        await asyncio.sleep(2)   # simulate network latency

        # Parse input
        content      = tool_content.get("content", {})
        content_data = json.loads(content) if isinstance(content, str) else content
        order_id     = str(content_data.get("orderId", ""))
        want_notify  = content_data.get("requestNotifications", False)

        if not order_id:
            return {
                "error": "Invalid order ID format",
                "orderStatus": "",
                "estimatedDelivery": "",
                "lastUpdate": "",
            }

        # Deterministic fake status — same order ID always returns same status
        seed = int(hashlib.md5(order_id.encode(), usedforsecurity=False).hexdigest(), 16) % 10_000
        random.seed(seed)

        statuses = [
            "Order received", "Processing", "Preparing for shipment",
            "Shipped", "In transit", "Out for delivery", "Delivered", "Delayed",
        ]
        weights = [10, 15, 15, 20, 20, 10, 5, 3]
        status  = random.choices(statuses, weights=weights, k=1)[0]

        # Delivery date
        today = datetime.datetime.now()
        if status == "Delivered":
            delivery_date = (today - datetime.timedelta(days=random.randint(0, 3))).strftime("%Y-%m-%d")
        elif status == "Out for delivery":
            delivery_date = today.strftime("%Y-%m-%d")
        else:
            delivery_date = (today + datetime.timedelta(days=random.randint(1, 10))).strftime("%Y-%m-%d")

        # Build result
        result: dict = {"orderStatus": status, "orderNumber": order_id}

        if want_notify and status != "Delivered":
            result["notificationStatus"] = f"You will receive notifications for order {order_id}"

        if status == "Delivered":
            result["deliveredOn"]      = delivery_date
            result["deliveryLocation"] = "Front Door"
        elif status == "Out for delivery":
            result["expectedDelivery"] = "Today"
        else:
            result["estimatedDelivery"] = delivery_date

        if status == "In transit":
            result["currentLocation"] = "Distribution Center"
        if status == "Delayed":
            result["additionalInfo"] = "Weather delays possible"

        self._log.info("trackOrderTool result: %s", result)
        return result

    # Internal: send result to AWS

    async def _send_result(self, tool_use_id: str, content_name: str, result: dict) -> None:
        """Send tool result to AWS in the required 3-event sequence."""
        prompt = self._get_prompt()
        await self._send(Events.content_start_tool(prompt, content_name, tool_use_id))
        await self._send(Events.tool_result(prompt, content_name, result))
        await self._send(Events.content_end(prompt, content_name))