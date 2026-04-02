import logging
import asyncio
from config import TOOL_TIMEOUT_SECS
import pytz
import json
import random
import hashlib
import datetime

# Tool Processor
class ToolProcessor:
    def __init__(self):
        self._log = logging.getLogger("bedrock_stream.ToolProcessor")
        self._log.info("ToolProcessor initialised")

    async def process_tool_async(self, tool_name: str, tool_content: dict):
        self._log.info("Running tool: %s", tool_name)
        try:
            # Hard per-tool timeout so a hung tool never blocks the session
            result = await asyncio.wait_for(
                self._run_tool(tool_name, tool_content),
                timeout=TOOL_TIMEOUT_SECS,
            )
            self._log.debug("Tool [%s] result: %s", tool_name, result)
            return result
        except asyncio.TimeoutError:
            self._log.error("Tool [%s] timed out after %.1f s", tool_name, TOOL_TIMEOUT_SECS)
            return {"error": f"Tool {tool_name} timed out"}
        except Exception as exc:
            self._log.exception("Tool [%s] raised: %s", tool_name, exc)
            raise

    async def _run_tool(self, tool_name: str, tool_content: dict):
        tool = tool_name.lower()

        if tool == "getdateandtimetool":
            pst = pytz.timezone("America/Los_Angeles")
            now = datetime.datetime.now(pst)
            return {
                "formattedTime": now.strftime("%I:%M %p"),
                "date": now.strftime("%Y-%m-%d"),
                "year": now.year,
                "month": now.month,
                "day": now.day,
                "dayOfWeek": now.strftime("%A").upper(),
                "timezone": "PST",
            }

        elif tool == "trackordertool":
            # Simulated async delay
            await asyncio.sleep(2)

            content = tool_content.get("content", {})
            content_data = json.loads(content) if isinstance(content, str) else content
            order_id = str(content_data.get("orderId", ""))
            request_notifications = content_data.get("requestNotifications", False)

            if not order_id:
                return {
                    "error": "Invalid order ID format",
                    "orderStatus": "",
                    "estimatedDelivery": "",
                    "lastUpdate": "",
                }

            seed = int(hashlib.md5(order_id.encode(), usedforsecurity=False).hexdigest(), 16) % 10_000
            random.seed(seed)

            statuses = [
                "Order received", "Processing", "Preparing for shipment",
                "Shipped", "In transit", "Out for delivery", "Delivered", "Delayed",
            ]
            weights = [10, 15, 15, 20, 20, 10, 5, 3]
            status = random.choices(statuses, weights=weights, k=1)[0]

            today = datetime.datetime.now()
            if status == "Delivered":
                delivery_date = (today - datetime.timedelta(days=random.randint(0, 3))).strftime("%Y-%m-%d")
            elif status == "Out for delivery":
                delivery_date = today.strftime("%Y-%m-%d")
            else:
                delivery_date = (today + datetime.timedelta(days=random.randint(1, 10))).strftime("%Y-%m-%d")

            tracking_info: dict = {"orderStatus": status, "orderNumber": order_id}

            if request_notifications and status != "Delivered":
                tracking_info["notificationStatus"] = f"You will receive notifications for order {order_id}"

            if status == "Delivered":
                tracking_info["deliveredOn"]       = delivery_date
                tracking_info["deliveryLocation"]  = "Front Door"
            elif status == "Out for delivery":
                tracking_info["expectedDelivery"] = "Today"
            else:
                tracking_info["estimatedDelivery"] = delivery_date

            if status == "In transit":
                tracking_info["currentLocation"] = "Distribution Center"
            if status == "Delayed":
                tracking_info["additionalInfo"] = "Weather delays possible"

            self._log.info("trackOrderTool result: %s", tracking_info)
            return tracking_info

        else:
            self._log.warning("Unsupported tool: %s", tool_name)
            return {"error": f"Unsupported tool: {tool_name}"}

