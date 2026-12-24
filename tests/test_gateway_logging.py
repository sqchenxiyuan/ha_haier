"""Exercise gateway logging with mock requests and no Home Assistant instance."""

import asyncio
from enum import Enum, auto
import importlib
import json
import logging
from pathlib import Path
import sys
import traceback
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from urllib.parse import urlencode


TOKEN = "fictional-test-token"
CLIENT_ID = "fictional-test-client"
GATEWAY = "wss://example.invalid"


class ClientResponseError(Exception):
    def __init__(self, url, status):
        super().__init__(f"HTTP {status} for {url}")
        self.status = status


class WSServerHandshakeError(ClientResponseError):
    """Stand-in for aiohttp's URL-bearing handshake exception."""


class WSMsgType(Enum):
    TEXT = auto()
    CLOSED = auto()
    CLOSING = auto()
    ERROR = auto()


def module(name, **attributes):
    result = ModuleType(name)
    result.__dict__.update(attributes)
    return result


def failing_handshake():
    url = f"{GATEWAY}/userag?{urlencode({'token': TOKEN, 'agClientId': CLIENT_ID})}"
    failure = WSServerHandshakeError(url, 403)
    failure.__cause__ = ValueError(f"Mock gateway response for {CLIENT_ID}")
    return failure


class GatewayLoggingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        source = Path(__file__).resolve().parents[1] / "custom_components"
        self.callbacks = []
        self.events = Mock()
        self.session = MagicMock()
        self.websocket = self.session.ws_connect.return_value.__aenter__.return_value
        self.websocket.exception = Mock()

        def schedule(hass, callback, interval):
            self.callbacks.append(callback)
            return Mock()

        def listen(hass, event, callback):
            self.control_callback = callback
            return Mock()

        fake_modules = {
            "custom_components": module("custom_components", __path__=[str(source)]),
            "custom_components.haier": module(
                "custom_components.haier", __path__=[str(source / "haier")]
            ),
            "custom_components.haier.const": module(
                "custom_components.haier.const", DOMAIN="haier", APP_ID="", APP_VERSION=""
            ),
            "custom_components.haier.core.device": module(
                "custom_components.haier.core.device", HaierDevice=object
            ),
            "custom_components.haier.core.event": module(
                "custom_components.haier.core.event",
                EVENT_DEVICE_CONTROL="command",
                EVENT_DEVICE_DATA_CHANGED="data",
                EVENT_DEVICE_ONLINE_CHANGED="online",
                EVENT_GATEWAY_DISCONNECTED="disconnected",
                listen_event=listen,
                fire_event=self.events,
            ),
            "aiohttp": module(
                "aiohttp",
                ClientError=Exception,
                ClientResponseError=ClientResponseError,
                WSMsgType=WSMsgType,
            ),
            "dateutil.relativedelta": module("dateutil.relativedelta", relativedelta=Mock()),
            "homeassistant.core": module("homeassistant.core", HomeAssistant=object),
            "homeassistant.helpers.aiohttp_client": module(
                "homeassistant.helpers.aiohttp_client",
                async_get_clientsession=lambda hass: self.session,
            ),
            "homeassistant.helpers.event": module(
                "homeassistant.helpers.event", async_track_time_interval=schedule
            ),
            "homeassistant.helpers.storage": module("homeassistant.helpers.storage", Store=object),
        }
        self.enterContext(patch.dict(sys.modules, fake_modules))
        for name in ("client", "device_gateway"):
            sys.modules.pop(f"custom_components.haier.core.{name}", None)
        self.gateway_module = importlib.import_module("custom_components.haier.core.device_gateway")
        self.client_module = importlib.import_module("custom_components.haier.core.client")
        self.hass = SimpleNamespace(data={"haier": {}})
        self.client = SimpleNamespace(
            get_device_gateway=AsyncMock(return_value=GATEWAY),
            get_devices_online_status=AsyncMock(return_value={}),
            get_device_snapshot_data=AsyncMock(return_value={"state": "idle"}),
        )
        self.gateway = self.gateway_module.HaierDeviceGateway(
            self.hass, self.client, TOKEN, CLIENT_ID
        )

    def assert_redacted_logs(self, records):
        rendered = "\n".join(logging.Formatter("%(levelname)s %(message)s").format(r) for r in records)
        self.assertFalse(any(value in rendered for value in (TOKEN, CLIENT_ID, "Traceback")))
        self.assertTrue(all(record.exc_info is None for record in records))
        return rendered

    async def test_handshake_errors_log_status_and_back_off(self):
        self.session.ws_connect.side_effect = [
            failing_handshake(), failing_handshake(), asyncio.CancelledError()
        ]
        with self.assertLogs(self.gateway_module.__name__, "DEBUG") as captured:
            with patch.object(self.gateway_module.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                await self.gateway.connect([])

        status_logs = self.assert_redacted_logs(captured.records)
        self.assertIn("WSServerHandshakeError", status_logs)
        self.assertIn("HTTP 403", status_logs)
        self.assertEqual([call.args for call in sleep.await_args_list], [(1,), (2,)])

    async def test_cancelling_retry_does_not_export_the_handshake_exception_chain(self):
        self.session.ws_connect.side_effect = failing_handshake()
        with self.assertLogs(self.gateway_module.__name__, "DEBUG") as captured:
            with patch.object(self.gateway_module.asyncio, "sleep", side_effect=asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError) as cancelled:
                    await self.gateway.connect([])

        chain = "".join(traceback.format_exception(cancelled.exception))
        self.assertFalse(any(value in chain for value in (TOKEN, CLIENT_ID)))
        self.assertIsNone(cancelled.exception.__context__)
        self.assert_redacted_logs(captured.records)

    async def test_receive_errors_do_not_log_the_underlying_message_or_chain(self):
        self.websocket.__aiter__.return_value = [SimpleNamespace(type=WSMsgType.ERROR)]
        self.websocket.exception.return_value = failing_handshake()
        self.session.ws_connect.side_effect = [
            self.session.ws_connect.return_value, asyncio.CancelledError()
        ]
        with self.assertLogs(self.gateway_module.__name__, "DEBUG") as captured:
            with patch.object(self.gateway_module.asyncio, "sleep", new_callable=AsyncMock):
                await self.gateway.connect([])

        self.assertIn("WSServerHandshakeError", self.assert_redacted_logs(captured.records))

    async def test_gateway_request_retry_exhaustion_logs_only_safe_details(self):
        send_request = AsyncMock(side_effect=[failing_handshake(), failing_handshake()])
        retry_request = self.client_module.retry_on_exception((ClientResponseError,), max_tries=2)(
            send_request
        )
        with self.assertLogs(self.client_module.__name__, "DEBUG") as captured:
            with self.assertRaises(WSServerHandshakeError):
                await retry_request()

        self.assertIn("HTTP 403", self.assert_redacted_logs(captured.records))
        self.assertEqual(send_request.await_count, 2)

    async def test_connect_subscribes_and_handles_status_without_logging_raw_messages(self):
        appliance = SimpleNamespace(id="mock-appliance", product_name="mock-product")
        gateway_address = f"{GATEWAY}/{TOKEN}"
        self.client.get_device_gateway.return_value = gateway_address
        self.websocket.__aiter__.return_value = [
            SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps({"topic": "Ack", "tag": TOKEN})),
        ]
        with self.assertLogs(self.gateway_module.__name__, "DEBUG") as captured:
            await self.gateway._connect([appliance])

        self.assert_redacted_logs(captured.records)
        self.session.ws_connect.assert_called_once_with(
            f"{gateway_address}/userag", params={"token": TOKEN, "agClientId": CLIENT_ID}
        )
        self.assertEqual(
            json.loads(self.websocket.send_str.await_args.args[0]),
            {
                "agClientId": CLIENT_ID,
                "topic": "BoundDevs",
                "content": {"devs": [appliance.id]},
            },
        )
        self.events.assert_any_call(
            self.hass, "data", {"deviceId": appliance.id, "attributes": {"state": "idle"}}
        )
        self.events.assert_called_with(self.hass, "disconnected", {})
        self.assertFalse(self.hass.data["haier"]["gateway_connected"])

    async def test_gateway_callback_errors_do_not_escape_or_log_request_details(self):
        self.websocket.send_str.side_effect = [
            None, failing_handshake(), failing_handshake(), failing_handshake()
        ]
        appliance = SimpleNamespace(id="mock-appliance", product_name="mock-product")
        with patch.object(self.gateway_module, "FORCE_REFRESH_PRODUCT_NAMES", ["mock-product"]):
            await self.gateway._connect([appliance])

        heartbeat, refresh = self.callbacks
        with self.assertLogs(self.gateway_module.__name__, "DEBUG") as captured:
            await heartbeat(None)
            await refresh(None)
            callback_failed = False
            try:
                await self.control_callback(
                    SimpleNamespace(data={"deviceId": "mock-appliance", "attributes": {}})
                )
            except ClientResponseError:
                callback_failed = True

        self.assertFalse(callback_failed, "Gateway callback leaked an exception to the event bus")
        safe_log = self.assert_redacted_logs(captured.records)
        self.assertIn("heartbeat", safe_log)
        self.assertIn("force refresh", safe_log)
        self.assertIn("command", safe_log)
