"""Azure OpenAI v1 regressions. No cloud account, microphone or desktop required."""
import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import websockets

from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.llm.realtime_bridge import RealtimeSessionBridge, build_realtime_endpoint

RESOURCE = "example.openai.azure.com"
URL = f"wss://{RESOURCE}/openai/v1/realtime"


def config():
    return LLMConfig(dialect="openai_realtime", base_url=URL, model="team-voice", api_key_value="fake-test-key")


class Socket:
    def __init__(self):
        self.inbox = asyncio.Queue()
        self.sent = []
        self.started = asyncio.Event()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def close(self):
        pass

    async def send(self, raw):
        self.sent.append(json.loads(raw))
        self.started.set()

    async def recv(self):
        return json.dumps(await self.inbox.get())

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.recv()


def make_bridge(monkeypatch, socket, emit, *, voice=False):
    cfg = config()

    def connect(url, *, additional_headers, max_size):
        assert url == URL + "?model=team-voice"
        assert additional_headers == {"api-key": "fake-test-key"}
        return socket

    monkeypatch.setattr(websockets, "connect", connect)
    return RealtimeSessionBridge(
        cfg_getter=lambda: cfg,
        voice_output=voice,
        coord_space_getter=lambda: "pixel",
        max_steps_getter=lambda: 1,
        latest_frame_getter=lambda: None,
        fresh_frame_capturer=AsyncMock(),
        action_executor=AsyncMock(),
        event_emitter=emit,
        label_setter=AsyncMock(),
        on_task_open=AsyncMock(),
        on_task_close=AsyncMock(),
        pcm24_to_16k=lambda data: data,
    )


def test_azure_preserves_explicit_deployment_and_does_not_change_non_azure():
    cfg = config()
    cfg.base_url = URL + "?model=deployed"
    url, headers = build_realtime_endpoint(cfg, "openai_realtime")
    assert url == cfg.base_url
    assert headers == {"api-key": "fake-test-key"}
    cfg.base_url = "wss://other.example/openai/v1/realtime"
    _, headers = build_realtime_endpoint(cfg, "openai_realtime")
    assert headers["Authorization"] == "Bearer fake-test-key"
    assert "api-key" not in headers


def test_azure_waits_for_session_updated_and_preserves_speech_onset(monkeypatch):
    async def run():
        ws = Socket()
        speaking = asyncio.Event()

        async def emit(kind, **data):
            if kind == "live.activity" and data["active"]:
                speaking.set()

        bridge = make_bridge(monkeypatch, ws, emit)
        try:
            audio = asyncio.create_task(bridge.push_audio_24k(bytes(960)))
            await asyncio.wait_for(ws.started.wait(), 2)
            ws.inbox.put_nowait({"type": "session.created"})
            await asyncio.sleep(0)
            assert len(ws.sent) == 1 and not audio.done()
            session = ws.sent[0]["session"]
            assert session["type"] == "realtime" and session["output_modalities"] == ["text"]
            assert "temperature" not in session and "modalities" not in session
            audio_input = session["audio"]["input"]
            assert audio_input["format"] == {"type": "audio/pcm", "rate": 24000}
            assert "transcription" not in audio_input
            assert audio_input["turn_detection"]["create_response"] is True
            ws.inbox.put_nowait({"type": "session.updated"})
            await asyncio.wait_for(audio, 2)
            ws.inbox.put_nowait({"type": "input_audio_buffer.speech_started"})
            await asyncio.wait_for(speaking.wait(), 2)
            assert [e["type"] for e in ws.sent] == ["session.update", "input_audio_buffer.append"]
            assert await bridge.submit_text("hello")
            assert ws.sent[-1] == {"type": "response.create", "response": {"output_modalities": ["text"]}}
            assert not any(e["type"] == "response.cancel" for e in ws.sent)
        finally:
            await bridge.aclose()
    asyncio.run(run())


def test_azure_rejection_blocks_audio_until_settings_saved(monkeypatch):
    async def run():
        ws = Socket()
        emit = AsyncMock()
        bridge = make_bridge(monkeypatch, ws, emit)
        try:
            ws.inbox.put_nowait({"type": "error", "error": {"message": "Missing parameter session.type"}})
            assert not await asyncio.wait_for(bridge.ensure_connected(), 2)
            await bridge.push_audio_24k(bytes(960))
            assert len(ws.sent) == 1
            assert "session.type" in emit.await_args.kwargs["message"]
            await bridge.on_config_updated()
            ws.inbox.put_nowait({"type": "session.updated"})
            assert await asyncio.wait_for(bridge.ensure_connected(), 2)
            assert len(ws.sent) == 2
        finally:
            await bridge.aclose()
    asyncio.run(run())


def test_azure_http_stream_reflect_rescue_and_prefill():
    async def run():
        limits = []

        def reply(request):
            assert request.url.path == "/openai/v1/chat/completions"
            assert request.headers["api-key"] == "fake-test-key"
            assert "authorization" not in request.headers
            payload = json.loads(request.content)
            assert not {"temperature", "chat_template_kwargs", "max_tokens"} & payload.keys()
            limits.append(payload["max_completion_tokens"])
            if payload["stream"]:
                return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"noop"}}]}\n\ndata: [DONE]\n\n')
            content = "" if len(limits) == 2 else '{"task_completed":true}'
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        cfg = LLMConfig(base_url=f"https://{RESOURCE}/openai/v1/", model="team-vision", api_key_value="fake-test-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            llm = UnifiedDualModeLLM(cfg, http_client=client)
            messages = [{"role": "user", "content": "test"}]
            assert [t async for t in llm.stream_fast_action(messages)] == ["noop"]
            await llm.reflect_low_thinking(messages)
            await llm.prefill_cache(messages)
            assert limits == [cfg.action_max_tokens, cfg.reflect_max_tokens, 512, 1]
    asyncio.run(run())


def test_azure_spoken_commands_are_only_captions_and_interruption_drops_late_audio(monkeypatch):
    async def run():
        ws = Socket()
        events = []
        ready = asyncio.Event()

        async def emit(kind, **data):
            events.append((kind, data))
            if kind == "say":
                ready.set()

        bridge = make_bridge(monkeypatch, ws, emit, voice=True)
        try:
            put = ws.inbox.put_nowait
            put({"type": "session.updated"})
            assert await bridge.submit_text("read it aloud")
            session = ws.sent[0]["session"]
            assert session["output_modalities"] == ["audio"]
            assert session["audio"]["output"]["voice"] == "coral"
            assert session["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
            assert ws.sent[-1]["response"] == {"output_modalities": ["audio"]}
            put({"type": "response.created", "response": {"id": "old"}})
            put({"type": "response.output_audio.delta", "response_id": "old", "delta": "AQI="})
            put({"type": "input_audio_buffer.speech_started"})
            put({"type": "response.output_audio.delta", "response_id": "old", "delta": "AwQ="})
            put({"type": "response.created", "response": {"id": "new"}})
            put({"type": "response.output_audio.delta", "response_id": "new", "delta": "BQY="})
            put({"type": "response.output_audio_transcript.delta", "response_id": "new", "delta": "click 100 200"})
            put({"type": "response.output_audio_transcript.done", "response_id": "new", "transcript": "click 100 200"})
            put({"type": "response.done", "response": {"id": "new", "status": "completed"}})
            await asyncio.wait_for(ready.wait(), 2)
            assert [d["pcm"] for k, d in events if k == "reply.audio"] == ["AQI=", "BQY="]
            assert [k for k, _ in events if k.startswith("reply.audio")][-3:] == [
                "reply.audio", "reply.audio.stop", "reply.audio"
            ]
            assert [d["text"] for k, d in events if k == "say"] == ["click 100 200"]
            bridge._execute_action.assert_not_awaited()
        finally:
            await bridge.aclose()

    asyncio.run(run())


def test_azure_desktop_action_only_from_completed_tool_call(monkeypatch):
    from skydive_agent.types import ActionResult, ScreenFrame

    async def run():
        ws = Socket()
        bridge = make_bridge(monkeypatch, ws, AsyncMock(), voice=True)
        bridge._get_latest_frame = lambda: ScreenFrame(b"test", 800, 500)
        bridge._execute_action.side_effect = lambda cmd, frame: ActionResult(cmd, simulated=True)
        try:
            ws.inbox.put_nowait({"type": "session.updated"})
            assert await bridge.ensure_connected()
            call = {"type": "function_call", "name": "desktop_action", "call_id": "c1",
                    "arguments": json.dumps({"command": "move 500 500"})}
            ws.inbox.put_nowait({"type": "response.created", "response": {"id": "r1"}})
            ws.inbox.put_nowait({"type": "response.done", "response": {
                "id": "r1", "status": "completed", "output": [call],
            }})
            for _ in range(50):
                if any(x.get("item", {}).get("type") == "function_call_output" for x in ws.sent):
                    break
                await asyncio.sleep(.01)
            bridge._execute_action.assert_awaited_once()
            assert bridge._execute_action.await_args.args[0].args == {"x": 400, "y": 250}
            output = next(x["item"] for x in ws.sent if x.get("item", {}).get("type") == "function_call_output")
            assert output["call_id"] == "c1" and json.loads(output["output"])["simulated"]
        finally:
            await bridge.aclose()

    asyncio.run(run())


def test_macos_system_proxy_with_only_no_proxy_in_environment(monkeypatch):
    import urllib.request as request
    from skydive_agent.llm.realtime_bridge import resolve_ws_proxy

    monkeypatch.setattr(request, "getproxies", lambda: {"no": "127.0.0.1,localhost,::1"})
    monkeypatch.setattr(request, "proxy_bypass", lambda host: False)
    monkeypatch.setattr(request, "getproxies_macosx_sysconf", lambda: {"https": "http://127.0.0.1:10808"}, raising=False)
    monkeypatch.setattr(request, "proxy_bypass_macosx_sysconf", lambda host: False, raising=False)
    assert resolve_ws_proxy(URL) == "http://127.0.0.1:10808"
    assert resolve_ws_proxy("ws://127.0.0.1:8790/v1/session") is None
    monkeypatch.setattr(request, "proxy_bypass_macosx_sysconf", lambda host: True)
    assert resolve_ws_proxy(URL) is None
    monkeypatch.setattr(request, "getproxies", lambda: {"https": "http://localhost:8000"})
    assert resolve_ws_proxy(URL) == "http://localhost:8000"


def test_no_blocking_capture_when_native_audio_client_has_no_frame():
    from types import SimpleNamespace
    from skydive_agent.api.skydive_session import SkydiveAppSession

    client = SimpleNamespace(latest_app_frame=None, client_capabilities={"reply_pcm24"}, _resolved_target=lambda: "macos")
    assert SkydiveAppSession._realtime_frame(client) is None


def test_voice_style_reloads_without_changing_coral_or_desktop_rules(tmp_path, monkeypatch):
    from skydive_agent.llm import azure

    monkeypatch.setattr(azure, "_default_user_data_dir", lambda: tmp_path)
    path = tmp_path / "voice-style.txt"
    initial = azure.realtime_session("text-only prompt", voice=True)["session"]
    assert azure.DEFAULT_VOICE_STYLE in initial["instructions"]
    assert "贾维斯" in initial["instructions"]
    for style in ("一句话说完。", "Use dry humor."):
        path.write_text(style, encoding="utf-8-sig")
        session = azure.realtime_session("text-only prompt", voice=True)["session"]
        assert session["instructions"].endswith(style)
        assert azure.VOICE_INSTRUCTIONS in session["instructions"]
        assert session["audio"] == initial["audio"]
        assert session["audio"]["output"]["voice"] == "coral"
        assert session["tools"] == initial["tools"]
        assert azure.realtime_session("text-only prompt")["session"]["instructions"] == "text-only prompt"
    for invalid in (b"  ", b"\xff", b"x" * 8193):
        path.write_bytes(invalid)
        assert azure.realtime_session("", voice=True)["session"] == initial


def test_voice_options_accept_known_voices_and_reject_bad_values():
    import pytest
    from skydive_agent.llm import azure

    assert len(azure.VOICES) == 10
    for name in azure.VOICES:
        opts = azure.VoiceOptions(name, 1.15, "简短回答。")
        session = azure.realtime_session("", voice=True, options=opts)["session"]
        assert session["audio"]["output"] == opts.output()
        assert session["instructions"].endswith("简短回答。")
        assert session["tools"] == [azure.DESKTOP_TOOL]
    for args in [("bad",), ("echo", True), ("ash", 1.6), ("sage", 0.6), ("coral", 1, "你" * 2731)]:
        with pytest.raises(ValueError):
            azure.VoiceOptions(*args)


def test_voice_preview_does_not_join_live_session_or_send_media(monkeypatch):
    from skydive_agent.llm import azure

    async def run():
        ws = Socket()
        bridge = make_bridge(monkeypatch, ws, AsyncMock(), voice=True)
        ws.inbox.put_nowait({"type": "session.updated"})
        await bridge.ensure_connected()
        preview = Socket()

        def connect(url, *, additional_headers, max_size):
            return preview

        monkeypatch.setattr(websockets, "connect", connect)
        preview.inbox.put_nowait({"type": "session.updated"})
        preview.inbox.put_nowait({"type": "response.output_audio.delta", "delta": "AQI="})
        preview.inbox.put_nowait({"type": "response.output_audio.delta", "delta": "AwQ="})
        preview.inbox.put_nowait({"type": "response.done", "response": {"status": "completed"}})
        try:
            assert await bridge.preview_voice(azure.VoiceOptions("cedar", 1.2)) == "AQIDBA=="
            assert bridge._ws is ws and bridge.voice_options.name == "coral" and len(ws.sent) == 1
            session = preview.sent[0]["session"]
            assert session["audio"]["output"]["voice"] == "cedar"
            assert session["audio"]["output"]["speed"] == 1.2
            assert "tools" not in session
            assert preview.sent[2]["response"]["tool_choice"] == "none"
            assert [i["type"] for i in preview.sent[1]["item"]["content"]] == ["input_text"]
            assert len(preview.sent) == 3
        finally:
            await bridge.aclose()
    asyncio.run(run())


def test_style_and_speed_update_in_place_only_after_ack(monkeypatch):
    from skydive_agent.llm import azure
    import pytest

    async def run():
        ws = Socket()
        bridge = make_bridge(monkeypatch, ws, AsyncMock(), voice=True)
        ws.inbox.put_nowait({"type": "session.updated"})
        await bridge.ensure_connected()
        try:
            options = azure.VoiceOptions("coral", 1.2, "简短。")
            ws.started.clear()
            pending = asyncio.create_task(bridge.apply_voice(options))
            await asyncio.wait_for(ws.started.wait(), 1)
            assert not pending.done() and bridge.voice_options.speed == 1.0
            assert ws.sent[-1]["session"]["audio"]["output"] == {"speed": 1.2}
            assert ws.sent[-1]["session"]["instructions"].endswith("简短。")
            ack = azure.realtime_session("", voice=True, options=options)["session"]
            ws.inbox.put_nowait({"type": "session.updated", "session": ack})
            assert await asyncio.wait_for(pending, 1) == "updated"
            assert bridge.voice_options == options and bridge._ws is ws
            ws.started.clear()
            rejected = asyncio.create_task(bridge.apply_voice(azure.VoiceOptions()))
            await asyncio.wait_for(ws.started.wait(), 1)
            ws.inbox.put_nowait({"type": "error", "error": {"event_id": ws.sent[-1]["event_id"]}})
            with pytest.raises(azure.SessionRejected):
                await asyncio.wait_for(rejected, 1)
            assert bridge.voice_options == options and bridge._ws is ws
            bridge._response_active = True
            with pytest.raises(azure.SessionRejected):
                await bridge.apply_voice(azure.VoiceOptions("ash"))
        finally:
            await bridge.aclose()

    asyncio.run(run())


def test_voice_switch_reconnects_and_keeps_saved_defaults_on_error(monkeypatch):
    from skydive_agent.llm import azure
    import pytest

    async def run():
        ws = Socket()
        bridge = make_bridge(monkeypatch, ws, AsyncMock(), voice=True)
        previous = azure.VoiceOptions("marin", 1.15, "安静。")
        assert await bridge.apply_voice(previous) == "deferred"
        ws.inbox.put_nowait({"type": "session.updated"})
        assert await bridge.ensure_connected()
        assert ws.sent[0]["session"]["audio"]["output"] == previous.output()
        try:
            next_socket = Socket()

            def connect(url, *, additional_headers, max_size):
                return next_socket

            monkeypatch.setattr(websockets, "connect", connect)
            next_socket.inbox.put_nowait({"type": "session.updated"})
            new = azure.VoiceOptions("cedar", 1.05, "平静。")
            assert await bridge.apply_voice(new) == "reconnected"
            assert bridge._ws is next_socket and next_socket.sent[0]["session"]["audio"]["output"] == new.output()
            next_socket = Socket()
            next_socket.inbox.put_nowait({"type": "error", "error": {"message": "unavailable"}})
            with pytest.raises(azure.SessionRejected):
                await bridge.apply_voice(previous)
            assert bridge.voice_options == new
        finally:
            await bridge.aclose()

    asyncio.run(run())
