from __future__ import annotations

import asyncio

from job_agent.request_body_limits import MultipartRequestLimitMiddleware


def run_asgi(middleware, scope, receive):
    sent = []

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    return sent


def request_scope(headers: list[tuple[bytes, bytes]]) -> dict[str, object]:
    return {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/chat",
        "headers": headers,
    }


def test_multipart_limit_rejects_large_content_length_without_reading() -> None:
    app_called = False

    async def app(scope, receive, send):
        nonlocal app_called
        app_called = True
        assert scope["path"] == "/api/chat"
        assert callable(receive)
        assert callable(send)

    async def receive():
        raise AssertionError("Declared oversized request should not be read.")

    middleware = MultipartRequestLimitMiddleware(
        app,
        max_body_bytes=8,
        paths=frozenset({"/api/chat"}),
    )
    sent = run_asgi(
        middleware,
        request_scope(
            [
                (b"content-type", b"multipart/form-data; boundary=example"),
                (b"content-length", b"9"),
            ]
        ),
        receive,
    )

    assert not app_called
    assert sent[0]["status"] == 413
    assert dict(sent[0]["headers"])[b"connection"] == b"close"


def test_multipart_limit_rejects_chunked_body_when_actual_size_exceeds_limit() -> None:
    app_called = False
    messages = iter(
        [
            {"type": "http.request", "body": b"12345", "more_body": True},
            {"type": "http.request", "body": b"6789", "more_body": False},
        ]
    )

    async def app(scope, receive, send):
        nonlocal app_called
        app_called = True
        assert scope["path"] == "/api/chat"
        assert callable(receive)
        assert callable(send)

    async def receive():
        return next(messages)

    middleware = MultipartRequestLimitMiddleware(
        app,
        max_body_bytes=8,
        paths=frozenset({"/api/chat"}),
    )
    sent = run_asgi(
        middleware,
        request_scope([(b"content-type", b"multipart/form-data; boundary=example")]),
        receive,
    )

    assert not app_called
    assert sent[0]["status"] == 413


def test_multipart_limit_replays_bounded_body_to_application() -> None:
    received = []
    messages = iter(
        [{"type": "http.request", "body": b"12345678", "more_body": False}]
    )

    async def app(scope, receive, send):
        assert scope["path"] == "/api/chat"
        received.append(await receive())
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def receive():
        return next(messages)

    middleware = MultipartRequestLimitMiddleware(
        app,
        max_body_bytes=8,
        paths=frozenset({"/api/chat"}),
    )
    sent = run_asgi(
        middleware,
        request_scope([(b"content-type", b"multipart/form-data; boundary=example")]),
        receive,
    )

    assert received == [
        {"type": "http.request", "body": b"12345678", "more_body": False}
    ]
    assert sent[0]["status"] == 204
