from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from starlette.responses import JSONResponse

ASGIApp = Callable[[dict[str, Any], Callable[..., Awaitable[Any]], Callable[..., Awaitable[None]]], Awaitable[None]]


class MultipartRequestLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        max_body_bytes: int,
        paths: frozenset[str],
    ) -> None:
        if max_body_bytes < 1:
            raise ValueError("The multipart request limit must be positive.")
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.paths = paths

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Awaitable[Any]],
        send: Callable[..., Awaitable[None]],
    ) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in self.paths
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_type = headers.get(b"content-type", b"").lower()
        if not content_type.startswith(b"multipart/form-data"):
            await self.app(scope, receive, send)
            return

        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                await self._reject(scope, receive, send, 400, "Invalid Content-Length.")
                return
            if declared_size < 0:
                await self._reject(scope, receive, send, 400, "Invalid Content-Length.")
                return
            if declared_size > self.max_body_bytes:
                await self._too_large(scope, receive, send)
                return

        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_body_bytes:
                await self._too_large(scope, receive, send)
                return
            body.extend(chunk)
            more_body = message.get("more_body", False)

        payload = bytes(body)
        del body
        replayed = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": payload,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, replay_receive, send)

    async def _too_large(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Awaitable[Any]],
        send: Callable[..., Awaitable[None]],
    ) -> None:
        await self._reject(
            scope,
            receive,
            send,
            413,
            "The complete multipart request exceeds the maximum size.",
        )

    @staticmethod
    async def _reject(
        scope: dict[str, Any],
        receive: Callable[..., Awaitable[Any]],
        send: Callable[..., Awaitable[None]],
        status_code: int,
        detail: str,
    ) -> None:
        headers = {}
        if scope.get("http_version") in {"1.0", "1.1"}:
            headers["Connection"] = "close"
        response = JSONResponse(
            {"detail": detail},
            status_code=status_code,
            headers=headers,
        )
        await response(scope, receive, send)
