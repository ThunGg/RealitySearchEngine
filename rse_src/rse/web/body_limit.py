"""Bound request bytes before FastAPI/Pydantic parse JSON, including chunked bodies."""

from starlette.responses import JSONResponse


class BodyLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or scope.get("method") != "POST" or not path.startswith("/api/"):
            return await self.app(scope, receive, send)
        limit = 4096 if path == "/api/search" else 16384
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > limit:
                break
            body.extend(chunk)
            if not message.get("more_body", False):
                if body:
                    delivered = False

                    async def replay():
                        nonlocal delivered
                        if not delivered:
                            delivered = True
                            return {"type": "http.request", "body": bytes(body), "more_body": False}
                        return await receive()

                    return await self.app(scope, replay, send)
                break
        response = JSONResponse(
            {"error": f"Request body must be between 1 and {limit} bytes"}, status_code=400
        )
        await response(scope, receive, send)
