"""FastAPI HTTP boundary. Business services remain independent of the framework."""

from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Body, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException

from rse.scoring.qwen_protocol import InterpretationFailed, InterpretationUnavailable
from rse.security.auth import AuthError

from .body_limit import BodyLimitMiddleware
from .schemas import (
    AdminSession,
    AdminUser,
    ChangePassword,
    CreateUser,
    DeleteUser,
    EmptyBody,
    ErrorResponse,
    LoginRequest,
    OkResponse,
    ResetPassword,
    SearchBody,
    SearchResponse,
    SourceCreate,
    SourceResponse,
    SourcesResponse,
    SourceUpdate,
    UsersResponse,
)

LOG = logging.getLogger("rse.web")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        self.status, self.message = status, message


def create_api(application) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api):
        try:
            yield
        finally:
            application.close()

    api = FastAPI(
        title="Reality Search Engine",
        version="2.0.0",
        lifespan=lifespan,
        responses={400: {"model": ErrorResponse, "description": "Invalid request"}},
    )
    api.add_middleware(BodyLimitMiddleware)

    @api.exception_handler(InterpretationFailed)
    async def interpretation_failed(request, exc):
        return JSONResponse(
            status_code=422,
            content={
                "code": exc.code,
                "error": "Could not interpret this query reliably. Please rephrase it.",
                "attempts": exc.attempts,
            },
        )

    @api.exception_handler(InterpretationUnavailable)
    async def interpretation_unavailable(request, exc):
        LOG.error("Qwen unavailable: %s", exc)
        return JSONResponse(
            status_code=503,
            content={"code": exc.code, "error": "Query interpretation is temporarily unavailable."},
        )

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Never echo submitted passwords, credentials, or the raw body.
        errors = [
            ".".join(str(p) for p in item["loc"]) + ": " + item["msg"] for item in exc.errors()
        ]
        return JSONResponse({"error": "; ".join(errors)}, status_code=400)

    api.state.application = application

    @api.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @api.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return JSONResponse({"error": exc.message}, status_code=exc.status)

    @api.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    @api.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        LOG.error(
            "Request failed: %s", request.url.path, exc_info=(type(exc), exc, exc.__traceback__)
        )
        return JSONResponse(
            {"error": "Operation failed; see server log"},
            status_code=500,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
            },
        )

    def current_admin(request: Request, role=2, csrf=False):
        try:
            user = application.auth_store().session(request.cookies.get("rse_session"))
        except (AuthError, FileNotFoundError):
            user = None
        if user is None:
            raise ApiError(401, "Admin login required")
        if user["role"] > role:
            raise ApiError(403, "Admin level 1 required")
        if csrf and not hmac.compare_digest(
            request.headers.get("X-CSRF-Token", "").encode(), user["csrf"].encode()
        ):
            raise ApiError(403, "Invalid CSRF token")
        return user

    def admin(request: Request):
        return current_admin(request)

    def owner(request: Request):
        return current_admin(request, role=1)

    def same_origin(request: Request):
        # Trust configured/local hosts, never an arbitrary Host or forwarded header.
        hosts = {"localhost", "127.0.0.1"}
        host = application.config.web.host
        if host not in ("0.0.0.0", "::"):
            hosts.add(host)
        port = request.scope.get("server", (None, application.config.web.port))[1]
        scheme = request.url.scheme
        suffix = "" if port == (443 if scheme == "https" else 80) else f":{port}"
        origins = {f"{scheme}://{'[' + h + ']' if ':' in h else h}{suffix}" for h in hosts}
        if request.headers.get("origin") not in origins:
            raise ApiError(403, "Same-origin request required")

    def mutation_admin(request: Request, _: None = Depends(same_origin)):
        return current_admin(request, csrf=True)

    def mutation_owner(request: Request, _: None = Depends(same_origin)):
        return current_admin(request, role=1, csrf=True)

    def clear_cookie(response):
        response.delete_cookie("rse_session", path="/", httponly=True, samesite="strict")
        return {"ok": True}

    @api.get("/", include_in_schema=False)
    @api.get("/client.html", include_in_schema=False)
    def client():
        try:
            return Response(application.config.paths.client.read_bytes(), media_type="text/html")
        except OSError as exc:
            LOG.exception("Cannot read client.html")
            raise ApiError(500, "Cannot read client.html") from exc

    @api.get("/static/{name}", include_in_schema=False)
    def asset(name: str):
        assets = {
            "favicon.jpg": "image/jpeg",
            "styles.css": "text/css",
            "app.js": "text/javascript",
            "search.js": "text/javascript",
            "admin.js": "text/javascript",
        }
        if name not in assets:
            raise ApiError(404, "Asset not found")
        try:
            return Response(
                (application.config.paths.client.parent / "static" / name).read_bytes(),
                media_type=assets[name],
            )
        except OSError as exc:
            raise ApiError(404, "Asset not found") from exc

    @api.post("/api/search", tags=["Search"], response_model=SearchResponse)
    def search(body: SearchBody):
        query = body.query.strip()
        maximum = application.config.web.max_query_characters
        if not 0 < len(query) <= maximum:
            raise ApiError(400, f"Query must have 1–{maximum} characters")
        # Sync route: FastAPI runs blocking inference/SQLite/geocoding in its thread pool.
        return application.search_service.search(query)

    @api.get(
        "/api/admin/me",
        response_model=AdminSession,
        response_model_exclude_unset=True,
        tags=["Admin"],
    )
    def me(user: dict = Depends(admin)):
        return {"username": user["username"], "role": user["role"], "csrf_token": user["csrf"]}

    @api.get(
        "/api/admin/sources",
        response_model=SourcesResponse,
        response_model_exclude_unset=True,
        tags=["Sources"],
    )
    def sources(user: dict = Depends(admin)):
        return {"sources": application.sources.list_sources()}

    @api.get(
        "/api/admin/users",
        response_model=UsersResponse,
        response_model_exclude_unset=True,
        tags=["Admin"],
    )
    def users(user: dict = Depends(owner)):
        return {"users": application.auth_store().list_level2_users()}

    @api.post(
        "/api/admin/login",
        response_model=AdminSession,
        tags=["Admin"],
        dependencies=[Depends(same_origin)],
    )
    def login(request: Request, response: Response, data: LoginRequest):
        username, password = data.username, data.password
        if not isinstance(username, str) or not isinstance(password, str):
            raise ApiError(400, "Username and password are required")
        attempt_id = (
            (request.client.host if request.client else "unknown") + ":" + username.strip().lower()
        )
        if application.login_limiter.blocked(attempt_id):
            raise ApiError(429, "Too many attempts; try again in one minute")
        user = application.auth_store().authenticate(username, password)
        if user is None:
            application.login_limiter.failed(attempt_id)
            raise ApiError(401, "Invalid username or password")
        application.login_limiter.clear(attempt_id)
        token, csrf = application.auth_store().issue_session(user)
        response.set_cookie(
            "rse_session",
            token,
            max_age=application.auth_store().session_seconds,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
            path="/",
        )
        return {**user, "csrf_token": csrf}

    @api.post(
        "/api/admin/logout",
        response_model=OkResponse,
        response_model_exclude_unset=True,
        tags=["Admin"],
    )
    def logout(
        request: Request, response: Response, data: EmptyBody, user: dict = Depends(mutation_admin)
    ):
        token = request.cookies.get("rse_session")
        if token:
            application.auth_store().revoke_session(token)
        return clear_cookie(response)

    @api.post(
        "/api/admin/users",
        response_model=AdminUser,
        response_model_exclude_unset=True,
        tags=["Admin"],
        status_code=201,
    )
    def add_user(data: CreateUser, user: dict = Depends(mutation_owner)):
        if data.role not in (None, 2):
            raise ApiError(400, "Admin level 1 can create level 2 accounts only")
        username, password = data.username, data.password
        if not isinstance(username, str) or not isinstance(password, str):
            raise ApiError(400, "Username and password are required")
        application.auth_store().add_user(username, password, 2)
        return {"username": username.strip().lower(), "role": 2}

    @api.post(
        "/api/admin/users/reset",
        response_model=OkResponse,
        response_model_exclude_unset=True,
        tags=["Admin"],
    )
    def reset_user(data: ResetPassword, user: dict = Depends(mutation_owner)):
        application.auth_store().reset_level2_password(data.username, data.new_password)
        return {"ok": True}

    @api.post(
        "/api/admin/users/delete",
        response_model=OkResponse,
        response_model_exclude_unset=True,
        tags=["Admin"],
    )
    def delete_user(data: DeleteUser, user: dict = Depends(mutation_owner)):
        application.auth_store().delete_level2_user(data.username)
        return {"ok": True}

    @api.post(
        "/api/admin/password",
        response_model=OkResponse,
        response_model_exclude_unset=True,
        tags=["Admin"],
    )
    def password(response: Response, data: ChangePassword, user: dict = Depends(mutation_admin)):
        application.auth_store().change_own_password(
            user["username"], data.current_password, data.new_password
        )
        return clear_cookie(response)

    @api.post(
        "/api/admin/sources",
        response_model=SourceResponse,
        responses={201: {"model": SourceResponse, "description": "Source created"}},
        response_model_exclude_unset=True,
        tags=["Sources"],
    )
    def save_source(
        response: Response,
        data: SourceCreate | SourceUpdate = Body(discriminator="mode"),
        user: dict = Depends(mutation_admin),
    ):
        with application.search_service.lock:
            source = application.sources.save_source(data.model_dump())
        response.status_code = 200 if data.mode == "edit" else 201
        return source

    # Preserve the existing admin service validation contract (HTTP 400 + {error}).
    async def validation_error(request: Request, exc: Exception):
        if request.url.path.startswith("/api/admin/"):
            return JSONResponse({"error": str(exc)}, status_code=400)
        return await unexpected_error(request, exc)

    api.add_exception_handler(ValueError, validation_error)
    api.add_exception_handler(AuthError, validation_error)

    def openapi():
        if api.openapi_schema is None:
            from fastapi.openapi.utils import get_openapi

            schema = get_openapi(title=api.title, version=api.version, routes=api.routes)
            for methods in schema["paths"].values():
                for operation in methods.values():
                    operation.get("responses", {}).pop("422", None)
            api.openapi_schema = schema
        return api.openapi_schema

    api.openapi = openapi
    return api
