import asyncio
import logging
import math
import multiprocessing
import sys
import threading
import time
from contextlib import AsyncExitStack
from typing import Any, Optional, Callable, Awaitable, AsyncGenerator, Union

import anyio
import fastapi
import httpx
import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.routing import Match
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocketState

from .route import Route
from ..backend_config import EnvEntry
from ..config import config
from ..config.defs import ROUTER_MAX_CONNECTIONS, ROUTER_MAX_KEEPALIVE_CONNECTIONS, ROUTER_POOL_TIMEOUT
from ..utilities.process.mp import SafeQueue
from .websocket_client import ConnectionClosed, WebSocketRejected, connect_websocket


def _get_close_code(code: Optional[int]) -> int:
    """
    Return the code to close one side of a relayed WebSocket connection with, given the code
    the other side was closed with.
    """
    if code is None or code == 1005:
        # Closed without a code
        return 1000
    if (1000 <= code <= 1014 and code not in (1004, 1006)) or 3000 <= code <= 4999:
        return code
    # The connection was dropped (1006), failed (1015) or the code is not a valid one. None of these
    # can be sent, so report an error
    return 1011


class _Session(httpx.AsyncClient):
    """
    The httpx client used for one target, together with what the proxy tracks about it.
    Once created, a session is only used from the event loop of the server.
    """

    def __init__(self, max_connections: Optional[int], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_connections = max_connections
        # hands out the `max_connections` of the session, created on first use (inside the event loop)
        self.semaphore = None
        # number of requests using the session, the ones waiting for a connection included
        self.in_flight = 0
        # set when no route uses the session anymore: it is then closed as soon as `in_flight` is back to 0
        self.retired = False


class _RequestExitStackMiddleware:
    """
    Gives every request an ``AsyncExitStack``, stored in the request scope, that is unwound once the request is
    over, whichever way it ended: response sent, client disconnected, response replaced or error raised by a
    callback. What a request holds on to (connection, response stream of the target) is released through it.
    """

    def __init__(self, app: Callable[..., Awaitable[None]], proxy: "FastAPIProxy") -> None:
        self.app = app
        self.proxy = proxy

    async def __call__(self, scope: dict, receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # sessions only open connections in the loop serving the requests: this is the loop that has to close them
        self.proxy._loop = asyncio.get_running_loop()
        async with AsyncExitStack() as exit_stack:
            scope[FastAPIProxy.EXIT_STACK_SCOPE_KEY] = exit_stack
            await self.app(scope, receive, send)


class FastAPIProxy:
    ALL_REST_METHODS = ["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"]
    # The one value that means "no limit" in every connection setting (max_connections,
    # max_keepalive_connections, pool_timeout). The defaults of the settings are in config/default/sdk.conf
    UNLIMITED = -1
    EXIT_STACK_SCOPE_KEY = "clearml.router.exit_stack"
    # Minimum number of seconds between two log messages about requests answered with 503
    POOL_TIMEOUT_LOG_INTERVAL_SEC = 10.0

    def __init__(
        self,
        port: int,
        workers: Optional[int] = None,
        default_target: Optional[str] = None,
        log_level: Optional[str] = None,
        access_log: Optional[bool] = None,
        enable_streaming: bool = True,
        max_connections: Optional[int] = None,
        max_keepalive_connections: Optional[int] = None,
        pool_timeout: Optional[float] = None,
        task_id: Optional[str] = None,
    ) -> None:
        self.app = None
        self.routes = {}
        self.port = port
        self.message_queue = SafeQueue()
        self.uvicorn_subprocess = None
        self.workers = workers
        self.access_log = access_log
        self.log_level = None
        self.enable_streaming = enable_streaming
        self.max_connections = self._get_setting("max_connections", max_connections, ROUTER_MAX_CONNECTIONS, int, 1)
        self.max_keepalive_connections = self._get_setting(
            "max_keepalive_connections", max_keepalive_connections, ROUTER_MAX_KEEPALIVE_CONNECTIONS, int, 0
        )
        self.pool_timeout = self._get_setting("pool_timeout", pool_timeout, ROUTER_POOL_TIMEOUT, float, 0)
        self._default_target = default_target
        # the task the endpoint telemetry of the routes reports under, passed explicitly: the process serving
        # the routes does not inherit the current task unless it is forked
        self._task_id = task_id
        self._default_session = None
        self._in_subprocess = False
        # event loop of the server, known once it serves its first request
        self._loop = None
        self._closing_sessions = set()
        self._pool_timeout_logged_at = None

    def _create_default_route(self) -> None:
        proxy = self

        class DefaultRouteMiddleware(BaseHTTPMiddleware):
            async def dispatch(
                self,
                request: Request,
                call_next: Callable[[Request], Awaitable[Response]],
            ) -> Response:
                scope = {
                    "type": "http",
                    "method": request.method,
                    "path": request.url.path,
                    "root_path": "",
                    "headers": request.headers.raw,
                    "query_string": request.url.query.encode("utf-8"),
                    "client": request.client,
                    "server": request.scope.get("server"),
                    "scheme": request.url.scheme,
                    "extensions": request.scope.get("extensions", {}),
                    "app": request.scope.get("app"),
                }
                for route in proxy.app.router.routes:
                    if route.matches(scope)[0] == Match.FULL:
                        return await call_next(request)
                try:
                    return await proxy._forward(
                        request,
                        request.scope[proxy.EXIT_STACK_SCOPE_KEY],
                        proxy._default_session,
                        proxy._default_target + request.url.path,
                    )
                except httpx.PoolTimeout:
                    return proxy._pool_timeout_response(proxy._default_target)

        self.app.add_middleware(DefaultRouteMiddleware)

    @classmethod
    def _get_setting(
        cls,
        name: str,
        value: Any,
        env_entry: EnvEntry,
        value_type: Callable[[Any], Union[int, float]],
        minimum: int,
    ) -> Union[int, float]:
        """
        Resolve a connection setting: an explicit argument overrides the environment variable, which overrides
        the configuration file. The defaults are the values of config/default/sdk.conf and are defined only there.
        An invalid value raises a ``ValueError`` naming where the value came from, whichever source that is:
        a typo must not silently change the number of connections the proxy opens.
        """
        source = f"the `{name}` argument"
        if value is None:
            value, source = env_entry.get(), f"the {env_entry.key} environment variable"
        if value is None:
            value, source = config.get(f"router.{name}", None), f"sdk.router.{name} in the configuration file"
        try:
            if isinstance(value, bool) or (value_type is int and isinstance(value, float)):
                raise ValueError(value)
            parsed = value_type(value)
            valid = parsed == cls.UNLIMITED or (parsed >= minimum and math.isfinite(parsed))
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(
                f"Invalid HttpRouter {name} value {value!r} set by {source}: expected "
                f"{'an integer' if value_type is int else 'a number'} >= {minimum}, or {cls.UNLIMITED} for no limit"
            )
        return parsed

    @classmethod
    def _unlimited_to_none(cls, value: Union[int, float]) -> Optional[Union[int, float]]:
        # httpx and anyio use None for "no limit"
        return None if value == cls.UNLIMITED else value

    def _get_session_limits(self) -> httpx.Limits:
        return httpx.Limits(
            max_connections=self._unlimited_to_none(self.max_connections),
            max_keepalive_connections=self._unlimited_to_none(self.max_keepalive_connections),
        )

    def _get_session_timeout(self) -> httpx.Timeout:
        # No connect, read or write timeout: a target may take arbitrarily long to answer or to stream its response.
        # Only waiting for a free connection is bounded. Without it (as with `timeout=None`), the requests over
        # `max_connections` would wait forever, with nothing telling why they hang
        return httpx.Timeout(None, pool=self._unlimited_to_none(self.pool_timeout))

    def _create_session(self, **kwargs: Any) -> _Session:
        # Always pass explicit limits: httpx otherwise caps each client at 100 connections
        return _Session(
            max_connections=self._unlimited_to_none(self.max_connections),
            timeout=self._get_session_timeout(),
            limits=self._get_session_limits(),
            **kwargs,
        )

    async def proxy(
        self,
        request: Request,
        path: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> Response:
        route_data = self.routes.get(source_path)
        if not route_data:
            return Response(status_code=404)

        exit_stack = request.scope[self.EXIT_STACK_SCOPE_KEY]
        # Counted before anything is awaited: from here on, removing the route cannot close the session
        # under this request
        session = route_data.session
        session.in_flight += 1
        exit_stack.push_async_callback(self._release_session, session)

        request = await route_data.on_request(request)
        try:
            proxied_response = await self._forward(
                request,
                exit_stack,
                session,
                url=f"{route_data.target_url}/{path}" if path else route_data.target_url,
            )
        except httpx.PoolTimeout as e:
            await route_data.on_error(request, e)
            return self._pool_timeout_response(route_data.target_url)
        except Exception as e:
            await route_data.on_error(request, e)
            raise
        return await route_data.on_response(proxied_response, request)

    async def _forward(self, request: Request, exit_stack: AsyncExitStack, session: _Session, url: str) -> Response:
        """
        Send the request to the target and convert its response. The connection and the response of the target
        are released through `exit_stack`, i.e. when the request is over, even if the response returned here is
        never sent (or not entirely): the client disconnects, a callback replaces the response or raises.
        Raises ``httpx.PoolTimeout`` if no connection to the target became free in time.
        """
        await self._acquire_connection(session, exit_stack)
        proxied_response = await self._send_request(request, session, url)
        exit_stack.push_async_callback(proxied_response.aclose)
        return await self._convert_httpx_response_to_fastapi(proxied_response)

    async def _acquire_connection(self, session: _Session, exit_stack: AsyncExitStack) -> None:
        """
        Wait, for `pool_timeout` seconds at most, until fewer than `max_connections` requests are being
        forwarded by the session.
        The requests over the limit are held here and not in the connection pool of httpx (limited to the same
        `max_connections`). That pool rescans all its connections for every request it holds, each time a
        request starts or ends: a few hundred requests waiting in it are enough to stall the event loop.
        """
        if session.max_connections is None:
            return
        if session.semaphore is None:
            session.semaphore = anyio.Semaphore(session.max_connections)
        try:
            session.semaphore.acquire_nowait()
        except anyio.WouldBlock:
            try:
                with anyio.fail_after(self._unlimited_to_none(self.pool_timeout)):
                    await session.semaphore.acquire()
            except TimeoutError:
                raise httpx.PoolTimeout(
                    f"All {session.max_connections} connections were in use for {self.pool_timeout} seconds"
                ) from None
        exit_stack.callback(session.semaphore.release)

    def _pool_timeout_response(self, target: str) -> Response:
        now = time.monotonic()
        if (
            self._pool_timeout_logged_at is None
            or now - self._pool_timeout_logged_at >= self.POOL_TIMEOUT_LOG_INTERVAL_SEC
        ):
            # not once per request: under load there can be thousands of them
            self._pool_timeout_logged_at = now
            logging.getLogger("clearml.router").warning(
                f"HttpRouter: answering requests with 503 (Service Unavailable), all {self.max_connections} "
                f"connections to {target} were in use for {self.pool_timeout} seconds. "
                "If the target can serve more requests at the same time raise sdk.router.max_connections "
                "(check the open files limit first, see the setting in clearml.conf), "
                "to let requests wait longer raise sdk.router.pool_timeout. "
                f"This message is logged at most once every {self.POOL_TIMEOUT_LOG_INTERVAL_SEC:g} seconds"
            )
        return Response(
            content="Service Unavailable: all the connections to the target are in use",
            status_code=503,
            media_type="text/plain",
        )

    async def _release_session(self, session: _Session) -> None:
        session.in_flight -= 1
        if session.retired and not session.in_flight:
            await session.aclose()

    def _retire_session(self, session: _Session) -> None:
        """
        Close a session that no route uses anymore, once the requests it is still serving are over.
        This is called from the thread reading the message queue, while the connections of the session belong
        to the event loop of the server: the session is handed over to that loop.
        """
        if self._loop is None:
            # no request was served yet: the session never opened a connection
            return
        try:
            self._loop.call_soon_threadsafe(self._retire_session_in_loop, session)
        except RuntimeError:
            # the loop is closed, the server is shutting down
            pass

    def _retire_session_in_loop(self, session: _Session) -> None:
        session.retired = True
        if not session.in_flight:
            # the loop only keeps weak references to its tasks: hold on to this one until the session is closed
            closing = asyncio.ensure_future(session.aclose())
            self._closing_sessions.add(closing)
            closing.add_done_callback(self._closing_sessions.discard)

    async def _send_request(self, request: Request, session: httpx.AsyncClient, url: str) -> httpx.Response:
        if not self.enable_streaming:
            proxied_response = await session.request(
                method=request.method,
                url=url,
                headers=dict(request.headers),
                content=await request.body(),
                params=request.query_params,
            )
        else:
            request = session.build_request(
                method=request.method,
                url=url,
                content=request.stream(),
                params=request.query_params,
                headers=dict(request.headers),
                timeout=httpx.USE_CLIENT_DEFAULT,
            )
            proxied_response = await session.send(
                request=request,
                auth=httpx.USE_CLIENT_DEFAULT,
                follow_redirects=httpx.USE_CLIENT_DEFAULT,
                stream=True,
            )
        return proxied_response

    async def _convert_httpx_response_to_fastapi(self, httpx_response: httpx.Response) -> fastapi.responses.Response:
        if self.enable_streaming and httpx_response.headers.get("transfer-encoding", "").lower() == "chunked":

            async def upstream_body_generator() -> AsyncGenerator[bytes, None]:
                async for chunk in httpx_response.aiter_bytes():
                    yield chunk

            return StreamingResponse(
                upstream_body_generator(),
                status_code=httpx_response.status_code,
                headers=dict(httpx_response.headers),
            )
        if not self.enable_streaming:
            content = httpx_response.content
        else:
            content = await httpx_response.aread()
        fastapi_response = Response(
            content=content,
            status_code=httpx_response.status_code,
            media_type=httpx_response.headers.get("content-type", None),
            headers=dict(httpx_response.headers),
        )
        # should delete content-length when not present in the original response
        # relevant for:
        # https://datatracker.ietf.org/doc/html/rfc9112#body.content-length:~:text=MUST%20NOT%20send%20a%20Content%2DLength%20header
        if httpx_response.headers.get("content-length") is None:
            try:
                del fastapi_response.headers["content-length"]  # no pop available
            except Exception:
                pass
        return fastapi_response

    def _create_default_websocket_route(self) -> None:
        proxy = self

        class DefaultWebSocketRouteMiddleware:
            # The middleware of the default route for HTTP requests is not called for WebSocket connections
            def __init__(self, app: ASGIApp) -> None:
                self.app = app

            async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
                if scope["type"] != "websocket" or any(
                    route.matches(scope)[0] == Match.FULL for route in proxy.app.router.routes
                ):
                    await self.app(scope, receive, send)
                    return
                websocket = WebSocket(scope, receive, send)
                await proxy._forward_websocket(websocket, proxy._default_target + websocket.url.path)

        self.app.add_middleware(DefaultWebSocketRouteMiddleware)

    async def proxy_websocket(self, websocket: WebSocket, source_path: str) -> None:
        route_data = self.routes.get(source_path)
        if not route_data:
            await websocket.send_denial_response(Response(status_code=404))
            return
        path = websocket.path_params.get("path")
        await self._forward_websocket(
            websocket,
            f"{route_data.target_url}/{path}" if path else route_data.target_url,
            route=route_data,
        )

    async def _forward_websocket(self, websocket: WebSocket, url: str, route: Optional[Route] = None) -> None:
        """
        Connect a WebSocket client of the proxy to a target, then relay their messages until one of them
        closes the connection. The client is answered only once the target answered the proxy: it is accepted
        with the subprotocol the target selected, or rejected with the response the target rejected the proxy with.
        """
        query = websocket.scope.get("query_string")
        if query:
            url = "{}?{}".format(url, query.decode("latin-1"))
        # Take the "websocket.connect" event. Until the client is accepted, the next event is its disconnection
        await websocket.receive()
        client_event = asyncio.ensure_future(websocket.receive())
        connection = asyncio.ensure_future(
            connect_websocket(url, websocket.headers.items(), websocket.scope.get("subprotocols"))
        )
        try:
            if route:
                route.on_websocket_request()
            await asyncio.wait([client_event, connection], return_when=asyncio.FIRST_COMPLETED)
            if not connection.done():
                # The client disconnected before the target answered
                return
            rejection = None
            try:
                upstream = connection.result()
            except WebSocketRejected as e:
                rejection = e
            # The target answered: as for an HTTP request, a rejection is a response as well
            if route:
                route.on_websocket_response()
            if rejection:
                await websocket.send_denial_response(
                    Response(rejection.body, status_code=rejection.status_code, media_type=rejection.content_type)
                )
                return
            await websocket.accept(subprotocol=upstream.subprotocol)
            await self._relay_websocket(websocket, upstream, client_event)
        finally:
            client_event.cancel()
            if not connection.done():
                connection.cancel()
            elif not connection.cancelled() and connection.exception() is None:
                # Relaying closes the connection to the target: this has an effect only if it failed,
                # or if the client could not be accepted
                await connection.result().close(1011)

    @staticmethod
    async def _relay_websocket(websocket: WebSocket, upstream: Any, client_event: asyncio.Future) -> None:
        """
        Relay the messages of an accepted client and of the target it is connected to. When one of them
        closes the connection, close the connection to the other one with the same code and reason.

        :param websocket: The connection of the client to the proxy
        :param upstream: The connection of the proxy to the target
        :param client_event: The next event of the client, pending since before the client was accepted
        """

        async def client_to_target() -> Optional[dict]:
            # Returns the event of the client disconnecting, None if the target closed the connection first
            message = await client_event
            try:
                while message["type"] == "websocket.receive":
                    text = message.get("text")
                    await upstream.send(message["bytes"] if text is None else text)
                    message = await websocket.receive()
            except ConnectionClosed:
                return None
            return message

        async def target_to_client() -> None:
            # Returns when the target closed the connection, or when the client is gone
            try:
                async for message in upstream:
                    if isinstance(message, str):
                        await websocket.send_text(message)
                    else:
                        await websocket.send_bytes(message)
            except (ConnectionClosed, WebSocketDisconnect):
                pass

        from_client = asyncio.ensure_future(client_to_target())
        from_target = asyncio.ensure_future(target_to_client())
        try:
            done, _ = await asyncio.wait([from_client, from_target], return_when=asyncio.FIRST_COMPLETED)
        finally:
            from_client.cancel()
            from_target.cancel()
        # Let the canceled relay finish, and raise the error of a relay that failed
        await asyncio.wait([from_client, from_target])
        for relay in done:
            relay.result()
        disconnect = from_client.result() if from_client in done else None
        if disconnect or websocket.application_state != WebSocketState.CONNECTED:
            # The client closed the connection, or is gone without closing it
            disconnect = disconnect or {}
            await upstream.close(_get_close_code(disconnect.get("code", 1006)), disconnect.get("reason") or "")
        else:
            await websocket.close(_get_close_code(upstream.close_code), upstream.close_reason)

    def add_route(
        self,
        source: str,
        target: str,
        request_callback: Optional[callable] = None,
        response_callback: Optional[callable] = None,
        error_callback: Optional[callable] = None,
        endpoint_telemetry: Union[bool, dict] = True,
    ) -> Optional[Route]:
        if not self._in_subprocess:
            self.message_queue.put(
                {
                    "method": "add_route",
                    "kwargs": {
                        "source": source,
                        "target": target,
                        "request_callback": request_callback,
                        "response_callback": response_callback,
                        "error_callback": error_callback,
                        "endpoint_telemetry": endpoint_telemetry,
                    },
                }
            )
            return
        should_add_route = source not in self.routes
        previous_route = self.routes.get(source)
        if previous_route:
            previous_route.stop_endpoint_telemetry()
        self.routes[source] = Route(
            target,
            request_callback=request_callback,
            response_callback=response_callback,
            error_callback=error_callback,
            # A route that is replaced hands its session over: no session is left behind unclosed, and the
            # requests in flight on the previous route are not cut off
            session=previous_route.session if previous_route else self._create_session(),
        )
        if should_add_route:
            # The endpoints are plain coroutine functions whose only parameter is the request or the WebSocket.
            # FastAPI takes the value of any other parameter from the query string of the request, and its older
            # versions do not await a functools.partial of a coroutine function on Python 3.8 and 3.9
            async def http_endpoint(request: Request) -> Response:
                return await self.proxy(request, path=request.path_params.get("path"), source_path=source)

            async def websocket_endpoint(websocket: WebSocket) -> None:
                await self.proxy_websocket(websocket, source_path=source)

            for path in (source, source.rstrip("/") + "/{path:path}"):
                self.app.add_api_route(path, http_endpoint, methods=self.ALL_REST_METHODS)
                self.app.add_api_websocket_route(path, websocket_endpoint)
        # The route serves requests from here on: setting up its telemetry may call the server or fail
        if endpoint_telemetry is True:
            endpoint_telemetry = {}
        if endpoint_telemetry is not False:
            self.routes[source].set_endpoint_telemetry_args(**{"task_id": self._task_id, **endpoint_telemetry})
        if self._in_subprocess:
            self.routes[source].start_endpoint_telemetry()
        return self.routes[source]

    def remove_route(self, source: str) -> None:
        if not self._in_subprocess:
            self.message_queue.put({"method": "remove_route", "kwargs": {"source": source}})
            return
        route = self.routes.get(source)
        if route:
            route.stop_endpoint_telemetry()
        if source in self.routes:
            # we are not popping the key to prevent calling self.app.add_api_route multiple times
            # when self.add_route is called on the same source_path after removal
            self.routes[source] = None
        if route:
            # only now that no new request can pick the session up
            self._retire_session(route.session)

    def _create_app(self) -> None:
        self._in_subprocess = True
        self.app = FastAPI()
        if self._default_target:
            self._default_session = self._create_session()
            self._create_default_route()
            self._create_default_websocket_route()
        # Added last, which makes it the outermost middleware: it has to wrap the default route middleware as well
        self.app.add_middleware(_RequestExitStackMiddleware, proxy=self)

    def _start(self) -> None:
        self._create_app()
        for route in self.routes.values():
            route.start_endpoint_telemetry()
        threading.Thread(target=self._rpc_manager, daemon=True).start()
        uvicorn.run(
            self.app,
            port=self.port,
            host="0.0.0.0",
            workers=self.workers,
            log_level=self.log_level,
            access_log=self.access_log,
        )

    def _rpc_manager(self) -> None:
        while True:
            message = self.message_queue.get()
            try:
                if message["method"] == "add_route":
                    self.add_route(**message["kwargs"])
                elif message["method"] == "remove_route":
                    self.remove_route(**message["kwargs"])
            except Exception as e:
                # The thread must outlive a failing call: the routes added after it are served through it
                logging.getLogger("clearml.router").warning(
                    f"HttpRouter: {message['method']} of route {message['kwargs'].get('source')!r} failed: {e!r}"
                )

    def start(self) -> None:
        # On Linux the server process is forked, so it has the current task, the configuration and the
        # user's __main__ (the callbacks of the routes are passed to it by reference). Forkserver, the default
        # start method on Linux from Python 3.14 on, gives it none of these. Other platforms use their default
        # start method (spawn), where the endpoint telemetry fetches the task of the router by its id.
        context = multiprocessing.get_context("fork" if sys.platform.startswith("linux") else None)
        self.uvicorn_subprocess = context.Process(target=self._start)
        self.uvicorn_subprocess.start()

    def stop(self) -> None:
        if self.uvicorn_subprocess:
            self.uvicorn_subprocess.terminate()
            self.uvicorn_subprocess = None
