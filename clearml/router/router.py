from typing import Optional, Callable, Dict, Union, List, Any  # noqa

from fastapi import Request, Response  # noqa

from .proxy import HttpProxy


class HttpRouter:
    """
    An HttpRouter manages HTTP routing for an application: it creates, deploys, and manages local and
    external endpoints, and configures a local proxy for traffic routing.

    The local proxy routes WebSocket connections the same way it routes HTTP requests. This requires
    the ``websockets`` package, which is installed with ``pip install clearml[router]``.

    Example usage:

    .. code-block:: py

        def request_callback(request, persistent_state):
            persistent_state["last_request_time"] = time.time()

        def response_callback(response, request, persistent_state):
            print("Latency:", time.time() - persistent_state["last_request_time"])
            if urllib.parse.urlparse(str(request.url).rstrip("/")).path == "/modify":
                new_content = response.body.replace(b"modify", b"modified")
                headers = copy.deepcopy(response.headers)
                headers["Content-Length"] = str(len(new_content))
                return Response(status_code=response.status_code, headers=headers, content=new_content)

        router = Task.current_task().get_http_router()
        router.set_local_proxy_parameters(incoming_port=9000)
        router.create_local_route(
            source="/",
            target="http://localhost:8000",
            request_callback=request_callback,
            response_callback=response_callback,
            endpoint_telemetry={"model": "MyModel"}
        )
        router.deploy(wait=True)

    """

    _instance = None

    def __init__(self, task: Any) -> None:
        """
        Do not use directly. Use ``Task.get_http_router()`` instead.
        """
        self._task = task
        self._external_endpoint_port = None
        self._proxy = None
        self._proxy_params = {"port": HttpProxy.DEFAULT_PORT, "access_log": True}

    def set_local_proxy_parameters(
        self,
        incoming_port: Optional[int] = None,
        default_target: Optional[str] = None,
        log_level: Optional[str] = None,
        access_log: bool = True,
        enable_streaming: bool = True,
        max_connections: Optional[int] = None,
        max_keepalive_connections: Optional[int] = None,
        pool_timeout: Optional[float] = None,
    ) -> None:
        """
        Set the parameters with which the local proxy is initialized.

        :param incoming_port: The incoming port of the proxy.
        :param default_target: If ``None``, no default target is set. Otherwise, route all traffic
            (HTTP requests and WebSocket connections) that doesn't match a local route created via
            ``create_local_route()`` to this target.
        :param log_level: Python log level for the proxy, one of:
            'critical', 'error', 'warning', 'info', 'debug', 'trace'.
        :param access_log: If ``True``, enable the access log. If ``False``, disable it.
        :param enable_streaming: If ``True``, enable streaming of responses with the ``transfer-encoding``
            header set. If ``False``, no response will be streamed.
        :param max_connections: The maximum number of requests the proxy forwards at the same time, each over
            its own connection, to the target of each local route (and to ``default_target``). A request over
            this limit waits for a free connection for up to ``pool_timeout`` seconds. Must be at least ``1``,
            or ``-1`` for no limit. Every request in flight holds two file descriptors (the client's socket and
            the target's): before raising the limit or removing it, check the open files limit of the process
            (``ulimit -n``) as described next to ``sdk.router.max_connections`` in the configuration file.
            If ``None`` (default), use the ``CLEARML_ROUTER_MAX_CONNECTIONS`` environment variable if set,
            otherwise ``sdk.router.max_connections`` from the configuration file (200 by default).
        :param max_keepalive_connections: The maximum number of idle connections the proxy keeps open to
            a target for reuse. ``0`` means no idle connection is kept (connections are never reused),
            ``-1`` means no limit. Large values slow the proxy down when a burst of requests arrives.
            If ``None`` (default), use the ``CLEARML_ROUTER_MAX_KEEPALIVE_CONNECTIONS`` environment variable
            if set, otherwise ``sdk.router.max_keepalive_connections`` from the configuration file
            (20 by default).
        :param pool_timeout: The number of seconds a request waits for a free connection when
            ``max_connections`` requests are already being forwarded to its target. After that the proxy answers
            the request with ``503 Service Unavailable`` and logs a warning. ``0`` means requests never wait,
            ``-1`` means no limit (requests wait for as long as it takes, as the proxy used to do).
            If ``None`` (default), use the ``CLEARML_ROUTER_POOL_TIMEOUT`` environment variable if set,
            otherwise ``sdk.router.pool_timeout`` from the configuration file (30 seconds by default).

        An invalid value in any of the last three parameters, in their environment variables or in the
        configuration file raises a ``ValueError`` when the local proxy is started.
        """
        self._proxy_params["port"] = incoming_port or HttpProxy.DEFAULT_PORT
        self._proxy_params["default_target"] = default_target
        self._proxy_params["log_level"] = log_level
        self._proxy_params["access_log"] = access_log
        self._proxy_params["enable_streaming"] = enable_streaming
        self._proxy_params["max_connections"] = max_connections
        self._proxy_params["max_keepalive_connections"] = max_keepalive_connections
        self._proxy_params["pool_timeout"] = pool_timeout

    def start_local_proxy(self) -> None:
        """
        Start the local proxy without deploying the router, i.e. requesting an external endpoint.
        """
        if self._proxy is None:
            self._proxy = HttpProxy(task_id=self._task.id if self._task is not None else None, **self._proxy_params)

    def create_local_route(
        self,
        source: str,
        target: str,
        request_callback: Callable[[Request], Dict] = None,
        response_callback: Callable[[Response, Request], Dict] = None,
        endpoint_telemetry: Union[bool, Dict] = True,
        error_callback: Callable[[Request, Exception], Dict] = None,
    ) -> None:
        """
        Create a local route from a source to a target through a proxy. If no proxy instance
        exists, one is automatically created.
        This function enables routing traffic between the source and target endpoints, optionally
        allowing custom callbacks to handle requests and responses or to gather telemetry data
        at the endpoint.
        To customize proxy parameters, use the ``HttpRouter.set_local_proxy_parameters()`` method.
        By default, the proxy binds to port 9000 for incoming requests.

        WebSocket connections to the source are routed to the target as well: the proxy opens a connection
        to the target for each client and relays the messages in both directions, until one side closes
        the connection. The target answers the opening handshake: the subprotocol it selects, or the HTTP
        response it rejects the connection with, is returned to the client. ``request_callback``,
        ``response_callback`` and ``error_callback`` are called for HTTP requests only, not for WebSocket
        connections. If endpoint telemetry is enabled, opening a WebSocket connection counts as one request.

        :param source: The source path for routing the traffic. For example, ``/`` will intercept
            all the traffic sent to the proxy, while ``/example`` will only intercept the calls
            that have ``/example`` as the path prefix.
        :param target: The target URL where the intercepted traffic is routed. WebSocket connections
            are opened to the same address, with the ``ws`` scheme for an ``http`` URL and ``wss`` for
            an ``https`` one.
        :param request_callback: A function used to process each request before it is forwarded to the target.
            The callback must have the following parameters:

            - ``request`` - The intercepted FastAPI request.
            - ``persistent_state`` - A dictionary meant to be used as a caching utility object.

            Shared with ``response_callback`` and ``error_callback``.
            The callback can return a FastAPI Request, in which case this request will be forwarded to the target.
        :param response_callback: A function used to process each response before it is returned by the proxy.
            The callback must have the following parameters:

            - ``response`` - The FastAPI response.
            - ``request`` - The FastAPI request (after being preprocessed by the proxy).
            - ``persistent_state`` - A dictionary meant to be used as a caching utility object.
            Shared with ``request_callback`` and ``error_callback``.
            The callback can return a FastAPI Response, in which case this response will be forwarded.
        :param endpoint_telemetry: If ``True``, enable endpoint telemetry. If ``False``, disable it.
            If a dictionary is passed, enable endpoint telemetry with custom parameters.
            The parameters are:

            - ``endpoint_url`` - URL to the endpoint, mandatory if no external URL has been requested.
            - ``endpoint_name`` - Name of the endpoint.
            - ``model_name`` - Name of the model served by the endpoint.
            - ``model`` - Referenced model.
            - ``model_url`` - URL to the model.
            - ``model_source`` - Source of the model.
            - ``model_version`` - The model's version.
            - ``app_id`` - App ID, if used inside a ClearML app.
            - ``app_instance`` - The ID of the instance the ClearML app is running.
            - ``tags`` - ClearML tags.
            - ``system_tags`` - ClearML system tags.
            - ``container_id`` - Container ID, should be unique.
            - ``input_size`` - The input size expected by the model.
            - ``input_type`` - The input type expected by the model/endpoint.
            - ``report_statistics`` - Whether to report endpoint statistics.
        :param error_callback: Callback to be called on request error.
            The callback must have the following parameters:

            - ``request`` - The FastAPI request which caused the error.
            - ``error`` - An exception which indicates which error occurred.
            - ``persistent_state`` - A dictionary meant to be used as a caching utility object.

            Shared with ``request_callback`` and ``response_callback``.
        """
        self.start_local_proxy()
        self._proxy.add_route(
            source,
            target,
            request_callback=request_callback,
            response_callback=response_callback,
            endpoint_telemetry=endpoint_telemetry,
            error_callback=error_callback,
        )

    def remove_local_route(self, source: str) -> None:
        """
        Remove a local route. If endpoint telemetry is enabled for that route, disable it.

        :param source: The source path used to route the traffic; the route matching this path is removed.
        """
        if self._proxy:
            self._proxy.remove_route(source)

    def deploy(
        self,
        wait: bool = False,
        wait_interval_seconds: float = 3.0,
        wait_timeout_seconds: float = 90.0,
        static_route: Optional[str] = None
    ) -> Optional[Dict]:
        """
        Start the local HTTP proxy and request an external endpoint for an application.

        By default, the incoming port bound by the proxy is 9000. To customize the proxy parameters, use
        ``HttpRouter.set_local_proxy_parameters()``. To create local routes through the proxy, use
        ``HttpRouter.create_local_route()``.

        :param wait: If ``True``, wait for the endpoint to be assigned (default ``False``).
        :param wait_interval_seconds: The poll frequency when waiting for the endpoint.
        :param wait_timeout_seconds: If this timeout is exceeded while waiting for the endpoint,
            the method will no longer wait and ``None`` will be returned.
        :param static_route: The static route name (not the route path).
            When set, the external endpoint requested will use this route
            instead of generating it based on the task ID. Useful for creating
            persistent, load balanced routes.

        :return: If ``wait`` is ``False``, this method returns ``None``. If ``wait`` is ``True`` but no endpoint
            could be found before timing out, this method also returns ``None``. Otherwise, it returns a
            dictionary containing the following values:

            - ``endpoint`` - raw endpoint. One might need to authenticate in order to use this endpoint
            - ``browser_endpoint`` - endpoint to be used in browser. Authentication will be handled via the browser
            - ``port`` - the port exposed by the application
            - ``protocol`` - the protocol used by the endpoint
        """
        self.start_local_proxy()
        return self._task.request_external_endpoint(
            port=self._proxy.port,
            protocol="http",
            wait=wait,
            wait_interval_seconds=wait_interval_seconds,
            wait_timeout_seconds=wait_timeout_seconds,
            static_route=static_route
        )

    def wait_for_external_endpoint(
        self,
        wait_interval_seconds: float = 3.0,
        wait_timeout_seconds: float = 90.0,
    ) -> Optional[Dict]:
        """
        Wait for an external endpoint to be assigned.

        :param wait_interval_seconds: The poll frequency when waiting for the endpoint.
        :param wait_timeout_seconds: If this timeout is exceeded while waiting for the endpoint,
            the method will no longer wait.

        :return: If no endpoint could be found while waiting, this method returns ``None``. Otherwise, it
            returns a dictionary containing the following values:

            - ``endpoint`` - raw endpoint. One might need to authenticate in order to use this endpoint
            - ``browser_endpoint`` - endpoint to be used in browser. Authentication will be handled via the browser
            - ``port`` - the port exposed by the application
            - ``protocol`` - the protocol used by the endpoint
        """
        return self._task.wait_for_external_endpoint(
            protocol="http",
            wait_interval_seconds=wait_interval_seconds,
            wait_timeout_seconds=wait_timeout_seconds,
        )

    def list_external_endpoints(self) -> List[Dict]:
        """
        List all external endpoints assigned.

        :return: A list of dictionaries. Each dictionary contains the following values:

            - ``endpoint`` - raw endpoint. One might need to authenticate in order to use this endpoint
            - ``browser_endpoint`` - endpoint to be used in browser. Authentication will be handled via the browser
            - ``port`` - the port exposed by the application
            - ``protocol`` - the protocol used by the endpoint
        """
        return self._task.list_external_endpoints(protocol="http")
