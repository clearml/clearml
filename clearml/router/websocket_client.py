"""
Opens the WebSocket connections of the router proxy to the targets of its routes.
This is the only module that depends on the API of the ``websockets`` package.
"""
import inspect
import re
from typing import Any, List, Optional, Tuple

import httpx

try:
    # The client that the installed version of websockets uses by default. It was replaced in version 14
    # by one with a few differences, told apart below by the arguments it accepts
    from websockets import connect as _connect
    from websockets.exceptions import ConnectionClosed, InvalidHandshake

    _CONNECT_ARGUMENTS = inspect.signature(_connect).parameters
except ImportError:
    # The proxy serves HTTP without the websockets package: it is only needed once a WebSocket connection
    # is forwarded. As empty tuples, the exceptions match nothing in an ``except`` clause
    _connect = None
    ConnectionClosed = InvalidHandshake = ()
    _CONNECT_ARGUMENTS = ()

# Headers of the client's opening handshake that describe its connection to the proxy. The connection to
# the target is negotiated separately, so these are set again by the websockets package
_HANDSHAKE_HEADERS = frozenset(
    (
        "host",
        "connection",
        "upgrade",
        "sec-websocket-key",
        "sec-websocket-version",
        "sec-websocket-extensions",
        "sec-websocket-protocol",
    )
)

# A Host header is forwarded to the target only when it is a plain "host" or "host:port". It becomes part
# of the URL requested from the target, where any other character could change the path or the query
_HOST_HEADER = re.compile(r"(?:[A-Za-z0-9._-]+|\[[0-9A-Fa-f:.]+\])(?::(?P<port>[0-9]{1,5}))?")


class WebSocketRejected(Exception):
    """
    The target answered the opening handshake with an HTTP response instead of accepting the connection.
    """

    def __init__(self, status_code: int, body: bytes = b"", content_type: Optional[str] = None) -> None:
        super().__init__("The target rejected the WebSocket connection: HTTP {}".format(status_code))
        self.status_code = status_code
        self.body = body
        self.content_type = content_type


async def connect_websocket(url: str, headers: List[Tuple[str, str]], subprotocols: List[str]) -> Any:
    """
    Open a WebSocket connection to a target of the proxy, on behalf of a client of the proxy.

    :param url: URL of the target, query string included. ``http`` and ``https`` URLs are connected to
        as ``ws`` and ``wss``.
    :param headers: Headers of the opening handshake sent by the client. They are sent to the target,
        except for those that describe the client's own connection to the proxy.
    :param subprotocols: Subprotocols offered by the client, offered in turn to the target.

    :return: The connection of the ``websockets`` package. Depending on the installed version it is
        a ``ClientConnection`` or a ``WebSocketClientProtocol``, which the proxy uses in the same way.
    :raise WebSocketRejected: If the target rejected the connection with an HTTP response.
    """
    if _connect is None:
        raise RuntimeError(
            "Forwarding WebSocket connections requires the 'websockets' package: pip install clearml[router]"
        )
    target = httpx.URL(url)
    secure = target.scheme in ("https", "wss")
    arguments = {
        "subprotocols": subprotocols or None,
        # The client decides how long it waits for the target to accept the connection
        "open_timeout": None,
        # The messages of the target are relayed whatever their size: the default limit is 1 MiB
        "max_size": None,
        # Only the client and the target check each other's liveness: a ping sent by the proxy would close
        # the connection to a target that is alive but too busy to answer in time
        "ping_interval": None,
        # Targets are usually on the same host, where compressing messages only costs CPU time
        "compression": None,
    }
    # The argument for the headers was renamed in version 14 of websockets
    headers_argument = "additional_headers" if "additional_headers" in _CONNECT_ARGUMENTS else "extra_headers"
    arguments[headers_argument] = [
        (name, value) for name, value in headers if name.lower() not in _HANDSHAKE_HEADERS
    ]
    if "proxy" in _CONNECT_ARGUMENTS:
        # Since version 15, websockets connects through the proxy server set in the environment unless
        # told otherwise. A target is always connected to directly
        arguments["proxy"] = None
    netloc = target.netloc.decode("ascii")
    host = next((value for name, value in headers if name.lower() == "host"), "")
    host_match = _HOST_HEADER.fullmatch(host)
    if host_match and int(host_match.group("port") or 0) <= 65535:
        # Forward the Host header of the client, as done for HTTP requests. The websockets package takes
        # the header from the URL, so the URL is given the client's host and the connection is opened
        # to the address of the target explicitly
        netloc = host
        arguments["host"] = target.host
        arguments["port"] = target.port or (443 if secure else 80)
        if secure:
            arguments["server_hostname"] = target.host
    if target.userinfo:
        netloc = "{}@{}".format(target.userinfo.decode("ascii"), netloc)
    uri = "{}://{}{}".format("wss" if secure else "ws", netloc, target.raw_path.decode("ascii"))
    try:
        return await _connect(uri, **arguments)
    except InvalidHandshake as e:
        rejection = _get_rejection(e)
        if rejection is None:
            raise
        raise rejection from e


def _get_rejection(error: Exception) -> Optional[WebSocketRejected]:
    """
    Return the HTTP response a target rejected the handshake with, None if the handshake failed otherwise.
    """
    # websockets 14 and above: InvalidStatus carries the whole response
    response = getattr(error, "response", None)
    if response is not None:
        content_type = response.headers.get("Content-Type")
        return WebSocketRejected(response.status_code, bytes(response.body or b""), content_type)
    # older versions: InvalidStatusCode carries the status code, the body of the response is not read
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        return WebSocketRejected(status_code)
    return None
