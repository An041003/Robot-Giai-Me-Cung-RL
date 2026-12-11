"""Small HTTP cleanup AFTER STOP, never a prerequisite for stopping motion."""
from http.server import BaseHTTPRequestHandler


def discard_stop_body(handler: BaseHTTPRequestHandler) -> None:
    """Drain small normal POST bodies to avoid TCP resets with unread data.

    The caller must already have issued STOP. Never parse JSON here; bound both
    size and wait so missing/malformed data cannot hold a request worker forever.
    """
    previous_timeout = handler.connection.gettimeout()
    try:
        length = int(handler.headers.get('Content-Length', '0'))
        if 0 < length <= 4096:
            handler.connection.settimeout(.1)
            handler.rfile.read(length)
    except (ValueError, OSError):
        pass
    finally:
        handler.connection.settimeout(previous_timeout)
