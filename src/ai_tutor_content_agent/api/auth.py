"""Validate HTTP listener settings and authenticate Bearer requests."""

from collections.abc import Callable
from ipaddress import ip_address
from secrets import compare_digest

from fastapi import Request
from fastapi.security import HTTPBearer
from fastapi.security.utils import get_authorization_scheme_param

bearer_scheme = HTTPBearer(auto_error=False, scheme_name="HTTPBearer")


def validate_bearer_token(token: str) -> str:
    """Require a non-empty token made of visible ASCII characters."""
    if not token or not all("!" <= char <= "~" for char in token):
        raise ValueError("Bearer token must contain visible ASCII characters without spaces")
    return token


def is_loopback_host(host: str) -> bool:
    """Recognize localhost and numeric loopback addresses."""
    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def bearer_validator(token: str) -> Callable[[Request], bool]:
    """Build a header-only validator using the app's configured Bearer token."""
    expected = validate_bearer_token(token).encode("ascii")

    def authenticate(request: Request) -> bool:
        scheme, credentials = get_authorization_scheme_param(request.headers.get("Authorization"))
        return scheme.lower() == "bearer" and compare_digest(credentials.encode("utf-8"), expected)

    return authenticate
