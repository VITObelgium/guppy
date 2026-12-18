import logging
import threading

import jwt
import requests
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from guppy.config import config as cfg

logger = logging.getLogger(__name__)

bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="EntraIdBearer",
    description="Entra ID access token (v2) for this API",
)

_jwks_client: jwt.PyJWKClient | None = None
_jwks_lock = threading.Lock()

# OpenAPI documentation for the failure modes of require_auth
AUTH_RESPONSES = {
    401: {"description": "Missing, invalid or expired bearer token"},
    403: {"description": "Valid token without the required app role"},
    503: {"description": "Signing keys of the identity provider could not be retrieved"},
}


class AuthUnavailableError(Exception):
    """The identity provider's discovery document or signing keys could not be retrieved."""


def _resolve_jwks_uri() -> str:
    if cfg.oidc.jwks_uri:
        return cfg.oidc.jwks_uri
    try:
        response = requests.get(cfg.oidc.discovery_url, timeout=10)
        response.raise_for_status()
        jwks_uri = response.json().get("jwks_uri")
    except (requests.RequestException, ValueError) as e:
        raise AuthUnavailableError(f"Unable to load OIDC discovery document from {cfg.oidc.discovery_url}: {e}") from e
    if not jwks_uri:
        raise AuthUnavailableError(f"OIDC discovery document at {cfg.oidc.discovery_url} has no jwks_uri")
    return jwks_uri


def _get_jwks_client() -> jwt.PyJWKClient:
    global _jwks_client
    if _jwks_client is None:
        with _jwks_lock:
            if _jwks_client is None:
                jwks_uri = _resolve_jwks_uri()
                try:
                    # PyJWKClient refetches the key set (rate limited) when it sees an unknown 'kid', which covers key rotation
                    _jwks_client = jwt.PyJWKClient(jwks_uri, cache_keys=True, timeout=10)
                except jwt.PyJWKClientError as e:
                    raise AuthUnavailableError(f"Invalid JWKS URI {jwks_uri}: {e}") from e
    return _jwks_client


def _get_signing_key(token: str) -> jwt.PyJWK:
    client = _get_jwks_client()
    try:
        # Served from cache when fresh; any failure here is server side, not a problem with the token
        client.get_signing_keys()
    except jwt.PyJWTError as e:
        raise AuthUnavailableError(f"Unable to load signing keys from {client.uri}: {e}") from e
    return client.get_signing_key_from_jwt(token)


def verify_token(token: str) -> dict:
    """
    Validates an Entra ID v2 access token and returns its claims.

    Raises:
        jwt.PyJWTError: The token is malformed, expired, not signed by the tenant or not issued for this API.
        AuthUnavailableError / jwt.PyJWKClientConnectionError: The signing keys could not be retrieved.
    """
    signing_key = _get_signing_key(token)
    claims = jwt.decode(
        token,
        signing_key.key,
        algorithms=["RS256"],
        audience=cfg.oidc.audience,
        issuer=cfg.oidc.authority,
        leeway=cfg.oidc.leeway_seconds,
        options={"require": ["exp", "iat", "iss", "aud"]},
    )
    if str(claims.get("tid", "")).lower() != cfg.oidc.tenant_id.lower():
        raise jwt.InvalidTokenError("Token was issued by a different tenant")
    return claims


def require_auth(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme)) -> dict | None:
    """
    FastAPI dependency guarding sensitive endpoints with an Entra ID bearer token.

    Returns the token claims, or None when authentication is disabled.
    """
    if cfg.oidc.auth_disabled:
        return None

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        claims = verify_token(credentials.credentials)
    except (AuthUnavailableError, jwt.PyJWKClientConnectionError) as e:
        logger.error(f"Token verification unavailable: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service unavailable",
        )
    except jwt.PyJWTError as e:
        logger.info(f"Rejected access token: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )

    required_role = cfg.oidc.required_role
    if required_role and required_role not in (claims.get("roles") or []):
        logger.info(f"Access denied for oid={claims.get('oid')}: missing role '{required_role}'")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient permissions",
            headers={"WWW-Authenticate": 'Bearer error="insufficient_scope"'},
        )

    logger.debug(f"Authenticated oid={claims.get('oid')} preferred_username={claims.get('preferred_username')}")
    return claims
