from fastapi import APIRouter

from guppy.config import config as cfg
from guppy.db.schemas import AuthConfigResponse

router = APIRouter(
    prefix="/auth",
    tags=["auth"]
)


@router.get("/config", response_model=AuthConfigResponse, description="Public OIDC settings the admin UI needs to sign users in and request an access token for this API.")
def get_auth_config():
    return AuthConfigResponse(
        client_id=cfg.oidc.client_id,
        tenant_id=cfg.oidc.tenant_id,
        authority=cfg.oidc.authority,
        scopes=list(cfg.oidc.scopes),
        auth_disabled=cfg.oidc.auth_disabled,
    )
