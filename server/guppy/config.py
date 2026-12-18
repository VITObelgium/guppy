import logging
import os
from dataclasses import dataclass

import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Database:
    type: str
    host: str
    user: str
    passwd: str
    db: str
    schema: str = 'guppy'


@dataclass(frozen=True)
class _Deploy:
    path: str
    content: str

    @property
    def api_prefix(self) -> str:
        return f"{self.path}/api"


@dataclass(frozen=True)
class _Guppy:
    size_limit: int


@dataclass(frozen=True)
class _Geoserver:
    username: str
    password: str


@dataclass(frozen=True)
class _Oidc:
    tenant_id: str
    client_id: str
    audience: str
    scopes: tuple[str, ...]
    authority: str
    discovery_url: str
    jwks_uri: str
    required_role: str
    leeway_seconds: int
    auth_disabled: bool


@dataclass(frozen=True)
class _Config:
    deploy: _Deploy
    database: _Database
    guppy: _Guppy
    geoserver: _Geoserver
    oidc: _Oidc


default_deploy_path: str = ''
default_content_path: str = '/content'


def sanitize_deploy_path(deploy_path: str) -> str:
    # Remove all leading and tailing slashes; an empty path means "deploy at the root"
    deploy_path = (deploy_path or '').strip('/')
    return '/' + deploy_path if deploy_path else ''


_OIDC_ENV_VARS = {
    'tenant_id': 'GUPPY_OIDC_TENANT_ID',
    'client_id': 'GUPPY_OIDC_CLIENT_ID',
    'audience': 'GUPPY_OIDC_AUDIENCE',
    'scopes': 'GUPPY_OIDC_SCOPES',
    'authority': 'GUPPY_OIDC_AUTHORITY',
    'discovery_url': 'GUPPY_OIDC_DISCOVERY_URL',
    'jwks_uri': 'GUPPY_OIDC_JWKS_URI',
    'required_role': 'GUPPY_OIDC_REQUIRED_ROLE',
    'leeway_seconds': 'GUPPY_OIDC_LEEWAY_SECONDS',
    'auth_disabled': 'GUPPY_AUTH_DISABLED',
}


def _oidc_values_from_env(env: dict) -> dict:
    return {key: env[var] for key, var in _OIDC_ENV_VARS.items() if var in env}


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('true', '1', 'yes')


def _parse_scopes(value) -> tuple[str, ...]:
    if not value:
        return ()
    if isinstance(value, str):
        return tuple(value.split())
    return tuple(str(scope).strip() for scope in value if str(scope).strip())


def _build_oidc(values: dict) -> _Oidc:
    def get(key: str) -> str:
        value = values.get(key)
        return str(value).strip() if value is not None else ''

    tenant_id = get('tenant_id')
    client_id = get('client_id')
    auth_disabled = _parse_bool(values.get('auth_disabled', False))

    if auth_disabled:
        logger.warning("AUTHENTICATION DISABLED — do not use in production")
    elif not tenant_id or not client_id:
        raise SystemExit("OIDC not configured: set GUPPY_OIDC_TENANT_ID and GUPPY_OIDC_CLIENT_ID (or GUPPY_AUTH_DISABLED=true for local development)")

    authority = get('authority') or (f"https://login.microsoftonline.com/{tenant_id}/v2.0" if tenant_id else '')
    discovery_url = get('discovery_url') or (f"{authority.rstrip('/')}/.well-known/openid-configuration" if authority else '')
    scopes = _parse_scopes(values.get('scopes')) or ((f"api://{client_id}/access_as_user",) if client_id else ())
    try:
        leeway_seconds = int(get('leeway_seconds') or 60)
    except ValueError:
        raise SystemExit("Invalid OIDC leeway_seconds '%s': must be an integer" % values.get('leeway_seconds'))

    return _Oidc(
        tenant_id=tenant_id,
        client_id=client_id,
        audience=get('audience') or client_id,
        scopes=scopes,
        authority=authority,
        discovery_url=discovery_url,
        jwks_uri=get('jwks_uri'),
        required_role=get('required_role'),
        leeway_seconds=leeway_seconds,
        auth_disabled=auth_disabled,
    )


def parse_config_file(config_file: str) -> _Config:
    logger.info(f"Parsing {config_file}...")
    try:
        yml_file = open(config_file, 'r')
    except IOError:
        logger.info(" not found")
        raise SystemExit("No usable config file found")
    with yml_file:
        yml_data = yaml.load(yml_file, Loader=yaml.SafeLoader)
    logger.info(" OK")
    yml_data['deploy'] = yml_data.get('deploy') or {}
    if 'path' not in yml_data['deploy']:
        yml_data['deploy']['path'] = default_deploy_path
    if 'content' not in yml_data['deploy']:
        yml_data['deploy']['content'] = default_content_path
    yml_data['deploy']['path'] = sanitize_deploy_path(yml_data['deploy']['path'])
    return _Config(
        deploy=_Deploy(
            path=yml_data['deploy']['path'],
            content=yml_data['deploy']['content']
        ),
        database=_Database(
            type=yml_data['database']['type'] if 'type' in yml_data['database'] else 'postgres',
            host=yml_data['database']['host'] if 'host' in yml_data['database'] else '',
            user=yml_data['database']['user'] if 'user' in yml_data['database'] else '',
            passwd=yml_data['database']['passwd'] if 'passwd' in yml_data['database'] else '',
            db=yml_data['database']['db'],
            schema=yml_data['database']['schema'] if 'schema' in yml_data['database'] else 'guppy',
        ),
        guppy=_Guppy(size_limit=int(float(yml_data['guppy']['size_limit'])) if 'guppy' in yml_data and 'size_limit' in yml_data['guppy'] else 10000),
        geoserver=_Geoserver(username=yml_data['geoserver']['username'] if 'geoserver' in yml_data and 'username' in yml_data['geoserver'] else '',
                             password=yml_data['geoserver']['password'] if 'geoserver' in yml_data and 'password' in yml_data['geoserver'] else ''),
        oidc=_build_oidc({**(yml_data.get('oidc') or {}), **_oidc_values_from_env(os.environ)}),
    )


config: _Config = None
# The docker way to configure containers is by using environment variables
guppy_env_vars = {k: v for k, v in os.environ.items() if k.startswith('GUPPY_')}
if guppy_env_vars:
    if 'GUPPY_CONFIG_FILE' in guppy_env_vars:
        config = parse_config_file(guppy_env_vars['GUPPY_CONFIG_FILE'])
    else:
        if 'GUPPY_DATABASE_PASSWD_FILE' in guppy_env_vars:
            try:
                with open(guppy_env_vars['GUPPY_DATABASE_PASSWD_FILE']) as f:
                    guppy_env_vars['GUPPY_DATABASE_PASSWD'] = f.readline().strip()
            except IOError:
                raise SystemExit("Password file '%s' not found!" % guppy_env_vars['GUPPY_DATABASE_PASSWD_FILE'])
        if 'GUPPY_GEOSERVER_PASSWD_FILE' in guppy_env_vars:
            try:
                with open(guppy_env_vars['GUPPY_GEOSERVER_PASSWD_FILE']) as f:
                    guppy_env_vars['GUPPY_GEOSERVER_PASSWD'] = f.readline().strip()
            except IOError:
                raise SystemExit("Password file '%s' not found!" % guppy_env_vars['GUPPY_GEOSERVER_PASSWD_FILE'])
        if 'GUPPY_DEPLOY_PATH' not in guppy_env_vars:
            guppy_env_vars['GUPPY_DEPLOY_PATH'] = default_deploy_path
        if 'GUPPY_CONTENT_PATH' not in guppy_env_vars:
            guppy_env_vars['GUPPY_CONTENT_PATH'] = default_content_path
        guppy_env_vars['GUPPY_DEPLOY_PATH'] = sanitize_deploy_path(guppy_env_vars['GUPPY_DEPLOY_PATH'])
        try:
            config = _Config(
                deploy=_Deploy(
                    path=guppy_env_vars['GUPPY_DEPLOY_PATH'],
                    content=guppy_env_vars['GUPPY_CONTENT_PATH'],
                ),
                database=_Database(
                    type=guppy_env_vars['GUPPY_DATABASE_TYPE'] if 'GUPPY_DATABASE_TYPE' in guppy_env_vars else 'sqlite',
                    host=guppy_env_vars['GUPPY_DATABASE_HOST'] if 'GUPPY_DATABASE_HOST' in guppy_env_vars else '',
                    user=guppy_env_vars['GUPPY_DATABASE_USER'] if 'GUPPY_DATABASE_USER' in guppy_env_vars else '',
                    passwd=guppy_env_vars['GUPPY_DATABASE_PASSWD'] if 'GUPPY_DATABASE_PASSWD' in guppy_env_vars else '',
                    db=guppy_env_vars['GUPPY_DATABASE_DB'],
                    schema=guppy_env_vars['GUPPY_DATABASE_SCHEMA'] if 'GUPPY_DATABASE_SCHEMA' in guppy_env_vars else 'guppy',
                ),
                guppy=_Guppy(size_limit=int(float(guppy_env_vars['GUPPY_SIZE_LIMIT'])) if 'GUPPY_SIZE_LIMIT' in guppy_env_vars else 10000),
                geoserver=_Geoserver(username=guppy_env_vars['GUPPY_GEOSERVER_USER'] if 'GUPPY_GEOSERVER_USER' in guppy_env_vars else '',
                                     password=guppy_env_vars['GUPPY_GEOSERVER_PASSWD'] if 'GUPPY_GEOSERVER_PASSWD' in guppy_env_vars else ''),
                oidc=_build_oidc(_oidc_values_from_env(guppy_env_vars)),
            )
        except KeyError as key_error:
            raise SystemExit("Environment variable '%s' not found!" % key_error)
else:
    # No environment variables declared, read marvin config file
    try:
        config = parse_config_file("/etc/marvin/guppy.yml")
    except SystemExit:
        # Marvin config file not found, running in dev, read local config file
        config = parse_config_file("config.yml")
