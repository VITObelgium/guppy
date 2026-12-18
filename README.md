<img src=".github/splash.png" alt="Guppy, A Python web API for easy geospatial analysis of raster data" />

## Quickstart

Assuming Docker and docker-compose are installed on your system, you can start the Guppy server with the following commands:

```bash
cd server
docker-compose up
```

Then interact with the API at http://localhost:8080/api/docs

The docker-compose setup runs with `GUPPY_AUTH_DISABLED=true`, so the guarded endpoints accept requests without a
token. This is for local development only; see [Authentication (Entra ID)](#authentication-entra-id) for any shared
or production deployment.

## Installation

Instead of using the docker-compose file, you can also run the Guppy server locally.
This allows you to run the server in a development environment and to make changes to the code.

### Conda environment

Ensure miniconda is installed on your system. If not, download and install it from [here](https://docs.conda.io/en/latest/miniconda.html).

```bash
conda env create --file environment.yml
```

## Usage

### Configuration


#### Configuration file: `config.yml`

Create a configuration file in the directory `server` named `config.yml` with the following content. Adjust for your specific setup.
minimal yaml (local development without authentication):

```yaml
# ./server/config.yml
database:
  type: sqlite
  db: guppy.sqlite
deploy:
  content: /content
oidc:
  auth_disabled: true
```

full yaml:

```yaml
database:
  type: sqlite
  db: guppy.sqlite
deploy:
  path: guppy      # optional base path, default empty (API served at /api)
  content: /content
guppy:
  size_limit: 2510000000
geoserver:
  username: geoserver_account
  password: geoserver_password
oidc:
  tenant_id: 00000000-0000-0000-0000-000000000000
  client_id: 11111111-1111-1111-1111-111111111111
  # Optional, defaults shown
  # audience: <client_id>
  # scopes: [api://<client_id>/access_as_user]
  # authority: https://login.microsoftonline.com/<tenant_id>/v2.0
  # discovery_url: <authority>/.well-known/openid-configuration
  # jwks_uri: <taken from the discovery document>
  # required_role: Guppy.Admin   # empty = any valid token is accepted
  # leeway_seconds: 60
  # auth_disabled: false
```

The whole `deploy` section is optional. `deploy.path` is a base path in front of every route: with `path: guppy` the
API is served at `/guppy/api` and the docs at `/guppy/api/docs`.

if you prefer a postgresql database change the database section to:

```yaml
database:
  host: example-host.vito.be
  user: johndoe
  passwd: top-secret-password
  db: guppy
```

For PostgreSQL, the database must already exist. On startup, Guppy creates the
configured schema (default `guppy`) and missing tables; the database user needs
permission to create the schema if it does not exist. Set `database.schema` in
the configuration file or `GUPPY_DATABASE_SCHEMA` in the environment to use a
different schema.

#### Configuration via environment variables

Alternatively, you can set the configuration via environment variables.
Setting any `GUPPY_*` variable switches to environment-only configuration, unless `GUPPY_CONFIG_FILE` is set. In that
case the configuration file is used and only the `GUPPY_OIDC_*` and `GUPPY_AUTH_DISABLED` variables override its
`oidc` section.

The following environment variables are available:

| Environment variable        | Description                                                      |
|-----------------------------|------------------------------------------------------------------|
| GUPPY_CONFIG_FILE           | Path to the configuration file                                   |
| GUPPY_DEPLOY_PATH           | Optional base path in front of all routes. default: empty        |
| GUPPY_CONTENT_PATH          | Path of the content directory. default: /content                 |
| GUPPY_SIZE_LIMIT            | Maximum input area size in m² for stats/data calls               |
| GUPPY_DATABASE_TYPE         | Database type (sqlite, postgres) default: sqlite                 |
| GUPPY_DATABASE_HOST         | Database host                                                    |
| **GUPPY_DATABASE_DB**       | Database name OR path to Sqlite file.                            |
| GUPPY_DATABASE_SCHEMA       | PostgreSQL schema name (default: guppy)                          |
| GUPPY_DATABASE_USER         | Database user                                                    |
| GUPPY_DATABASE_PASSWD       | Database password                                                |
| GUPPY_DATABASE_PASSWD_FILE  | Path to a file containing the database password                  |
| GUPPY_GEOSERVER_USER        | GeoServer account username                                       |
| GUPPY_GEOSERVER_PASSWD      | GeoServer account password                                       |
| GUPPY_GEOSERVER_PASSWD_FILE | Path to a file containing the password for the GeoServer account |
| **GUPPY_OIDC_TENANT_ID**    | Entra ID tenant ID (GUID). Required unless auth is disabled      |
| **GUPPY_OIDC_CLIENT_ID**    | Client ID of the app registration. Required unless auth is disabled |
| GUPPY_OIDC_AUDIENCE         | Expected `aud` claim. default: client ID                         |
| GUPPY_OIDC_SCOPES           | Space-separated scopes for clients. default: `api://<client-id>/access_as_user` |
| GUPPY_OIDC_AUTHORITY        | Authority, also the expected `iss`. default: `https://login.microsoftonline.com/<tenant-id>/v2.0` |
| GUPPY_OIDC_DISCOVERY_URL    | OpenID discovery document. default: `<authority>/.well-known/openid-configuration` |
| GUPPY_OIDC_JWKS_URI         | Signing keys URL; skips discovery when set                       |
| GUPPY_OIDC_REQUIRED_ROLE    | App role required in the `roles` claim. default: empty (any valid token) |
| GUPPY_OIDC_LEEWAY_SECONDS   | Clock-skew tolerance in seconds. default: 60                     |
| GUPPY_AUTH_DISABLED         | `true` disables token verification. Local development only. default: false |

bold items are mandatory for correct working of the server.
### Start server

```bash
# activate conda environment
conda activate guppy

# change directory to 'server'
cd server

# start server using defaults
PYTHONPATH=. python guppy/server.py
```

Your empty Guppy server is available at http://127.0.0.1:5000/api/docs

Run the server with reload option to automatically restart the server when changes are made to the code.

```bash
python -m uvicorn guppy.server:app --reload --port 5000 --host 0.0.0.0
```

## Admin UI

The server no longer renders HTML pages. The admin UI is a separate React single-page application hosted at
`{deploy}/admin`. It reads its sign-in settings from `GET {deploy}/api/auth/config` and calls the guarded endpoints
with an `Authorization: Bearer <token>` header.

## Authentication (Entra ID)

Guppy validates Microsoft Entra ID (v2) access tokens on a small set of sensitive endpoints. All other endpoints stay
public. No client secret is needed; tokens are verified with the public signing keys of the tenant.

### App registration

A single app registration is shared by the admin SPA and the API:

1. Register an application in Entra ID and note the **Application (client) ID** and **Directory (tenant) ID**.
2. *Authentication*: add the **Single-page application** platform with the redirect URIs of the admin UI
   (e.g. `https://example.com/guppy/admin`).
3. *Expose an API*: set the Application ID URI to `api://<client-id>` and add the scope `access_as_user`.
4. *Manifest*: set `requestedAccessTokenVersion` to `2` (`accessTokenAcceptedVersion` in the legacy manifest).
   Guppy only accepts v2 tokens.
5. Optional: create an app role (e.g. `Guppy.Admin`), assign it to users or groups, enable
   **Assignment required** on the enterprise application and set `GUPPY_OIDC_REQUIRED_ROLE` to the role value.

Configure Guppy with `GUPPY_OIDC_TENANT_ID` and `GUPPY_OIDC_CLIENT_ID` (or the `oidc` section of `config.yml`).
The tenant ID must be the GUID, not a domain name, because it has to match the `iss` and `tid` claims of the token.
The server refuses to start when these are missing, unless authentication is disabled.

### Guarded endpoints

| Method | Path                               |
|--------|------------------------------------|
| POST   | `{deploy}/api/upload`              |
| GET    | `{deploy}/api/{layer_name}/generate_db` |
| POST   | `{deploy}/api/layer`               |
| PUT    | `{deploy}/api/layer/{layerName}`   |
| DELETE | `{deploy}/api/layer/{layerName}`   |
| GET    | `{deploy}/api/cache/clear`         |
| GET    | `{deploy}/api/tilestats`           |
| GET    | `{deploy}/api/tilestatsgpkg`       |
| DELETE | `{deploy}/api/layers/delete`       |

Responses of a guarded endpoint:

| Status | Meaning                                                                               |
|--------|---------------------------------------------------------------------------------------|
| 401    | Missing, malformed, expired or otherwise invalid token (wrong issuer, audience or tenant) |
| 403    | Valid token, but the required app role is missing from the `roles` claim              |
| 503    | The signing keys of the identity provider could not be retrieved                      |

`GET {deploy}/api/auth/config` is public and returns the settings a client needs to sign in:

```json
{"clientId": "...", "tenantId": "...", "authority": "https://login.microsoftonline.com/<tenant-id>/v2.0", "scopes": ["api://<client-id>/access_as_user"], "authDisabled": false}
```

### Using a token in Swagger

Obtain an access token for the scope `api://<client-id>/access_as_user`, for example with the Azure CLI (the CLI must
be allowed to request this scope, e.g. by adding it as an authorized client application under *Expose an API*):

```bash
az account get-access-token --scope api://<client-id>/access_as_user --query accessToken -o tsv
```

Open `{deploy}/api/docs`, click **Authorize** and paste the token without the `Bearer ` prefix. Swagger keeps the
token across page reloads. The same header can be used for scripts, e.g. `upload/upload_guppy.py` reads it from the
`GUPPY_ACCESS_TOKEN` environment variable.

### Disabling authentication for local development

`GUPPY_AUTH_DISABLED=true` (or `oidc.auth_disabled: true` in `config.yml`) turns off token verification on all
guarded endpoints, and the server logs `AUTHENTICATION DISABLED` at startup. Never use this on a shared or production
deployment. When running from `config.yml` without other `GUPPY_*` variables, set it in the file: setting only
`GUPPY_AUTH_DISABLED` would switch the server to environment-only configuration.

## Access the API

All REST endpoints are served under `{deploy}/api`. Documentation for the API is available at
http://127.0.0.1:5000/api/docs (OpenAPI schema at `/api/openapi.json`, ReDoc at `/api/redoc`).

Outside `/api`, the server also exposes:

| Endpoint                | Description                                                       |
|-------------------------|-------------------------------------------------------------------|
| `{deploy}/health/live`  | Liveness check: `OK` while the process serves requests, no dependencies checked |
| `{deploy}/health/ready` | Readiness check: `OK` when the database is reachable, `503` otherwise |
| `{deploy}/metrics`      | Prometheus metrics (health checks are not counted)                |
| `{deploy}/mcp/`         | MCP server (streamable HTTP); `{deploy}/mcp` redirects here       |

Use `/health/live` for Kubernetes liveness probes and `/health/ready` for readiness probes, load balancers and the
docker-compose healthcheck. Don't use `/health/ready` as a liveness probe: a database outage would then restart the
container repeatedly.

### Layer overview PNG

Generate an overview with `GET {deploy}/api/tiles/overview/{layer_name}.png`. The
`width` and `height` query parameters are required and accept values from 1 to
4096 pixels. COG layers are fitted to the requested canvas and rendered in
grayscale. MBTiles layers show black outlines for all tiles present at zoom 8.

```text
http://127.0.0.1:5000/api/tiles/overview/my_layer.png?width=800&height=600
```

MBTiles overview fill filters support both legacy Mapbox property syntax
(`["==", "typegebied", "Brandincident"]`) and expression syntax
(`["==", ["get", "typegebied"], "Brandincident"]`). The style can be supplied
directly or nested under `styling`. Delete the layer's cached overview PNG after
changing its style to regenerate the preview.

`{deploy}` is the optional base path from `deploy.path` in `config.yml` or `GUPPY_DEPLOY_PATH`. It is empty by
default.

## Breaking changes

All API routes moved under `{deploy}/api` and the server-rendered admin pages were removed. There are no redirects
from the old routes. The deploy path is now optional and defaults to empty (it used to default to `/api`); the `/api`
segment is added automatically, so a deployment that set `GUPPY_DEPLOY_PATH=/api` must drop it to avoid
`/api/api/...` routes.

| Old                                                      | New                                             | Token required |
|----------------------------------------------------------|-------------------------------------------------|----------------|
| `{deploy}/admin/upload` (POST)                           | `{deploy}/api/upload`                           | yes            |
| `{deploy}/admin/{layer_name}/generate_db`                | `{deploy}/api/{layer_name}/generate_db`         | yes            |
| `{deploy}/admin/layer` (POST)                            | `{deploy}/api/layer`                            | yes            |
| `{deploy}/admin/layer/{layerName}` (PUT/DELETE)          | `{deploy}/api/layer/{layerName}`                | yes            |
| `{deploy}/admin/cache/clear`                             | `{deploy}/api/cache/clear`                      | yes            |
| `{deploy}/admin/tilestats`                               | `{deploy}/api/tilestats`                        | yes            |
| `{deploy}/admin/tilestatsgpkg`                           | `{deploy}/api/tilestatsgpkg`                    | yes            |
| `{deploy}/layers/delete` (DELETE)                        | `{deploy}/api/layers/delete`                    | yes            |
| `{deploy}/admin/upload/ui`, `/admin/layers`, `/admin/stats`, `/admin/map` | removed                        | —              |
| `/favicon.ico`                                           | removed                                         | —              |
| `{deploy}/admin/metrics`                                 | `{deploy}/metrics`                              | no             |
| `{deploy}/mcp` (MCP)                                     | `{deploy}/mcp/`                                 | no             |
| `{deploy}/health` (MCP health)                           | `{deploy}/health/live`                          | no             |
| `{deploy}/healthcheck`                                   | `{deploy}/health/ready`                         | no             |
| `{deploy}/docs`, `{deploy}` (OpenAPI JSON), `/redoc`     | `{deploy}/api/docs`, `{deploy}/api/openapi.json`, `{deploy}/api/redoc` | no |
| `{deploy}/layers…`, `{deploy}/tiles/…`, …                | `{deploy}/api/…` (same suffix)                  | no             |
| —                                                        | `{deploy}/api/auth/config`                      | no             |