"""Granola's MCP server, reached with our own OAuth client. Tokens live in the macOS Keychain."""

from __future__ import annotations

import asyncio
import html
import json
import re
import subprocess
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import keyring
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.shared.auth import AuthorizationCodeResult, OAuthClientInformationFull, OAuthClientMetadata, OAuthMetadata, OAuthToken

from . import config

CALLBACK_PORT = 47219
REDIRECT_URI = f"http://localhost:{CALLBACK_PORT}/callback"
EXPIRED = "import has expired"  # in Granola's answer to a part that comes too late


class NeedsLogin(RuntimeError):
    pass


class NotSent(RuntimeError):
    """The session with Granola could not be set up, so the call was never made."""


class ImportRefused(RuntimeError):
    """Granola answered that it did not take this call, so the call created no note."""


class ImportExpired(ImportRefused):
    """Granola takes the parts of one import only within 24 hours of the first."""


class KeychainStorage(TokenStorage):
    async def get_tokens(self) -> OAuthToken | None:
        raw = keyring.get_password(config.KEYCHAIN_SERVICE, "tokens")
        return OAuthToken.model_validate_json(raw) if raw else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        keyring.set_password(config.KEYCHAIN_SERVICE, "tokens", tokens.model_dump_json())
        if tokens.expires_in:
            keyring.set_password(config.KEYCHAIN_SERVICE, "expires_at", str(time.time() + tokens.expires_in))

    def expires_at(self) -> float:
        raw = keyring.get_password(config.KEYCHAIN_SERVICE, "expires_at")
        return float(raw) if raw else 0.0  # unknown: treat as expired so the refresh token is used

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        raw = keyring.get_password(config.KEYCHAIN_SERVICE, "client")
        return OAuthClientInformationFull.model_validate_json(raw) if raw else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        keyring.set_password(config.KEYCHAIN_SERVICE, "client", client_info.model_dump_json())


def _wait_for_code(timeout: float = 300) -> AuthorizationCodeResult:
    result: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            query = parse_qs(urlparse(self.path).query)
            if "code" in query:
                result.update({k: v[0] for k, v in query.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write("granola-et is signed in to Granola. You can close this tab.".encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", CALLBACK_PORT), Handler)
    server.timeout = 1
    deadline = datetime.now() + timedelta(seconds=timeout)
    while "code" not in result and datetime.now() < deadline:
        server.handle_request()
    server.server_close()
    if "code" not in result:
        raise NeedsLogin("sign-in timed out")
    return AuthorizationCodeResult(code=result["code"], state=result.get("state"), iss=result.get("iss"))


class _Provider(OAuthClientProvider):
    """Two SDK gaps when tokens come from storage, which made every new process need a browser sign-in:
    it forgets the token expiry (so an expired token is sent and rejected without a refresh), and it
    refreshes against <mcp host>/token instead of the discovered authorization server. Restore both."""

    async def _initialize(self) -> None:
        await super()._initialize()
        if not self.context.current_tokens:
            return
        self.context.token_expiry_time = KeychainStorage().expires_at() - 60
        if self.context.oauth_metadata is None:
            try:
                self.context.oauth_metadata = await _authorization_metadata()
            except Exception:  # discovery failure falls back to the SDK's normal 401 handling
                pass


async def _authorization_metadata() -> OAuthMetadata:
    async with create_mcp_http_client() as http:
        prm = (await http.get(f"{_origin(config.GRANOLA_MCP)}/.well-known/oauth-protected-resource")).json()
        issuer = prm["authorization_servers"][0].rstrip("/")
        meta = await http.get(f"{issuer}/.well-known/oauth-authorization-server")
        return OAuthMetadata.model_validate_json(meta.content)


def _origin(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _provider(interactive: bool) -> OAuthClientProvider:
    async def redirect(url: str) -> None:
        if not interactive:
            raise NeedsLogin("Granola sign-in required: run `granola-et login`")
        subprocess.run(["open", url], check=False)

    async def callback() -> AuthorizationCodeResult:
        return await asyncio.to_thread(_wait_for_code)

    return _Provider(
        server_url=config.GRANOLA_MCP,
        client_metadata=OAuthClientMetadata(
            client_name="granola-et (Estonian transcripts)",
            redirect_uris=[REDIRECT_URI],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            token_endpoint_auth_method="none",
            scope="mcp",
        ),
        storage=KeychainStorage(),
        redirect_handler=redirect,
        callback_handler=callback,
    )


async def _call(tool: str, args: dict, interactive: bool = False) -> str:
    calling = False
    try:
        async with create_mcp_http_client(auth=_provider(interactive)) as http:
            async with streamable_http_client(config.GRANOLA_MCP, http_client=http) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    calling = True
                    result = await session.call_tool(tool, args, read_timeout_seconds=300)
    except Exception as exc:
        causes = list(_leaves(exc))
        if calling or any(isinstance(cause, NeedsLogin) for cause in causes):
            raise
        raise NotSent("; ".join(f"{type(cause).__name__}: {cause}" for cause in causes)) from exc
    text = "\n".join(getattr(c, "text", "") for c in getattr(result, "content", []) or [])
    if result.is_error:
        failure = ImportExpired if EXPIRED in text else RuntimeError
        raise failure(f"{tool} failed: {text[:500]}")
    return text


def call(tool: str, args: dict, interactive: bool = False) -> str:
    try:
        return asyncio.run(_call(tool, args, interactive))
    except BaseExceptionGroup as group:  # anyio task groups wrap the real error
        for exc in _leaves(group):
            if isinstance(exc, NeedsLogin):
                raise exc from None
        raise


def _leaves(exc: BaseException):
    if isinstance(exc, BaseExceptionGroup):
        for e in exc.exceptions:
            yield from _leaves(e)
    else:
        yield exc


def login() -> str:
    return call("get_account_info", {}, interactive=True)


def find_title(started: datetime, ended: datetime) -> str | None:
    """Title of the Granola note created when this recording started, if exactly one fits."""
    text = call("search_meetings", {
        "from_date": (started - timedelta(hours=2)).isoformat(),
        "to_date": (ended + timedelta(hours=1)).isoformat(),
        "captured_by_me_only": True, "max_participants": 0, "limit": 20,
    })
    matches = []
    for m in re.finditer(r'<meeting id="[^"]+" title="([^"]*)"[^>]*?created_at="([^"]+)"', text):
        created = datetime.fromisoformat(m.group(2))
        if abs((created - started).total_seconds()) <= 600:
            matches.append(html.unescape(m.group(1)))
    return matches[0] if len(matches) == 1 else None


def import_part(args: dict) -> dict:
    """Send one call of create_meeting_note_from_transcript; return the parsed response fields."""
    text = call("create_meeting_note_from_transcript", args)
    # Granola can refuse in plain text without flagging an error; only a JSON outcome is success.
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or not data.get("outcome"):
        if EXPIRED in text:
            raise ImportExpired(f"import refused: {text[:300]}")
        if data is None and text.strip():
            raise ImportRefused(f"import refused: {text[:300]}")
        raise RuntimeError(f"import answered without an outcome: {text[:300]}")
    outcome = str(data["outcome"])
    if outcome.startswith("existing") or "duplicate" in outcome or "reject" in outcome:
        # e.g. existing_meeting: Granola matched the recording it made itself and created nothing
        raise ImportRefused(f"import not created ({outcome}): {text[:300]}")
    return data
