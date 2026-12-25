"""Cross-platform Windows <-> WSL2 path helpers and display formatting."""

from __future__ import annotations

from functools import lru_cache
import ipaddress
import os
from pathlib import Path
import platform
import re
from urllib.parse import urlparse

_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_WIN_DRIVE_ROOT_RE = re.compile(r"^([A-Za-z]):$")
_WSL_MNT_RE = re.compile(r"^/mnt/([a-zA-Z])(?:/(.*))?$")
PACK_ID_RE = re.compile(r"^[a-z0-9_-]+$")
_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.azure.internal",
        "100.100.100.200",
        "fd00:ec2::254",
        "instance-data",
    }
)
_AWS_IPV6_METADATA_IP = ipaddress.ip_address("fd00:ec2::254")

__all__ = [
    "PACK_ID_RE",
    "format_display_path",
    "is_wsl",
    "normalize_user_path",
    "safe_resolve_under",
    "validate_llm_http_url",
    "validate_pack_id",
    "win_to_wsl_path",
    "wsl_to_win_path",
]


def validate_llm_http_url(url: str) -> str:
    """Validate an HTTP(S) LLM endpoint URL and block SSRF / cloud-metadata hosts."""
    cleaned = url.strip()
    if not cleaned or "\r" in cleaned or "\n" in cleaned:
        raise ValueError("LLM URL must be a valid http:// or https:// URL.")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError("LLM URL must be a valid http:// or https:// URL.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Embedded credentials in LLM URL are not permitted.")
    _ = parsed.port

    host = parsed.hostname.lower().rstrip(".")
    if not host:
        raise ValueError("LLM URL must include a valid hostname.")
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked metadata host: {host}")

    ip_candidate = host.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(ip_candidate)
    except ValueError:
        if "%" in host:
            raise ValueError(f"Invalid hostname in LLM URL: {host!r}") from None
        return cleaned

    mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
    eff = mapped or ip
    if (
        ip.is_link_local
        or eff.is_link_local
        or ip.is_unspecified
        or eff.is_unspecified
        or ip.is_multicast
        or eff.is_multicast
        or str(eff) in ("169.254.169.254", "100.100.100.200")
        or ip == _AWS_IPV6_METADATA_IP
    ):
        raise ValueError(f"Blocked unsafe or metadata IP address: {host}")
    return cleaned


def validate_pack_id(pack_id: str) -> str:
    """Validate that a Language Pack ID contains only safe characters `[a-z0-9_-]`."""
    if not PACK_ID_RE.fullmatch(pack_id):
        raise ValueError(f"Invalid pack_id {pack_id!r}: only [a-z0-9_-] allowed.")
    return pack_id


def safe_resolve_under(base_dir: Path, user_rel_path: str | Path) -> Path:
    """Resolve a relative path strictly inside `base_dir`, rejecting traversal or absolute paths."""
    root = base_dir.resolve()
    candidate = Path(user_rel_path)
    if candidate.is_absolute():
        raise ValueError(f"Absolute paths are not permitted inside a pack: {user_rel_path!r}")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes base directory '{root}': {user_rel_path!r}")
    return resolved


@lru_cache(maxsize=1)
def is_wsl() -> bool:
    """Return True when running inside Windows Subsystem for Linux (WSL/WSL2)."""
    if os.name != "posix":
        return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    rel = platform.release().lower()
    if "microsoft" in rel or "wsl" in rel:
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def win_to_wsl_path(raw: str) -> str:
    """Convert a Windows drive path (e.g. 'D:\\ai\\packs') into '/mnt/d/ai/packs'."""
    text = raw.strip()
    m_root = _WIN_DRIVE_ROOT_RE.match(text)
    if m_root:
        return f"/mnt/{m_root.group(1).lower()}"
    m = _WIN_DRIVE_RE.match(text)
    if not m:
        return raw
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/").lstrip("/")
    return f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"


def wsl_to_win_path(raw: str) -> str:
    """Convert a WSL '/mnt/<drive>/...' path into Windows 'D:\\...' format."""
    text = raw.strip()
    m = _WSL_MNT_RE.match(text)
    if not m:
        return raw
    drive = m.group(1).upper()
    rest = (m.group(2) or "").replace("/", "\\")
    return f"{drive}:\\{rest}" if rest else f"{drive}:\\"


def normalize_user_path(raw: str | Path, base_dir: Path | None = None) -> Path:
    """Normalize a path entered in Windows, WSL2, or POSIX format to a resolved runtime Path."""
    text = str(raw).strip()
    if not text:
        return (base_dir or Path.cwd()).resolve()

    if is_wsl():
        text = win_to_wsl_path(text)
    elif os.name == "nt":
        m = _WSL_MNT_RE.match(text)
        if m:
            text = wsl_to_win_path(text)

    candidate = Path(text).expanduser()
    if not candidate.is_absolute() and base_dir is not None:
        candidate = base_dir / candidate
    return candidate.resolve()


def format_display_path(path: str | Path) -> str:
    """Format a runtime path cleanly for UI display (Windows 'D:\\...' on Windows and WSL2)."""
    text = str(path)
    if os.name == "nt":
        if _WSL_MNT_RE.match(text):
            return wsl_to_win_path(text)
        return str(Path(text))
    if is_wsl():
        if _WIN_DRIVE_RE.match(text) or _WIN_DRIVE_ROOT_RE.match(text):
            return text.replace("/", "\\")
        if _WSL_MNT_RE.match(text):
            return wsl_to_win_path(text)
    return text
