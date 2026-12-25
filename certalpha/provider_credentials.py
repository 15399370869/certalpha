"""Opt-in, current-user Windows Credential Manager storage for provider keys.

The provider registry contains only a storage flag. Credential targets bind a
provider name to its exact normalized endpoint; endpoint edits cannot reuse a
credential for a different destination. No plaintext fallback is supported.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from urllib.parse import urlsplit

STORAGE = "windows_credential_manager"
_GENERIC = 1
_PERSIST_LOCAL_MACHINE = 2  # persists for this Windows user across logons
_NOT_FOUND = 1168


def credential_target(provider: str, endpoint: str) -> str:
    parts = urlsplit(endpoint.strip().rstrip("/"))
    if not provider.strip() or parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("Credential storage requires a provider and valid endpoint")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("Credential endpoint must not contain authentication or query data")
    url = f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path.rstrip('/')}"
    binding = json.dumps([provider.strip(), url], ensure_ascii=False, separators=(",", ":"))
    return "CertAlpha/provider/v1/" + hashlib.sha256(binding.encode("utf-8")).hexdigest()


class _Credential(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME), ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD), ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p), ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


def _api():
    if os.name != "nt":
        raise ValueError("本机凭据保存仅支持 Windows Credential Manager；未保存明文副本")
    dll = ctypes.WinDLL("advapi32", use_last_error=True)
    ptr = ctypes.POINTER(_Credential)
    dll.CredWriteW.argtypes = [ptr, wintypes.DWORD]
    dll.CredWriteW.restype = wintypes.BOOL
    dll.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                            ctypes.POINTER(ptr)]
    dll.CredReadW.restype = wintypes.BOOL
    dll.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    dll.CredDeleteW.restype = wintypes.BOOL
    dll.CredFree.argtypes = [ctypes.c_void_p]
    dll.CredFree.restype = None
    return dll


def store_provider_key(provider: str, endpoint: str, key: str) -> None:
    raw = key.strip().encode("utf-8")
    if not raw or len(raw) > 2500:
        raise ValueError("API key 为空或超过本机安全存储容量")
    target = credential_target(provider, endpoint)
    dll = _api()
    buffer = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    cred = _Credential(Type=_GENERIC, TargetName=target,
                       Comment="CertAlpha provider credential (explicit opt-in)",
                       CredentialBlobSize=len(raw), CredentialBlob=buffer,
                       Persist=_PERSIST_LOCAL_MACHINE, UserName=provider)
    try:
        if not dll.CredWriteW(ctypes.byref(cred), 0):
            raise ValueError(f"Windows 凭据保存失败 (code={ctypes.get_last_error()})")
    finally:
        ctypes.memset(buffer, 0, len(raw))


def load_provider_key(provider: str, endpoint: str) -> str:
    target = credential_target(provider, endpoint)
    dll = _api()
    ptr = ctypes.POINTER(_Credential)()
    if not dll.CredReadW(target, _GENERIC, 0, ctypes.byref(ptr)):
        code = ctypes.get_last_error()
        if code == _NOT_FOUND:
            return ""
        raise ValueError(f"Windows 凭据读取失败 (code={code})")
    try:
        return ctypes.string_at(ptr.contents.CredentialBlob,
                                ptr.contents.CredentialBlobSize).decode("utf-8")
    finally:
        dll.CredFree(ptr)


def delete_provider_key(provider: str, endpoint: str) -> None:
    target = credential_target(provider, endpoint)
    dll = _api()
    if not dll.CredDeleteW(target, _GENERIC, 0):
        code = ctypes.get_last_error()
        if code != _NOT_FOUND:
            raise ValueError(f"Windows 凭据删除失败 (code={code})")
