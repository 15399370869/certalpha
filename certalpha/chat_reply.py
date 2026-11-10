"""Bounded recovery of reply envelopes, never of executable tool commands."""
from __future__ import annotations

import json
import re


FORMAT_ERROR = "本轮回复格式错误，未能取得可展示的正文。工具指令未作为回答展示；请重试本轮请求。"

# These commands begin with a valid JSON escape (e.g. \b in \bar). Only
# repair them after strict decoding has failed; valid JSON is never rewritten.
_TEX_COMMANDS = re.compile(
    r"\\(?:bar|beta|begin|boldsymbol|mathbf|frac|forall|nu|neq|nabla|"
    r"right|rho|rangle|mathrm|text|theta|tau|times|tilde|top|underbrace|uparrow)\b"
)


def looks_like_protocol(text: str) -> bool:
    value = text.strip()
    return value.startswith(('{', '[', '```json')) or bool(
        re.match(r'^```\s*\n\s*\{', value))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('重复 JSON 字段')
        result[key] = value
    return result


def recover_reply(text: str) -> dict | None:
    """Decode one complete reply; repair string escapes, not syntax/actions.

    No quote guessing, truncated-object completion, or tool execution. Recovered
    contracts must still pass the normal evidence and formula gates.
    """
    source = text.strip()
    fence = re.fullmatch(r'```(?:json)?\s*\n([\s\S]*?)\n```', source)
    if fence:
        source = fence[1].strip()
    if not source.startswith('{') or not source.endswith('}'):
        return None
    try:
        result = json.loads(source, object_pairs_hook=_unique_object)
    except ValueError:
        out = []; inside = False; i = 0
        while i < len(source):
            char = source[i]
            if char == '"':
                inside = not inside
            if inside and char == '\\' and i + 1 < len(source):
                nxt = source[i + 1]
                if nxt not in '"\\/bfnrtu' or _TEX_COMMANDS.match(source, i):
                    out.append('\\\\'); i += 1; continue
                out.extend((char, nxt)); i += 2; continue
            if inside and ord(char) < 32:
                out.append(json.dumps(char)[1:-1])
            else:
                out.append(char)
            i += 1
        try:
            result = json.loads(''.join(out), object_pairs_hook=_unique_object)
        except ValueError:
            return None
    if (not isinstance(result, dict) or result.get('action') != 'reply'
            or not isinstance(result.get('text'), str)
            or not result['text'].strip()
            or not set(result) <= {'action', 'text', 'contract'}):
        return None
    return result
