"""Account visibility and retirement outside the frozen execution fingerprint."""
import json
from pathlib import Path
from .multifactor_contract import direction_of, definition_hash, validate_factors
from .pool_admission import verdict_view
from .paper_trading import VerifiedSources, PaperTrading, api_request as trading_request


def deleted_ids(store):
    with store.db() as db:
        return {r[0] for r in db.execute("SELECT DISTINCT account FROM audit WHERE action='ACCOUNT_REMOVED'")}


def remove(store, ident):
    with store.db() as db:
        db.execute('BEGIN IMMEDIATE')
        if not db.execute('SELECT 1 FROM accounts WHERE id=?', (ident,)).fetchone():
            raise ValueError('模拟账户不存在')
        # PAUSED is checked inside the existing advance transaction, including racing jobs.
        db.execute("UPDATE accounts SET status='PAUSED' WHERE id=?", (ident,))
        if not db.execute("SELECT 1 FROM audit WHERE account=? AND action='ACCOUNT_REMOVED'", (ident,)).fetchone():
            store.audit(db, ident, 'ACCOUNT_REMOVED', '移出账户列表，停止推进，保留合同和流水')
    return {'removed': ident}


def target_to_close(journal):
    """Latest documented rebalance. Compare recorded targets with that execution-day close."""
    if not journal:
        return None
    day = next((d for d in reversed(journal.get("days", [])) if d.get("targets")), None)
    if not day:
        return None
    date = day["exec_date"]
    close = next((d for d in journal.get("daily", []) if d["date"] == date), None)
    pos = {p["instrument"]: p["market_value_cents"] for p in journal.get("positions", []) if p["date"] == date}
    if (not close or close["equity_cents"] <= 0 or sum(pos.values()) != close["market_value_cents"]
            or (sum(pos.values()) + close["cash_cents"] + close.get("receivable_cents", 0)
                + close.get("pending_rights_value_cents", 0)) != close["equity_cents"]):
        return None
    target = {p["instrument"]: p["weight"] for p in day["targets"]}
    return {"signal_date": day["signal_date"], "exec_date": date, "stocks": [
        {"code": s, "target": target.get(s, 0), "close": pos.get(s, 0) / close["equity_cents"]}
        for s in sorted(set(pos) | set(target))]}


def bind_sources(body, history_file):
    """Read-only creation boundary. Execution and existing contract fingerprints stay intact."""
    refs = body.get('sources', [])
    if not isinstance(refs, list):
        raise ValueError('研究来源须为列表')
    if not refs:
        if body.get("source_mode") == "research":
            raise ValueError("研究组合不可缺少来源")
        return body
    validate_factors(body["factors"])
    expressions = [str(f['expression']).strip() for f in body['factors']]
    if len(refs) != len(expressions) or history_file is None or not Path(history_file).is_file():
        raise ValueError('无法核实所选研究来源')
    history = {}
    for line in Path(history_file).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            row = json.loads(line)
            history.setdefault(row.get('runId'), []).append(row)
    by_expr, definitions = {}, {}
    for ref in refs:
        if not isinstance(ref, dict):
            raise ValueError('研究来源记录无效')
        rid, expr = ref.get('runId'), str(ref.get('expression') or '').strip()
        rows = history.get(rid, [])
        if (not rid or not expr or expressions.count(expr) != 1 or expr in by_expr or len(rows) != 1 or
                any(str((r.get('factor') or {}).get('expression') or '').strip() != expr for r in rows)):
            raise ValueError('研究来源与最终公式不一致或无法唯一对应，请重新选择来源')
        row = rows[0]
        view = verdict_view(row)
        if (not view["admissible"] or row.get("multifactor_admissible", True) is not True
                or row.get("direction_check") == "conflict"):
            raise ValueError(f"研究来源 {rid} 未获多因子准入")
        src = row["factor"]
        fid = src.get("id") or src.get("factor_id") or rid
        trusted = dict(expression=expr, factor_id=fid, params=src.get("params") or {},
                       direction=direction_of(src))
        digest = definition_hash(trusted)
        requested = body["factors"][expressions.index(expr)]
        for obj in (ref, requested):
            if (any(k in obj and obj[k] != trusted[k] for k in ("direction", "params", "factor_id"))
                    or obj.get("definition_sha256", digest) != digest):
                raise ValueError("研究来源的方向、参数或编号与公式不匹配")
        definitions[expr] = dict(trusted, weight=requested.get("weight", 1.))
        by_expr[expr] = dict(runId=rid, expression=expr, name=src.get("name"),
                             factor_id=fid, definition_sha256=digest,
                             verdict=view["effective"], verdict_zh=view["zh"],
                             metrics=row.get("metrics") or {})
    bound = [definitions[e] for e in expressions]
    validate_factors(bound)
    return {**body, "factors": bound, "source_mode": "research",
            "sources": VerifiedSources(by_expr[e] for e in expressions)}



def api_request(method, ident, body=None, *, history_file=None):
    if method == 'create':
        return trading_request(method, ident, bind_sources(body or {}, history_file))
    store = PaperTrading()
    if method == 'remove':
        if body != {'confirm_id': ident}:
            raise ValueError('请确认要删除的账户 ID')
        return remove(store, ident)
    if method == 'list':
        result = trading_request(method, ident, body)
        hidden = deleted_ids(store)
        result['accounts'] = [r for r in result['accounts'] if r['id'] not in hidden]
        return result
    if ident in deleted_ids(store):
        raise ValueError('模拟账户已删除，历史流水已保留')
    if method == 'detail':
        # Compare within the verified account event, before trimming the cumulative ledger for HTTP.
        result = store.detail(ident)
        if result.get('code_binding_matches') is False:
            from .paper_version_draft import draft
            try:
                result['version_draft'] = draft(result['contract'])
            except (KeyError, TypeError, ValueError):
                # Keep the original ledger readable even for unsupported legacy formulas.
                result['version_draft'] = None
        last = dict(result['last'])
        j = last.get('journal')
        result['target_to_close'] = target_to_close(j)
        if j:
            last['journal'] = {k: [r for r in j.get(k, []) if r.get('date') == last['day']]
                               for k in ('positions', 'trades', 'orders', 'daily')}
        result['events'] = [{k:e[k] for k in ('day','at','mode','equity_cny','net_return','hash')} for e in result['events']]
        result['last'] = last
        result['last_attempt'] = store.last_attempt(ident)
        return result
    return trading_request(method, ident, body)
