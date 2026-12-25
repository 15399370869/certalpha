"""Public PIT event fields; detailed samples stay in local retrieval diagnostics."""
_COUNTS = {"total_chunks", "pit_filter_available_at_unknown", "pit_filter_available_at_future",
    "pit_filter_pub_eff_future", "pit_filter_no_doc_map", "pit_filter_no_sha256",
    "pit_filter_sha_mismatch", "pit_filter_intraday_mismatch", "pit_filter_tz_mismatch",
    "restricted_index_size", "doc_filter_removed"}
_LABELS = {"pit_filter_available_at_unknown":"可得时间未知", "pit_filter_available_at_future":"晚于查询时点",
    "pit_filter_pub_eff_future":"发布或生效时间较晚", "pit_filter_tz_mismatch":"时区或精度不符",
    "pit_filter_intraday_mismatch":"缺盘中精度", "pit_filter_no_sha256":"缺版本哈希",
    "pit_filter_sha_mismatch":"版本不符","pit_filter_no_doc_map":"缺原件映射","doc_filter_removed":"范围排除"}


def public_diag(diag):
    diag = diag or {}
    return {k: diag[k] for k in _COUNTS if type(diag.get(k)) is int and diag[k] >= 0}


def public_event(ev):
    if ev.get("type") in ("tool", "tool_start", "sources"):
        from .chat_progress import public_tool_event
        return public_tool_event(ev)
    if ev.get("type") != "pit_evidence":
        return dict(ev)
    allowed = {"ts","eid","type","status","as_of","diagnostic","n_entries","docs","entries","entries_truncated"}
    out = {k: ev[k] for k in allowed if k in ev}
    counts = public_diag(out.get("diagnostic"))
    if "diagnostic" in out:
        out["diagnostic"] = counts
    if out.get("status") == "rejected":
        out["reason"] = "，".join(f"{label} {counts[k]}" for k,label in _LABELS.items() if counts.get(k)) or "未找到合格证据"
    if out.get("status") == "rejected" and counts.get("restricted_index_size",0):
        out["reason"] = "有时点合格材料，但未找到符合查询条件的证据"
    if out.get("status") == "error":
        out["error"] = "时点格式或检索状态异常，未生成历史证据"
    return out
