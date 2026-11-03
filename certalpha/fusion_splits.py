# -*- coding: utf-8 -*-
"""ML_INNER_FOLDS_V3 — single source of truth for per-outer-fold inner splits.

FUSION_PREREG v1.2 §2.0 semantics + v1.3 §6/§9 bindings (R-R21, R20-4).
Pure functions: no filesystem state beyond the module's own source bytes
(builder self-hash), no label loading, no panel IO.

v2 → v3 hardening (user ruling R20-4 items 1-8, all fail-closed):
  1. trading calendar must be **strictly ascending** (v2 only de-duplicated);
  2. production params are pinned to the v1.3 frozen set — a manifest that
     declares anything else is rejected *before* any other check;
  3. the validator REBUILDS the expected manifest by calling the same builder
     and compares the full canonical JSON (every field);
  4. (3) doubles as the canonical-JSON full-field comparison;
  5. mining ∪ I1 ∪ I2 ∪ I3 must cover the whole outer-train span with no gaps;
  6. I3 must end exactly at outer_train_end;
  7. the payload binds prereg_sha256 (v1.3 file), builder_sha256 (this source
     file's bytes) and parent_boundary_sha256 (outer-fold boundary manifest);
     any drift of prereg text, this builder, or the boundary changes a hash.
  8. negative tamper tests live in tests/test_fusion_inner_folds_v3.py.

Contract (v1.2 §2.0, unchanged): first mine_fraction (60%) of the outer-train
trading days = mining segment; the rest split contiguously into I1, I2, I3
(remainder days to the LAST blocks); each Ij uses an expanding fit starting at
the first training day with ``fit_end = cal[pos(val_start) - (embargo+1)]``;
val >= 60 days, fit >= 200 days; nothing may reach outer validation or
final-val dates.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "ml-inner-folds-v3"
CODE_VERSION = "fusion-splits-v3"
INNER_FOLD_IDS = ("I1", "I2", "I3")

# v1.2 §2.0 frozen execution parameters (not tuned, not score-driven).
DEFAULT_MINE_FRACTION = 0.60
DEFAULT_N_INNER_FOLDS = 3
DEFAULT_EMBARGO_DAYS = 2
DEFAULT_MIN_VALIDATION_DAYS = 60
DEFAULT_MIN_FIT_DAYS = 200

FROZEN_PARAMS = {
    "mine_fraction": DEFAULT_MINE_FRACTION,
    "n_inner_folds": DEFAULT_N_INNER_FOLDS,
    "embargo_days": DEFAULT_EMBARGO_DAYS,
    "min_validation_days": DEFAULT_MIN_VALIDATION_DAYS,
    "min_fit_days": DEFAULT_MIN_FIT_DAYS,
}

# v1.3 绑定 (R-R21): FUSION_PREREG_v1.3.md 的冻结 SHA; builder 换代须同步评审。
FROZEN_PREREG_SHA256 = ("501505033f0f00104205ad8aca2ee7c053128c870d534518b8ea54f955718045")


class InnerFoldError(ValueError):
    """Raised for any ML_INNER_FOLDS_V3 construction or validation failure."""


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def sha256_of(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def builder_sha256() -> str:
    """本源文件字节哈希 — builder 漂移的硬凭证。"""
    from pathlib import Path
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def _iso(value: Any) -> str:
    import datetime as _dt
    if isinstance(value, str):
        text = value[:10]
    elif isinstance(value, (_dt.date, _dt.datetime)):
        text = value.isoformat()[:10]
    else:  # pandas Timestamp / anything with .date()
        try:
            text = value.date().isoformat()
        except AttributeError as exc:
            raise InnerFoldError(f"无法解析日期: {value!r}") from exc
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise InnerFoldError(f"日期必须为 YYYY-MM-DD: {value!r}")
    return text


def normalize_trading_index(trading_index: Sequence[Any]) -> list[str]:
    """ISO day list, **strictly ascending**, no duplicates (v3 硬门 #1)."""
    seen: list[str] = []
    prev: str | None = None
    for raw in trading_index:
        day = _iso(raw)
        if prev is not None and day <= prev:
            raise InnerFoldError(
                f"交易日历必须严格升序: {day} ≤ 前一日 {prev} (乱序/重复)")
        seen.append(day)
        prev = day
    if not seen:
        raise InnerFoldError("交易日历为空")
    return seen


def calendar_sha256(cal: Sequence[str]) -> str:
    return sha256_of({"schema": SCHEMA_VERSION, "days": list(cal)})


def parent_boundary_sha256(outer_fold: int, outer_train_start: Any,
                           outer_train_end: Any,
                           outer_val_start: Any | None) -> str:
    return sha256_of({
        "schema": SCHEMA_VERSION,
        "outer_fold": int(outer_fold),
        "outer_train_start": _iso(outer_train_start),
        "outer_train_end": _iso(outer_train_end),
        "outer_val_start": _iso(outer_val_start) if outer_val_start is not None else None,
    })


def build_inner_fold_manifest(
    trading_index: Sequence[Any],
    outer_fold: int,
    outer_train_start: Any,
    outer_train_end: Any,
    mine_fraction: float = DEFAULT_MINE_FRACTION,
    n_inner_folds: int = DEFAULT_N_INNER_FOLDS,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    min_validation_days: int = DEFAULT_MIN_VALIDATION_DAYS,
    min_fit_days: int = DEFAULT_MIN_FIT_DAYS,
    outer_val_start: Any | None = None,
) -> dict[str, Any]:
    """Deterministic per-fold inner split manifest (v1.2 §2.0 + v1.3 bindings).

    Non-frozen overrides are still constructible **only** to exercise
    fail-closed paths; the payload flags ``params_are_frozen`` False and the
    validator rejects such manifests outright (v3 硬门 #2).
    """
    if outer_fold not in (1, 2, 3):
        raise InnerFoldError(f"outer_fold 必须 ∈ {{1,2,3}}, got {outer_fold}")
    if n_inner_folds != 3:
        raise InnerFoldError("v1.2 冻结 n_inner_folds=3")
    if not 0.0 < float(mine_fraction) < 1.0:
        raise InnerFoldError(f"mine_fraction 必须在 (0,1): {mine_fraction}")
    if int(embargo_days) < 0:
        raise InnerFoldError("embargo_days 不能为负")

    cal = normalize_trading_index(trading_index)
    pos = {d: i for i, d in enumerate(cal)}
    ts_start, ts_end = _iso(outer_train_start), _iso(outer_train_end)
    if ts_start not in pos or ts_end not in pos:
        raise InnerFoldError("outer 训练边界日期必须落在交易日历内")
    if ts_start >= ts_end:
        raise InnerFoldError(f"outer_train_start 必须早于 outer_train_end: {ts_start} {ts_end}")
    tr = [i for i in range(pos[ts_start], pos[ts_end] + 1)]  # positions, ascending
    n_tr = len(tr)
    if n_tr < min_fit_days + 2 * min_validation_days:
        raise InnerFoldError(
            f"OF{outer_fold} 训练段过短: {n_tr}d < min_fit+{2*min_validation_days}d 下限")

    split = int(n_tr * float(mine_fraction))          # 与 nested_bounds 同法
    if split < 1 or n_tr - split < n_inner_folds * min_validation_days:
        raise InnerFoldError(
            f"selection 段过短: {n_tr - split}d < {n_inner_folds * min_validation_days}d")
    mine_days = [cal[i] for i in tr[:split]]
    select_days = [cal[i] for i in tr[split:]]

    # I1..I3 contiguous; remainder days go to the LAST blocks (deterministic).
    base, rem = divmod(len(select_days), n_inner_folds)
    sizes = [base + (1 if j >= n_inner_folds - rem else 0) for j in range(n_inner_folds)]
    blocks: list[list[str]] = []
    cursor = 0
    for size in sizes:
        blocks.append(select_days[cursor:cursor + size])
        cursor += size
    assert cursor == len(select_days)

    first_fit_pos = tr[0]
    inner_folds: dict[str, Any] = {}
    for fold_id, block in zip(INNER_FOLD_IDS, blocks):
        val_start = block[0]
        val_end = block[-1]
        gap_pos = pos[val_start] - (int(embargo_days) + 1)
        if gap_pos < first_fit_pos:
            raise InnerFoldError(
                f"{fold_id}: EMB 后无可训练日期 (val_start={val_start}, gap_pos={gap_pos})")
        fit_start = cal[first_fit_pos]
        fit_end = cal[gap_pos]
        n_fit = gap_pos - first_fit_pos + 1
        if n_fit < min_fit_days:
            raise InnerFoldError(
                f"{fold_id}: fit 段过短 {n_fit}d < min_fit_days={min_fit_days}")
        if len(block) < min_validation_days:
            raise InnerFoldError(
                f"{fold_id}: validation 段过短 {len(block)}d < {min_validation_days}")
        inner_folds[fold_id] = {
            "fit_start": fit_start, "fit_end": fit_end,
            "val_start": val_start, "val_end": val_end,
            "n_fit_days": int(n_fit), "n_val_days": int(len(block)),
            "val_positions": [pos[d] for d in block],
        }

    params = {
        "mine_fraction": float(mine_fraction),
        "n_inner_folds": int(n_inner_folds),
        "embargo_days": int(embargo_days),
        "min_validation_days": int(min_validation_days),
        "min_fit_days": int(min_fit_days),
    }
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "code_version": CODE_VERSION,
        "outer_fold": int(outer_fold),
        "outer_train_start": ts_start,
        "outer_train_end": ts_end,
        "outer_val_start": _iso(outer_val_start) if outer_val_start is not None else None,
        "mine_start": mine_days[0],
        "mine_end": mine_days[-1],
        "inner_folds": inner_folds,
        "params": params,
        "params_are_frozen": params == FROZEN_PARAMS,
        "prereg_sha256": FROZEN_PREREG_SHA256,
        "builder_sha256": builder_sha256(),
        "calendar_sha256": calendar_sha256(cal),
        "parent_boundary_sha256": parent_boundary_sha256(
            outer_fold, ts_start, ts_end, outer_val_start),
    }
    payload["manifest_sha256"] = sha256_of(payload)
    return payload


def validate_inner_fold_manifest(
    manifest: Mapping[str, Any],
    trading_index: Sequence[Any],
    *,
    expected_outer_fold: int | None = None,
    forbidden_dates: Iterable[Any] = (),
) -> None:
    """Fail-closed re-validation (v3).  A manifest that does not stand up to a
    full recomputation against the live calendar must never reach selection."""
    cal = normalize_trading_index(trading_index)
    pos = {d: i for i, d in enumerate(cal)}
    m = dict(manifest)

    if m.get("schema_version") != SCHEMA_VERSION:
        raise InnerFoldError(f"schema_version 不匹配: {m.get('schema_version')!r} "
                             f"(本校验器只接 {SCHEMA_VERSION}; 旧代 manifest 属历史证据, 不重开)")
    if m.get("code_version") != CODE_VERSION:
        raise InnerFoldError(f"code_version 不匹配: {m.get('code_version')!r}")
    if expected_outer_fold is not None and int(m.get("outer_fold", -1)) != int(expected_outer_fold):
        raise InnerFoldError(
            f"manifest outer_fold={m.get('outer_fold')} 不匹配期望 OF{expected_outer_fold}")

    # 1) content hash must match its own body
    body = dict(m)
    got = str(body.pop("manifest_sha256", ""))
    if got != sha256_of(body):
        raise InnerFoldError("manifest_sha256 与内容不一致 (被改写)")

    # 2) v3 硬门 #7: prereg / builder 绑定
    if m.get("prereg_sha256") != FROZEN_PREREG_SHA256:
        raise InnerFoldError(
            f"prereg_sha256 非 v1.3 冻结值: {str(m.get('prereg_sha256'))[:16]}…")
    if m.get("builder_sha256") != builder_sha256():
        raise InnerFoldError(
            "builder_sha256 与当前 fusion_splits 源不一致 (builder 漂移 — 旧 manifest 作废)")

    # 3) v3 硬门 #2: 生产参数钉死 (先于一切语义/重建)
    if m.get("params") != FROZEN_PARAMS or not m.get("params_are_frozen", False):
        raise InnerFoldError(
            f"params 偏离 v1.3 冻结集: {m.get('params')!r} ≠ {FROZEN_PARAMS!r}")

    # 4) bound hashes must match the live calendar & declared boundary
    if m.get("calendar_sha256") != calendar_sha256(cal):
        raise InnerFoldError("calendar_sha256 与当前交易日历不一致")
    if m.get("parent_boundary_sha256") != parent_boundary_sha256(
            int(m["outer_fold"]), m["outer_train_start"], m["outer_train_end"],
            m.get("outer_val_start")):
        raise InnerFoldError("parent_boundary_sha256 与边界声明不一致")

    # 5) v3 硬门 #3/#4: validator 调 builder 重建 expected, canonical JSON 全字段比较
    try:
        expected = build_inner_fold_manifest(
            cal, int(m["outer_fold"]), m["outer_train_start"], m["outer_train_end"],
            outer_val_start=m.get("outer_val_start"))
    except InnerFoldError as exc:
        raise InnerFoldError(f"builder 重建失败 (manifest 不可能由现 builder 合法产出): {exc}")
    if canonical_json({k: v for k, v in expected.items()}) != \
            canonical_json({k: v for k, v in m.items()}):
        diff = [k for k in expected if expected.get(k) != m.get(k)]
        raise InnerFoldError(f"manifest 与 builder 重建不等 (canonical 全字段比较), 差异键: {diff}")

    ts_start, ts_end = _iso(m["outer_train_start"]), _iso(m["outer_train_end"])
    train_span = set(range(pos[ts_start], pos[ts_end] + 1))

    # 6) 语义独立断言层 (builder 出 bug 时的第二道闸; 与重建比较互为冗余)
    forbidden = {_iso(d) for d in forbidden_dates}
    mine_end, mine_start = _iso(m["mine_end"]), _iso(m["mine_start"])
    if pos[mine_start] != pos[ts_start]:
        raise InnerFoldError("mining 起点不是训练段首日")

    prev_val_end_pos: int | None = None
    covered: set[int] = set()
    for fold_id in INNER_FOLD_IDS:
        blk = m["inner_folds"][fold_id]
        fit_start, fit_end = _iso(blk["fit_start"]), _iso(blk["fit_end"])
        val_start, val_end = _iso(blk["val_start"]), _iso(blk["val_end"])
        n_val = pos[val_end] - pos[val_start] + 1
        if prev_val_end_pos is not None and pos[val_start] != prev_val_end_pos + 1:
            raise InnerFoldError(f"{fold_id}: validation 与前段不连续 (空洞或重叠)")
        if n_val != int(blk["n_val_days"]):
            raise InnerFoldError(f"{fold_id}: n_val_days 与日历不符")
        if pos[fit_end] != pos[val_start] - (FROZEN_PARAMS["embargo_days"] + 1):
            raise InnerFoldError(f"{fold_id}: fit_end ≠ val_start − (EMB+1)")
        if pos[fit_start] != pos[ts_start]:
            raise InnerFoldError(f"{fold_id}: expanding fit 起点不是训练段首日")
        positions = [int(p) for p in blk["val_positions"]]
        if positions != list(range(pos[val_start], pos[val_end] + 1)):
            raise InnerFoldError(f"{fold_id}: val_positions 与日期文本不连续不一致")
        covered.update(positions)
        if any(cal[p] in forbidden for p in range(pos[fit_start], pos[val_end] + 1)):
            raise InnerFoldError(f"{fold_id}: fit/val 跨度含禁区日期")
        prev_val_end_pos = pos[val_end]

    # v3 硬门 #5/#6: mining ∪ I1..I3 完整覆盖训练段, 无空洞; I3 恰终于 train_end
    mine_cover = set(range(pos[ts_start], pos[mine_end] + 1))
    if mine_cover & covered:
        raise InnerFoldError("mining 与 inner 段交叠")
    union = mine_cover | covered
    if union != train_span:
        holes = sorted(train_span - union)
        raise InnerFoldError(
            f"mining/I1/I2/I3 未完整覆盖训练段: 空洞 {len(holes)} 日 (首个 {cal[holes[0]] if holes else '-'})")
    if prev_val_end_pos != pos[ts_end]:
        raise InnerFoldError(f"I3 未终于 outer_train_end ({cal[prev_val_end_pos]} ≠ {ts_end})")
    ov = m.get("outer_val_start")
    if ov is not None and prev_val_end_pos >= pos[_iso(ov)]:
        raise InnerFoldError("inner 段与 outer validation 交叠")


def manifest_matches_inputs(manifest: Mapping[str, Any], trading_index: Sequence[Any]) -> bool:
    try:
        validate_inner_fold_manifest(manifest, trading_index)
        return True
    except InnerFoldError:
        return False
