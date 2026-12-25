"""Closing-time chain for the price-only account set.

Gate on the Hithink snapshot, append raw BaoStock sessions, rebuild the panel,
score, execute every account and republish the overview. Every step leaves a
receipt; a failed step stops the chain instead of publishing partial numbers.
"""
import argparse, json, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
O2 = ROOT / 'outputs/account_price_replay_v2'
RUNS = ROOT / 'certalpha_runs/account_price_v2'
PY = sys.executable


def read(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding='utf8'))
    except Exception:
        return default


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding='utf8')
    os.replace(tmp, p)


def contract():
    cat = read(ROOT / 'certalpha_runs/simulation_dashboard/catalog.json')
    entry = next(x for x in cat['datasets'] if x['id'] == 'full-market-20261103')
    root = Path(entry.get('original_root', entry['root']))
    return json.loads((root / 'historical_contract/contract.json').read_text(encoding='utf-8-sig'))


def latest_session(sessions, now, after=(19, 30)):
    today = now.date().isoformat()
    if today in sessions and (now.hour, now.minute) >= after:
        return today
    prior = [d for d in sessions if d < today]
    return prior[-1] if prior else None


def snapshot_target():
    runs = ROOT / 'certalpha_runs/market_tools/runs'
    for p in sorted(runs.glob('*/dashboard.json'), key=lambda x: x.stat().st_mtime, reverse=True):
        body = read(p, {}) or {}
        if body.get('target_date'):
            return body['target_date']
    return None


def call(step, args, timeout, log):
    started = time.time()
    proc = subprocess.run([PY, *args], cwd=str(ROOT), capture_output=True, text=True, encoding='utf8', errors='replace', timeout=timeout)
    entry = dict(step=step, argv=args, returncode=proc.returncode, seconds=round(time.time() - started, 1),
                 tail=(proc.stdout or '')[-1500:], error=(proc.stderr or '')[-1500:])
    with log.open('a', encoding='utf8') as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + '\n')
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--date')
    parser.add_argument('--after', default='19:30')
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    a = parser.parse_args()
    now = datetime.now()
    sessions = contract()['sessions']
    target = a.date or latest_session(sessions, now, tuple(int(x) for x in a.after.split(':')))
    if target not in sessions:
        print(json.dumps(dict(state='skipped', reason='no contracted session', target=target), ensure_ascii=False))
        return 0
    receipt_path = RUNS / 'receipts' / f'{target}.json'
    previous = read(receipt_path, {}) or {}
    if previous.get('state') == 'completed' and not a.force:
        print(json.dumps(dict(state='unchanged', target=target), ensure_ascii=False))
        return 0
    RUNS.mkdir(parents=True, exist_ok=True)
    log = RUNS / 'daily.log'
    steps = []
    obs = snapshot_target()
    if obs != target:
        entry = call('hithink-update', ['-m', 'certalpha.market_tools', '--scheduled'], 900, log)
        steps.append(entry)
        obs = snapshot_target()
    if obs != target:
        save(receipt_path, dict(state='blocked', target=target, reason='hithink snapshot not at target', snapshot_target=obs,
                                steps=steps, checked_at=now.isoformat()))
        print(json.dumps(dict(state='blocked', target=target, snapshot_target=obs), ensure_ascii=False))
        return 2
    dates = [d for d in sessions if '2026-11-04' <= d <= target]
    entry = call('bars', ['scripts/backfill_price_v2_bars.py', '--start', target, '--end', target], 2400, log)
    steps.append(entry)
    extend = read(O2 / 'bars_extend_receipt.json', {}) or {}
    if entry['returncode'] != 0:
        save(receipt_path, dict(state='failed', target=target, failed='bars', steps=steps, checked_at=now.isoformat()))
        print(json.dumps(dict(state='failed', failed='bars'), ensure_ascii=False))
        return 3
    for step, argv, timeout in [
        ('prep', ['scripts/replay_account_price_v2.py', 'prep', '--end', target], 3600),
        ('scores', ['scripts/replay_account_price_v2.py', 'scores'], 3600),
    ]:
        entry = call(step, argv, timeout, log)
        steps.append(entry)
        if entry['returncode'] != 0:
            save(receipt_path, dict(state='failed', target=target, failed=step, steps=steps, checked_at=now.isoformat()))
            print(json.dumps(dict(state='failed', failed=step), ensure_ascii=False))
            return 3
    procs, shard_logs = [], []
    width = len(contract()['factors']) // a.shards + 1
    for i in range(a.shards):
        lo, hi = i * width, min((i + 1) * width, len(contract()['factors']))
        if lo >= hi:
            continue
        out = RUNS / f'shard_{lo}_{hi}.out'
        shard_logs.append(out)
        procs.append(subprocess.Popen([PY, 'scripts/replay_account_price_v2.py', 'execute', '--start', str(lo), '--stop', str(hi), '--end', target],
                                      cwd=str(ROOT), stdout=out.open('w', encoding='utf8'), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    steps.append(dict(step='execute', returncode=max(codes), seconds=None, shards=codes))
    if max(codes) != 0:
        save(receipt_path, dict(state='failed', target=target, failed='execute', steps=steps, checked_at=now.isoformat()))
        print(json.dumps(dict(state='failed', failed='execute'), ensure_ascii=False))
        return 3
    entry = call('publish', ['scripts/publish_account_price_v2.py'], 3600, log)
    steps.append(entry)
    summary = read(O2 / 'dashboard' / 'replay_summary.json', {}) or {}
    state = 'completed' if entry['returncode'] == 0 and summary.get('valuation_day') == target else 'failed'
    save(receipt_path, dict(state=state, target=target, steps=steps, summary=summary, checked_at=datetime.now().isoformat()))
    print(json.dumps(dict(state=state, target=target, median=summary.get('net_return_median'), mean=summary.get('net_return_mean'),
                          positive=summary.get('positive'), negative=summary.get('negative')), ensure_ascii=False))
    return 0 if state == 'completed' else 3


if __name__ == '__main__':
    raise SystemExit(main())
