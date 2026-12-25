"""Append raw BaoStock sessions to an existing per-code bar archive (price-only v2)."""
import argparse, csv, io, json, socket, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/account_price_replay_v2'
FIELDS = 'date,code,open,high,low,close,preclose,volume,amount,tradestatus,isST'


def sessions():
    cat = json.loads((ROOT / 'certalpha_runs/simulation_dashboard/catalog.json').read_text(encoding='utf8'))
    entry = next(x for x in cat['datasets'] if x['id'] == 'full-market-20261103')
    root = Path(entry.get('original_root', entry['root']))
    contract = json.loads((root / 'historical_contract/contract.json').read_text(encoding='utf-8-sig'))
    return contract['sessions']


def existing(path):
    with path.open(encoding='utf8') as fh:
        return list(csv.DictReader(fh))


def fetch(job):
    codes, deps, start, end, expected = job
    sys.path.insert(0, deps)
    import baostock as bs
    socket.setdefaulttimeout(20)
    for attempt in range(4):
        if bs.login().error_code == '0':
            break
        time.sleep(2 + attempt)
    else:
        raise RuntimeError('baostock login unavailable')
    done = 0
    problems = []
    try:
        for code in codes:
            path = OUT / 'bars' / (code + '.csv')
            rows = existing(path)
            have = {r['date'] for r in rows}
            missing = [d for d in expected if d not in have]
            if not missing:
                continue
            fetched = []
            for attempt in range(3):
                q = bs.query_history_k_data_plus(code, FIELDS, start_date=start, end_date=end, frequency='d', adjustflag='3')
                fetched = []
                while q.error_code == '0' and q.next():
                    fetched.append(q.get_row_data())
                if q.error_code == '0':
                    break
                bs.logout()
                time.sleep(1 + attempt)
                bs.login()
            if q.error_code != '0':
                problems.append([code, q.error_code])
                continue
            if any(r[1] != code for r in fetched):
                problems.append([code, 'instrument mismatch'])
                continue
            merged = {r['date']: r for r in rows}
            for r in fetched:
                if r[0] in expected:
                    merged[r[0]] = dict(zip(FIELDS.split(','), r))
            missing_after = [d for d in expected if d not in merged]
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=FIELDS.split(','))
            writer.writeheader()
            for day in sorted(merged):
                writer.writerow(merged[day])
            tmp = path.with_suffix('.extend')
            tmp.write_text(buf.getvalue(), encoding='utf8', newline='')
            tmp.replace(path)
            done += 1
            if missing_after:
                problems.append([code, 'no bar ' + ','.join(missing_after)])
    finally:
        bs.logout()
    return done, problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='2026-12-10')
    parser.add_argument('--end', default='2026-12-15')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    cal = sessions()
    expected = [d for d in cal if args.start <= d <= args.end]
    if not expected:
        raise SystemExit('no contracted session in window')
    active = json.loads((ROOT / 'certalpha_runs/factor_forward_accounts_20261103_v1/active.json').read_text(encoding='utf8'))
    codes = sorted(p.stem for p in (OUT / 'bars').glob('*.csv'))
    if len(codes) < 5000:
        raise SystemExit('bar archive incomplete')
    part = max(1, len(codes) // args.workers)
    jobs = [(codes[i:i + part], active['baostock_dependencies'], args.start, args.end, expected)
            for i in range(0, len(codes), part)]
    total, all_problems = 0, []
    with ProcessPoolExecutor(len(jobs)) as pool:
        for done, problems in pool.map(fetch, jobs):
            total += done
            all_problems.extend(problems)
            print('archived', total, 'problems', len(all_problems), flush=True)
    report = dict(window=expected, codes=len(codes), updated=total, problems=all_problems[:50], problem_count=len(all_problems))
    (OUT / 'bars_extend_receipt.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
