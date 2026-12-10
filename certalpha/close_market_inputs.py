"""Read only the server-bound D2 numerical research artifact, checking its chain."""
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo
from .public_factor_catalog import file_sha, json_sha

_HMM_LOCK = Lock()


def _read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def expected_close(root, now=None):
    """Latest scheduled completed close, using the registered session calendar."""
    root = Path(root).resolve()
    config = _read(root / 'profiles/pku_certalpha/d2_daily_v1.json')
    path = (root / config['calendar']).resolve()
    if not path.is_relative_to(root / 'certalpha_runs') or file_sha(path) != config['frozen_files'][config['calendar']]:
        raise ValueError('交易日历核验失败')
    sessions = _read(path)['sessions']
    if not sessions or sorted(set(sessions)) != sessions or any(date.fromisoformat(d).isoformat() != d for d in sessions):
        raise ValueError('交易日历无效')
    shanghai = ZoneInfo('Asia/Shanghai')
    clock = datetime.now(shanghai) if now is None else now.astimezone(shanghai)
    today = clock.date().isoformat()
    if today > sessions[-1]:
        raise ValueError('交易日历已过期')
    cutoff = clock.date() - timedelta(days=int(clock.time() < time(15)))
    return next(d for d in reversed(sessions) if d <= cutoff.isoformat())


def current_overview(root, *, now=None, include_d2=True):
    root = Path(root).resolve()
    base = (root / 'certalpha_runs').resolve()
    try:
        session = expected_close(root, now=now)
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return {'expected_session': None, 'hmm': {'status': 'CALENDAR_UNAVAILABLE'},
                'd2': {'status': 'CALENDAR_UNAVAILABLE'}}

    hmm = {'status': 'WAITING'}
    path = base / 'market_current/hmm_latest.json'
    if path.is_file():
        try:
            envelope = _read(path)
            observation = envelope['payload']
            if json_sha(observation) != envelope['sha256']:
                raise ValueError('HMM observation binding changed')
            latest = observation['latest']
            day = latest['date']
            if observation['schema'] != 'hmm-current-close/v1' or day > session:
                raise ValueError('invalid observation session')
            hmm = {'status': 'STALE', 'observed_session': day} if day < session else {
                'status': 'CURRENT', 'observed_session': day, 'state': latest['state'],
                'training_end': latest['training_end'], 'posterior_4': latest['posterior_4'],
                'confirm_reason': latest['confirm_reason'], 'label_level': latest['label_level'],
            }
        except (OSError, ValueError, KeyError, TypeError):
            hmm = {'status': 'EVIDENCE_BLOCKED'}
    try:
        manifest, _, _ = _hmm_inputs(base, session)
        if hmm['status'] == 'CURRENT' and (
            observation['market_sha256'] != manifest['sha256']['market.csv']
            or observation['calendar_sha256'] != manifest['sha256']['calendar.csv']
        ):
            hmm = {'status': 'WAITING', 'observed_session': session}
        hmm['can_calculate'] = True
    except (OSError, ValueError, KeyError, TypeError):
        hmm['can_calculate'] = False

    if not include_d2:
        return {'expected_session': session, 'hmm': hmm}

    d2 = {'status': 'WAITING', 'input_session': None, 'score_session': None}
    path = base / 'd2_daily/latest.json'
    if path.is_file():
        try:
            pointer = _read(path)
            receipt_path = (root / pointer['run'] / 'daily_receipt.json').resolve()
            if not receipt_path.is_relative_to(base) or file_sha(receipt_path) != pointer['receipt_sha256']:
                raise ValueError('daily receipt binding changed')
            receipt = _read(receipt_path)
            day = receipt['session']
            if day != pointer['session'] or day > session or receipt['status'] != pointer['admission']:
                raise ValueError('daily receipt session or admission mismatch')
            passed = (receipt['status'] == 'ADMITTED_FOR_SCORING'
                      and receipt.get('same_convention_proven') is True and not receipt['blockers'])
            d2 = {
                'status': 'STALE' if day < session else ('WAITING_SCORE' if passed else 'BLOCKED'),
                'input_session': day, 'score_session': None,
                'complete_stocks': receipt.get('complete_stocks'),
                'context_stocks': receipt.get('context_stocks'),
                'blockers': receipt['blockers'],
            }
            if day == session and passed and 'accepted_input' in receipt:
                d2.update(_score_current_d2(root, receipt_path.parent, receipt))
        except (OSError, ValueError, KeyError, TypeError):
            d2 = {'status': 'EVIDENCE_BLOCKED', 'input_session': None, 'score_session': None}
    return {'expected_session': session, 'hmm': hmm, 'd2': d2}


def _score_current_d2(root, run, receipt):
    """Score a single released cross-section with the bound v2 factor allocation."""
    import numpy as np
    from .d2_research_v2 import base, compose_factor_scores, load_combination_proposal

    binding = receipt['accepted_input']
    model = _read(root / 'certalpha_runs/d2_research_v2/latest.json')
    if model['sha256'] != binding['model_report_sha256']:
        raise ValueError('日更输入绑定的 D2 v2 模型已变化')
    report_path = (root / model['report']).resolve()
    if not report_path.is_relative_to(root / 'certalpha_runs') or file_sha(report_path) != model['sha256']:
        raise ValueError('D2 v2 模型报告核验失败')
    scope = _read(report_path)['scope']
    proposal = load_combination_proposal(report_path, model['sha256'], scope)
    contract = binding['feature_contract']
    if json_sha(contract) != scope['source_feature_contract_sha256']:
        raise ValueError('D2 日更特征与冻结训练合同不一致')
    panel = (run / binding['panel']).resolve()
    if not panel.is_relative_to(run) or file_sha(panel) != receipt['files_sha256'][binding['panel']]:
        raise ValueError('D2 已验收截面核验失败')
    ids = contract['feature_ids']
    day = receipt['session']
    with np.load(panel, allow_pickle=False) as values:
        stocks, dates, x, eligible = (values[k] for k in ('stocks', 'dates', 'x', 'eligible'))
    if (dates.tolist() != [day] or stocks.tolist() != scope['stocks'] or proposal['decision_day'] > day
            or x.shape != (1, len(stocks), len(ids)) or eligible.shape != (1, len(stocks))
            or eligible.dtype != np.bool_ or not eligible.any() or not np.isfinite(x[eligible]).all()):
        raise ValueError('D2 已验收截面的日期、股票池、资格或特征不完整')
    weights = {row['factor_id']: row['weight'] for row in proposal['factors']}
    ranked = np.stack([base.rank_panel(np.where(eligible, x[:, :, j], np.nan))
                       for j in range(len(ids))], axis=-1)
    scores, exposure = compose_factor_scores(ranked, ids, eligible, weights)
    order = sorted(((str(code), float(score)) for code, score in zip(stocks, scores[0]) if np.isfinite(score)),
                   key=lambda item: (-item[1], item[0]))
    return {'status': 'SCORED', 'score_session': day, 'model_decision_day': proposal['decision_day'],
            'score_count': len(order), 'top_scores': order[:10], 'factor_exposure': exposure}


def _hmm_inputs(base, session):
    directory = base / 'market_current'
    manifest = _read(directory / 'inputs.json')
    if manifest['session'] != session or not manifest['source'].strip():
        raise ValueError('最新收盘日的沪深 300 日线尚未就绪')
    market, calendar = (directory / name for name in ('market.csv', 'calendar.csv'))
    for path in (market, calendar):
        if not path.resolve().is_relative_to(base) or file_sha(path) != manifest['sha256'][path.name]:
            raise ValueError('最新收盘行情或交易日历核验失败')
    return manifest, market, calendar


def calculate_current_hmm(root):
    from scripts.publish_hmm_current import publish

    root = Path(root).resolve()
    if not _HMM_LOCK.acquire(blocking=False):
        raise ValueError('HMM 正在计算，请稍后刷新')
    try:
        now = datetime.now(ZoneInfo('Asia/Shanghai'))
        session = expected_close(root, now=now)
        base = (root / 'certalpha_runs').resolve()
        manifest, market, calendar = _hmm_inputs(base, session)
        return publish(root, market, calendar, source=manifest['source'], now=now,
                       expected_hashes=manifest['sha256'])['latest']
    finally:
        _HMM_LOCK.release()
