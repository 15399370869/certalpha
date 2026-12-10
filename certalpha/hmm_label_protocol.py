"""Fixed research-only relabeling of a shared four-component fit."""
from collections import Counter, defaultdict
import numpy as np

from .hmm_market_observer import LABELS

THREE = ('三态·上行端', '三态·中间态', '三态·下行端')
TWO = ('二态·上行端', '二态·下行端')
UNKNOWN = '未确定'
CONFIDENCE = .55
PERSISTENCE = 2


def rank_window(window):
    means = np.asarray(window['means'])
    sigma = np.asarray(window['deviations'])[:, 0]
    occupancy = np.asarray(window['occupancy'])
    if not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError('发射分布的收益标准差无效')
    scores = means[:, 0] / sigma
    order = np.argsort(-scores, kind='stable')
    gaps = -np.diff(scores[order])
    minimum = max(20, int(np.ceil(window['train_sessions'] * .03)))
    adjacent = np.diff(-means[order, 0]) / np.sqrt(
        (sigma[order[:-1]]**2 + sigma[order[1:]]**2) / 2)
    window.update(ranked_components=order.tolist(), rank_scores=scores.tolist(),
                  adjacent_return_effect_size=adjacent.tolist(),
                  expected_duration=[1/(1-v) if v<1 else None for v in window['self_transition']],
                  min_effective_train_days=minimum)
    window['advisory_flags'] = dict(
        component_below_minimum=int((occupancy<minimum).sum()),
        self_transition_below_080=sum(v<.8 for v in window['self_transition']),
        expected_duration_below_5=sum(v is not None and v<5 for v in window['expected_duration']))
    gate_failures = []
    for labels, groups in (
        (LABELS, ((0,), (1,), (2,), (3,))),
        (THREE, ((0,), (1,2), (3,))),
        (TWO, ((0,1), (2,3))),
    ):
        sparse = any(occupancy[order[list(group)]].sum() < minimum for group in groups)
        tied = any(gaps[group[-1]] <= 1e-10 for group in groups[:-1])
        if not sparse and not tied:
            window['label_level'] = len(labels)
            window['map_reason'] = '四态排序通过' if not gate_failures else '；'.join(gate_failures)+'；已降级'
            return order, labels, groups
        failures = [reason for reason, flag in [('有效训练样本不足', sparse), ('分组边界排名并列', tied)] if flag]
        gate_failures.append(f"{len(labels)}态："+'、'.join(failures))
    window.update(label_level=0, map_reason='；'.join(gate_failures))
    return order, (), ()


def relabel(rows, windows):
    by_fit = defaultdict(list)
    for row in rows:
        by_fit[row['training_end']].append(row)
    observations = []
    baseline_reasons = Counter()
    for window in windows:
        batch = by_fit[window['training_end']]
        order, labels, groups = rank_window(window)
        streak = 0
        previous = None
        outcomes = Counter()
        baseline_reasons[window['v1_reason']] += 1
        for old in batch:
            raw = np.asarray(old['raw_probabilities'])
            posterior = raw[order].copy()
            scores = np.asarray(window['rank_scores'])[order]
            # Spread mass over tied ranks to preserve label-permutation invariance.
            for tied in np.split(np.arange(4),np.flatnonzero(-np.diff(scores)>1e-10)+1):
                posterior[tied] = posterior[tied].mean()
            grouped = [float(posterior[list(group)].sum()) for group in groups]
            best = int(np.argmax(grouped)) if grouped else None
            confidence = grouped[best] if best is not None else None
            candidate = labels[best] if confidence is not None and confidence>=CONFIDENCE else None
            streak = streak+1 if candidate and candidate==previous else int(candidate is not None)
            previous = candidate
            confirmed = streak>=PERSISTENCE
            reason = ('已确认' if confirmed else '窗口只能输出软标签' if not labels else
                      '后验低于阈值' if not candidate else '连续确认不足')
            outcomes[reason] += 1
            observations.append(dict(
                date=old['date'],training_end=old['training_end'],v1_state=old['state'],
                state=candidate if confirmed else UNKNOWN, label_level=len(labels) if confirmed else 'soft',
                window_label_level=len(labels), confidence=confidence if confidence is not None else float(posterior.max()),
                map_reason=window['map_reason'],
                confirm_reason=reason, posterior_4=dict(zip(LABELS,posterior.tolist())),
                probabilities=dict(zip(labels,grouped)) if labels else None))
        window['observation_days'] = len(batch)
        window['confirmation_counts'] = dict(outcomes)
        window['posterior_pass_rate'] = (outcomes['已确认']+outcomes['连续确认不足'])/len(batch)
    v1_mapped = sum(row['mapping_status']=='MAPPED' for row in rows)
    v1_confirmed = sum(row['state']!=UNKNOWN for row in rows)
    funnel=dict(total_days=len(rows), v1=dict(window_eligible=v1_mapped, confirmed=v1_confirmed,
                    window_rejected=len(rows)-v1_mapped, daily_rejected=v1_mapped-v1_confirmed,
                    window_reasons=dict(baseline_reasons)),
                v2=dict(window_eligible=sum(row['window_label_level']>0 for row in observations),
                    confirmed=sum(row['state']!=UNKNOWN for row in observations),
                    confirmed_four=sum(row['label_level']==4 for row in observations),
                    soft_days=len(observations),
                    daily_reasons=dict(Counter(row['confirm_reason'] for row in observations)),
                    window_levels=dict(Counter(w['label_level'] for w in windows))),
                advisory_windows={key:sum(w['advisory_flags'][key]>0 for w in windows)
                                  for key in windows[0]['advisory_flags']})
    return observations, funnel


def metric_cells(ics, weights, bootstrap, minimum):
    valid = np.isfinite(ics)
    w = weights[:,None] * valid
    values = np.where(valid,ics,0)
    mass = w.sum(axis=0)
    safe_mass = np.where(mass>0,mass,1)
    squares = (w*w).sum(axis=0)
    effective = mass**2/np.where(squares>0,squares,1)
    days = (w>0).sum(axis=0)
    mean = (w*values).sum(axis=0)/safe_mass
    correction = 1-squares/safe_mass**2
    variance = (w*(values-mean)**2).sum(axis=0)/safe_mass
    sd = np.sqrt(variance/np.where(correction>0,correction,1))
    bootstrap_mass = bootstrap @ w
    replicates = (bootstrap @ (w*values))/np.where(bootstrap_mass>0,bootstrap_mass,1)
    cells=[]
    for i in range(ics.shape[1]):
        enough = effective[i]+1e-8>=minimum
        samples=replicates[bootstrap_mass[:,i]>0,i]
        interval=np.quantile(samples,[.025,.975]).tolist() if enough and len(samples)>=.95*len(bootstrap) else None
        cells.append(dict(days=int(days[i]),effective_days=float(effective[i]),weight_sum=float(mass[i]),
                          rankic=float(mean[i]) if enough else None,
                          icir=float(mean[i]/sd[i]) if enough and sd[i]>1e-10 else None,
                          rankic_interval=interval))
    return cells

