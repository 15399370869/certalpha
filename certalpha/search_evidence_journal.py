"""Durable proposal-first journal. Development IC is not independent evidence.

One journal belongs to one writer/run. Hash chaining detects accidental edits;
it is not a signature or protection against a privileged administrator.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class SearchEvidenceJournal:
    def __init__(self, path, *, binding):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('x', encoding='utf-8')
        self.previous = '0' * 64
        self.sequence = 0
        self.append('RUN', binding)

    def append(self, kind, payload, observation=None):
        body = dict(sequence=self.sequence, previous=self.previous, kind=kind,
                    at_utc=datetime.now(timezone.utc).isoformat(), payload=payload)
        # Measurements are hash-bound but are never inputs to a research decision.
        if observation:
            body["observation"] = observation
        row = {**body, 'sha256': digest(body)}
        self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.previous = row['sha256']
        self.sequence += 1

    def close(self):
        self.stream.close()


def inspect_journal(path):
    previous = '0' * 64
    proposals, results, selections = {}, {}, []
    for sequence, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines()):
        row = json.loads(line)
        body = {k: v for k, v in row.items() if k != 'sha256'}
        if (row['sequence'] != sequence or row['previous'] != previous
                or row['sha256'] != digest(body)):
            raise ValueError('journal chain mismatch')
        previous = row['sha256']
        kind, item = row['kind'], row['payload']
        if sequence == 0 and kind != 'RUN':
            raise ValueError('journal must start with a run binding')
        if kind == 'PROPOSAL':
            identity = item['candidate_id']
            if identity in proposals or any(p not in results for p in item['parent_candidates']):
                raise ValueError('duplicate identity or unresolved parent')
            proposals[identity] = item
        elif kind == 'RESULT':
            identity = item['candidate_id']
            if identity not in proposals or identity in results:
                raise ValueError('result without unique preceding proposal')
            if item['status'] != 'EVALUATED' and item.get('daily_ic'):
                raise ValueError('engineering failure cannot have an invented IC series')
            results[identity] = item
        elif kind == 'SELECTION':
            selections.append(item)
    if not previous.strip('0'):
        raise ValueError('empty journal')
    evaluated = [r for r in results.values() if r['status'] == 'EVALUATED']
    grids = [tuple((d['fold_id'], d['date']) for d in r['daily_ic']) for r in evaluated]
    complete = bool(grids) and all(g == grids[0] for g in grids)
    return {
        'proposal_count': len(proposals), 'result_count': len(results),
        'pending_count': len(proposals) - len(results),
        'evaluated_count': len(evaluated),
        'engineering_failure_count': sum(r['status'] != 'EVALUATED' for r in results.values()),
        'distinct_evaluated_ast_count': len({r['ast_hash'] for r in evaluated}),
        'aligned_daily_ic_grid': complete,
        'selection_event_count': len(selections), 'tail_sha256': previous,
        'independent_evaluation': False,
        'statistical_inference': 'NOT_AUTHORIZED',
        'missing_for_return_tests': ['candidate execution journals', 'aligned net returns',
                                     'predeclared inference target and selection correction'],
        'claim_boundary': 'This run only. Inner-CV direction is selected from these same ICs; no naive p-value or independent effect claim.',
    }
