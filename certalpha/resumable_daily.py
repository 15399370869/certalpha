"""Resume only verified completed stages; retain all attempt logs."""
import json
from pathlib import Path
import sys
import uuid
from . import capture_checkpoints as checkpoints
from .durable_steps import run_step, StepFailure


def step(root, run, name, args, outputs, *, resumable=False, timeout=1800):
    root, run = Path(root).resolve(), Path(run).resolve()
    if checkpoints.load(run, name) is not None:
        print('verified reuse', name, flush=True)
        return
    args = list(args)
    for rel in outputs:
        path = checkpoints.bounded(run, rel)
        if path.exists():
            if resumable:
                if '--resume' not in args:args.append('--resume')
            else:
                # Preserve partial derived artifacts instead of overwriting them.
                archive = checkpoints.bounded(run, '_partial/' + uuid.uuid4().hex + '/' + rel)
                archive.parent.mkdir(parents=True, exist_ok=True)
                path.rename(archive)
    attempt = run / '_attempts' / name / uuid.uuid4().hex
    print('starting', name, flush=True)
    try:
        run_step(root, attempt, name, [sys.executable, '-u', *args], timeout=timeout)
        # A completed full-roster attempt can contain source gaps (e.g. a
        # delisted name has no rows in this interval). Keep those in the report
        # and let lifecycle reconciliation and the unchanged admission gate
        # judge them; stage completion is not complete market coverage.
        if name == 'other_sources_step':
            report = json.loads((run/'other_sources/collection_log.json').read_text(encoding='utf-8'))
            if report['failures']:raise StepFailure(name, 'INCOMPLETE_CAPTURE')
        files = []
        for rel in outputs:
            path = checkpoints.bounded(run, rel)
            if not path.exists():raise ValueError('missing stage output: ' + rel)
            files.extend(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else files.append(path)
        checkpoints.seal(run,name,{'completed':True},files)
    except Exception as exc:
        exc.run = str(run)
        raise
