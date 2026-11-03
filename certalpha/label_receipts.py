"""Check source-bound availability for every frozen sample before statistics."""
import hashlib
import json
from pathlib import Path
from .evaluation_protocol import content_hash
from .execution_verification import label_available


def check_label_receipts(directory, *, expected_samples, evaluation_at):
    root=Path(directory);missing=[];invalid=[];seen=set()
    for sample in expected_samples:
        key=str(sample['sample_id'])
        if key in seen:raise ValueError('duplicate frozen label sample')
        seen.add(key)
        path=root/(hashlib.sha256(key.encode()).hexdigest()+'.json')
        if not path.is_file():missing.append(key);continue
        try:
            r=json.loads(path.read_text(encoding='utf8'))
            if r.get('sha256')!=content_hash({k:v for k,v in r.items() if k!='sha256'}):raise ValueError('receipt modified')
            for f,v in sample.items():
                if r.get(f)!=v:raise ValueError('receipt/sample binding mismatch: '+f)
            if not r.get('source_files_sha256'):raise ValueError('no dependency source binding')
            for name,digest in r['source_files_sha256'].items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('source changed')
            if not label_available(r,evaluation_at=evaluation_at):raise ValueError('label not actually available')
        except (ValueError,KeyError,OSError,TypeError) as exc:invalid.append({'sample_id':key,'reason':str(exc)})
    return {'status':'READY' if seen and not missing and not invalid else 'BLOCKED',
            'expected_samples':len(seen),'missing':missing,'invalid':invalid,
            'evaluated_at':str(evaluation_at),'labels_replaced':False}
