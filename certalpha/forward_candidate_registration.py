"""Register an independent candidate for a new actual session after a missed first seal."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .forward_daily_service import checked_active, exclusive, ledger_status, now, read, sha
from .forward_publication import pending_candidate
from .forward_signal_timing import deadline, seal_allowed

REGISTER = """
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from certalpha.factor_forward_accounts import register,verified
from certalpha.forward_daily_service import read
previous=read(Path(sys.argv[2])/'contract.json')
candidate=Path(sys.argv[3])
if not candidate.exists():
    register(candidate,Path(sys.argv[2])/'source_factor_manifest.json',Path(sys.argv[4]),
             first_signal_date=sys.argv[5],top_n=previous['execution']['top_n'],
             capital_cny=previous['execution']['capital_cny'],
             history_window_sessions=previous['warmup_sessions'],
             statistical_family_size=previous['statistical_family_size'],seal_next_session=True)
new=verified(candidate)
ignore={'sha256','registered_at_utc','first_signal_date','calendar_sha256'}
if new['first_signal_date']!=sys.argv[5] or any(
        new.get(k)!=previous.get(k) for k in (new.keys()|previous.keys())-ignore):
    raise ValueError('Candidate contract differs from frozen policy')
"""


def save(path, body):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding="utf-8")
    os.replace(stage,path)


def register_current_candidate(active_path, day):
    active_path = Path(active_path).resolve()
    root = active_path.parent
    with exclusive(root/"forward_activation.lock") as acquired:
        if not acquired:
            return
        active, runtime, active_campaign, contract = checked_active(active_path)
        if (not seal_allowed(contract,day,now()) or day<=contract["first_signal_date"]
                or ledger_status(active_campaign)["inputs"]):
            return
        pending = pending_candidate(active_path)
        prior_campaign = active_campaign
        missed = {contract["first_signal_date"]}
        if pending is not None:
            _, _, prior_campaign, previous = pending
            if (day<=previous["first_signal_date"] or now()<deadline(previous,previous["first_signal_date"])
                    or ledger_status(prior_campaign)["inputs"]):
                return
            missed.add(previous["first_signal_date"])
        candidate = root/f"campaign_90d_automated_from_{day.replace('-','')}"
        calendar_path = root/f"calendar_for_{day}.json"
        save(calendar_path,{"sessions":contract["sessions"],"source_contract_sha256":contract["sha256"]})
        seed = {}
        for year in (int(day[:4])-1,int(day[:4])):
            name=f"calendar_{year}.json"
            for source in sorted(prior_campaign.glob(f"market_sources/*/attempt_*/{name}"),reverse=True):
                data=read(source)
                if data.get("error_code")=="0" and data.get("rows"):
                    seed[name]=source
                    break
            else:
                raise ValueError(f"Missing source-bound calendar year {year}")
        subprocess.run([sys.executable,"-B","-c",REGISTER,str(runtime),str(active_campaign),str(candidate),
                        str(calendar_path),day],check=True,timeout=120)
        dest=candidate/"market_sources"/day/"attempt_calendar_seed"
        dest.mkdir(parents=True,exist_ok=True)
        for name,source in seed.items():
            target=dest/name
            if not target.exists():
                target.write_bytes(source.read_bytes())
            if sha(target)!=sha(source):
                raise ValueError("Seeded calendar evidence changed")
        registered=read(candidate/"contract.json")
        pointer=root/f"pending_candidate_{day}.json"
        payload=dict(active,csmar_action_evidence=True,campaign=candidate.name,runtime=runtime.name,contract_sha256=registered["sha256"],
                     first_signal_date=day,first_possible_execution_date=deadline(registered,day).date().isoformat(),
                     effective_at_utc=registered["registered_at_utc"])
        payload["unsealed_planned_signal_dates"]=sorted(set(active.get("unsealed_planned_signal_dates",[]))|missed)
        payload["superseded_campaigns"]=[*active.get("superseded_campaigns",[]),active_campaign.name]
        save(pointer,payload)
        checked_active(pointer)
        pending_path=root/"pending_forward.json"
        if pending_path.exists():
            backup=root/f"pending_forward_expired_{time.time_ns()}.json"
            backup.write_bytes(pending_path.read_bytes())
        save(pending_path,{"pointer":pointer.name,"contract_sha256":registered["sha256"],
                           "prior_active_sha256":sha(active_path),
                           "missed_signal_dates":sorted(missed),
                           "calendar_source_hashes":{str(path):sha(path) for path in seed.values()}})
