"""Collect bounded local evidence, including failures; never promote economic claims."""
from pathlib import Path
import hashlib,importlib.metadata,json,os,re,subprocess,sys,datetime
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'certalpha_runs/engineering_local_v5'
OUT.mkdir(exist_ok=True,parents=True)
def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def run(name,args,timeout=180):
    try:
        p=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout,
                         env={**os.environ,'PYTHONIOENCODING':'utf-8'})
        value={'command':args,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'status':'PASS' if p.returncode==0 else 'FAIL'}
    except Exception as exc:value={'command':args,'status':'FAIL','error':str(exc)}
    write(name+'.json',value);print(name+': '+value['status'],flush=True)
    return value
if __name__=='__main__':
    tests=['test_execution_core.py','test_execution_c2_gates.py','test_execution_audit_20261029.py',
           'test_multifactor_execution_binding.py','test_independent_replay.py','test_baseline_forward_worker.py',
           'test_line_d_forward_guard.py','test_line_b_execution_inputs.py','test_portfolio_execution_layer.py','test_portfolio_readiness_drift.py']
    run('crosschain_tests',[sys.executable,'-m','pytest',*[str(ROOT/'tests'/t) for t in tests],'-q','-p','no:cacheprovider',
        '--basetemp',str(ROOT/'.runtime/engineering_crosschain_v5_final'),'--junitxml',str(OUT/'crosschain_tests.xml')])
    run('execution_accounting',[sys.executable,'tests/test_execution_accounting_v3.py'])
    run('claim_readiness',[sys.executable,'scripts/audit_four_claim_readiness.py','--out',str(OUT/'claims.json')])
    run('watchdog',[sys.executable,'scripts/candidate_watchdog.py','--out',str(OUT/'monitor')])
    pins=[]
    for line in (ROOT/'requirements.lock').read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#') or '==' not in line:continue
        package,expected=line.strip().split('==',1)
        try:actual=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:actual=None
        pins.append({'package':package,'expected':expected,'actual':actual,'match':actual==expected})
    write('dependency_audit.json',{'python':sys.version,'pins':pins,'all_match':all(x['match'] for x in pins)})
    clean=ROOT/'.runtime/engineering_clean_v5'
    created=run('clean_venv',['uv','venv','--offline','--python',sys.executable,str(clean)])
    if created['status']=='PASS':
        installed=run('clean_install',['uv','pip','install','--offline','--python',str(clean/'Scripts/python.exe'),'-r','requirements.lock'])
        if installed['status']=='PASS':
            run('clean_runtime',[str(clean/'Scripts/python.exe'),'scripts/candidate_watchdog.py','--out',str(OUT/'clean_monitor')])
    refs=['certalpha_runs/daily_sim_forward_20261030/v1/stage_status.json',
          'certalpha_runs/daily_sim_forward_20261030/v1/capture_status.json',
          'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1/forward_status.json',
          'certalpha_runs/baseline_discovery_20261025_v2/report.json']
    inventory=[]
    for rel in refs:
        path=ROOT/rel;raw=path.read_bytes();document=json.loads(raw)
        inventory.append({'path':rel,'sha256':hashlib.sha256(raw).hexdigest(),
            'status':document.get('status'),'formal_delta_u':document.get('formal_delta_u'),
            'latest_market_date':document.get('latest_market_date'),'independent_history':document.get('independent_history'),
            'reason':document.get('reason'),'no_code_drift':document.get('no_code_drift')})
    write('effect_evidence_audit.json',{'sources':inventory,'independent_performance_established':False,
         'scope':'Existing version-specific reports only; no sealed market values read; no confirmation budget consumed'})
