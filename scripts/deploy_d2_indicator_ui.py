"""Deploy only the D2 adapter/component, preserving the live HMM integration."""
import argparse,shutil
from datetime import datetime,timezone
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target',type=Path,required=True);a=p.parse_args()
    source=Path(__file__).resolve().parents[1];target=a.target.resolve()
    backup=target/'certalpha_runs/d2_indicators/deploy_backups'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup.mkdir(parents=True)
    files=['certalpha/d2_research_web.py','webapp-ui/src/pages/OnlineShadow.tsx']
    for name in files:
        dst=backup/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target/name,dst)
    path=target/files[0];text=path.read_text(encoding='utf-8')
    insertion='    from .d2_indicator_web import overview as indicators\n    current=indicators(root)\n    if current is not None:return current\n'
    if insertion not in text:
        if text.count('def overview(root):\n')!=1:raise ValueError('unexpected live D2 adapter')
        text=text.replace('def overview(root):\n','def overview(root):\n'+insertion)
        path.write_text(text,encoding='utf-8',newline='\n')
    path=target/files[1];text=path.read_text(encoding='utf-8')
    if "from './D2IndicatorLearning'" not in text:
        needle="import { D2NumericalLearning, type NumericalLearning } from './D2NumericalLearning'"
        if text.count(needle)!=1:raise ValueError('unexpected live D2 UI import')
        text=text.replace(needle,needle+"\nimport { D2IndicatorLearning, isIndicator, type IndicatorLearning } from './D2IndicatorLearning'")
        for before,after in [('useState<NumericalLearning|null>','useState<NumericalLearning|IndicatorLearning|null>'),
            ('numerical_learning:NumericalLearning|null','numerical_learning:NumericalLearning|IndicatorLearning|null'),
            ('<D2NumericalLearning data={numerical}/>','{isIndicator(numerical)?<D2IndicatorLearning data={numerical}/>:<D2NumericalLearning data={numerical}/>}')]:
            if text.count(before)!=1:raise ValueError('unexpected live D2 UI binding')
            text=text.replace(before,after)
        path.write_text(text,encoding='utf-8',newline='\n')
    for name in ['certalpha/d2_indicator_web.py','webapp-ui/src/pages/D2IndicatorLearning.tsx']:
        if (target/name).exists():shutil.copy2(target/name,backup/Path(name).name)
        shutil.copy2(source/name,target/name)
    print('D2 UI deployed; backup:',backup)
