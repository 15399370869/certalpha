from decimal import Decimal
import json
import os
from pathlib import Path

import pytest
from certalpha.multifactor_attribution import cost_attribution

pytestmark = pytest.mark.history


@pytest.fixture(scope="module")
def history_root():
    root = Path(os.environ.get("CERTALPHA_COST_HISTORY_DIR") or
                Path(__file__).resolve().parents[1] / "certalpha_runs/multifactor_pilot_20261028/v2")
    for name in ("executions/B_equal__base.json", "execution_registry.json"):
        if not (root / name).is_file():
            pytest.fail(f"Historical cost integration requires {root / name}")
    return root


def test_embedded_costs_close_once_to_gross(history_root):
    root=history_root
    d=json.loads((root/'executions/B_equal__base.json').read_text(encoding='utf-8'))
    reg=json.loads((root/'execution_registry.json').read_text(encoding='utf-8'))
    cm=next(p['cost_model'] for p in reg['protocols'] if p['protocol_id']=='portfolio_execution')
    a=cost_attribution(d,cm)
    total = sum(Decimal(str(fee)) for fee in a['fees_cny'].values())
    assert total == Decimal('5156760.79')
    assert a['net_return']+a['cost_drag']==pytest.approx(d['summary']['gross_return'])
    assert a['two_sided_turnover_on_initial']==pytest.approx(d['summary']['turnover'])

def test_reported_cost_tamper_rejected(history_root):
    root=history_root
    d=json.loads((root/'executions/B_equal__base.json').read_text(encoding='utf-8'))
    d['cost_detail']['total_cny']+=1
    cm={'half_spread_bps_per_edge':2,'residual_slippage_bps_per_edge':3}
    with pytest.raises(ValueError,match='reported total'):cost_attribution(d,cm)
