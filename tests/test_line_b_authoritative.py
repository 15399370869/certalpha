import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('b_authority',ROOT/'scripts/line_b_finalize_authoritative.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def test_supplier_source_maps_all_three_fields_and_display():
    code='price_ceiling:t[47],price_floor:t[48],zsj:t[4];"昨\u2003收:",this.props.codeState.hq[4]'
    assert set(m.semantic_assertions(code))=={'limit_up','limit_down','previous_close'}

@pytest.mark.parametrize('missing',['price_ceiling:t[47]','price_floor:t[48]','zsj:t[4]','昨\u2003收:','this.props.codeState.hq[4]'])
def test_supplier_semantic_drift_blocks_reuse(missing):
    code='price_ceiling:t[47],price_floor:t[48],zsj:t[4];"昨\u2003收:",this.props.codeState.hq[4]'
    with pytest.raises(ValueError):m.semantic_assertions(code.replace(missing,''))
