import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pku_dl_eval


def test_missing_factor_panel_is_not_silently_accepted(tmp_path):
    pd.DataFrame({"A": [1.]}).to_parquet(tmp_path / "factor_panel_DL01.parquet")
    with pytest.raises(ValueError, match="不完整"):
        pku_dl_eval.load_factor_panels(tmp_path)


def test_nonfinite_values_do_not_count_toward_spearman_sample():
    a = pd.Series(np.arange(30, dtype=float))
    b = a.copy()
    assert pku_dl_eval.cs_spearman(a, b) == pytest.approx(1)
    a.iloc[0] = np.inf
    assert np.isnan(pku_dl_eval.cs_spearman(a, b))
