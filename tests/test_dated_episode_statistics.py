import pytest
from certalpha.portfolio_evaluation import closed_round_trips


@pytest.mark.parametrize('kind', ['CASH_PAYMENT', 'SHARE_CREDIT', 'TAX_DEBIT'])
def test_dated_action_without_episode_lineage_is_unavailable(kind):
    # Receipt may arrive after the original holding was fully liquidated.
    journal={'days':[{'corp_actions_applied':[{'kind':kind,'instrument':'000001',
                                            'cash_cents':100,'qty':10}],
                      'fees':[],'fills':[]}]}
    metrics,trips=closed_round_trips(journal)
    assert trips==[]
    for value in metrics.values():
        assert value['value'] is None
        assert 'episode' in value['reason']
