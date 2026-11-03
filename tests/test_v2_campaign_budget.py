from scripts.v2_campaign_chain import (
    build_campaign_governance,
    expand_shards,
    scaled_per_strategy_budget,
    summarize_strategy_runs,
)


def _protocol():
    return {
        "_sha16": "proto-v2",
        "decision": {"seed_list": [101, 102]},
        "shared_controls": {
            "folds": [1, 2],
            "strategies": ["A_stratified_random", "B_rule_grid",
                           "C_tpe_only", "D_cts_tpe"],
            "trial_budget_per_strategy_fold_seed": 480,
        },
    }


def test_shard_expansion_keeps_negative_controls_d_only():
    shards = expand_shards(_protocol())
    main = [s for s in shards if s["kind"] == "main"]
    neg = [s for s in shards if s["kind"] != "main"]
    assert len(main) == 4
    assert len(neg) == 4
    assert all(s["strategies"] == ["D_cts_tpe"] for s in neg)


def test_budget_is_per_strategy_not_multiplied_by_strategy_count():
    assert scaled_per_strategy_budget(480, 40, 1.0) == (480, 40)
    assert scaled_per_strategy_budget(480, 40, 0.05) == (24, 2)


def test_main_and_negative_stats_use_correct_denominators():
    report = {"runs": [
        {"strategy": "A_stratified_random",
         "stats": {"n_attempts": 480, "n_mine_passed": 48, "pass_rate": 0.1}},
        {"strategy": "D_thompson_tpe",
         "stats": {"n_attempts": 480, "n_mine_passed": 24, "pass_rate": 0.05}},
    ]}
    main, by = summarize_strategy_runs(report, "main")
    neg, _ = summarize_strategy_runs(report, "neg_label")
    assert main == {"n_attempts": 960, "n_mine_passed": 72, "pass_rate": 0.075}
    assert neg == by["D_thompson_tpe"]


def test_campaign_governance_rebuilds_from_all_ledgers_and_keeps_full_budget(tmp_path):
    run_dir = tmp_path / "main" / "shared" / "seed101_fold1" / "A" / "seed101"
    run_dir.mkdir(parents=True)
    rows = [
        {"candidate_id": "a", "canonical_hash": "ha", "status": "mine_passed",
         "evaluated": True, "code_version": "c", "data_hash": "d",
         "universe": "u", "date_range": ["x", "y"]},
        {"candidate_id": "b", "canonical_hash": "hb", "status": "static_rejected",
         "evaluated": False, "code_version": "c", "data_hash": "d",
         "universe": "u", "date_range": ["x", "y"]},
    ]
    (run_dir / "candidate_ledger.jsonl").write_text(
        "\n".join(__import__("json").dumps(x) for x in rows), encoding="utf-8")
    out = build_campaign_governance(tmp_path, _protocol(), "camp")
    assert out["budget"]["preregistered_total_candidate_budget"] == 9600
    assert out["budget"]["generated_attempts"] == 2
    assert out["trials"]["failed_attempts"] == 1
    assert (tmp_path / "multiple_testing_report.json").exists()

