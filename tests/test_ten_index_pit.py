"""Offline tests. Real data tests run when the versioned local snapshot exists."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from certalpha import index_pit_v1 as v
from certalpha.pit_data import get_panel
from certalpha.index_backtest import api


class Base(unittest.TestCase):
    def test_catalog(self):
        expected = set("000300 000905 000852 000016 932000 399006 000688 000985 000510 000906".split())
        default = api("catalog", {})
        self.assertEqual({i["code"] for i in default["indices"]}, expected | {"SP500", "NASDAQ100"})
        self.assertEqual(default["snapshot_sha256"], v.PIN)
        newer = api("catalog", {"pit_source":"v1.2"})
        self.assertEqual({i["code"] for i in newer["indices"]}, expected)
        self.assertEqual(newer["snapshot_sha256"], v.PIN12)
        with self.assertRaises(ValueError):
            api("catalog", {"pit_source":"v1.3"})

    def test_v12_no_fallback(self):
        with patch.object(v,"PIN12","0"*64):
            with self.assertRaises(ValueError):
                get_panel(["close"],"pit_v12:hs300","2025-05-13","2025-05-14")

    def test_wrong_hash(self):
        with self.assertRaises(ValueError):
            v.checked(v.Path(__file__), "0"*64)

    def test_no_fallback(self):
        with patch.object(v,"snapshot",side_effect=ValueError("snapshot failed")):
            with self.assertRaisesRegex(ValueError,"snapshot failed"):
                get_panel(["close"],"pit_v1:hs300","2025-05-13","2025-05-14")

    def test_legacy(self):
        from certalpha import pit_data
        with patch.object(pit_data, "_load_base_bundle",side_effect=ValueError("legacy")):
            with self.assertRaisesRegex(ValueError,"legacy"):
                get_panel(["close"],"hs300","2025-05-13","2025-05-14")

    def test_no_large_inspection(self):
        with self.assertRaises(ValueError):
            api("alignment",dict(start="2015-01-04",end="2026-01-04",universe="zzqz"))


@unittest.skipUnless((v.ROOT/"snapshot.json").is_file(),"requires local snapshot")
class Local(unittest.TestCase):
    def test_pinned_snapshot_and_unmodified_noncore(self):
        info=v.snapshot()
        self.assertEqual(info["schema"],"index-alignment/v1.1")
        self.assertEqual(tuple(info["overrides"]),v.CORE)
        v.checked(v.ORIGINAL/"snapshot.json",info["parent"])
        data=v.finance(["equity_parent"],pd.DatetimeIndex(["2026-05-18"]),["000554"],info)
        self.assertTrue(data["equity_parent"].isna().all().all())

    def test_daily_roster_uses_same_snapshot(self):
        from certalpha.pit_sources import daily_mask
        days=pd.DatetimeIndex(["2026-05-18"])
        mask=daily_mask(days,None,"000300")
        self.assertEqual(int(mask.sum().sum()),300)
        self.assertEqual(mask.attrs["universe_coverage"]["snapshot_sha256"],v.PIN)

    def test_independent_annual_report_does_not_unquarantine_csmar(self):
        ix=pd.DatetimeIndex(["2013-03-27","2013-03-28","2014-04-28"])
        prior=v.finance(["net_profit"],ix,["000554"],v.snapshot())["net_profit"]["000554"]
        new=v.finance(["net_profit"],ix,["000554"],v.snapshot("v1.2"))["net_profit"]["000554"]
        self.assertTrue(pd.isna(prior.iloc[1]))
        self.assertNotEqual(new.iloc[0],np.float32(23672017.00))
        self.assertEqual(new.iloc[1],np.float32(23672017.00))
        self.assertEqual(new.iloc[2],prior.iloc[2])
        evidence=pd.read_parquet(v.ROOT12/"core/net_profit_events.parquet",
            filters=[("code","==","000554"),("rp","==",pd.Timestamp("2012-12-31"))])
        self.assertEqual(len(evidence),1)
        self.assertTrue(evidence.source.iloc[0].startswith("CNINFO"))
        self.assertEqual(evidence.eff.iloc[0],ix[1])
        self.assertEqual(evidence.net_profit.iloc[0],23672017.00)

    def test_v12_consolidated_original_precedes_revision(self):
        ix=pd.DatetimeIndex(["2019-04-08","2019-04-09","2019-04-24"])
        data=v.finance(["revenue","net_profit"],ix,["002267"],v.snapshot("v1.2"))
        np.testing.assert_array_equal(data["revenue"]["002267"],
            np.float32([5800338283.03+7642949839.74-5388463583.25,
                        8999288324.24,3765705508.89+8999288324.24-2896836571.79]))
        self.assertEqual(data["net_profit"].iloc[1,0],np.float32(404187524.13))
        self.assertNotEqual(data["revenue"].iloc[1,0],np.float32(8992964357.26))

    def test_v12_eod_and_open_have_their_own_lineage(self):
        args=(["net_profit","universe_member","security_id","is_tradable"],"pit_v12:sz50","2026-05-18","2026-05-19")
        close=get_panel(*args,asof_rule="after_close")
        early=get_panel(*args,asof_rule="before_open")
        self.assertEqual(close.metadata["finance"]["previous_revision"],v.PIN)
        self.assertEqual(close.metadata["source_manifest_anchor"],v.PIN12)
        self.assertEqual(close.metadata["finance"]["version"],"index-alignment/v1.2")
        self.assertTrue(early.data.iloc[0].isna().all())
        for k in args[0]:
            pd.testing.assert_series_equal(close.field(k).iloc[0],early.field(k).iloc[1],check_names=False,check_dtype=False)
        with self.assertRaises(ValueError):
            get_panel(["close"],"pit_v12:zzqz","2021-08-26","2021-08-26")

    def test_blocks(self):
        info=v.snapshot()
        for code, day in [("000985","2021-08-26"),("399006","2026-06-15"),("000510","2024-09-20"),
                          ("000300","2026-09-14"),("000905","2011-11-07")]:
            with self.assertRaises(ValueError):
                v.read_roster(code,day,day,info)

    def test_guard(self):
        with self.assertRaisesRegex(ValueError,"冲突"):
            get_panel(["limit_status_known"],"zz500","2012-01-06","2012-01-06",asof_rule="after_close")

    def test_same_day_reports(self):
        f=v.finance(["net_profit"],pd.DatetimeIndex(["2026-04-27","2026-04-28"]),
                    ["000012","000554"],v.snapshot())["net_profit"]
        # 000012 annual and Q1 were both published on April 28. Separate
        # manual TTM identities for Q3 2025 and Q1 2026 (raw CNY).
        np.testing.assert_allclose(f["000012"],[266772318+150395724-786449734,
                                               125668291-15869985-98642973],rtol=1e-6)
        np.testing.assert_allclose(f["000554"],[168955018.63]*2,rtol=1e-6)

    def test_bad_report_blocks_its_dependencies_only(self):
        dates=pd.DatetimeIndex(["2013-03-28","2013-08-28","2014-04-25","2014-04-28"])
        a=v.finance(["net_profit"],dates,["000554"],v.snapshot())["net_profit"]["000554"]
        self.assertTrue(a.iloc[:3].isna().all())
        np.testing.assert_allclose(a.iloc[3],10488192.87,rtol=1e-6)

    def test_pre_correction_has_own_evidence(self):
        dates=pd.DatetimeIndex(["2023-04-25","2023-04-26"])
        a=v.finance(["net_profit"],dates,["000019"],v.snapshot())["net_profit"]["000019"]
        np.testing.assert_allclose(a,[428720226.09+318389492.98-296948496.29,
                                      420764671.03+105444874.99-137438033.98],rtol=1e-6)
        self.assertFalse(np.isclose(a.iloc[1],420594871.27+105444874.99-137438033.98))

    def test_open_lag_and_identity(self):
        args=(["close","net_profit","listing_date","security_id","universe_member","is_tradable"],
              "pit_v1:sz50","2026-05-18","2026-05-19")
        eod=get_panel(*args,asof_rule="after_close")
        early=get_panel(*args,asof_rule="before_open")
        self.assertTrue(early.data.iloc[0].isna().all())
        for key in args[0]:
            pd.testing.assert_series_equal(early.field(key).iloc[-1],eod.field(key).iloc[0],
                                           check_names=False,check_dtype=False)
        self.assertTrue(eod.field("universe_member").sum(axis=1).eq(50).all())
        self.assertTrue(eod.field("security_id").notna().all().all())
        self.assertFalse(early.metadata["universe_coverage"]["membership_complete"])
        self.assertNotEqual(eod.metadata["query_hash"],early.metadata["query_hash"])

    def test_one_price_and_raw(self):
        fields=["open","close","is_one_price_limit_down","is_tradable","limit_down_price"]
        r=get_panel(fields,"zz500","2026-05-18","2026-05-18",asof_rule="after_close",adjustment="raw")
        down=r.field("is_one_price_limit_down")
        self.assertEqual(int(down.sum().sum()),1)
        self.assertFalse((r.field("is_tradable")&down).any().any())
        np.testing.assert_allclose(r.field("close").to_numpy()[down],r.field("limit_down_price").to_numpy()[down])
