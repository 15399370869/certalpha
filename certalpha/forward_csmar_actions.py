"""Date- and count-verified CSMAR evidence for forward input assembly."""
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from .forward_signal_timing import seal_allowed

# CSMAR TRD data dictionary, ShrTyp classification. These rows change
# ownership or circulation of existing shares, without a pro-rata entitlement.
HOLDING_ONLY_CHANGES = frozenset({"00005", "00009", "60000"})
# https://file.csmar.com/group1/M00/AA/99/CuIKV2XAnKiABeLbAB4nDGC5Ano840.pdf
# These capital changes also require observed continuity of the reference price.
CAPITAL_CHANGES_REQUIRING_REFERENCE = frozenset({"00050","00060","00070","05000","06000","40000"})

SPECS = {
    "distribution": ("TRD_Cptl", "Stkcd", "Exdistdt", "Stkcd Disttyp Annodt Exdistdt Paydt Amount Roprc Markettype"),
    "rights": ("RS_Robasic", "Stkcd", "Exddt", "Stkcd Roadt Regdt Exddt Paystdt Payclsdt Tlstdt Roprc Rorto Roexdprc Rnshrro EQEventID"),
    "dividend": ("CD_Dividend", "Stkcd", "Exdistdt", "Stkcd Finyear Disye Rank Schedu Ddadt Annocont Regdt Exdistdt Divdt Paydt Perspt Pertran Btperdiv Atperdiv Trfojb DistributionBaseShares"),
    "factors": ("TRD_AdjustFactor", "Symbol", "TradingDate", "TradingDate Symbol FwardFactor BwardFactor CumulateFwardFactor CumulateBwardFactor"),
    "cap_change": ("TRD_Capchg", "Stkcd", "Shrchgdt", "Stkcd Shrchgdt Shrtyp Nshrttl Nshra Nshrrot Nshrprf"),
}


def query_spec(name, start, day):
    table, _, date_col, cols = SPECS[name]
    return {"table": table, "columns": cols.split(),
            "condition": f"{date_col} >= '{start}' AND {date_col} <= '{day}'",
            "startTime": f"{int(start[:4])-1}-01-01" if name in {"dividend","rights"} else start,
            "endTime": day}


def dec(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Nonfinite CSMAR event field")
    return result


class CsmarActionEvidence:
    def __init__(self, paths, start, day, roster, contract):
        self.refs = {}
        self.table_source = {}
        self.rows = {name: defaultdict(list) for name in SPECS}
        self.first_signal = contract["first_signal_date"]
        exchanges = {r["code"]: r["exchange"] for r in roster}
        received = set()
        for path in map(Path, paths):
            raw = path.read_bytes()
            self.refs[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
            body = json.loads(raw)
            if body["source"] != "CSMAR_PYTHON_API" or not seal_allowed(
                    contract, day, datetime.fromisoformat(body["observed_at"])):
                raise ValueError("CSMAR source or acquisition window is invalid")
            for name, result in body["results"].items():
                if name not in SPECS:
                    continue
                if name in received or result["request"] != query_spec(name, start, day):
                    raise ValueError(f"Duplicate or wrong-scope CSMAR query: {name}")
                received.add(name)
                self.table_source[name] = str(path.resolve())
                count, query = result["count"], result["rows"]
                if count["code"] != 0:
                    raise ValueError(f"CSMAR count query failed: {name}")
                if query["code"] == 0:
                    rows = query["data"]["previewDatas"]
                elif query["code"] == -5501 and count["data"] == 0 and query.get("data") is None:
                    # CSMAR reports a successful zero count and a no-rows business response.
                    rows = []
                else:
                    raise ValueError(f"CSMAR returned a failed query: {name}")
                if type(count["data"]) is not int or count["data"] != len(rows):
                    raise ValueError(f"Truncated CSMAR query: {name}")
                _, code_col, date_col, cols = SPECS[name]
                factor_keys = set()
                for row in rows:
                    code, date = str(row[code_col]), row[date_col]
                    if not set(cols.split()) <= row.keys() or not start <= date <= day:
                        raise ValueError(f"Invalid CSMAR row: {name}")
                    if code not in exchanges:
                        continue
                    if name == "distribution" and {1:"SH",32:"SH",4:"SZ",16:"SZ"}.get(row["Markettype"]) != exchanges[code]:
                        raise ValueError("CSMAR distribution market mismatch")
                    if name == "factors":
                        if (code, date) in factor_keys or min(dec(row[k]) for k in ("FwardFactor", "BwardFactor")) <= 0:
                            raise ValueError("Invalid CSMAR factor row")
                        factor_keys.add((code, date))
                    self.rows[name][code].append((date, row))
        if received != SPECS.keys():
            raise ValueError("Incomplete CSMAR action tables")

    def confirms_empty(self, code, mcp_response, primary_has_events, bars=()):
        if (mcp_response.get("code") != 3002 or primary_has_events
                or any(self.rows[name].get(code) for name in SPECS if name!="cap_change")):
            return False
        changes = self.rows["cap_change"].get(code, ())
        if not changes:
            return True
        if any(row["Shrtyp"] not in HOLDING_ONLY_CHANGES | CAPITAL_CHANGES_REQUIRING_REFERENCE
               for _,row in changes):
            return False
        trading = [r for r in bars if r.get("tradestatus")=="1"]
        for date, row in changes:
            if row["Shrtyp"] in HOLDING_ONLY_CHANGES:
                continue
            previous = next((r for r in reversed(trading) if r["date"]<date),None)
            following = next((r for r in trading if r["date"]>=date),None)
            if (previous is None or following is None or previous.get("close") is None
                    or following.get("preclose") is None):
                return False
            close, reference = dec(previous["close"]), dec(following["preclose"])
            if min(close,reference)<=0 or abs(reference-close)>Decimal(".011"):
                return False
        return True

    def on(self, table, code, day):
        return [row for date, row in self.rows[table].get(code, ()) if date == day]

    def share_terms(self, event, primary, csmar):
        code, ex = event["code"], event["ex_date"]
        rows = self.on("distribution", code, ex)
        shares = [r for r in rows if r["Disttyp"]=="SD"]
        cash = [r for r in rows if r["Disttyp"]=="CA"]
        total = dec(event["per_share_bonus"])
        if (total <= 0 or len(shares)!=1 or dec(shares[0]["Amount"])!=total
                or not shares[0]["Paydt"] or shares[0]["Paydt"]<ex
                or len(shares)+len(cash)!=len(rows)):
            return primary,csmar
        cash_amount = dec(event["cash_dividend_per_share"])
        if cash_amount and (len(cash)!=1 or dec(cash[0]["Amount"])!=cash_amount
                            or not cash[0]["Paydt"] or cash[0]["Paydt"]<ex):
            return primary,csmar
        if not cash_amount and cash:
            return primary,csmar
        refs = " + ".join(sorted(self.refs))

        def fill(items, fields):
            description, bonus, reserve, amount, pay, listing = fields
            output = []
            for original, ref in items:
                item = dict(original)
                text = str(item.get(description) or "")
                sends, converts = "送" in text, "转" in text
                known = [item.get(bonus),item.get(reserve)]
                if sends == converts or any(x not in (None,"") and dec(x)<0 for x in known):
                    output.append((original,ref))
                    continue
                active, absent = (bonus,reserve) if sends else (reserve,bonus)
                if (item.get(active) in (None,"") or dec(item[active])!=total
                        or item.get(absent) not in (None,"") and dec(item[absent])!=0):
                    output.append((original,ref))
                    continue
                item[absent] = 0 if item.get(absent) in (None,"") else item[absent]
                if item.get(listing) in (None,""):
                    item[listing] = shares[0]["Paydt"]
                if not cash_amount and "派" not in text and item.get(amount) in (None,""):
                    item[amount] = 0
                if cash_amount and item.get(pay) in (None,"") and item.get(amount) not in (None,"") and dec(item[amount])==cash_amount:
                    item[pay] = cash[0]["Paydt"]
                output.append((item,ref+" + "+refs))
            return output

        return (fill(primary,("dividCashStock","dividStocksPs","dividReserveToStockPs",
                              "dividCashPsBeforeTax","dividPayDate","dividStockMarketDate")),
                fill(csmar,("Annocont","Perspt","Pertran","Btperdiv","Divdt","Paydt")))

    def cash_terms(self, event, primary, csmar):
        """Use a dated cash payment or corroborate independently sourced components."""
        code, ex = event["code"], event["ex_date"]
        rows = self.on("distribution", code, ex)
        if len(rows) != 1 or rows[0]["Disttyp"] != "CA" or event["per_share_bonus"]:
            return primary, csmar
        row = rows[0]
        pay = row["Paydt"]
        if not pay or pay < ex or dec(row["Amount"]) != dec(event["cash_dividend_per_share"]):
            return primary, csmar
        refs = " + ".join(sorted(self.refs))
        revised = [(dict(item,Divdt=pay), ref+" + "+refs)
                   if not item.get("Divdt") and item.get("Btperdiv") is not None
                   and dec(item["Btperdiv"])==dec(row["Amount"]) else (item,ref) for item,ref in csmar]
        if len(primary) < 2:
            return primary, revised
        components = [item for item, _ in primary]
        if any(not item.get("dividCashPsBeforeTax") for item in components):
            return primary, revised
        amounts = [dec(item["dividCashPsBeforeTax"]) for item in components]
        record = {item.get("dividRegistDate") for item in components}
        plans = {item.get("dividPlanAnnounceDate") for item in components}
        if (None in record or "" in record or len(record)!=1 or len(plans)!=len(components)
                or not all(plans) or sum(amounts)!=dec(row["Amount"])
                or any(item.get("dividPayDate")!=pay
                       or item.get("dividStocksPs") not in ("0","0.000000",0)
                       or item.get("dividReserveToStockPs") not in ("","0","0.000000",0,None)
                       or "派" not in str(item.get("dividCashStock"))
                       or any(mark in str(item.get("dividCashStock")) for mark in ("送","转","配"))
                       for item in components)):
            return primary, revised
        if any(item.get("Regdt") not in record or item.get("Divdt")!=pay
               or item.get("Btperdiv") is None or dec(item["Btperdiv"]) not in amounts
               or item.get("Perspt") not in (None,0) or item.get("Pertran") not in (None,0)
               for item, _ in revised):
            return primary, revised
        aggregate = dict(components[0], dividCashPsBeforeTax=str(row["Amount"]),
                         dividCashStock="现金派息（已核验同日分项）")
        return [(aggregate," + ".join(dict.fromkeys([*(ref for _,ref in primary),
                                                   *(ref for _,ref in revised), refs])))], []

    def historical_rights(self, event, bars):
        code, ex = event["code"], event["ex_date"]
        rights = self.on("rights", code, ex)
        if not rights:
            return None
        distributions = self.on("distribution", code, ex)
        factors = self.on("factors", code, ex)
        if (len(rights) != 1 or len(distributions) != 1 or len(factors) != 1
                or distributions[0]["Disttyp"] != "RO" or event["cash_dividend_per_share"]
                or event["per_share_bonus"]):
            raise ValueError("Ambiguous historical rights event")
        terms, distribution, factor = rights[0], distributions[0], factors[0]
        if not (terms["Regdt"] < terms["Paystdt"] <= terms["Payclsdt"] < ex
                <= terms["Tlstdt"] < self.first_signal and terms["Tlstdt"] == distribution["Paydt"]):
            raise ValueError("Rights event requires formal-period settlement")
        ratio, actual, price = (dec(terms["Rorto"]), dec(distribution["Amount"]), dec(terms["Roprc"]))
        if not 0 < actual <= ratio or price <= 0 or price != dec(distribution["Roprc"]):
            raise ValueError("Invalid rights entitlement or pricing inputs")
        preceding = [r for r in bars if r["date"] < ex and r.get("tradestatus") == "1"]
        current = [r for r in bars if r["date"] == ex]
        if not preceding or len(current) != 1:
            raise ValueError("Historical rights requires both observed trading marks")
        before = dec(preceding[-1]["close"])
        reference = dec(current[0]["preclose"])
        theoretical = (before + actual * price) / (1 + actual)
        if (before <= 0 or reference <= 0 or abs(theoretical - reference) > Decimal(".011")
                or abs(reference / before - dec(factor["FwardFactor"])) > Decimal(".0000005")):
            raise ValueError("Historical rights reference or factor mismatch")
        return {"date": ex, "instrument": code, "rights_ratio": str(ratio), "pricing_ratio": str(actual),
                "subscription_price": str(price), "listing_date": terms["Tlstdt"],
                "official_preclose": str(reference), "theoretical_reference": str(theoretical),
                "source_refs": sorted(self.refs)}
