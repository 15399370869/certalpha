"""Only report return contrasts when model coverage meets the registered minimum."""


def reportable(summary, review):
    p = summary["protocol"]
    if p.get("contract_version") != "v2.8" or p["generator"] != "model":
        return summary["contrasts"]
    threshold = p["design"]["minimum_receipt_fraction"]
    result = {}
    for pair, comparison in summary["contrasts"].items():
        missing = [a for a in pair.split("-") if a in "CDEF"
                   and review["arms"][a].get("matched", 0) < threshold * summary["arms"][a]["attempts"]]
        result[pair] = (dict(status="insufficient", cycles=comparison["cycles"], low_coverage=missing)
                        if missing else comparison)
    return result
