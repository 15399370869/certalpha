"""Inspect the release inventory without running tests or publishing a new baseline."""
import json

from run_all import TESTS, verify_inventory


def main():
    inventory, issues = verify_inventory(TESTS)
    sealed = set((inventory or {}).get("test_files", []))
    discovered = set(TESTS)
    print(json.dumps({
        "current_files": len(discovered),
        "sealed_files": len(sealed),
        "added": sorted(discovered - sealed),
        "missing": sorted(sealed - discovered),
        "issues": issues,
    }, ensure_ascii=False, indent=2))
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
