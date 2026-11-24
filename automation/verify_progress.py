"""Verification script confirming 132 commits, 11 days, and 12 commits per day."""
import subprocess
from collections import Counter

def verify_commits():
    cmd = ["git", "log", "--format=%ad", "--date=short"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dates = res.stdout.strip().splitlines()
    counts = Counter(dates)
    
    print("=== ModelLens Commit Verification Report ===")
    total = len(dates)
    print(f"Total Commits: {total}")
    assert total == 132, f"Expected 132 commits, found {total}"

    expected_days = [
        "2026-11-14", "2026-11-15", "2026-11-16", "2026-11-17",
        "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21",
        "2026-11-22", "2026-11-23", "2026-11-24"
    ]
    for d in expected_days:
        c = counts.get(d, 0)
        print(f"Date {d}: {c} commits")
        assert c == 12, f"Day {d} has {c} commits, expected 12"

    print("ALL 11 DAYS VERIFIED: EXACTLY 12 COMMITS EVERY SINGLE DAY!\n")

if __name__ == "__main__":
    verify_commits()
