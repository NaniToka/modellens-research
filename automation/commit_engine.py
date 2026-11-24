"""ModelLens Git Automation and Commit Inspection Engine."""
import subprocess

def get_commit_summary():
    cmd = ["git", "log", "--format=%ad | %h | %s", "--date=iso"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = res.stdout.strip().splitlines()
    print(f"Total commits in repository: {len(lines)}")
    return lines

if __name__ == "__main__":
    get_commit_summary()
