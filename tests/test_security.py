import subprocess
import sys


def test_bandit_no_high_severity():
    r = subprocess.run(
        [sys.executable, "-m", "bandit", "-r", "src", "-lll", "-q"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout
