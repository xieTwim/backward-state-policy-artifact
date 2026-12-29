#!/usr/bin/env python3
"""Run the standard-library exact checks and compare with the supplied final results."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TASKS = [
    ("checker", []), ("oracle", []), ("oracle_mutations", []), ("two_stage", []),
    ("optimization", ["--selftest"]), ("optimization", []),
    ("attention_enumeration", []), ("one_copy", []), ("curl", []),
]

def main():
    with tempfile.TemporaryDirectory() as temp:
        for name, args in TASKS:
            command = [sys.executable, "-I", "-B", "-S", str(HERE / (name + ".py")), *args]
            expected = HERE / "results" / (name + ".json")
            output = Path(temp) / (name + ".json")
            compare = not args and expected.exists()
            if compare:
                command += ["--json", str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                print(result.stdout + result.stderr)
                raise SystemExit(result.returncode)
            if compare:
                assert json.loads(output.read_text()) == json.loads(expected.read_text()), name + ": final result differs"
            print("PASS", name, *args, "(final result matches)" if compare else "", flush=True)
        control = subprocess.run([sys.executable, "-I", "-B", "-S", str(HERE / "curl.py"), "--negative-control"],
                                 capture_output=True, text=True)
        assert control.returncode != 0 and "AssertionError" in control.stderr, "curl control was not detected"
        print("PASS curl negative control")
    print("All exact checks passed.")

if __name__ == "__main__":
    main()
