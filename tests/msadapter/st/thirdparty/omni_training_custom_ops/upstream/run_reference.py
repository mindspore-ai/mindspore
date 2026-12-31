"""Run original Omni pytest sources with real PyTorch in an isolated test directory.

Use the interpreter that has torch_npu and the Omni distribution installed.
Arguments after the operator directory are passed to pytest unchanged.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    """Restore upstream filenames outside the MSAdapter import and pytest tree."""
    root = Path(__file__).resolve().parent
    cases = {path.parent.name for path in root.glob("*/test_*.py.txt")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", choices=sorted(cases))
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    source = root / args.operator
    with TemporaryDirectory(prefix="omni_reference_") as temp:
        tests = []
        for fixture in sorted(source.glob("test_*.py.txt")):
            target = Path(temp) / fixture.stem
            data = fixture.read_bytes()
            target.write_bytes(data)
            print(hashlib.sha256(data).hexdigest(), target.name, flush=True)
            tests.append(target.name)
        command = [sys.executable, "-m", "pytest", "--confcutdir", temp, *tests, *args.pytest_args]
        return subprocess.run(command, cwd=temp, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
