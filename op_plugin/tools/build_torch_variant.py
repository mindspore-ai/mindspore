"""Select one Torch build target before configuring the plugin."""
import argparse
import importlib.metadata
import json
import os
import re
import subprocess
from pathlib import Path
import sys


def probe_torch():
    """Inspect installed Torch in a child process for build configuration."""
    try:
        distribution = importlib.metadata.distribution("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
    code = '''import json, torch
from pathlib import Path
print("MS_PLUGIN_TORCH=" + json.dumps({
 "version": torch.__version__.split("+", 1)[0],
 "full_version": torch.__version__,
 "build_type": "cpu" if torch.version.cuda is None and getattr(torch.version, "hip", None) is None else "accelerator",
 "cxx11_abi": int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 0)),
 "root": str(Path(torch.__file__).resolve().parent)}))
'''
    env = dict(os.environ)
    # Preserve caller import resolution (venv, editable install, explicit sys.path).
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in sys.path if p)
    # The plugin variant is CPU-only. Importing Torch for metadata must not
    # auto-load optional device extensions such as torch_npu, whose accelerator
    # runtime libraries may intentionally be absent in a CPU build environment.
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=60, check=False)
    lines = [line for line in run.stdout.splitlines() if line.startswith("MS_PLUGIN_TORCH=")]
    if run.returncode or len(lines) != 1:
        raise RuntimeError("Installed Torch cannot be inspected; repair the installation. " + run.stderr[-2000:])
    info = json.loads(lines[0].split("=", 1)[1])
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", info["version"]):
        raise RuntimeError("Only stable Torch release versions are supported")
    if info["version"] != distribution.version.split("+", 1)[0]:
        raise RuntimeError("Torch package metadata and imported Torch versions differ")
    return info


def build_arguments(info):
    """Use installed Torch, or bundled 2.7.1 only when Torch is absent."""
    if info is None:
        return ['-DOP_PLUGIN_TORCH_ROOT=', '-DOP_PLUGIN_TORCH_VERSION=2.7.1',
                '-DOP_PLUGIN_CXX11_ABI=1']
    return ['-DOP_PLUGIN_TORCH_ROOT='+info['root'],
            '-DOP_PLUGIN_TORCH_VERSION='+info['version'],
            '-DOP_PLUGIN_CXX11_ABI='+str(info['cxx11_abi'])]


def main():
    """Write one CMake argument per line; do not build a second variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--require-cpu', action='store_true',
                        help='Require an installed CPU Torch for the unified build')
    args = parser.parse_args()
    output = Path(args.output)
    output.unlink(missing_ok=True)
    info = probe_torch()
    if args.require_cpu and (info is None or info['build_type'] != 'cpu'):
        raise RuntimeError('The unified build requires an installed CPU Torch')
    arguments = build_arguments(info)
    output.write_text('\n'.join(arguments)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
