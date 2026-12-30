#!/bin/bash
set -e
case_dir=$(cd "$(dirname "$0")" && pwd)
exec python "$case_dir/../net_utils.py" "$case_dir"
