#!/bin/bash
# Assemble the Qwen2.5-VL dependencies next to LLM, before CI packages the test cases.
set -e
llm=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
scripts=$(dirname "$llm")
mm="$scripts/MM"
revision=4860381cc33ef59ab80f68b0e8b817a48bd7cec6

# Never overwrite a separately provisioned MM installation.
if [[ -e "$mm" ]]; then
    for dep in MindSpeed-MM/pretrain_vlm.py MindSpeed/mindspeed Megatron-LM/megatron; do
        if [[ ! -e "$mm/$dep" ]]; then
            echo "Incomplete MM installation: missing $mm/$dep" >&2
            exit 1
        fi
    done
    echo "Using existing MM installation at $mm"
    exit 0
fi

stage=$(mktemp -d "$scripts/.mm.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for attempt in 1 2 3; do
    rm -rf -- "$stage/source"
    if git clone --depth 1 --branch 2.1.0 https://gitee.com/ascend/MindSpeed-MM.git "$stage/source"; then
        break
    fi
    if (( attempt == 3 )); then
        echo "Error: git clone MindSpeed-MM failed after 3 attempts" >&2
        exit 1
    fi
    echo "git clone MindSpeed-MM failed (attempt $attempt/3), retrying in $((attempt * 5))s" >&2
    sleep "$((attempt * 5))"
done
if [[ $(git -C "$stage/source" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected MindSpeed-MM 2.1.0 at $revision" >&2
    exit 1
fi

# The two families share converted sources, but use different attention implementations.
out="$stage/MM"
mkdir -p "$out/MindSpeed-MM/examples/mindspore" "$out/MindSpeed" "$out/Megatron-LM"
cp -R "$stage/source"/{LICENSE,mindspeed_mm,pretrain_vlm.py} "$out/MindSpeed-MM/"
cp -R "$stage/source/examples/mindspore/qwen2.5vl" "$out/MindSpeed-MM/examples/mindspore/"
cp -R "$llm/MindSpeed"/{LICENSE,mindspeed} "$out/MindSpeed/"
cp -R "$llm/Megatron-LM"/{LICENSE,megatron} "$out/Megatron-LM/"
cp "$stage/source/examples/mindspore/qwen2vl/dot_product_attention.py" \
    "$out/MindSpeed/mindspeed/core/transformer/dot_product_attention.py"
# The build host and the Ascend worker can have different architectures.
# Keep torchvision and timm local to MM. Resolving their torch dependencies
# would install PyTorch alongside the MSAdapter proxy used by these tests.
python3 -m pip install --no-deps --no-compile --only-binary=:all: \
    --platform manylinux2014_aarch64 --implementation cp --python-version 3.10 \
    --target "$out/MindSpeed-MM" diffusers==0.30.3 torchvision==0.16.0 timm==1.0.15
mv "$out" "$mm"
echo "Prepared Qwen2.5-VL dependencies at $mm"
