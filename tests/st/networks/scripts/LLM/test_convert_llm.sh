#!/bin/bash
script_path=$(readlink -f "${BASH_SOURCE[0]}")
llm_path=$(dirname "$script_path")
script_dir=$(dirname "$llm_path")
networks_dir=$(dirname "$script_dir")
MindSpeed_Core_MS_PATH="$networks_dir"/MindSpeed-Core-MS

cd "$llm_path" || exit 1
src_tools="$MindSpeed_Core_MS_PATH/tools"
dst_tools="$llm_path/tools"
rm -rf "$dst_tools"
cp -r "$src_tools" "$dst_tools" || exit 1

#MindSpeed-LLM
rm -rf MindSpeed-LLM/
git clone https://gitee.com/ascend/MindSpeed-LLM.git -b 2.1.0
if [ $? -ne 0 ]; then
    echo "Error: git clone MindSpeed-LLM"
    exit 1
fi
cd MindSpeed-LLM
git checkout a840be21ef9582e4afa18538f0ed75db999326f7 || exit 1 #0719
rm -rf tests
cd ..
echo "------------------------------------done MindSpeed-LLM"

#MindSpeed
rm -rf MindSpeed/
git clone https://gitee.com/ascend/MindSpeed.git -b 2.1.0_core_r0.8.0
if [ $? -ne 0 ]; then
    echo "Error: git clone MindSpeed"
    exit 1
fi
cd MindSpeed
git checkout 21c1e1ddfb99173ec502039622fe2c70869b23ec || exit 1 #0716
rm -rf tests_extend
cd ..
echo "...............................................done MindSpeed"

#Megatron-LM
rm -rf Megatron-LM/
git clone https://gitee.com/mirrors/Megatron-LM.git -b core_r0.8.0
if [ $? -ne 0 ]; then
    echo "Error: git clone Megatron-LM"
    exit 1
fi
git -C Megatron-LM checkout baf94af3c667248865f23df73b9fb8e2395e6fd0 || exit 1
rm -rf Megatron-LM/tests
echo "..............................................done Megatron-LM"

# Convert the common packages before assembling the two independent training trees.
python3 tools/transfer.py \
    --megatron_path "$llm_path/Megatron-LM/megatron/" \
    --mindspeed_path "$llm_path/MindSpeed/mindspeed/" \
    --mindspeed_llm_path "$llm_path/MindSpeed-LLM/" || exit 1

# Use packaging directly in the pinned sources before copying them into MM.
# Setuptools 82 removed pkg_resources. Some imports are local to functions.
sed -i 's/^\([[:blank:]]*\)from pkg_resources import packaging$/\1import packaging.version/' \
    Megatron-LM/megatron/core/tensor_parallel/random.py \
    Megatron-LM/megatron/core/transformer/attention.py \
    Megatron-LM/megatron/core/dist_checkpointing/strategies/torch.py \
    Megatron-LM/megatron/core/models/retro/config.py \
    Megatron-LM/megatron/core/transformer/custom_layers/transformer_engine.py \
    Megatron-LM/megatron/legacy/model/transformer.py \
    MindSpeed/mindspeed/model/transformer.py \
    MindSpeed-LLM/mindspeed_llm/legacy/model/transformer.py || exit 1

echo "..............................................done code_convert"
bash "$llm_path/prepare_mm.sh" || exit 1

#transformers
rm -rf transformers/
git clone https://gitee.com/mirrors/huggingface_transformers.git -b v4.47.0 --depth 1
if [ $? -ne 0 ]; then
    echo "Error: git clone msadaptor"
    exit 1
fi
mv huggingface_transformers transformers
cd transformers
git apply ../tools/rules/transformers.diff || exit 1
rm -rf tests
cd ..
echo "..............................................done apply transformers"

# Stage the pure Python wheel for the test host, without modifying the build environment.
rm -rf accelerate/
python3 -m pip install --no-deps --no-compile --only-binary=:all: \
    --target "$llm_path/accelerate/src" accelerate==1.6.0 || exit 1
# Unlike a clone, the wheel lives inside the parent Git tree.
prefix=$(git rev-parse --show-prefix 2>/dev/null || true)
git apply --directory="${prefix}accelerate" tools/rules/accelerate.diff || exit 1
echo "..............................................done apply accelerate"

export PYTHONPATH="$llm_path/Megatron-LM:$llm_path/MindSpeed:$llm_path/MindSpeed-LLM:$llm_path/transformers/src:$llm_path/accelerate/src:$PYTHONPATH"
echo "$PYTHONPATH"
