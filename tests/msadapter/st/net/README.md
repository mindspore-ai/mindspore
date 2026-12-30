# MSAdapter network tests

Run from the repository root on a single host with eight Ascend devices. Each
test starts its own eight-worker msrun job. Run the tests sequentially.

## Environment

- Activate the Ascend toolkit and install a MindSpore wheel with MSAdapter,
  the converted MindSpeed dependencies and their Python requirements.
- In a clean gate checkout, `tests/st/networks/scripts/LLM/test_convert_llm.sh`
  uses the MindSpeed-Core-MS submodule to convert the LLM sources. It calls
  `prepare_mm.sh` to copy the converted MindSpeed and Megatron packages into
  `tests/st/networks/scripts/MM` and stage MindSpeed-MM `4860381c`. The Qwen
  attention implementation is installed only in the MM copy. Include both
  `scripts/LLM` and `scripts/MM` under `tests/st/networks` in the test archive.
  The build needs Git access to Gitee and a pip index or cache with wheels
  for Accelerate 1.6.0, Diffusers 0.30.3, torchvision 0.16.0 and timm 1.0.15.
  The MM bundle targets CPython 3.10 on Linux AArch64. It stages the vision
  packages without installing PyTorch because MSAdapter provides `torch`.
  Provision the test image with `tests/st/networks/requirements.txt` before
  running the tests. Training workers do not download or install packages.
- Set `MS_LLM_ROOT` to the directory containing MindSpeed-LLM, Megatron-LM
  and MindSpeed. Set `MS_MM_ROOT` to the separate directory containing
  MindSpeed-MM, Megatron-LM and MindSpeed. An explicit path takes precedence.
  Without overrides the tests check `tests/st/networks/scripts/{LLM,MM}`,
  `tests/st/networks/MindSpeed-Core-MS/{LLM,MM}`
  and the layouts used by the MSAdapter setup scripts, including
  `scripts/MindSpeed-Core-MS` for LLM and `scripts/MindSpeed-Core-MS/MM` for MM.
  If no complete installation is found, the error lists the missing directories
  for each path checked.
- Use matching converted branches for each model family. The LLM tests use
  MindSpeed-LLM `a840be21`, MindSpeed `21c1e1dd` and Megatron-LM `baf94af3`.
  Qwen2.5-VL uses MindSpeed-MM 2.1 with its matching attention implementation.
  The two VL tests were checked with `diffusers==0.30.3`. Version 0.32.2
  imports sub-byte unsigned torch types unavailable in this adapter.
- For the legacy PyNative conversion, the launcher copies the affected
  Python packages into the test's temporary directory. It uses MSAdapter
  autograd for pipeline gradients and activation recomputation, and the
  fused AdamW update. The legacy LoRA loader moves each wrapped layer's
  `_extra_state` together with its base weight during strict checkpoint loading.
  For Qwen2.5-VL LoRA only, the launcher supplies missing `AttnBackend` and
  `megatron.core.rerun_state_machine` metadata types in a private Megatron
  copy. This lets the legacy loader read newer checkpoint metadata while
  preserving native definitions, strict weight checks and shared sources.
- Set `MS_DATASET_ROOT` if the data is mounted outside
  `/home/workspace/mindspore_dataset/msadapter/test_input/net`.

Qwen2.5-VL SFT starts from scratch. Its reference predates the switch from
host to device initialization in MSAdapter. The same seed can produce
different weights on those paths. During construction of this model only,
each worker initializes the vision patch projection and the normal weight
matrices on the host, then copies each shard to its Ascend device. This
preserves the original draw order without adding a checkpoint dependency.
For this test the legacy MindSpeed tensor hook also accumulates the gradient
passed to it. Checking `param.grad` before the hook returns would discard the
first of four microbatches when the parameter has no previous gradient.
The learning rate schedule is unchanged. LoRA still loads its base and
adapter checkpoints.

| Data directory | Required inputs |
| --- | --- |
| test_ds3_pretrain | tokenizer and dataset/dataset/enwiki_text_document index and binary |
| test_ds3_sft | tokenizer and finetune_dataset/alpaca SFT files |
| test_qwen_sft | R1 tokenizer, dataset/finetune_dataset/alpaca SFT files and ckpt |
| test_qwen25vl_sft_lora | Qwen2.5-VL-72B-Instruct, datasets/mllm_format_llava_instruct_data.json and images for both VL tests, plus ckpt_base_model and ckpt_lora_model for LoRA |

## Run

```bash
python -m pytest -c tests/st/pytest.ini --strict-markers -sv \
    -m 'level0 and platform_ascend910b and allcards' tests/msadapter/st/net
```

Each test writes training output and msrun logs under its pytest temporary
directory. The training smoke tests require a finite primary loss at every
reference step, with no skipped steps or conflicting worker values. LoRA
resumes at step 2. The other tests start at step 1. All runs end at step 10.

The tests retain the original per-step checks for each network.

- DeepSeek-V3 pretraining, DeepSeek-V3 SFT and Qwen SFT check
  `len(pta_loss) - len(ms_loss) < 20` on the logged strings. The current
  PTA strings have at most 19 characters, so every valid loss passes this
  length check. Absolute errors are diagnostic only for these three tests.
- Qwen2.5-VL SFT and Qwen2.5-VL LoRA require the absolute difference between
  the MindSpore and PTA loss values to be strictly below 0.01 at each step.
  The comparison prints all recorded differences before reporting the
  iterations that exceed or equal the threshold.
