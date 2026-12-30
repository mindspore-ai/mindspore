# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Run MSAdapter training in an isolated directory and compare per-step losses."""
from collections import deque
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


NET_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = "/home/workspace/mindspore_dataset/msadapter/test_input/net"


def _model_root(multimodal):
    """Use the converted MindSpeed trees, allowing separate LLM and MM installations."""
    tests = NET_DIR.parents[2]
    networks = tests / "st/networks"
    core = networks / "MindSpeed-Core-MS"
    legacy = tests / "MindSpeed-Core-MS"
    # Match scripts/msadapter/set_path.sh and set_path_mm.sh without sourcing them.
    scripts = tests.parent / "scripts/MindSpeed-Core-MS"
    kind = "MM" if multimodal else "LLM"
    override = os.getenv(f"MS_{kind}_ROOT")
    if override:
        candidates = [Path(override)]
    elif multimodal:
        # Prefer dedicated MM trees to avoid using the LLM versions of Megatron and MindSpeed.
        candidates = [core / kind, legacy / kind, networks / "scripts/MM", scripts / kind, core, legacy]
    else:
        candidates = [core / kind, legacy / kind, core, networks / "scripts/LLM", legacy, scripts]
    model = "MindSpeed-MM" if multimodal else "MindSpeed-LLM"
    diagnostics = []
    for root in candidates:
        missing = [name for name in (model, "MindSpeed", "Megatron-LM") if not (root / name).is_dir()]
        if not missing:
            return root.resolve()
        diagnostics.append(f"{root} missing {', '.join(missing)}")
    raise FileNotFoundError(
        f"Set MS_{kind}_ROOT to the converted {model}, MindSpeed and Megatron-LM parent.\n"
        + "\n".join(diagnostics))


def _prepare_lora_checkpoint_types(megatron, work):
    """Expose newer checkpoint metadata types only in the LoRA worker's Megatron copy."""
    enums = Path("core/transformer/enums.py")
    rerun = Path("core/rerun_state_machine.py")
    has_backend = "AttnBackend" in (megatron / enums).read_text(encoding="utf-8")
    has_rerun = (megatron / rerun).is_file() or (megatron / "core/rerun_state_machine").is_dir()
    if has_backend and has_rerun:
        return

    local = work / "megatron"
    shutil.copytree(megatron, local, ignore=shutil.ignore_patterns("__pycache__"))
    if not has_rerun:
        shutil.copyfile(NET_DIR / "lora_rerun_types.py", local / rerun)
    if has_backend:
        return

    # The checkpoint stores megatron.core.transformer.enums.AttnBackend by value.
    # Match Megatron Core 0.11 without changing the attention implementation.
    with (local / enums).open("a", encoding="utf-8") as stream:
        stream.write("""

class AttnBackend(enum.Enum):
    flash = 1
    fused = 2
    unfused = 3
    local = 4
    auto = 5
""")


def _prepare_lora(package, local):
    """Move Megatron's per-layer metadata together with LoRA base weights."""
    helper = Path("tasks/finetune/lora/utils.py")
    if not (package / helper).is_file():
        return
    source = (package / helper).read_text(encoding="utf-8")
    if "def modify_keys_with_dict(" not in source or "_extra_state" in source:
        return
    marker = "    return modified_dict"
    if source.count(marker) != 1:
        raise RuntimeError(f"Unsupported MindSpeed-MM LoRA key mapping in {package / helper}")
    if not local.exists():
        shutil.copytree(package, local, ignore=shutil.ignore_patterns("__pycache__"))
    # Only move metadata for weights that the original mapper actually renamed.
    remap = """    for key in tuple(modified_dict):
        if not key.endswith('._extra_state'):
            continue
        module = key[:-len('._extra_state')]
        weight = module + '.weight'
        if weight in dictionary and weight not in modified_dict and module + '.base_layer.weight' in modified_dict:
            target = module + '.base_layer._extra_state'
            if target in modified_dict:
                raise ValueError(f'Duplicate LoRA metadata for {module}')
            modified_dict[target] = modified_dict.pop(key)
    return modified_dict"""
    (local / helper).write_text(source.replace(marker, remap), encoding="utf-8")


def _prepare_vl_grid(package, local):
    """Use Python integers for the Qwen2-VL rotary position grid in the private MM copy."""
    encoder = Path("models/vision/vision_encoders/qwen2vl_vit_model.py")
    if not (package / encoder).is_file():
        return
    source = (package / encoder).read_text(encoding="utf-8")
    loop = "        for t, h, w in grid_thw:\n            hpos_ids = torch.arange(h)"
    if loop not in source:
        return
    if source.count(loop) != 1:
        raise RuntimeError(f"Ambiguous MindSpeed-MM rotary position loop in {package / encoder}")
    if not local.exists():
        shutil.copytree(package, local, ignore=shutil.ignore_patterns("__pycache__"))
    # Read all grid sizes once. Tensor // int can create a CPU divisor under strict Ascend dispatch.
    host_loop = loop.replace("in grid_thw:", "in grid_thw.tolist():")
    (local / encoder).write_text(source.replace(loop, host_loop), encoding="utf-8")


def _prepare_vl_positions(package, local):
    """Avoid mixed-device advanced indexing in the Qwen2.5-VL language model's RoPE indices."""
    helper = Path("models/vision/vlm_attentionmask_for_llm.py")
    if not (package / helper).is_file():
        return
    source = (package / helper).read_text(encoding="utf-8")
    # Other model variants in the same file use identical assignments.
    match = re.search(r"^def qwen2_5_vl_get_rope_index\(.*?(?=^def |\Z)", source, re.MULTILINE | re.DOTALL)
    assign = "            position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)"
    if not match or assign not in match.group():
        return
    body = match.group()
    loop = "        for i, input_ids in enumerate(total_input_ids):"
    finish = "        mrope_position_deltas = torch.tensor("
    if any(body.count(marker) != 1 for marker in (loop, assign, finish)):
        raise RuntimeError(f"Unsupported MindSpeed-MM Qwen2.5-VL position mapping in {package / helper}")
    # Fill valid tokens in each of the three axes, retaining the original padding and dtype.
    body = body.replace(loop, "        position_rows = []\n" + loop)
    body = body.replace(assign, """            mask = (attention_mask[i] == 1).view(1, -1).expand(3, -1)
            values = llm_positions.to(position_ids.device).to(position_ids.dtype)
            position_rows.append(position_ids[:, i, :].masked_scatter(mask, values))""")
    body = body.replace(finish, """        if position_rows:
            position_ids = torch.stack(position_rows, dim=1)
""" + finish)
    if not local.exists():
        shutil.copytree(package, local, ignore=shutil.ignore_patterns("__pycache__"))
    (local / helper).write_text(source[:match.start()] + body + source[match.end():], encoding="utf-8")


def _prepare_vl_embeddings(package, local):
    """Keep the image and text embedding gradients on the training device."""
    model = Path("models/vlm_model.py")
    if not (package / model).is_file():
        return
    source = (package / model).read_text(encoding="utf-8")
    merge = "input_embeds = input_embeds.masked_scatter(image_mask, vit_embeds)"
    if merge not in source:
        return
    if source.count(merge) != 1:
        raise RuntimeError(f"Ambiguous image embedding merge in {package / model}")
    if not local.exists():
        shutil.copytree(package, local, ignore=shutil.ignore_patterns("__pycache__"))
    # MaskedScatter's input gradient uses a CPU zero in MaskedFill. Scatter into
    # a constant buffer so only the image gradient takes that path. Where routes
    # the text gradient directly, preserving the original mask and token order.
    replacement = """image_embeds = torch.zeros_like(input_embeds).masked_scatter(image_mask, vit_embeds)
                    input_embeds = torch.where(image_mask, image_embeds, input_embeds)"""
    (local / model).write_text(source.replace(merge, replacement), encoding="utf-8")


def _trace_vl_decoder(local):
    """Add milestones to the private MindSpeed-MM copy only."""
    path = local / "models/vlm_model.py"
    if not path.is_file():
        return
    source = path.read_text(encoding="utf-8")
    points = (
        ("attention_mask, position_ids = prepare_positionsids_mask_for_llm(", "positions start"),
        ("output = self.text_decoder(", "decoder start"),
        ("output = output.contiguous().float()", "logits conversion"),
        ("loss = self.compute_megatron_loss(output, labels)", "TP loss start"),
    )
    lines = []
    for line in source.splitlines(keepends=True):
        for prefix, event in points:
            if line.lstrip().startswith(prefix):
                indent = line[:len(line) - len(line.lstrip())]
                lines.append(f'{indent}from mm_progress import mark\n{indent}mark("{event}")\n')
                break
        lines.append(line)
    path.write_text("".join(lines), encoding="utf-8")


def _mm_entry(model, work):
    """Adapt the MindSpeed-MM 2.1 entry in the test directory only."""
    # The original loader resets every worker to Ascend:0 after CPU preprocessing.
    # Use a scoped CPU context so each worker returns to its own device on exit.
    package = model / "mindspeed_mm"
    local = work / "mindspeed_mm"
    helper = Path("mindspore/data/datasets/utils.py")
    if (package / helper).is_file():
        source = (package / helper).read_text(encoding="utf-8")
        if 'mindspore.set_context(device_target="CPU")' in source:
            shutil.copytree(package, local, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(NET_DIR / "mm_device.py", local / helper)
    _prepare_lora(package, local)
    _prepare_vl_grid(package, local)
    _prepare_vl_positions(package, local)
    _prepare_vl_embeddings(package, local)

    # Tensor.to in the bundled adapter expects a device object for a specific NPU.
    entry = (model / "pretrain_vlm.py").read_text(encoding="utf-8")
    entry = entry.replace("device=torch.cuda.current_device()",
                          "device=torch.device('npu', torch.cuda.current_device())")
    # Record the first batch and forward separately, even if a later call never returns.
    marker = "    output_tensor = model(**get_batch(data_iterator))"
    if marker in entry:
        shutil.copyfile(NET_DIR / "mm_progress.py", work / "mm_progress.py")
        _trace_vl_decoder(local)
        entry = entry.replace(marker, """    from mm_progress import first_forward, mark, trace_first_send
    mark("batch start")
    batch = get_batch(data_iterator)
    mark("batch returned")
    trace_first_send()
    output_tensor = first_forward(model, batch)""")
    (work / "pretrain_vlm.py").write_text(entry, encoding="utf-8")


def _prepare_vl_init(work):
    """Keep the non-LoRA reference's initialization local to its model constructor."""
    path = work / "pretrain_vlm.py"
    source = path.read_text(encoding="utf-8")
    marker = "    model = VLMModel(vlm_config)"
    if source.count(marker) != 1:
        raise RuntimeError(f"Unsupported MindSpeed-MM model constructor in {path}")
    shutil.copyfile(NET_DIR / "vl_init.py", work / "vl_init.py")
    replacement = """    from vl_init import build_vl_model
    model = build_vl_model(VLMModel, vlm_config)"""
    path.write_text(source.replace(marker, replacement), encoding="utf-8")


def _prepare_vl_grad_hook(work):
    """Accumulate the first microbatch in the legacy MindSpeed tensor hook."""
    path = work / "mindspeed/mindspore/core/distributed/distributed_data_parallel.py"
    if not path.is_file():
        return
    source = path.read_text(encoding="utf-8")
    # register_hook runs before the current gradient is stored in param.grad.
    # The legacy hook adds its argument to main_grad but tests the previous
    # value of param.grad, which is still None on the first backward pass.
    start = "    def param_hook(*unused):"
    end = "    return param_hook"
    if "param.register_hook(" not in source or "param.main_grad.add_(*unused)" not in source:
        return
    if source.count(start) != 1 or source.count(end) != 1:
        raise RuntimeError(f"Unsupported MindSpeed gradient hook in {path}")
    before, hook = source.split(start)
    hook, after = hook.split(end)
    hook = hook.replace("param.grad is not None", "grad is not None")
    hook = hook.replace("param.main_grad.add_(*unused)", "param.main_grad.add_(grad)")
    path.write_text(before + "    def param_hook(grad):" + hook + end + after, encoding="utf-8")


def _prepare_vl_unpadding(path):
    """Select complete token rows without expanding indices over every attention head."""
    if not path.is_file():
        return
    source = path.read_text(encoding="utf-8")
    binding = "index_first_axis = IndexFirstAxis.apply"
    if binding not in source:
        return
    if source.count(binding) != 1:
        raise RuntimeError(f"Ambiguous MindSpeed unpadding helper in {path}")
    # nonzero(flatten(mask)) gives unique row indices. Native index_select also
    # propagates gradients without the custom backward's repeated scatter indices.
    replacement = """def index_first_axis(input_tensor, indices):
    return torch.index_select(input_tensor, 0, indices)"""
    path.write_text(source.replace(binding, replacement), encoding="utf-8")


def _prepare_mm(model, dataset, work):
    """Keep both the Qwen2.5-VL data cache and the small model configs local to this run."""
    _prepare_vl_unpadding(work / "mindspeed/core/transformer/dot_product_attention.py")
    _mm_entry(model, work)
    configs = model / "examples/mindspore/qwen2.5vl"
    data = json.loads((configs / "data_72b.json").read_text(encoding="utf-8"))
    params = data["dataset_param"]
    params["preprocess_parameters"]["model_name_or_path"] = str(dataset / "Qwen2.5-VL-72B-Instruct")
    params["basic_parameters"].update(
        dataset_dir=str(dataset / "datasets"),
        dataset=str(dataset / "datasets/mllm_format_llava_instruct_data.json"),
        cache_dir=str(work / "cache"), preprocessing_batch_size=100, preprocessing_num_workers=1, max_samples=100)
    data["dataloader_param"]["shuffle"] = False
    config = json.loads((configs / "model_72b.json").read_text(encoding="utf-8"))
    config["image_encoder"]["vision_encoder"].update(num_layers=2, pipeline_num_layers=[2, 0])
    config["text_decoder"].update(num_layers=2, pipeline_num_layers=[1, 1])
    (work / "data.json").write_text(json.dumps(data), encoding="utf-8")
    (work / "model.json").write_text(json.dumps(config), encoding="utf-8")


def _adapt_schedule(path, source):
    """Keep the model-specific loss code, including the LLM's MTP loss scaling."""
    replacements = [
        ("    if input_tensor[0] is None:\n        input_tensor[0] = num_tokens\n", ""),
        ("        _pynative_executor.set_grad_flag(True)\n"
         "        _pynative_executor.new_graph(forward_step_func, input_tensor[0])",
         "        torch.set_grad_enabled(True)"),
        ("    if not forward_only:\n"
         "        _pynative_executor.end_graph(forward_step_func, output_tensor, input_tensor[0])\n", ""),
    ]
    if "_pynative_executor.grad(config.forward_step_func" in source:
        # The gate's 21c1e1dd checkout and pre-converted installations use different executor signatures.
        if "_pynative_executor.check_run(grad_, config.forward_step_func," in source:
            calls = (
                "    _pynative_executor.check_run(grad_, config.forward_step_func, None, None, "
                "input_tensor[0], create_graph=False)\n"
                "    _pynative_executor.grad(config.forward_step_func, grad_, None, None, "
                "input_tensor[0], output_tensor_grad[0])"
            )
        else:
            calls = (
                "    _pynative_executor.check_run(config.forward_step_func, input_tensor[0], create_graph=False)\n"
                "    _pynative_executor.grad(config.forward_step_func, grad_, None, None, False, "
                "input_tensor[0], output_tensor_grad[0])"
            )
        replacements.append((
            "    grad_ = C.GradOperation(True, True, True)\n" + calls,
            "    torch.autograd.backward(output_tensor[0], grad_tensors=output_tensor_grad[0])",
        ))
    for original, replacement in replacements:
        if source.count(original) != 1:
            raise RuntimeError(f"Unsupported MindSpeed pipeline schedule in {path}")
        source = source.replace(original, replacement)
    # Autograd needs each stage's actual output until backward sends the input gradient.
    for output in ("output_tensor", "output_tensor[0]"):
        source = source.replace(f"deallocate_output_tensor({output}, config.deallocate_pipeline_outputs)",
                                f"deallocate_output_tensor({output}, False)")
    path.write_text(source, encoding="utf-8")


def _prepare_checkpoint(path):
    """Use Megatron's backward API, retaining the existing RNG and activation handling."""
    source = path.read_text(encoding="utf-8")
    call = "outputs, f_vjp = torch.autograd.vjp(ctx.run_function, *detached_inputs)"
    if call not in source:
        return
    backward = "    grads = f_vjp(*args)\n    return (None, None) + grads"
    if source.count(call) != 1 or source.count(backward) != 1:
        raise RuntimeError(f"Unsupported MindSpeed checkpoint in {path}")
    source = source.replace(call, "outputs = ctx.run_function(*detached_inputs)")
    source = source.replace(backward, """    pairs = [(out, grad) for out, grad in zip(outputs, args)
             if torch.is_tensor(out) and out.requires_grad]
    if not pairs:
        raise RuntimeError("No differentiable output from the recomputed layer")
    tensors, gradients = zip(*pairs)
    torch.autograd.backward(tensors, gradients)
    grads = tuple(x.grad if torch.is_tensor(x) else None for x in detached_inputs)
    return (None, None) + grads""")
    path.write_text(source, encoding="utf-8")


def _prepare_llm_batch(path):
    """Move pretraining inputs to the source rank's NPU before tensor-parallel broadcasts."""
    if not path.is_file():
        return
    source = path.read_text(encoding="utf-8")
    # The MindSpore loader in a840be21 omits the transfers in the original LLM loader.
    # Keep sequence-length processing and document metadata on the host.
    marker = """        if args.pipeline_model_parallel_size == 1:
            _broadcast(batch['tokens'])"""
    transfer = """        for key in ('tokens', 'labels', 'loss_mask', 'attention_mask', 'position_ids'):
            if batch[key] is not None and batch[key].is_cpu:
                batch[key] = batch[key].cuda()
"""
    if transfer in source or 'data["tokens"].cuda(' in source:
        return
    if source.count(marker) != 1:
        raise RuntimeError(f"Unsupported MindSpeed-LLM batch loader in {path}")
    path.write_text(source.replace(marker, transfer + marker), encoding="utf-8")


def _prepare_ds3_moe(package):
    """Keep the legacy MoE permutation and expert exchange on the token device."""
    permute = package / "core/transformer/moe/moe_utils.py"
    mapping = package / "mindspore/core/tensor_parallel/mappings.py"
    source = permute.read_text(encoding="utf-8")
    # FloorDiv can promote the Python top-k to a CPU tensor under strict dispatch.
    select = "    permuted_tokens = tokens.index_select(0, sorted_indices // topk)"
    if source.count(select) != 1:
        raise RuntimeError(f"Unsupported MindSpeed MoE permutation in {permute}")
    source = source.replace(select, """    sorted_indices = sorted_indices.to(device=tokens.device)
    token_indices = sorted_indices
    if topk != 1:
        divisor = torch.tensor(topk, dtype=sorted_indices.dtype, device=tokens.device)
        token_indices = sorted_indices // divisor
    permuted_tokens = tokens.index_select(0, token_indices)""")
    permute.write_text(source, encoding="utf-8")

    # The dispatcher supplies one tensor and one NumPy array. Backward swaps them.
    # Convert both to integer counts before summing, without iterating over NPU scalars.
    source = mapping.read_text(encoding="utf-8")
    allocation = """        output = input.new_empty(
            size=[int(sum(output_split_sizes))] + list(input.size()[1:]),
            dtype=input.dtype,
        )"""
    if source.count(allocation) != 1:
        raise RuntimeError(f"Unsupported MindSpeed AllToAll in {mapping}")
    source = source.replace(allocation, """        output_split_sizes = [int(n) for n in output_split_sizes.tolist()]
        input_split_sizes = [int(n) for n in input_split_sizes.tolist()]
        shape = (sum(output_split_sizes), *input.shape[1:])
        output = torch.empty(shape, dtype=input.dtype, device=input.device)""")
    for name in ("input_split_sizes", "output_split_sizes"):
        argument = f"{name}.tolist() if output_split_sizes is not None else None"
        if source.count(argument) != 1:
            raise RuntimeError(f"Unsupported MindSpeed {name} in {mapping}")
        source = source.replace(argument, name)
    mapping.write_text(source, encoding="utf-8")


def _prepare_mindspeed(root, model, work):
    """Adapt the legacy 21c1e1dd and a840be21 conversions in a private worker import directory."""
    schedule = Path("mindspore/core/pipeline_parallel/schedules.py")
    # MindSpeed-LLM registers its own forward_step over MindSpeed's implementation.
    # Keep the two on the same autograd engine, including during recomputation.
    for package in (root / "MindSpeed/mindspeed", model / "mindspeed_llm"):
        if not (package / schedule).is_file():
            continue
        source = (package / schedule).read_text(encoding="utf-8")
        if "_pynative_executor.new_graph(forward_step_func, input_tensor[0])" not in source:
            continue
        local = work / package.name
        shutil.copytree(package, local, ignore=shutil.ignore_patterns("__pycache__"))
        _adapt_schedule(local / schedule, source)
        if package.name == "mindspeed_llm":
            _prepare_llm_batch(local / "mindspore/training/utils.py")
            # Prompt templates are resolved relative to the installed package.
            if (model / "configs").is_dir():
                (work / "configs").symlink_to(model / "configs", target_is_directory=True)
            continue
        adamw = local / "optimizer/adamw.py"
        checkpoint = local / "mindspore/core/tensor_parallel/random.py"
        if adamw.is_file():
            _prepare_adamw(adamw)
        if checkpoint.is_file():
            _prepare_checkpoint(checkpoint)


def _prepare_adamw(path):
    """Keep the external optimizer's state layout and use MSAdapter's fused update."""
    source = path.read_text(encoding="utf-8")
    if "torch_npu.npu_apply_adam_w(" not in source:
        return
    start = source.index("        exp_avg_sq = exp_avg_sqs[i]") + len("        exp_avg_sq = exp_avg_sqs[i]\n")
    end = source.index("\n\n\nclass FusedTorchAdamW", start)
    update = """        torch._fused_adamw_(
            [param], [grad], [exp_avg], [exp_avg_sq],
            [max_exp_avg_sqs[i]] if amsgrad else [], [step],
            amsgrad=amsgrad, lr=lr, beta1=beta1, beta2=beta2,
            weight_decay=weight_decay, eps=eps, maximize=maximize
        )"""
    source = source[:start] + update + source[end:]
    source = source.replace("step: int,", "step: Tensor,")
    source = source.replace("group['step'] = 1\n",
                            "group['step'] = torch.tensor(1, dtype=torch.int64, device=torch.cuda.current_device())\n")
    source = source.replace("group['step'] += 1\n",
                            "group['step'] += 1\n                if group['step'].is_cpu:\n"
                            "                    group['step'] = group['step'].cuda()\n")
    path.write_text(source, encoding="utf-8")


def _training_env(case, work):
    """Use the installed wheel's adapter without exposing mindspore/multiprocessing as a top-level module."""
    mm = case.name.startswith("test_qwen25vl")
    root = _model_root(mm)
    model = root / ("MindSpeed-MM" if mm else "MindSpeed-LLM")
    _prepare_mindspeed(root, model, work)
    if case.name == "test_qwen25vl_sft_lora":
        _prepare_lora_checkpoint_types(root / "Megatron-LM/megatron", work)
    if case.name in ("test_ds3_pretrain", "test_ds3_sft") and (work / "mindspeed").is_dir():
        _prepare_ds3_moe(work / "mindspeed")
    spec = importlib.util.find_spec("mindspore")
    if not spec or not spec.origin:
        raise ImportError("Install the MindSpore wheel with MSAdapter before running network tests")
    package = Path(spec.origin).resolve().parent
    for name in ("msadapter", "msa_thirdparty"):
        if not (package / name / "__init__.py").is_file():
            raise FileNotFoundError(package / name)
        (work / name).symlink_to(package / name, target_is_directory=True)

    env = os.environ.copy()
    data = Path(env.get("MS_DATASET_ROOT", DEFAULT_DATA)).resolve()
    paths = [work, package / "msa_thirdparty", model, root / "Megatron-LM", root / "MindSpeed"]
    paths.extend(path for path in (root / "transformers/src", root / "accelerate/src", root / "safetensors_dir")
                 if path.is_dir())
    paths.extend(filter(None, env.get("PYTHONPATH", "").split(os.pathsep)))
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), MS_DATASET_ROOT=str(data), PYTHONHASHSEED="42",
               PYTHONUNBUFFERED="1",
               HCCL_DETERMINISTIC="true", ASCEND_LAUNCH_BLOCKING="1", NCCL_DETERMINISTIC="1")
    if mm:
        # Both variants use the same tokenizer and image dataset.
        _prepare_mm(model, data / "test_qwen25vl_sft_lora", work)
        if case.name == "test_qwen25vl_sft":
            _prepare_vl_init(work)
            _prepare_vl_grad_hook(work)
        # Keep synchronous execution for LoRA to surface failures at the offending operation.
        blocking = "1" if case.name == "test_qwen25vl_sft_lora" else "0"
        env.update(MindSpeed_MM_PATH=str(model), CLOSE_MATMUL_K_SHIFT="1", ASCEND_LAUNCH_BLOCKING=blocking,
                   PYTHONFAULTHANDLER="1")
    else:
        env["MindSpeed_LLM_PATH"] = str(model)
    return env


def _worker_logs(work):
    """Collect only this invocation's msrun workers, excluding the scheduler."""
    return sorted(path for name in ("msrun_log", "msrun_log_qwen_sft")
                  for path in (work / name).glob("worker_[0-9]*.log"))


def _report_training_failure(log):
    """Keep worker errors visible in pytest even when the temporary logs are not archived."""
    for path in [log, *_worker_logs(log.parent)]:
        progress = deque(maxlen=12)
        stalled = deque(maxlen=48)
        dumping = False
        events = deque(maxlen=5)
        frames = deque(maxlen=8)
        tail = deque(maxlen=8)
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if line.startswith(("Timeout (", "Fatal Python error:")):
                    stalled.clear()
                    dumping = True
                if dumping and len(stalled) < stalled.maxlen:
                    stalled.append(line.strip()[-350:])
                if "[VL first step]" in line:
                    progress.append(line.strip()[-350:])
                if 'File "' in line and ', line ' in line:
                    frames.append(line.strip()[-350:])
                if re.search(r"load(?:ed|ing)? .*checkpoint|error:|exiting|training is done|killed|exit code|signal",
                             line, re.I):
                    events.append(line.strip()[-350:])
                tail.append(line.strip()[-350:])
        summary = "\n".join(dict.fromkeys([*progress, *stalled, *frames, *events, *tail]))
        print(f"Training diagnostics from {path.name}:\n{summary}")


def train(case, work):
    """Run msrun via the model-specific command, surfacing worker errors to pytest."""
    env = _training_env(case, work)
    suffix = "_ms.sh" if case.name.startswith("test_qwen25vl") else ".sh"
    script = case / (case.name + suffix)
    log = work / "ms_det.txt"
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(["bash", str(script)], cwd=work, env=env, stdout=output,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        _report_training_failure(log)
        raise RuntimeError(f"{script.name} exited with {result.returncode}, see {log}")
    return log


def _read_losses(log, losses):
    """Read the primary loss, preserving duplicate and non-finite checks across workers."""
    pattern = re.compile(r"\biteration\s+(\d+)\s*/\s*(\d+)\s*\|.*?\|\s*(?:lm )?loss:\s*([^\s|]+)")
    with log.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            assert not re.search(r"number of (?:skipped|nan) iterations:\s*[1-9]", line), line
            match = pattern.search(line)
            if match:
                step, total, value = match.groups()
                loss = float(value)
                assert math.isfinite(loss), f"{log} iteration {step} has loss {value}"
                assert int(total) == 10, f"{log} expected 10 training iterations, got {total}"
                index = int(step)
                assert 1 <= index <= 10, f"Invalid training iteration {step} in {log}"
                # Preserve trailing zeros and exponent notation for the legacy length check.
                previous = losses.setdefault(index, value)
                assert float(previous) == loss, f"Conflicting losses at step {step} in {log}"


def parse_losses(log, *, as_text=False):
    """Read worker losses or fall back to the console, optionally keeping the logged text."""
    losses = {}
    if log.name == "ms_det.txt":
        for worker in _worker_logs(log.parent):
            _read_losses(worker, losses)
    if not losses:
        _read_losses(log, losses)
    if not losses and log.name == "ms_det.txt":
        _report_training_failure(log)
    assert losses, f"No training loss found in {log}"
    if as_text:
        return losses
    return {step: float(value) for step, value in losses.items()}


def check_accuracy(test_file, work):
    """Require complete training logs and apply each network's original loss check."""
    case = Path(test_file).resolve().parent
    check_length = case.name in ("test_ds3_pretrain", "test_ds3_sft", "test_qwen_sft")
    expected = parse_losses(case / "pta_det.txt", as_text=True)
    # The checked-in LoRA reference starts at iteration 2.
    first = 2 if case.name == "test_qwen25vl_sft_lora" else 1
    assert sorted(expected) == list(range(first, 11)), f"Incomplete PTA reference for {case.name}"
    log = train(case, work)
    actual = parse_losses(log, as_text=True)
    missing = sorted(expected.keys() - actual.keys())
    if missing:
        _report_training_failure(log)
        raise AssertionError(f"Missing steps {missing} in {log}")
    errors = []
    for step, reference in expected.items():
        observed = actual[step]
        diff = abs(float(observed) - float(reference))
        print(f"iteration {step}, PTA {reference}, MindSpore {observed}, absolute error {diff}")
        if check_length:
            assert len(reference) - len(observed) < 20, (
                f"{case.name} iteration {step} loss length: PTA {len(reference)}, "
                f"MindSpore {len(observed)} (at least 20 characters shorter), see {log}"
            )
        elif diff >= 0.01:
            errors.append(f"iteration {step} loss error {diff} >= 0.01")
    assert not errors, f"{case.name} {', '.join(errors)}, see {log}"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        output_log = train(Path(sys.argv[1]).resolve(), Path(directory))
        Path("ms_det.txt").write_bytes(output_log.read_bytes())
        print(output_log.read_text(encoding="utf-8", errors="replace"))
