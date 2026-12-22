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
"""Normal ST for the explicit sparse lightning indexer gradients and KL loss."""
import inspect
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint.npu import npu_sparse_lightning_indexer_grad_kl_loss
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Select the execution mode supported by this explicit gradient API."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')


def _array(value):
    """Read the values actually representable by the input/output dtype."""
    return value.astype(ms.float32).asnumpy().astype(np.float64)


def _probabilities(logits):
    """Compute a stable context softmax independently of the device kernel."""
    numerator = np.exp(logits - np.max(logits))
    return numerator / np.sum(numerator)


def _is_a5():
    """Whether the current device is the A5/950 product for the recorded backend contract."""
    return '950' in ms.hal.get_device_name(ms.get_context('device_id'), 'Ascend')


def _require_a5_backend(what):
    if not _is_a5():
        pytest.skip(f'{what} is a recorded A5 + CANN 9.3.0-beta.1 backend behavior, not a cross-product contract')


def _make_case(dtype, weight_dtype, layout='BSND', rope=False, sinks=False,
               large_sparse=False, heads=(32, 8), scale_value=None, max_dtype=ms.float32):
    """Build consistent sparse attention statistics and an independent reference."""
    rng = np.random.default_rng(20261202)
    query_lengths = [3] if large_sparse else ([2, 3] if layout == 'TND' else [3, 3])
    key_lengths = [1033] if large_sparse else ([7, 9] if layout == 'TND' else [11, 11])
    main_heads, index_heads = heads
    query_total, key_total = sum(query_lengths), sum(key_lengths)
    default_scale = float(1.0 / np.sqrt(512.0))
    scale = default_scale if scale_value is None else scale_value
    # Match the existing framework scalar contract, including its documented fallback.
    float_scale = float(np.float32(scale))
    effective_scale = scale if abs(scale) > np.finfo(np.float64).eps and abs(float_scale - scale) < 1e-6 \
        else float_scale
    # Large scalar inputs still produce finite, nontrivial main attention logits.
    main_amplitude = 0.5 * np.sqrt(default_scale / max(effective_scale, default_scale))
    query = Tensor(rng.normal(0, main_amplitude, (query_total, main_heads, 512)).astype(np.float32), dtype)
    key = Tensor(rng.normal(0, main_amplitude, (key_total, 1, 512)).astype(np.float32), dtype)
    query_index = Tensor(rng.normal(0, 0.25, (query_total, index_heads, 128)).astype(np.float32), dtype)
    key_index = Tensor(rng.normal(0, 0.25, (key_total, 1, 128)).astype(np.float32), dtype)
    weights = Tensor(rng.uniform(-0.35, 0.35, (query_total, index_heads)).astype(np.float32), weight_dtype)
    query_rope = None
    key_rope = None
    if rope:
        query_rope = Tensor(rng.normal(0, main_amplitude, (query_total, main_heads, 64)).astype(np.float32), dtype)
        key_rope = Tensor(rng.normal(0, main_amplitude, (key_total, 1, 64)).astype(np.float32), dtype)
    sink_tensor = Tensor(np.linspace(-0.8, 1.2, main_heads, dtype=np.float32)) if sinks else None
    arrays = [_array(value) for value in (query, key, query_index, key_index, weights)]
    query_data, key_data, query_index_data, key_index_data, weight_data = arrays
    query_rope_data = _array(query_rope) if rope else None
    key_rope_data = _array(key_rope) if rope else None
    sparse = np.full((query_total, 1, 1024), -1, dtype=np.int32)
    maxima = np.empty((query_total, main_heads), dtype=np.float32)
    sums = np.empty_like(maxima)
    d_query_index = np.zeros_like(query_index_data)
    d_key_index = np.zeros_like(key_index_data)
    d_weights = np.zeros_like(weight_data)
    loss = 0.0
    query_offset, key_offset = 0, 0
    for query_length, key_length in zip(query_lengths, key_lengths):
        for row in range(query_length):
            query_row = query_offset + row
            # sparse_mode=3 is the bottom-right aligned causal attention mask.
            causal_length = key_length - query_length + row + 1
            candidate_keys = key_index_data[key_offset:key_offset + causal_length, 0]
            raw_index_scores = query_index_data[query_row] @ candidate_keys.T
            candidate_scores = weight_data[query_row] @ np.maximum(raw_index_scores, 0.0)
            selected = np.sort(np.argsort(-candidate_scores, kind='stable')[:1024])
            sparse[query_row, 0, :selected.size] = selected
            global_keys = key_offset + selected
            index_scores = raw_index_scores[:, selected]
            relu_scores = np.maximum(index_scores, 0.0)
            index_prob = _probabilities(weight_data[query_row] @ relu_scores)
            attention_scores = query_data[query_row] @ key_data[global_keys, 0].T
            if rope:
                attention_scores += query_rope_data[query_row] @ key_rope_data[global_keys, 0].T
            attention_scores *= effective_scale
            row_max = np.max(attention_scores, axis=1)
            if sinks:
                row_max = np.maximum(row_max, _array(sink_tensor))
            # Statistics are computed from the selected sparse attention context.
            maxima[query_row] = _array(Tensor(row_max.astype(np.float32), max_dtype))
            attention_exp = np.exp(attention_scores - maxima[query_row, :, None])
            row_sum = np.sum(attention_exp, axis=1)
            if sinks:
                row_sum += np.exp(_array(sink_tensor) - maxima[query_row])
            sums[query_row] = row_sum
            main_prob = attention_exp / sums[query_row, :, None]
            normalizer = float(main_heads)
            if sinks:
                normalizer -= np.sum(np.exp(_array(sink_tensor) - maxima[query_row]) / sums[query_row])
            target = np.sum(main_prob, axis=0) / normalizer
            loss += np.sum(np.maximum(target, 1e-8) *
                           (np.log(np.maximum(target, 1e-8)) - np.log(np.maximum(index_prob, 1e-8))))
            score_gradient = index_prob - target
            d_weights[query_row] = relu_scores @ score_gradient
            relu_gradient = (index_scores > 0.0) * weight_data[query_row, :, None] * score_gradient
            d_query_index[query_row] = relu_gradient @ key_index_data[global_keys, 0]
            np.add.at(d_key_index[:, 0], global_keys, relu_gradient.T @ query_index_data[query_row])
        query_offset += query_length
        key_offset += key_length
    options = {}
    if layout == 'BSND':
        batch = len(query_lengths)
        query = query.reshape((batch, query_lengths[0], main_heads, 512))
        key = key.reshape((batch, key_lengths[0], 1, 512))
        query_index = query_index.reshape((batch, query_lengths[0], index_heads, 128))
        key_index = key_index.reshape((batch, key_lengths[0], 1, 128))
        weights = weights.reshape((batch, query_lengths[0], index_heads))
        sparse = sparse.reshape((batch, query_lengths[0], 1, 1024))
        maxima = maxima.reshape((batch, 1, query_lengths[0], main_heads))
        sums = sums.reshape(maxima.shape)
        if rope:
            query_rope = query_rope.reshape((batch, query_lengths[0], main_heads, 64))
            key_rope = key_rope.reshape((batch, key_lengths[0], 1, 64))
    else:
        options.update(layout='TND', actual_seq_qlen=np.cumsum(query_lengths).tolist(),
                       actual_seq_klen=np.cumsum(key_lengths).tolist())
        maxima = maxima[None]
        sums = sums[None]
    if rope:
        options.update(query_rope=query_rope, key_rope=key_rope)
    if sinks:
        options['sinks'] = sink_tensor
    arguments = (query, key, query_index, key_index, weights, Tensor(sparse),
                 Tensor(maxima, max_dtype), Tensor(sums), scale)
    expected = (d_query_index.reshape(query_index.shape), d_key_index.reshape(key_index.shape),
                d_weights.reshape(weights.shape), np.array([loss]))
    return arguments, options, expected


def _check_result(output, arguments, expected):
    """Check all four outputs, including their independent shape/dtype contracts."""
    assert isinstance(output, tuple) and len(output) == 4
    for actual, source in zip(output[:3], arguments[2:5]):
        assert actual.shape == source.shape and actual.dtype == source.dtype
    assert output[3].shape == (1,) and output[3].dtype == ms.float32
    # Index gradients have a low-precision matrix-product intermediate; loss remains FP32.
    gradient_rtol, gradient_atol = (0.025, 3e-4) if arguments[0].dtype == ms.bfloat16 else (0.006, 5e-5)
    for actual, reference in zip(output[:3], expected[:3]):
        np.testing.assert_allclose(_array(actual), reference, rtol=gradient_rtol, atol=gradient_atol)
    np.testing.assert_allclose(_array(output[3]), expected[3], rtol=1e-3, atol=1e-5)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('float_weights', [False, True])
@pytest.mark.parametrize('layout', ['BSND', 'TND'])
def test_sparse_lightning_indexer_grad_kl_numeric(dtype, float_weights, layout):
    """
    Feature: Sparse lightning indexer gradients and KL loss.
    Description: Compare both layouts, input dtypes and weights dtypes with paired rope against NumPy.
    Expectation: Three nontrivial gradients and the summed KL loss agree with independent formulas.
    """
    arguments, options, expected = _make_case(dtype, ms.float32 if float_weights else dtype, layout, rope=True)
    _check_result(npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options), arguments, expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('float_weights', [False, True])
@pytest.mark.parametrize('layout', ['BSND', 'TND'])
def test_sparse_lightning_indexer_grad_kl_no_rope_a5_contract(dtype, float_weights, layout):
    """
    Feature: A5 + CANN 9.3.0-beta.1 paired-rotary backend requirement.
    Description: Preserve omitted-rope inputs on the recorded A5 backend; skip on other products.
    Expectation: The A5 backend rejects missing rotary inputs explicitly; this is a behavior difference.
    """
    _require_a5_backend('paired rotary requirement')
    arguments, options, _ = _make_case(dtype, ms.float32 if float_weights else dtype, layout)
    with pytest.raises(RuntimeError, match="rope can't be null"):
        npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
def test_sparse_lightning_indexer_grad_kl_topk(dtype):
    """
    Feature: A genuinely sparse selected attention context.
    Description: Use causal key lengths above topK and compute statistics from the selected 1024 keys.
    Expectation: Gradients scatter into the selected keys and all four outputs match NumPy.
    """
    arguments, options, expected = _make_case(dtype, ms.float32, large_sparse=True, rope=True)
    _check_result(npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options), arguments, expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('layout', ['BSND', 'TND'])
def test_sparse_lightning_indexer_grad_kl_sinks(dtype, layout):
    """
    Feature: Ascend 950 sinks-aware V2 gradient and loss.
    Description: Include nonconstant sinks in attention statistics and target normalization.
    Expectation: The V2 results match the sinks-corrected independent reference.
    """
    if '950' not in ms.hal.get_device_name(ms.get_context('device_id'), 'Ascend'):
        pytest.skip('sinks requires Ascend 950')
    arguments, options, expected = _make_case(dtype, ms.float32, layout, rope=True, sinks=True)
    _check_result(npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options), arguments, expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('sinks', [False, True])
def test_sparse_lightning_indexer_grad_kl_public_contract(sinks):
    """
    Feature: Public import, signature, defaults and explicit None semantics.
    Description: Call the public API with omitted, explicit and None optional scalar defaults.
    Expectation: All forms preserve four-output numeric and metadata contracts.
    """
    assert mint.npu.npu_sparse_lightning_indexer_grad_kl_loss is npu_sparse_lightning_indexer_grad_kl_loss
    assert 'npu_sparse_lightning_indexer_grad_kl_loss' in mint.npu.__all__
    signature = inspect.signature(npu_sparse_lightning_indexer_grad_kl_loss)
    keyword_only = ('query_rope', 'key_rope', 'actual_seq_qlen', 'actual_seq_klen',
                    'layout', 'sparse_mode', 'pre_tokens', 'next_tokens', 'sinks')
    for name in keyword_only:
        assert signature.parameters[name].kind == inspect.Parameter.KEYWORD_ONLY
    for name in ('query_rope', 'key_rope', 'actual_seq_qlen', 'actual_seq_klen', 'sinks'):
        assert signature.parameters[name].default is None
    assert signature.parameters['layout'].default == 'BSND'
    assert signature.parameters['sparse_mode'].default == 3
    for name in ('pre_tokens', 'next_tokens'):
        assert signature.parameters[name].default == 9223372036854775807
    if sinks and not _is_a5():
        pytest.skip('sinks requires Ascend 950')
    arguments, rotary_options, expected = _make_case(ms.float16, ms.float32, rope=True, sinks=sinks)
    held_outputs = []
    for options in ({}, {}, {'layout': None, 'sparse_mode': None, 'pre_tokens': None, 'next_tokens': None},
                    {'layout': 'BSND', 'sparse_mode': 3, 'pre_tokens': 9223372036854775807,
                     'next_tokens': 9223372036854775807, 'actual_seq_qlen': [], 'actual_seq_klen': []}):
        output = npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **rotary_options, **options)
        _check_result(output, arguments, expected)
        for previous in held_outputs:
            _check_result(previous, arguments, expected)
        held_outputs.append(output)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
def test_sparse_lightning_indexer_grad_kl_tnd_tuples():
    """
    Feature: Tuple cumulative sequence lengths in the public TND API.
    Description: Pass unequal per-sequence cumulative lengths as tuples instead of lists.
    Expectation: Both accepted sequence containers produce the independent numerical results.
    """
    arguments, options, expected = _make_case(ms.float16, ms.float32, layout='TND', rope=True)
    for name in ('actual_seq_qlen', 'actual_seq_klen'):
        options[name] = tuple(options[name])
    _check_result(npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options), arguments, expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('max_dtype', [ms.float16, ms.bfloat16])
def test_sparse_lightning_indexer_grad_kl_max_dtype_a5_contract(max_dtype):
    """
    Feature: A5 + CANN 9.3.0-beta.1 FP32 softmax maximum requirement.
    Description: Supply low-precision maxima to otherwise valid paired-rotary inputs on A5.
    Expectation: The A5 backend reports its FP32 requirement; this is a behavior difference.
    """
    _require_a5_backend('FP32 softmax maximum requirement')
    arguments, options, _ = _make_case(ms.float16, ms.float32, max_dtype=max_dtype, rope=True)
    assert arguments[6].dtype == max_dtype and arguments[7].dtype == ms.float32
    with pytest.raises(RuntimeError, match='operator prototype OpDef') as error:
        npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options)
        ms.runtime.synchronize()
    supplied_type = 'DT_FLOAT16' if max_dtype == ms.float16 else 'DT_BFLOAT16'
    assert f'softmaxMax({supplied_type}, ND)' in str(error.value)
    assert 'softmaxMax(DT_FLOAT, ND)' in str(error.value)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('scale_value', [0.12345678901234568, 1e-20, 10000000001.0, 1, True])
def test_sparse_lightning_indexer_grad_kl_scalar_branches(scale_value):
    """
    Feature: Existing framework double scalar selection and fallback domain.
    Description: Use an original-double candidate and tiny/large float-main-value fallback candidates.
    Expectation: Each accepted scale produces finite outputs matching the documented helper contract.
    """
    # Output tolerances validate arithmetic/domain, not the exact ACLNN double argument bits.
    arguments, options, expected = _make_case(ms.bfloat16, ms.float32, scale_value=scale_value, rope=True)
    _check_result(npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options), arguments, expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
def test_sparse_lightning_indexer_grad_kl_a5_heads():
    """
    Feature: Additional Ascend 950 head combination.
    Description: Exercise the supported main/index head pair 48/24.
    Expectation: All four outputs preserve their metadata and agree with NumPy.
    """
    if '950' not in ms.hal.get_device_name(ms.get_context('device_id'), 'Ascend'):
        pytest.skip('the additional head pair requires Ascend 950')
    arguments, options, expected = _make_case(ms.float16, ms.float16, heads=(48, 24), rope=True)
    _check_result(npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options), arguments, expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('argument', ['query', 'key', 'query_rope', 'key_rope', 'sinks'])
def test_sparse_lightning_indexer_grad_kl_rank_errors(argument):
    """
    Feature: Source-defined rank validation.
    Description: Supply rank-two query/key/rope or rank-two sinks.
    Expectation: The call rejects the invalid rank before backend computation.
    """
    arguments, options, _ = _make_case(ms.float16, ms.float16)
    arguments = list(arguments)
    if argument in ('query', 'key'):
        arguments[0 if argument == 'query' else 1] = Tensor(np.zeros((2, 512)), ms.float16)
    else:
        options[argument] = Tensor(np.zeros((2, 64)), ms.float32 if argument == 'sinks' else ms.float16)
    with pytest.raises(ValueError, match='must have rank'):
        npu_sparse_lightning_indexer_grad_kl_loss(*arguments, **options)
        ms.runtime.synchronize()
