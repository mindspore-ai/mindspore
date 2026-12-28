# aclnnGenericBlockSparseAttention

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T10:06:47.236Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- **Description**: GenericBlockSparseAttention performs sparse attention computation. It supports block sparse mode with arbitrary granularity along the S axis. sparseBlockIdx specifies each Q block's selected KV blocks, and sparseBlockCount specifies the number of KV blocks retained for each Q block, enabling efficient sparse attention computation. Call aclnnGenericBlockSparseAttentionMetadata to generate metadata first.

- **Formula**: Sparse block size: $blockShapeX \times blockShapeY$

  $$
  attentionOut = Softmax(scaleValue \cdot query \cdot key_{sparse}^{T} + atten\_mask) \cdot value_{sparse}
  $$

  The input layout is specified by layoutQ and layoutKv. Supported combinations are listed under <a href="#other-constraints">Other Constraints</a> (TND/BSND/BNSD with dense or PA_BBND/PA_BNBD on <term>Ascend 950PR&950DT products</term>; see that section for product scope).

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnGenericBlockSparseAttentionGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process, and then call the "aclnnGenericBlockSparseAttention" API to execute the computation.

```c++
aclnnStatus aclnnGenericBlockSparseAttentionGetWorkspaceSize(
  const aclTensor   *query,
  const aclTensor   *key,
  const aclTensor   *value,
  const aclTensor   *sparseBlockIdx,
  const aclTensor   *sparseBlockCount,
  const aclTensor   *metadataOptional,
  const aclTensor   *attenMaskOptional,
  const aclTensor   *qDequantScaleOptional,
  const aclTensor   *kDequantScaleOptional,
  const aclTensor   *vDequantScaleOptional,
  const aclTensor   *pQuantScaleOptional,
  const aclTensor   *cuSeqLengthsQOptional,
  const aclTensor   *cuSeqLengthsKvOptional,
  const aclTensor   *sequsedQOptional,
  const aclTensor   *sequsedKvOptional,
  const aclTensor   *blockTableOptional,
  const aclIntArray *blockShape,
  char              *layoutQ,
  char              *layoutKv,
  int64_t            layoutSparsePattern,
  double             scaleValue,
  int64_t            maskType,
  int64_t            quantType,
  double             dstTypeMax,
  int64_t            softmaxPrecision,
  int64_t            winLeft,
  int64_t            winRight,
  int64_t            returnSoftmaxlse,
  int64_t            residualBlockMode,
  bool               isConsistentTopK,
  aclTensor         *attentionOut,
  aclTensor         *softmaxLseOptional,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```c++
aclnnStatus aclnnGenericBlockSparseAttention(
  void             *workspace,
  uint64_t          workspaceSize,
  aclOpExecutor    *executor,
  aclrtStream       stream)
```

## aclnnGenericBlockSparseAttentionGetWorkspaceSize

- **Parameters**

  For the meaning of the shape variables in the table, see <a href="#baseline-description">Baseline Description</a>.

  <table style="table-layout: fixed; width: 100%; word-break: break-word; overflow-wrap: anywhere;">
  <colgroup>
  <col style="width: 12%">
  <col style="width: 6%">
  <col style="width: 15%">
  <col style="width: 25%">
  <col style="width: 11%">
  <col style="width: 5%">
  <col style="width: 20%">
  <col style="width: 6%">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>query</td>
      <td>Input</td>
      <td>The query in the formula.</td>
      <td>Supports layoutQ="TND"/"BSND"/"BNSD". For shapes and product scope, see <a href="#layout-correspondence-description">Layout Correspondence Description</a> and <a href="#other-constraints">Other Constraints</a>.</td>
      <td>FLOAT16, BFLOAT16, FLOAT8_E4M3FN, INT8, FLOAT4_E2M1</td>
      <td>ND</td>
      <td>[totalQTokens, headNum, headDim]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>key</td>
      <td>Input</td>
      <td>key in the formula.</td>
      <td>Can be used as the original Key or Paged KV Cache. Supports layoutKv="TND"/"BSND"/"BNSD"/"PA_BBND"/"PA_BNBD" within product scope, including matching dense Q/KV layouts or PA layouts subject to product and quantization constraints below. For shapes, see <a href="#layout-correspondence-description">Layout Correspondence Description</a> and <a href="#paged-attention-related-description">Paged Attention Related Description</a>; for non-contiguous dim0, see <a href="#other-constraints">Other Constraints</a>.</td>
      <td>FLOAT16, BFLOAT16, FLOAT8_E4M3FN, INT8, FLOAT4_E2M1</td>
      <td>ND</td>
      <td>[numBlocks, blockSize, numKeyValueHeads, headDim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>value</td>
      <td>Input</td>
      <td>value in the formula.</td>
      <td>Can be used as the original Value input or Paged KV Cache input, and its shape is the same as that of key. Supported layouts match key, including PA_BBND/PA_BNBD KV or matching dense Q/KV layouts, subject to the product and quantization constraints below. See <a href="#other-constraints">Other Constraints</a>.</td>
      <td>FLOAT16, BFLOAT16, FLOAT8_E4M3FN, INT8, FLOAT4_E2M1</td>
      <td>ND</td>
      <td>Same as key</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sparseBlockIdx</td>
      <td>Input</td>
      <td>Sparse block index array. Specifies the KV block indices selected by each Q block.</td>
      <td>The value must be a valid KV block index (blocked based on the storage length of cu); invalid positions can be filled with -1, and valid values must be within the first sparseBlockCount positions. Detailed Reference: <a href="#layout-correspondence-description">layout Correspondence Description</a>.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>[numKeyValueHeads, totalQBlocks, maxKvBlockCount]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sparseBlockCount</td>
      <td>Input</td>
      <td>Number of KV blocks actually selected for each Q block.</td>
      <td>Detailed Reference: <a href="#layout-correspondence-description">layout Correspondence Description</a>.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>[numKeyValueHeads, totalQBlocks]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>metadataOptional</td>
      <td>Input</td>
      <td>Core split result of the AICPU operator aclnnGenericBlockSparseAttentionMetadata.</td>
      <td>        Must be passed in. Generated by aclnnGenericBlockSparseAttentionMetadata and must be regenerated for each call.
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(1024,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>attenMaskOptional</td>
      <td>Input</td>
      <td>atten_mask in the formula.</td>
      <td>
        See <a href="#mask-description">Mask Description</a>.<br>
        maskType=0/1: must be nullptr.<br>
        maskType=3 (Union): must be INT32 exactMask with shape [kvHeads, dim1, U×blockShapeY], where dim1 matches the sparse second dimension (capacity);
        bit <code>i</code> of each int32 (from the low bit, i&lt;unionSize) marks whether the i-th Q in the group can see that KV column.
      </td>
      <td>BOOL, INT32</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>qDequantScaleOptional</td>
      <td>Input</td>
      <td>Dequantization scaling factor of query.</td>
      <td>INT8 quantization (quantType=7) requires this scale as a contiguous, positive, finite FLOAT32 Tensor. INT8 shape: TND: [Tq,qHeadNum]; BSND: [B,Sq,qHeadNum]; BNSD: [B,qHeadNum,Sq]. For A8C8 (quantType=6), an E8M0 scale is required; see the A8C8 quantization contract for its shape. For quantType=0/5/8, pass nullptr. A4C4 (quantType=4) requires FLOAT8_E8M0; see the <a href="#a4c4quanttype4">A4C4</a> scale shapes.</td>
      <td>FLOAT32, FLOAT8_E8M0, FLOAT8_E8M0 (A4C4)</td>
      <td>ND</td>
      <td>INT8: TND: [Tq,qHeadNum]; BSND: [B,Sq,qHeadNum]; BNSD: [B,qHeadNum,Sq]; A8C8: see quantization contract A4C4: <a href="#a4c4quanttype4">A4C4</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>kDequantScaleOptional</td>
      <td>Input</td>
      <td>Dequantization scaling factor of key.</td>
      <td>INT8 quantization (quantType=7) requires this scale as a positive, finite FLOAT32 Tensor. For PA_BBND/PA_BNBD only the physical-page axis (the first axis) may be strided while the inner axes stay contiguous; TND/BSND/BNSD require contiguous storage. INT8 shape: PA_BBND/PA_BNBD: [numBlocks,kvHeadNum,128]; TND: [kvHeadNum,Tkv]; BSND/BNSD: [B,kvHeadNum,Sk]. For A8C8 (quantType=6), an E8M0 scale is required; see the A8C8 quantization contract for its shape. For quantType=0/5, pass nullptr.<br>For A8C4 (quantType=8), pass an independent BFLOAT16 K scale, one per token, KV head and 16 D elements. A4C4 (quantType=4) requires FLOAT8_E8M0; see the <a href="#a4c4quanttype4">A4C4</a> scale shapes.</td>
      <td>FLOAT32, FLOAT8_E8M0, BFLOAT16 (A8C4), FLOAT8_E8M0 (A4C4)</td>
      <td>ND</td>
      <td>INT8: PA_BBND/PA_BNBD: [numBlocks,kvHeadNum,128]; TND: [kvHeadNum,Tkv]; BSND/BNSD: [B,kvHeadNum,Sk]; A8C8: see quantization contract A4C4: <a href="#a4c4quanttype4">A4C4</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>vDequantScaleOptional</td>
      <td>Input</td>
      <td>Dequantization scaling factor of value.</td>
      <td>INT8 quantization (quantType=7) requires this scale as a positive, finite FLOAT32 Tensor. For PA layouts only the KV-head axis (the first axis) may be strided while the remaining axes stay contiguous; non-PA layouts require contiguous storage. INT8 shape: [kvHeadNum,D]. For A8C8 (quantType=6), an E8M0 scale is required; see the A8C8 quantization contract for its shape. For quantType=0/5, pass nullptr.<br>For A8C4 (quantType=8), pass an independent BFLOAT16 V scale, using the same layout as the K scale. A4C4 (quantType=4) requires FLOAT8_E8M0; see the <a href="#a4c4quanttype4">A4C4</a> scale shapes.</td>
      <td>FLOAT32, FLOAT8_E8M0, BFLOAT16 (A8C4), FLOAT8_E8M0 (A4C4)</td>
      <td>ND</td>
      <td>INT8: [kvHeadNum,D]; A8C8: see quantization contract A4C4: <a href="#a4c4quanttype4">A4C4</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>pQuantScaleOptional</td>
      <td>Input</td>
      <td>P quantization scale for quantType=6/7.</td>
      <td>INT8 quantization (quantType=7) requires this scale as a contiguous, positive, finite FLOAT32 Tensor. INT8 shape: [1]. For A8C8 (quantType=6), P scale is optional FLOAT32 [1], default 16.0. For quantType=0/4/5/8, pass nullptr.</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>INT8: [1]; A8C8: see quantization contract</td>
      <td>x</td>
    </tr>
    <tr>
      <td>cuSeqLengthsQOptional</td>
      <td>Input</td>
      <td>Describes the query sequence length of each batch, stored as prefix sums.</td>
      <td>        Optional input, used for variable-length sequence use cases.
        <ul>
          <li>Must be passed in when layoutQ is TND.</li>
          <li>When layoutQ is BNSD/BSND: if passed in, the operator processes data based on the actual sequence length specified by this input; if nullptr is passed in, S in the query shape is used (currently not supported).</li>
          <li>Elements are prefix sums: the 0th element is 0, the last element equals totalQTokens, and each subsequent element must be ≥ the previous element; the <strong>storage length</strong> qStorageLen_i of each batch is obtained by differencing adjacent elements, and Σ qStorageLen_i = totalQTokens.</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>ND</td>
      <td>(B+1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cuSeqLengthsKvOptional</td>
      <td>Input</td>
      <td>Describes the key/value sequence length of each batch, stored as prefix sums.</td>
      <td>        Optional input, used for variable-length sequence use cases.
        <ul>
          <li>Must be passed in when layoutKv is TND.</li>
          <li>Not passed in when layoutKv is not TND (must be nullptr). For PA_BBND/PA_BNBD, pass sequsedKvOptional instead.</li>
          <li>When layoutKv is BNSD/BSND: if passed in, the operator processes data based on the actual sequence length specified by this input; if nullptr is passed in, S in the key/value shape is used (currently not supported).</li>
          <li>Elements are prefix sums: the 0th element is 0, the last element equals the sum of KV storage lengths of all batches, and each subsequent element must be ≥ the previous element.</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>ND</td>
      <td>(B+1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sequsedQOptional</td>
      <td>Input</td>
      <td>Actual sequence length of the query in each batch.</td>
      <td>
        <ul>
          <li>If the actual length is not specified, nullptr can be passed in, indicating that the storage length is the same as that obtained by difference from cuSeqLengthsQOptional. BSND/BNSD must pass sequsedQ and does not use the cu difference.</li>
          <li>If passed, the shape is (B,), and each element must be ≥0 and ≤ the storage length of cu in the corresponding batch for TND, or ≤Sq for BSND/BNSD. See <a href="#other-constraints">Other Constraints</a> for the dual-length semantics when coexisting with cu.</li>
        </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sequsedKvOptional</td>
      <td>Input</td>
      <td>Actual sequence length of KV in each batch.</td>
      <td>
        <ul>
          <li>Must be passed in when layoutKv is PA_BBND/PA_BNBD, with shape (B,); each element must be ≥ 0.</li>
          <li>When layoutKv is TND: if the actual length is not specified, nullptr can be passed in, indicating that the storage length is the same as that obtained by difference from cuSeqLengthsKvOptional; if passed in, shape is (B,) and each element must be ≥ 0 and ≤ the storage length of cu in the corresponding batch. For the dual-length semantics when coexisting with cu, see <a href="#other-constraints">Other Constraints</a>.</li>
        </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>blockTableOptional</td>
      <td>Input</td>
      <td>The block table is used for PagedAttention.</td>
      <td>Must be passed in when layoutKv is PA_BBND/PA_BNBD; must be nullptr for non-PA layouts. See <a href="#paged-attention-related-description">Paged Attention Related Description</a> and <a href="#other-constraints">Other Constraints</a>.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B, maxNumBlocksPerBatch)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>blockShape</td>
      <td>Input</td>
      <td>Represents the sparse block shape array.</td>
      <td>Contains two elements [blockShapeX, blockShapeY]. Non-union uses [1,Y]; union (maskType=3) uses [X,Y] (unionSize is read from blockShapeX; X is an even integer from 2 to 16). See product constraints in <a href="#other-constraints">Other Constraints</a> and the mask description. A4C4 (quantType=4) uses [1,Y] with Y in {4,8,16,32,64,128}.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQ</td>
      <td>Input</td>
      <td>Represents the data layout format of the input query.</td>
      <td>Supported targets: "TND", "BNSD", and "BSND". For details and product scope, see <a href="#layout-correspondence-description">Layout Correspondence Description</a> and <a href="#other-constraints">Other Constraints</a>.</td>
      <td>String</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKv</td>
      <td>Input</td>
      <td>Represents the data layout of the input key and value.</td>
      <td>The target supports "TND", "BNSD", "BSND", "PA_BBND", and "PA_BNBD". See <a href="#layout-correspondence-description">Layout Correspondence Description</a> and <a href="#other-constraints">Other Constraints</a> for product scope.</td>
      <td>String</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutSparsePattern</td>
      <td>Input</td>
      <td>Represents the data layout format of input sparseBlockIdx and sparseBlockCount.</td>
      <td>Currently only supports the value "4". Detailed reference: <a href="#layout-correspondence-description">layout correspondence description</a>.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleValue</td>
      <td>Input</td>
      <td>The scale in the formula. Represents the scaling factor.</td>
      <td>Generally set to D^-0.5. If 0 is passed, the operator processes it as 1/√D internally.</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maskType</td>
      <td>Input</td>
      <td>Represents the mask type in the attention computation.</td>
      <td>        Value range: 0-5. For details, see <a href="#mask-description">Mask Description</a>.<br>
        Supports 0 (non-causal) and 1 (causal). For mask type 3 (Union exactMask), see the product-specific notes below.
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantType</td>
      <td>Input</td>
      <td>Represents the quantization method used.</td>
      <td>Quantization type: 0 for non-quantized inputs, 4 for A4C4 (MXFP4 CX), 5 for FP8, 6 for A8C8, 7 for INT8, and 8 for A8C4. Values 1, 2, and 3 are reserved and unsupported. See the product-specific notes below.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax</td>
      <td>Input</td>
      <td>Custom quantization range passed in for MXFP4 CX quantization.</td>
      <td>For A4C4 (quantType=4), 0 selects CX=6; explicit values must be finite and in [6,12]. Other modes require 0.</td>
      <td>double</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>softmaxPrecision</td>
      <td>Input</td>
      <td>Precision level used for Softmax computation.</td>
      <td>        Controls the data type used for operations in the online softmax and rescale phases. The value is 0 or 1:
        <ul>
          <li>0: fp32 is used for both online softmax and rescale. Suitable for use cases that require high computation precision.</li>
          <li>1: Mixed precision; fp16/bf16 (same as attentionOut) is used for online softmax, and fp32 is used for rescale. Numeric overflow may occur in the online softmax phase.</li>
        </ul>
        See the product-specific notes below for supported precision settings.
       INT8 (quantType=7) requires softmaxPrecision=0.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>winLeft</td>
      <td>Input</td>
      <td>In sliding window attention use cases, the number of preceding tokens that the sliding window needs to include.</td>
      <td>Used for sliding window attention; must be -1 when not enabled and must be used together with maskType. See <a href="#mask-description">Mask Description</a>. Currently, only -1 can be passed in.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>winRight</td>
      <td>Input</td>
      <td>In sliding window attention use cases, the number of backward tokens that the sliding window needs to include.</td>
      <td>Used for sliding window attention; must be -1 when not enabled and must be used together with maskType. See <a href="#mask-description">Mask Description</a>. Currently only supports passing in -1.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>returnSoftmaxlse</td>
      <td>Input</td>
      <td>Flag indicating whether to enable softmaxLse output.</td>
      <td>
        Non-quantized inputs (quantType=0) and A4C4 (quantType=4), and INT8 (quantType=7) support 0 or 1. High-precision FP8 (regular and Union, quantType=5, softmaxPrecision=0, D=128), A8C8 (quantType=6), and A8C4 (quantType=8) support 0 or 1; regular low-precision FP8 (quantType=5, softmaxPrecision=1) supports only 0.
        <ul>
          <li>0: indicates that softmaxLse is not output, and softmaxLseOptional must be passed as nullptr</li>
          <li>1: indicates that softmaxLse is output, and softmaxLseOptional is required</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>residualBlockMode</td>
      <td>Input</td>
      <td>Represents the state of the trailing incomplete block after the KV sequence is sparsified in units of blockShapeY.</td>
      <td>Supports 0 or 1 (union supports only 0). 0 indicates that whether the trailing incomplete block participates in the computation is determined by the value passed in for sparseBlockIdx. 1 indicates that the trailing incomplete block must participate in the computation but is definitely not included in sparseBlockIdx.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>isConsistentTopK</td>
      <td>Input</td>
      <td>Whether the maximum number of KV blocks selected by each Q block is the same within the same batch and head when the preceding operator performs sparse block selection.</td>
      <td>Only supports 0 or 1. 0 indicates inconsistency, and 1 indicates consistency.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>attentionOut</td>
      <td>Output</td>
      <td>attentionOut in the formula.</td>
      <td>Data type and shape are the same as query. layoutQ supports TND, BSND, or BNSD; for product scope, see <a href="#other-constraints">Other Constraints</a>.</td>
      <td>FLOAT16, BFLOAT16 (specified by this tensor for FP8 input)</td>
      <td>ND</td>
      <td>Same as query</td>
      <td>√</td>
    </tr>
    <tr>
      <td>softmaxLseOptional</td>
      <td>Output</td>
      <td>Intermediate log-sum-exp result of the Softmax computation.</td>
      <td>Softmax log-sum-exp result. Supported for non-quantized inputs (quantType=0), A4C4 (quantType=4), INT8 (quantType=7), high-precision FP8 (regular and Union, quantType=5, softmaxPrecision=0, D=128), A8C8 (quantType=6), and A8C4 (quantType=8). When returnSoftmaxlse=1, a FLOAT32 Tensor is required, with shape [Tq,qHeadNum,1] for TND or [B,qHeadNum,Sq,1] for BSND/BNSD. When returnSoftmaxlse=0, pass nullptr. Regular low-precision FP8 (quantType=5, softmaxPrecision=1) does not support LSE output.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size that needs to be applied by the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="A3,910b" id7 -->
  - <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
    - `quantType` supports 0 (non-quantized) and 7 (INT8 full quantization).
    - With non-quantized inputs, blockShapeY supports 1, 2, 4, 8, 16, 32, 64, and 128. Mask type 3 (Union) is also supported.
    - `softmaxPrecision` supports 0 or 1 for FLOAT16 and only 0 for BFLOAT16 or INT8.
  <!-- end id7 -->
  <!-- npu="950" id8 -->
  - <term>Ascend 950PR&950DT products</term>:
    - `quantType` supports 0 (non-quantized), 4 (A4C4), 5 (FP8), 6 (A8C8), and 8 (A8C4).
    - In non-Union scenarios with non-quantized or regular FP8 inputs, blockShapeY can be any integer from 1 to 128. Union (maskType=3) uses `blockShape=[X,Y]` with even X from 2 to 16 and `1≤Y≤128`. A8C8 supports `blockShape=[1,Y]` with Y in {4, 8, 16, 32, 64, 128} under the full-tile constraints and does not support Union.
    - In non-Union scenarios (maskType=0/1), non-quantized FLOAT16/BFLOAT16 and FP8 support `softmaxPrecision` 0 or 1. A8C8 requires 0 (FP32 scores and Softmax) and rejects 1. In Union scenarios, both non-quantized and FP8 inputs support only 0.
  <!-- end id8 -->
  <!-- npu="950,A3,910b" id9 -->
  - returnSoftmaxlse: non-quantized (quantType=0), A4C4 (quantType=4), INT8 (quantType=7) on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, and A8C4 (quantType=8) on <term>Ascend 950PR&950DT products</term> support 0 or 1; high-precision FP8 (regular and Union, quantType=5, softmaxPrecision=0, D=128) on <term>Ascend 950PR&950DT products</term> supports 0 or 1; regular low-precision FP8 (quantType=5, softmaxPrecision=1) on <term>Ascend 950PR&950DT products</term> supports only 0. A8C8 (quantType=6) supports optional FP32 LSE output.
  <!-- end id9 -->

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 280px">
  <col style="width: 90px">
  <col style="width: 785px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>A required argument such as query, key, value, sparseBlockIdx, sparseBlockCount, metadataOptional, or attentionOut is null.<br>blockTableOptional is null when layoutKv is PA_BBND or PA_BNBD.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>Parameters such as layout, maskType, blockShape, softmaxPrecision, quantType, returnSoftmaxlse, layoutSparsePattern, residualBlockMode, or isConsistentTopK do not match the constraints.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>An internal operation returns a null pointer, for example, when copying an output.</td>
    </tr>
  </tbody>
  </table>

## aclnnGenericBlockSparseAttention

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 168px">
  <col style="width: 128px">
  <col style="width: 854px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address applied on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Size of the workspace applied on the Device side, obtained by calling the first-phase API aclnnGenericBlockSparseAttentionGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

### Product Differences Constraints

- A4C4 (quantType=4) on <term>Ascend 950PR&950DT products</term>: D=192/256, blockShape=[1,Y] with Y in {4,8,16,32,64,128}, GQA group size 1–16, maskType=0/1, residualBlockMode=0/1, and softmaxPrecision=0. Q/K/V use FLOAT4_E2M1 with E8M0 scales; FP16/BF16 output and optional FP32 LSE are supported. [A4C4 API constraints](#a4c4quanttype4).

<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT products</term> non-quantized FLOAT16/BFLOAT16: `headDim` supports any value from 1 to 256; `layoutQ/layoutKv` supports `TND/PA_BBND`, `TND/PA_BNBD`, `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, `BSND/PA_BBND`, `BNSD/PA_BBND`, `BSND/PA_BNBD` and `BNSD/PA_BNBD`; other combinations are not supported. `maskType` supports 0 (non-causal), 1 (causal) and 3 (Union). Non-union uses `blockShape=[1,Y]` (`1≤Y≤128`); union uses `blockShape=[X,Y]` (`unionSize` is read from `blockShape[0]`; X is an even integer from 2 to 16). `residualBlockMode` supports 0 or 1 (Union supports only 0).
- <term>Ascend 950PR&950DT products</term> Union (`maskType=3`) supports only `quantType=0` (FP16/BF16 non-quantized) and `quantType=5` (FP8). Q supports `TND`, `BSND` and `BNSD`; paged K/V supports `PA_BBND` and `PA_BNBD`; non-paged K/V uses the same layout as Q. `blockShape=[X,Y]` (X is an even integer from 2 to 16, `1≤Y≤128`), `residualBlockMode=0`, `isConsistentTopk=false`; an INT32 exactMask must be passed. FP8 Union additionally requires `headDim=128`; paged KV additionally requires `Y` to divide the page size 128 (`Y∈{1,2,4,8,16,32,64,128}`). The group axis of the sparse tensors is concatenated in batch order, and each batch is grouped with X tokens per group based on the actual Q length.
- <term>Ascend 950PR&950DT products</term> regular FP8 (`quantType=5`) requires `headDim=128`, `maskType=1`, `residualBlockMode=0` and `blockShape=[1,Y]` (`1≤Y≤128`).
- <term>Ascend 950PR&950DT products</term> regular FP8 (`quantType=5`, `maskType=1`) high-precision mode (`softmaxPrecision=0`) supports only `headDim=128` and `1≤groupSize≤16`. Q/KV supports `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, and the three Q layouts above paired with `PA_BBND` or `PA_BNBD`. `returnSoftmaxlse` supports 0 or 1. Low-precision mode (`softmaxPrecision=1`) supports only `TND/PA_BBND` with LSE disabled.
<!-- end id10 -->
<!-- npu="A3,910b" id11 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term> non-quantized FLOAT16/BFLOAT16: `headDim` supports any value from 1 to 256; `layoutQ/layoutKv` supports `TND/PA_BBND`, `TND/PA_BNBD`, `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, `BSND/PA_BBND`, `BNSD/PA_BBND`, `BSND/PA_BNBD` and `BNSD/PA_BNBD`; `blockShape=[1,Y]` with Y in {1,2,4,8,16,32,64,128}; `maskType` supports 0 (non-causal), 1 (causal) and 3 (Union; see the Union constraints below); `residualBlockMode` supports 0 or 1. TND KV must pass `cuSeqLengthsKvOptional`, and dense Q/K/V are stored contiguously in their layouts; in causal mode, each batch must satisfy actual KV length ≥ actual Q length.
- Union (`maskType=3`) on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> supports `quantType=0` (non-quantized FP16/BF16) and `quantType=7` (INT8 full quantization). Non-quantized Union requires `residualBlockMode=0` and `blockShape=[X,Y]`, where X is an even integer from 2 to 16 and Y is 1, 2, 4, 8, 16, 32, 64, or 128. For non-quantized Union, the product of the GQA group size and `blockShapeX` must not exceed 128. Supports same-layout dense KV (TND, BSND, BNSD) and paged KV (PA_BBND, PA_BNBD) with 128-token pages. INT8 Union requires `residualBlockMode=0`, `isConsistentTopk=false`, and `blockShape=[X,Y]`, where X is an even integer from 2 to 16 and Y is 4, 8, 16, 32, 64, or 128. The GQA group size must not exceed 16, and its product with X must not exceed 128. Supported `headDim` values are 128, 192, and 256. INT8 Union supports same-layout dense KV (TND, BSND, BNSD) and paged KV (PA_BBND, PA_BNBD) with 128-token pages. Pass an INT32 exactMask for Union.
<!-- end id11 -->
<!-- npu="950,A3,910b" id12 -->
- <term>Ascend 950PR&950DT products</term> regular FP8 quantization requires `headDim=128`, `maskType=1`, `residualBlockMode=0` and `blockShape=[1,Y]` (`1≤Y≤128`).
- <term>Ascend 950PR&950DT products</term> `A8C8` (`quantType=6`) uses the Q32/KV512 or Q64/KV256 full-tile path: Q is TND/`BSND`/BNSD, and KV is same-layout dense or `PA_BBND`/`PA_BNBD` (page size 128); D=192/256 with blockShape=[1,4/8/16/32/64/128], groupSize=1–64, softmaxPrecision=0 (FP32 S), and optional FP32 LSE output; D128 is not supported. Full conditions are in the `A8C8` quantization contract; `residualBlockMode=0/1`; inputs that do not meet the full-tile conditions are rejected as unsupported.
- <term>Ascend 950PR&950DT products</term> regular FP8 (quantType=5, maskType≠3): `headDim` supports only 128, `maskType=1`, `residualBlockMode=0`, `blockShape=[1,Y]` (`1≤Y≤128`). FP8 Union is covered by the Union constraints above; Union does not support `quantType=6`.
- <term>Ascend 950PR&950DT products</term> regular FP8 (`quantType=5`, `maskType=1`) high-precision mode (`softmaxPrecision=0`) supports only `headDim=128` and `1≤groupSize≤16`. Q/KV supports `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, and the three Q layouts above paired with `PA_BBND` or `PA_BNBD`. `returnSoftmaxlse` supports 0 or 1. Low-precision mode (`softmaxPrecision=1`) supports only `TND/PA_BBND` with LSE disabled.
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term> INT8 full quantization: `quantType=7`, and the Q/K/V data type is INT8; `headDim` is 1 to 256, the Q head count must be an integer multiple of the KV head count, and the group size is 1 to 128; Q supports TND, BSND and BNSD, and KV is the same non-PA layout as Q or PA_BBND/PA_BNBD; PA `blockSize=128`; `blockShape=[1,Y]` with Y in {1,2,4,8,16,32,64,128}; `maskType=0/1`, `residualBlockMode=0/1`, `softmaxPrecision=0`. mode=1 implicitly appends the trailing incomplete block at the end of the visible range, which does not occupy topK or `sparseBlockCount`.
<!-- end id12 -->
<!-- npu="950,A3,910b" id13 -->
- Sparse index last-dimension capacity: non-quantized and INT8 full quantization on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> support 1 to INT32_MAX; non-quantized FLOAT16/BFLOAT16, A8C8 and regular FP8 (including FP8 Union) on <term>Ascend 950PR&950DT products</term> support 1 to INT32_MAX. The capacity must be no less than the maximum number of effective sparse blocks.
<!-- end id13 -->
<!-- npu="950,A3,910b" id14 -->
- `quantType`: <term>Ascend 950PR&950DT products</term> supports 0 (non-quantized), 5 (FP8 quantization), 6 (A8C8) or 8 (A8C4); <term>Atlas A2 products</term> and <term>Atlas A3 products</term> support 0 (non-quantized) or 7 (INT8 full quantization).
<!-- end id14 -->
<!-- npu="950,A3,910b" id15 -->
- `softmaxPrecision`: on <term>Ascend 950PR&950DT products</term> in non-Union scenarios (maskType=0/1), non-quantized FLOAT16/BFLOAT16 supports 0 or 1, the quantType=5 FP8 quantization scenario supports 0 or 1, and `A8C8` supports only 0 (FP32 S/Softmax; explicitly passing 1 raises an error); in Union scenarios (maskType=3), both non-quantized and FP8 quantization support only 0. On <term>Atlas A2 products</term> and <term>Atlas A3 products</term> in non-Union scenarios, FLOAT16 supports 0 or 1 and BFLOAT16 supports only 0; in Union scenarios (maskType=3), only 0 is supported.
<!-- end id15 -->
<!-- npu="A3,910b" id16 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term> non-quantized scenarios support LSE output for the layout combinations above with `residualBlockMode=0` or 1.
<!-- end id16 -->

### Baseline Description

The common fields in the constraints are defined as follows:

| Naming | Meaning |
| :---: | :--- |
| B | Batch Size, batch size of input samples. |
| S | Sequence Length, sequence length. |
| H | Head Size, size of the hidden layer. |
| N | Head Num, number of heads. |
| D | Head Dim, head dimension, where D=H/N. |
| T | Sum of sequence lengths of all batches. |
| totalQTokens | T of the query. |
| totalKTokens | T of the key. |
| totalVTokens | T of the value. |
| headNum | N of the query. |
| numKeyValueHeads | N of key/value. |
| headDim | D |
| batch | B |
| maxQSeqLength | S of the query in BNSD/BSND format. |
| maxKvSeqLength | S of key/value in BNSD/BSND format. |
| numBlocks | Number of physical pages of the Paged KV Cache. |
| blockSize | Number of tokens each page holds. |
| maxNumBlocksPerBatch | Second dimension of blockTable, which must be ≥ ceilDiv(maxKvSeqLength, blockSize). |
| qStorageLen_i | Storage length of each batch obtained by difference of the prefix sum of cuSeqLengthsQ. |
| totalQBlocks | Non-Union TND paths use the Q storage lengths, $\sum_i \mathrm{ceilDiv}(qStorageLen_i, blockShapeX)$. Union (`maskType=3`) actual group count is $G=\sum_i \mathrm{ceilDiv}(qEffectiveLen_i, 8)$; dim1 of `sparseBlockIdx`/`sparseBlockCount`/`exactMask` is capacity and must satisfy $G\le\mathrm{dim1}$; valid groups must be densely packed from the front in batch order. |
| totalKBlocks | Total number of KV blocks after chunking by storage length, i.e., $\sum_i \mathrm{ceilDiv}(kvStorageLen_i, blockShapeY)$ |
| maxKvBlockCount | Last dimension of sparseBlockIdx, which must be no less than the maximum of all elements in sparseBlockCount. Capacity upper limit is INT32_MAX. |
| blockShapeX / blockShapeY | Size of sparse blocks in the Q and KV directions. |

### Layout Correspondence Description

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 160px">
  <col style="width: 180px">
  <col style="width: 815px">
  </colgroup>
  <thead>
    <tr>
      <th>layoutQ</th>
      <th>layoutKv</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">TND</td>
      <td>TND</td>
      <td>Used for the original KV input, in use cases where the seqlen of each batch is concatenated.</td>
    </tr>
    <tr>
      <td>PA_BBND</td>
      <td>Used for the paged KV cache input, with data arranged as [numBlocks, blockSize, numKeyValueHeads, headDim].</td>
    </tr>
    <tr>
      <td>PA_BNBD</td>
      <td>Used for paged kv cache input, data by [numBlocks, numKeyValueHeads, blockSize, headDim] layout.</td>
    </tr>
    <tr>
      <td rowspan="3">BSND</td>
      <td>BSND</td>
      <td>Used for original KV input.</td>
    </tr>
    <tr>
      <td>PA_BBND</td>
      <td>Used for paged kv cache input, data by [numBlocks, blockSize, numKeyValueHeads, headDim] layout.</td>
    </tr>
    <tr>
      <td>PA_BNBD</td>
      <td>Used for paged kv cache input, data by [numBlocks, numKeyValueHeads, blockSize, headDim] layout.</td>
    </tr>
    <tr>
      <td rowspan="3">BNSD</td>
      <td>BNSD</td>
      <td>Used for original KV input.</td>
    </tr>
    <tr>
      <td>PA_BBND</td>
      <td>Used for paged kv cache input, with data laid out in [numBlocks, blockSize, numKeyValueHeads, headDim].</td>
    </tr>
    <tr>
      <td>PA_BNBD</td>
      <td>Used for paged kv cache input, with data laid out in [numBlocks, numKeyValueHeads, blockSize, headDim].</td>
    </tr>
  </tbody>
  </table>

Supported combinations and product scope are listed under <a href="#other-constraints">Other Constraints</a>; other layoutQ/layoutKv combinations are not supported.

The shapes of query and attentionOut are determined by layoutQ:

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 160px">
  <col style="width: 815px">
  <col style="width: 180px">
  </colgroup>
  <thead>
    <tr>
      <th>layoutQ</th>
      <th>shape</th>
      <th>Currently Supported</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>TND</td>
      <td>[totalQTokens, headNum, headDim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>BNSD</td>
      <td>[batch, headNum, maxQSeqLength, headDim]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>BSND</td>
      <td>[batch, maxQSeqLength, headNum, headDim]</td>
      <td>×</td>
    </tr>
  </tbody>
  </table>

The shapes of sparseBlockIdx and sparseBlockCount are determined by layoutSparsePattern. Currently, layoutSparsePattern only supports the value 4.

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 140px">
  <col style="width: 380px">
  <col style="width: 260px">
  <col style="width: 375px">
  </colgroup>
  <thead>
    <tr>
      <th>layoutSparsePattern</th>
      <th>sparseBlockIdx</th>
      <th>sparseBlockCount</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0</td>
      <td>[batch, numKeyValueHeads, maxQBlockCount, maxKvBlockCount]</td>
      <td>[batch, numKeyValueHeads, maxQBlockCount]</td>
      <td><ul><li>qHeads in the same Group share sparsePattern.</li><li>Indicates which KV blocks are selected by each Q block.</li></ul></td>
    </tr>
    <tr>
      <td>1</td>
      <td>[batch, numKeyValueHeads, maxKvBlockCount, maxQBlockCount]</td>
      <td>[batch, numKeyValueHeads, maxKvBlockCount]</td>
      <td><ul><li>qHeads in the same Group share sparsePattern.</li><li>Indicates the Q blocks selected by each KV block.</li></ul></td>
    </tr>
    <tr>
      <td>2</td>
      <td>[batch, headNum, maxQBlockCount, maxKvBlockCount]</td>
      <td>[batch, headNum, maxQBlockCount]</td>
      <td><ul><li>qHeads in the same Group have independent sparsePattern.</li><li>Indicates the KV blocks selected by each Q block.</li></ul></td>
    </tr>
    <tr>
      <td>3</td>
      <td>[batch, headNum, maxKvBlockCount, maxQBlockCount]</td>
      <td>[batch, headNum, maxKvBlockCount]</td>
      <td><ul><li>qHeads in the same Group have independent sparsePattern.</li><li>Indicates the Q blocks selected by each KV block.</li></ul></td>
    </tr>
    <tr>
      <td>4</td>
      <td>[numKeyValueHeads, totalQBlocks, maxKvBlockCount]</td>
      <td>[numKeyValueHeads, totalQBlocks]</td>
      <td><ul><li>qHeads in the same Group share sparsePattern.</li><li>Indicates which KV blocks are selected by each Q block.</li></ul></td>
    </tr>
    <tr>
      <td>5</td>
      <td>[numKeyValueHeads, totalKBlocks, maxQBlockCount]</td>
      <td>[numKeyValueHeads, totalKBlocks]</td>
      <td><ul><li>qHeads in the same Group share sparsePattern.</li><li>Indicates which Q blocks are selected by each KV block.</li></ul></td>
    </tr>
    <tr>
      <td>6</td>
      <td>[headNum, totalQBlocks, maxKvBlockCount]</td>
      <td>[headNum, totalQBlocks]</td>
      <td><ul><li>qHeads in the same Group have independent sparsePattern.</li><li>Indicates the KV blocks selected by each Q block.</li></ul></td>
    </tr>
    <tr>
      <td>7</td>
      <td>[headNum, totalKBlocks, maxQBlockCount]</td>
      <td>[headNum, totalKBlocks]</td>
      <td><ul><li>qHeads in the same Group have independent sparsePattern.</li><li>Indicates the Q blocks selected by each KV block.</li></ul></td>
    </tr>
  </tbody>
  </table>

The shapes of key and value are determined by layoutKv and whether Paged Cache is enabled. See <a href="#paged-attention-related-description">Paged Attention Related Description</a>.

### Paged Attention Related Description

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 420px">
  <col style="width: 160px">
  <col style="width: 575px">
  </colgroup>
  <thead>
    <tr>
        <th>blockTable</th>
        <th>kvLayout</th>
        <th>Key/Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">Non-empty, with shape [batch, maxNumBlocksPerBatch], indicating that paged cache is enabled.</td>
      <td>PA_BBND</td>
      <td>[numBlocks, blockSize, numKeyValueHeads, headDim]</td>
    </tr>
    <tr>
      <td>PA_BNBD</td>
      <td>[numBlocks, numKeyValueHeads, blockSize, headDim]</td>
    </tr>
    <tr>
      <td rowspan="3">Empty, indicating that paged cache is not enabled. The operator receives the original KV input.</td>
      <td>TND</td>
      <td>[totalKTokens, numKeyValueHeads, headDim]</td>
    </tr>
    <tr>
      <td>BSND</td>
      <td>[batch, maxKvSeqLength, numKeyValueHeads, headDim]</td>
    </tr>
    <tr>
      <td>BNSD</td>
      <td>[batch, numKeyValueHeads, maxKvSeqLength, headDim]</td>
    </tr>
  </tbody>
  </table>

PA_BBND/PA_BNBD require a non-empty blockTable. TND/BSND/BNSD require nullptr. For supported layout combinations and product scope, see <a href="#other-constraints">Other Constraints</a>.

### Quantization Related Description

For INT8, `S=scaleValue*(Q_int8*K_int8^T)*q_scale*k_scale` and `E=exp(S-row_max)`. Q/K scales apply per token and head. P quantization uses `P=clip(round_even(E*p_scale),0,127)`; the PV result is multiplied by V scale and divided by P scale, then normalized by the sum of E before P quantization. LSE is computed from the dequantized QK scores before P rounding.

For INT8 shapes, qHeadNum denotes the Q head count, kvHeadNum the KV head count, Tq/Tkv the total stored Q/KV token counts, and Sq/Sk the per-batch Q/KV storage capacities.

INT8 full quantization on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> uses `quantType=7`: Q/K/V are INT8 and the output is FLOAT16 or BFLOAT16. All four scales must be finite, positive FLOAT32 tensors. Under PA_BBND/PA_BNBD, the K scale page stride (≥ kvHeadNum × 128) and the V scale head stride (≥ D) are read independently, with contiguous inner axes; all other layouts and scales must be contiguous. Q scale shapes are TND `[Tq,qHeadNum]`, BSND `[B,Sq,qHeadNum]`, and BNSD `[B,qHeadNum,Sq]`; K scale shapes are PA `[numBlocks,kvHeadNum,128]`, TND `[kvHeadNum,Tkv]`, and BSND/BNSD `[B,kvHeadNum,Sk]`; V scale is `[kvHeadNum,D]` and P scale is `[1]`. `softmaxPrecision=0` is required; optional FLOAT32 LSE is supported. Value 5 remains reserved for FP8 on <term>Ascend 950PR&950DT products</term> and is rejected for INT8 inputs.

The following quantization configurations are described by the Ascend 950PR&950DT products (Ascend 950PR&950DT products) generation; see the mode-specific constraints for A8C8 (quantType=6) and A8C4 (quantType=8).

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 120px">
  <col style="width: 240px">
  <col style="width: 130px">
  <col style="width: 240px">
  <col style="width: 260px">
  <col style="width: 280px">
  <col style="width: 280px">
  </colgroup>
  <thead>
    <tr>
        <th>quantType</th>
        <th>QKV Data Type</th>
        <th>Symmetric/Asymmetric</th>
        <th>P Quantization Dynamic/Static</th>
        <th>Quantization Granularity</th>
        <th>Quantization Parameter shape</th>
        <th>Quantization Parameter dType</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0</td>
      <td>Non-quantized. QKV is used directly as input for computation.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>        qDequantScaleOptional(not passed in)<br>
        kDequantScaleOptional(not passed in)<br>
        vDequantScaleOptional(not passed in)<br>
        pQuantScaleOptional(not passed in)
      </td>
      <td>-</td>
    </tr>
    <tr>
      <td>1</td>
      <td rowspan="2">FLOAT8_E4M3</td>
      <td rowspan="3">Symmetric</td>
      <td>Static</td>
      <td>perGroup, QKV are grouped along the S dimension, and the group size must be the same as the sparse block size.<br>Specifically, when KV is a paged cache, blockSize must be an integer multiple of blockShapeY.</td>
      <td>        qDequantScaleOptional(required):
        <ul>
          <li>TND: [batch*ceilDiv(qSeqLength, blockShapeX), headNum, 1].</li>
          <li>BNSD: [batch, headNum, ceilDiv(maxQSeqLength, blockShapeX), 1].</li>
          <li>BSND: [batch, ceilDiv(maxQSeqLength, blockShapeX), headNum, 1].</li>
        </ul>
        kDequantScaleOptional(required):
        <ul>
          <li>TND: [batch*ceilDiv(qSeqLength, blockShapeY), kvHeadNum, 1].</li>
          <li>BNSD: [batch, kvHeadNum, ceilDiv(maxKvSeqLength, blockShapeY), 1].</li>
          <li>BSND: [batch, ceilDiv(maxKvSeqLength, blockShapeY), kvHeadNum, 1].</li>
          <li>PA_BBND: [batch, ceilDiv(blockSize, blockShapeY), kvHeadNum, 1].</li>
          <li>PA_BNBD: [batch, kvHeadNum, ceilDiv(blockSize, blockShapeY), 1].</li>
        </ul>
        vDequantScaleOptional(required):
        <ul>
          <li>TND: [batch*ceilDiv(qSeqLength, blockShapeY), kvHeadNum, 1].</li>
          <li>BNSD: [batch, kvHeadNum, ceilDiv(maxKvSeqLength, blockShapeY), 1].</li>
          <li>BSND: [batch, ceilDiv(maxKvSeqLength, blockShapeY), kvHeadNum, 1].</li>
          <li>PA_BBND: [batch, ceilDiv(blockSize, blockShapeY), kvHeadNum, 1].</li>
          <li>PA_BNBD: [batch, kvHeadNum, ceilDiv(blockSize, blockShapeY), 1].</li>
        </ul>
        pQuantScaleOptional(optional):
        <ul>
          <li>When passed in, it contains only a single element, which is used by the user to control the static quantization factor of P: [1].</li>
          <li>nullptr: The operator defaults the static quantization factor of P to 448.0.</li>
        </ul>
      </td>
      <td>FLOAT32</td>
    </tr>
    <tr>
      <td>2</td>
      <td>dynamic</td>
      <td rowspan="2">micro scaling, QKV is grouped along the matrix multiplication accumulation axis in a fixed group size of 32.<br>Specifically, when KV is a paged cache, blockSize must be an integer multiple of 64.</td>
      <td rowspan="2">        qDequantScaleOptional(required):
        <ul>
          <li>TND: [totalQTokens, headNum, ceilDiv(headDim, 64), 2].</li>
          <li>BNSD: [batch, headNum, maxQSeqLength, ceilDiv(headDim, 64), 2].</li>
          <li>BSND: [batch, maxQSeqLength, headNum, ceilDiv(headDim, 64), 2].</li>
        </ul>
        kDequantScaleOptional(required):
        <ul>
          <li>TND: [totalKTokens, kvHeadNum, ceilDiv(headDim, 64), 2].</li>
          <li>BNSD: [batch, kvHeadNum, maxKvSeqLength, ceilDiv(headDim, 64), 2].</li>
          <li>BSND: [batch, maxKvSeqLength, kvHeadNum, ceilDiv(headDim, 64), 2].</li>
          <li>PA_BBND: [batch, blockSize, kvHeadNum, ceilDiv(headDim, 64), 2].</li>
          <li>PA_BNBD: [batch, kvHeadNum, blockSize, ceilDiv(headDim, 64), 2].</li>
        </ul>
        vDequantScaleOptional(required):
        <ul>
          <li>TND: [batch*ceilDiv(kvSeqLength, 64), kvHeadNum, headDim, 2].</li>
          <li>BNSD: [batch, kvHeadNum, ceilDiv(maxKvSeqLength, 64), headDim, 2].</li>
          <li>BSND: [batch, ceilDiv(maxKvSeqLength, 64), kvHeadNum, headDim, 2].</li>
          <li>PA_BBND: [batch, ceilDiv(blockSize, 64), kvHeadNum, headDim, 2].</li>
          <li>PA_BNBD: [batch, kvHeadNum, ceilDiv(blockSize, 64), headDim, 2].</li>
        </ul>
      </td>
      <td rowspan="2">FLOAT8_E4M3</td>
    </tr>
    <tr>
      <td>3</td>
      <td>FLOAT4_E2M1</td>
      <td>Dynamic OCP</td>
    </tr>
    <tr>
      <td>4</td>
      <td>FLOAT4_E2M1</td>
      <td>Symmetric</td>
      <td>Dynamic CX</td>
      <td>Q/K/P: groups of 32; V: per-channel scales constant across the effective sequence.</td>
      <td>Q/K/V dequant scales are required; pQuantScaleOptional must be nullptr. <a href="#a4c4quanttype4">A4C4 scale shapes</a>.</td>
      <td>FLOAT8_E8M0</td>
    </tr>
    <tr>
      <td>5</td>
      <td>FLOAT8_E4M3</td>
      <td>Symmetric</td>
      <td>Static</td>
      <td>No quantization coefficients are passed in; instead, P is directly cast to fp8 in the operator.</td>
      <td>        qDequantScaleOptional(not passed)<br>
        kDequantScaleOptional(not passed)<br>
        vDequantScaleOptional(not passed)<br>
        pQuantScaleOptional(not passed)
      </td>
      <td>FLOAT32</td>
    </tr>
  </tbody>
  </table>

Ascend 950PR and 950DT support quantType=0, 4, 5, 6, and 8. Values 1–3 are reserved.

<!-- npu="950,A3,910b" id18 -->
### `A8C8` (quantType=6)

For A8C8 (quantType=6), the Q/K/V inputs are all 8-bit FLOAT8_E4M3FN, and the output is FLOAT16 or BFLOAT16. Q/K share one E8M0 dequantization scale per 32 elements along the D dimension; V shares a scale per logical KV sequence, per KV head and per channel, which the caller repeats and groups along the sequence before passing it in. P uses an external static per-tensor coefficient and does not compute a group scale on the fly. Its scale contract differs from regular FP8 (quantType=5).

| Input | dtype | shape |
| --- | --- | --- |
| `qDequantScaleOptional` (required) | FLOAT8_E8M0 | query.shape[:-1] + [ceil(D/64), 2] |
| `kDequantScaleOptional` (required) | FLOAT8_E8M0 | key.shape[:-1] + [ceil(D/64), 2] |
| `vDequantScaleOptional` (required) | FLOAT8_E8M0 | dense: [B,N2,D,2]; `PA_BBND`: [Np,2,N2,D,2]; `PA_BNBD`: [Np,N2,2,D,2] |
| pQuantScaleOptional (optional) | FLOAT32 | [1], default 16.0 |

- An E8M0 byte e represents `2**(e-127)`; the scale must be finite and must not use the NaN encoding 255. The last dimension of Q/K stores the scales of two consecutive 32-element groups; when D is not divisible by 64, the last pair is padded upward, and groups beyond D do not participate in the computation but must still use a finite encoding. The remaining scale axes of Q/K strictly follow their respective data layouts.
- The V scale uses [B,N2,D,2], independent of the TND/`BSND`/BNSD data layout; the last two bytes must be identical, and B must match the batch defined by the data or the cu prefix. For paged KV, the V scale is `PA_BBND` `[Np,2,N2,D,2]` or `PA_BNBD` `[Np,N2,2,D,2]`; Np is the number of physical pages. The caller must ensure the scale of the same logical sequence/head/channel is consistent across all pages and 64-token groups.
- Under `PA_BBND` and `PA_BNBD`, A8C8's K, V, K scale and V scale share the physical page table. The four tensors can each set their first-axis stride, and the axes within a page must be contiguous. Strides are counted in elements of each tensor and must cover at least one page. K/V strides must be aligned to `Nkv × D`, the K scale to `Nkv × D/32`, and the V scale to `Nkv × D × 2`.
- `pQuantScaleOptional` is a finite positive alpha, with `Pq=cast_fp8(P*alpha)`; the PV output is restored by `1/alpha`. P is the unnormalized exponential produced by online-softmax, and the original online normalization flow is preserved.
- Supported only on <term>Ascend 950PR&950DT products</term>. The Q layout is `TND/BSND/BNSD`, and KV is same-layout non-paged input or `PA_BBND/PA_BNBD` (page size 128); `D=192/256`, `Nq/Nkv=1–64`, `blockShape=[1,Y]` (Y=4/8/16/32/64/128), and the output is FP16/BF16.
- Requires `B>0`, KV physical capacity greater than 0, `maskType=0/1`, `residualBlockMode=0/1`, `softmaxPrecision=0`, and `1≤topK≤INT32_MAX` with topK no less than the actual count. Both Metadata and the main operator must use `quantType=6`.
- `returnSoftmaxlse` defaults to 0; when set to 1, an FP32 LSE is output, with shape `[Tq,Nq,1]` for TND or `[B,Nq,Sq,1]` for BSND/BNSD. The LSE of empty effective rows and padding is `-FLT_MAX`, and the corresponding O is 0.
- Scale tensors must use contiguous ND storage and satisfy the shape, dtype and value constraints above.
<!-- end id18 -->

### Mask Description

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 160px">
  <col style="width: 140px">
  <col style="width: 655px">
  <col style="width: 200px">
  </colgroup>
  <thead>
    <tr>
        <th>maskType</th>
        <th>Meaning</th>
        <th>attentionMaskOptional</th>
        <th>winLeft/winRight</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0</td>
      <td>No mask</td>
      <td>Not passed</td>
      <td>-1/-1</td>
    </tr>
    <tr>
      <td>1</td>
      <td>causal mask</td>
      <td>attenMaskOptional not passed in (built-in causal); planned BOOL [2048,2048] lower triangle.</td>
      <td>-1/-1</td>
    </tr>
    <tr>
      <td>2</td>
      <td>window mask</td>
      <td>Plan: BOOL [2048,2048] lower triangle, used together with winLeft/winRight.</td>
      <td>Actual number of tokens to look forward/backward included in the window.</td>
    </tr>
    <tr>
      <td>3</td>
      <td>Union exactMask</td>
      <td>Pass INT32 exactMask, shape [kvHeads, dim1, U×blockShapeY], where dim1 matches the sparse second dimension (capacity); bit i marks whether the i-th Q in the group can see that column.</td>
      <td>-1/-1</td>
    </tr>
    <tr>
      <td>4-5</td>
      <td>Various specialized masks</td>
      <td>Mask descriptions to be added later.</td>
      <td>-1/-1</td>
    </tr>
  </tbody>
  </table>

Supports maskType=0 (non-causal) and 1 (built-in causal); both require attenMaskOptional=nullptr and winLeft/winRight=-1. Ascend 950PR&amp;950DT products also support maskType=3 (Union), which requires INT32 exactMask (see the table above) with winLeft/winRight=-1. See Product Difference Constraints for the Union modes supported on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>. maskType 2/4/5 is not supported.

### Other Constraints

- Deterministic computation: aclnnGenericBlockSparseAttention defaults to a deterministic implementation.
- Before calling this API, run aclnnGenericBlockSparseAttentionMetadata to generate metadataOptional; the metadata must match the current inputs/attributes and must be regenerated for each call.
- Non-quantized FLOAT16/BFLOAT16 on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> and Ascend 950PR&amp;950DT supports any headDim from 1 to 256; `A8C8` supports only D=192/256 under the KV512 conditions; regular FP8 (quantType=5) on Ascend 950PR&amp;950DT supports only 128. The PA KV page blockSize is fixed at 128 and is independent of sparse blockShapeY.
- Each group of effective sparse indices must be non-negative, strictly increasing and non-repeating, located in the first `sparseBlockCount` positions; padding positions do not count toward the effective count. Indices can be selected arbitrarily and need not have equal strides or be on physically contiguous pages.
<!-- npu="A3,910b" id21 -->
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, when `maskType=1`, the KV visible length of the q-th effective Q token is `kvLen-qLen+q+1`, with q starting from 0; when `maskType=0`, the visible length is `kvLen`. When `residualBlockMode=1`, the explicit list contains only full KV blocks within the visible range; when the visible length is not an integer multiple of Y, the operator implicitly adds the last incomplete block, which is not counted in `sparseBlockCount` and does not occupy topK capacity.
<!-- end id21 -->
- Ascend 950PR&amp;950DT non-quant FLOAT16/BFLOAT16: `maskType` supports 0/1/3; non-union uses `blockShape=[1,Y]` (`1≤Y≤128`), union uses `blockShape=[X,Y]` (X is an even integer from 2 to 16); `residualBlockMode` supports 0 or 1 (union supports only 0). Layout combinations match the Chinese product constraints (TND/BSND/BNSD with dense or PA_BBND/PA_BNBD).
- Non-quantized FLOAT16/BFLOAT16 on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: `maskType` supports 0/1/3; non-union uses `blockShape=[1,Y]` (Y in {1,2,4,8,16,32,64,128}), union uses `blockShape=[X,Y]`; `residualBlockMode` supports 0 or 1 (union supports only 0). Union supports dense KV with the same layout (TND/BSND/BNSD) and paged KV (PA_BBND/PA_BNBD) with a page size of 128, requires INT32 exactMask, and requires the product of the GQA group size and blockShapeX to be no greater than 128.
- Regular FP8 on Ascend 950PR&amp;950DT: `headDim=128`, `maskType=1`, `residualBlockMode=0`, `blockShape=[1,Y]` (`1≤Y≤128`). Union on Ascend 950 supports only `quantType=0` (non-quantized FP16/BF16) and `quantType=5` (FP8). Union FP8 additionally allows the union layouts/`blockShape=[X,Y]` (X is an even integer from 2 to 16, `1≤Y≤128`)/`residualBlockMode=0` and requires INT32 exactMask; for paged KV, `Y` must also divide the PA page size 128 (`Y∈{1,2,4,8,16,32,64,128}`).
- `A8C8` (`quantType=6`) on Ascend 950PR&amp;950DT uses the complete Q32/KV512 or Q64/KV256 path (D=192/256, `blockShape` `[1,4]`, `[1,8]`, `[1,16]`, `[1,32]`, `[1,64]` or `[1,128]`, optional FP32 LSE). See the [A8C8 quantization contract](./aclnnGenericBlockSparseAttention.md#a8c8quanttype6) (Chinese) for full conditions.
- `softmaxPrecision`: On Ascend 950PR&amp;950DT, non-Union scenarios (maskType=0/1) allow non-quantized FLOAT16/BFLOAT16 with 0 or 1, regular FP8 (quantType=5) with 0 or 1, and `A8C8` with only 0 (FP32 scores/Softmax; value 1 is rejected); Union scenarios (maskType=3) support only 0 for both non-quantized and FP8. On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, non-Union scenarios allow FLOAT16 with 0 or 1 and BFLOAT16 with only 0, and Union scenarios (maskType=3) support only 0.
- Sparse index last-dimension capacity is 1 to `INT32_MAX` for non-quantized <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, non-quantized FLOAT16/BFLOAT16 and `A8C8` on Ascend 950PR&amp;950DT, and regular FP8 including FP8 Union.
- On <term>Ascend 950PR&950DT products</term>, regular FP8 (`quantType=5`, `maskType=1`) with `softmaxPrecision=0` requires `headDim=128` and `1≤groupSize≤16`. Supported Q/KV layouts are `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, and each Q layout paired with `PA_BBND` or `PA_BNBD`. Set `returnSoftmaxlse` to 0 or 1. Low precision (`softmaxPrecision=1`) supports only `TND/PA_BBND` with LSE disabled.
- For non-Union TND (`maskType=0/1`), the difference between adjacent elements of `cuSeqLengthsQOptional` determines the number of sparse slots per batch. Q padding still occupies sparse slots.
- Union (`maskType=3`) concatenates groups in batch order. For TND, use `sequsedQOptional` as the effective Q length when provided, or the difference between adjacent elements of `cuSeqLengthsQOptional` otherwise. `cuSeqLengthsQOptional` still determines where each batch starts in Q storage. A batch with zero effective Q length contributes no groups. A group with effective Q tokens and no selected KV blocks retains its slot with `sparseBlockCount=0`. The total group count `G` must be greater than zero, so at least one batch must have effective Q tokens. Sparse dim1 may be a capacity with `dim1 >= G`; only the first `G` groups are scheduled. `exactMask` dim1 must match the sparse capacity dim1.
- When layoutKv is PA_BBND/PA_BNBD, sequsedKvOptional must be passed in, and cuSeqLengthsKvOptional must not be passed.
- When seqused and the corresponding cu prefix sum are passed in together (on the Q side, and on the KV side when layoutKv is TND): the core splitting/task space is accumulated based on the actual valid length (seqused) of each batch; the seqused element of each batch must be ≤ the corresponding cu storage length and must be exactly the same as that on the Metadata side.
- When quantType=8, Q uses FLOAT8_E4M3FN and K/V use FLOAT4_E2M1. Other modes require matching Q/K/V data types.
- Under `PA_BBND`/`PA_BNBD`, only dim0 (physical page axis) of key/value can be non-contiguous; the elements within each page must be contiguous; stride0 must be ≥ blockSize×numKeyValueHeads×headDim and aligned to numKeyValueHeads×headDim. For `A8C8`, ACLNN normalizes K/V to contiguous pages; direct GE calls must provide contiguous page strides.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```c++
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_generic_block_sparse_attention.h"
#include "aclnnop/aclnn_generic_block_sparse_attention_metadata.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

namespace {

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

uint16_t FloatToFp16(float f)
{
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 31) & 0x1u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = (bits >> 13) & 0x3ffu;
  if (exp <= 0) {
    return static_cast<uint16_t>(sign << 15);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>((sign << 15) | 0x7c00u);
  }
  return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp) << 10) | mant);
}

float Fp16ToFloat(uint16_t h)
{
  uint32_t sign = (h >> 15) & 0x1u;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t f;
  if (exp == 0) {
    f = (sign << 31) | (mant << 13);
  } else if (exp == 31) {
    f = (sign << 31) | 0x7f800000u | (mant << 13);
  } else {
    f = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float result;
  std::memcpy(&result, &f, sizeof(result));
  return result;
}

void PrintOutResult(const std::vector<int64_t>& shape, void** deviceAddr)
{
  auto size = GetShapeSize(shape);
  std::vector<uint16_t> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                         size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  for (int64_t i = 0; i < size && i < 10; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, Fp16ToFloat(resultData[i]));
  }
}

int Init(int32_t deviceId, aclrtContext* context, aclrtStream* stream)
{
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateContext(context, deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetCurrentContext(*context);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
  auto size = GetShapeSize(shape) * sizeof(T);
  if (size > 0) {
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
  } else {
    *deviceAddr = nullptr;
  }

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

std::vector<uint16_t> MakeFp16Data(int64_t size, float value)
{
  std::vector<uint16_t> data(static_cast<size_t>(size), FloatToFp16(value));
  return data;
}

}  // namespace

int main()
{
  // 1. (boilerplate) Device/stream initialization. Refer to the acl API manual.
  // Fill in deviceId based on your actual device.
  int32_t deviceId = 0;
  aclrtContext context = nullptr;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &context, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // Regular path smoke case: TND query + PA_BBND KV
  int64_t B = 1;
  int64_t S1 = 4;
  int64_t S2 = 256;
  int64_t N1 = 4;
  int64_t N2 = 1;
  int64_t D = 128;
  int64_t topK = 2;
  int64_t blockSize = 128;
  int64_t blockShapeX = 1;
  double scaleValue = 1.0 / sqrt(static_cast<double>(D));

  int64_t T = B * S1;
  int64_t maxBlocks = (S2 + blockSize - 1) / blockSize;
  int64_t totalQBlocks = T;  // blockShapeX == 1

  // 2. Construct the inputs and outputs based on the API definition.
  std::vector<int64_t> qShape = {T, N1, D};
  std::vector<int64_t> kvShape = {maxBlocks, blockSize, N2, D};
  std::vector<int64_t> sparseIdxShape = {N2, totalQBlocks, topK};
  std::vector<int64_t> sparseCountShape = {N2, totalQBlocks};
  std::vector<int64_t> blockTableShape = {B, maxBlocks};
  std::vector<int64_t> cuSeqQShape = {B + 1};
  std::vector<int64_t> sequsedKvShape = {B};
  std::vector<int64_t> metadataShape = {1024};
  std::vector<int64_t> attnOutShape = {T, N1, D};

  void* qDeviceAddr = nullptr;
  void* kDeviceAddr = nullptr;
  void* vDeviceAddr = nullptr;
  void* sparseIdxDeviceAddr = nullptr;
  void* sparseCountDeviceAddr = nullptr;
  void* metadataDeviceAddr = nullptr;
  void* cuSeqQDeviceAddr = nullptr;
  void* sequsedKvDeviceAddr = nullptr;
  void* blockTableDeviceAddr = nullptr;
  void* attnOutDeviceAddr = nullptr;

  aclTensor* q = nullptr;
  aclTensor* k = nullptr;
  aclTensor* v = nullptr;
  aclTensor* sparseIdx = nullptr;
  aclTensor* sparseCount = nullptr;
  aclTensor* metadata = nullptr;
  aclTensor* cuSeqQ = nullptr;
  aclTensor* sequsedKv = nullptr;
  aclTensor* blockTable = nullptr;
  aclTensor* attnOut = nullptr;

  int64_t qSize = GetShapeSize(qShape);
  int64_t kvSize = GetShapeSize(kvShape);
  int64_t sparseIdxSize = GetShapeSize(sparseIdxShape);
  int64_t sparseCountSize = GetShapeSize(sparseCountShape);
  int64_t blockTableSize = GetShapeSize(blockTableShape);
  int64_t attnOutSize = GetShapeSize(attnOutShape);

  std::vector<uint16_t> qHostData = MakeFp16Data(qSize, 1.0f);
  std::vector<uint16_t> kHostData = MakeFp16Data(kvSize, 1.0f);
  std::vector<uint16_t> vHostData = MakeFp16Data(kvSize, 1.0f);
  std::vector<int32_t> sparseIdxHostData(sparseIdxSize, -1);
  std::vector<int32_t> sparseCountHostData(sparseCountSize, 0);
  std::vector<int32_t> blockTableHostData(blockTableSize);
  std::iota(blockTableHostData.begin(), blockTableHostData.end(), 0);
  std::vector<int64_t> cuSeqQHostData = {0, S1};
  std::vector<int32_t> sequsedKvHostData = {static_cast<int32_t>(S2)};
  std::vector<int32_t> metadataHostData(1024, 0);
  std::vector<uint16_t> attnOutHostData = MakeFp16Data(attnOutSize, 0.0f);

  // Causal-like sparse window: keep up to topK trailing KV blocks per Q token.
  int64_t history = S2 - S1;
  for (int64_t qBlock = 0; qBlock < totalQBlocks; qBlock++) {
    int64_t visible = history + qBlock + 1;
    int64_t lastKvBlock = std::min(maxBlocks - 1, (visible - 1) / blockSize);
    int64_t count = std::min(topK, lastKvBlock + 1);
    int64_t start = lastKvBlock - count + 1;
    for (int64_t i = 0; i < count; i++) {
      sparseIdxHostData[qBlock * topK + i] = static_cast<int32_t>(start + i);
    }
    sparseCountHostData[qBlock] = static_cast<int32_t>(count);
  }

  ret = CreateAclTensor(qHostData, qShape, &qDeviceAddr, aclDataType::ACL_FLOAT16, &q);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(kHostData, kvShape, &kDeviceAddr, aclDataType::ACL_FLOAT16, &k);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(vHostData, kvShape, &vDeviceAddr, aclDataType::ACL_FLOAT16, &v);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(sparseIdxHostData, sparseIdxShape, &sparseIdxDeviceAddr, aclDataType::ACL_INT32, &sparseIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(sparseCountHostData, sparseCountShape, &sparseCountDeviceAddr, aclDataType::ACL_INT32,
                        &sparseCount);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(metadataHostData, metadataShape, &metadataDeviceAddr, aclDataType::ACL_INT32, &metadata);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuSeqQHostData, cuSeqQShape, &cuSeqQDeviceAddr, aclDataType::ACL_INT64, &cuSeqQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(sequsedKvHostData, sequsedKvShape, &sequsedKvDeviceAddr, aclDataType::ACL_INT32, &sequsedKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(blockTableHostData, blockTableShape, &blockTableDeviceAddr, aclDataType::ACL_INT32,
                        &blockTable);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(attnOutHostData, attnOutShape, &attnOutDeviceAddr, aclDataType::ACL_FLOAT16, &attnOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  const int64_t blockShapeData[] = {blockShapeX, blockSize};
  aclIntArray* blockShape = aclCreateIntArray(blockShapeData, 2);
  CHECK_RET(blockShape != nullptr, LOG_PRINT("aclCreateIntArray failed\n"); return -1);

  char layoutQ[] = "TND";
  char layoutKv[] = "PA_BBND";

  // 3. Call Metadata first, and then call the main operator.
  uint64_t metadataWorkspaceSize = 0;
  aclOpExecutor* metadataExecutor = nullptr;
  ret = aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize(
      sparseIdx, sparseCount, cuSeqQ, nullptr, nullptr, sequsedKv, S1, S2, N1, N2, D, blockShape, layoutQ, layoutKv, 4, 1,
      0, 1, -1, -1, 0, 0, metadata, &metadataWorkspaceSize, &metadataExecutor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize failed. ERROR: %d\n", ret);
            return ret);

  void* metadataWorkspaceAddr = nullptr;
  if (metadataWorkspaceSize > 0) {
    ret = aclrtMalloc(&metadataWorkspaceAddr, metadataWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate metadata workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnGenericBlockSparseAttentionMetadata(metadataWorkspaceAddr, metadataWorkspaceSize, metadataExecutor,
                                                 stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGenericBlockSparseAttentionMetadata failed. ERROR: %d\n", ret);
            return ret);

  // 4. (boilerplate) Synchronize and wait for task execution to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream after metadata failed. ERROR: %d\n", ret);
            return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnGenericBlockSparseAttentionGetWorkspaceSize(
      q, k, v, sparseIdx, sparseCount, metadata, nullptr, nullptr, nullptr, nullptr, nullptr, cuSeqQ, nullptr, nullptr,
      sequsedKv, blockTable, blockShape, layoutQ, layoutKv, 4, scaleValue, 1, 0, 0.0, 1, -1, -1, 0, 0, 0, attnOut, nullptr,
      &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnGenericBlockSparseAttentionGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnGenericBlockSparseAttention(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGenericBlockSparseAttention failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output values and copy the results from device memory to host memory. Modify the code based on the API definition.
  PrintOutResult(attnOutShape, &attnOutDeviceAddr);

  // 6. Release aclTensor. Modify the code based on the API definition.
  aclDestroyIntArray(blockShape);
  aclDestroyTensor(q);
  aclDestroyTensor(k);
  aclDestroyTensor(v);
  aclDestroyTensor(sparseIdx);
  aclDestroyTensor(sparseCount);
  aclDestroyTensor(metadata);
  aclDestroyTensor(cuSeqQ);
  aclDestroyTensor(sequsedKv);
  aclDestroyTensor(blockTable);
  aclDestroyTensor(attnOut);

  // 7. Release device resources.
  aclrtFree(qDeviceAddr);
  aclrtFree(kDeviceAddr);
  aclrtFree(vDeviceAddr);
  aclrtFree(sparseIdxDeviceAddr);
  aclrtFree(sparseCountDeviceAddr);
  aclrtFree(metadataDeviceAddr);
  aclrtFree(cuSeqQDeviceAddr);
  aclrtFree(sequsedKvDeviceAddr);
  aclrtFree(blockTableDeviceAddr);
  aclrtFree(attnOutDeviceAddr);
  if (metadataWorkspaceSize > 0) {
    aclrtFree(metadataWorkspaceAddr);
  }
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtDestroyContext(context);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```

## A8C4 on Ascend 950PR and 950DT (quantType=8)

A8C4 requires a GQA group size of 1 to 32. The actual Q sequence length is at most 16 per batch item. For BSND and BNSD Q layouts, the Q tensor sequence axis is also limited to 16. PA_BBND, BSND, and TND KV layouts support up to five KV heads. This five-head limit does not apply to BNSD or PA_BNBD.

Q uses per-tensor FP8 E4M3FN (FLOAT8_E4M3FN) with a fixed scale of 1. K/V use packed FP4 E2M1 (FLOAT4_E2M1) with logical D=128, or 64 bytes per row.
K and V scales are mandatory, independent BFLOAT16 tensors: one scale per token, KV head and 16 D elements.
Scale shapes follow the KV layout with D replaced by 8:

| KV layout | K/V scale shape |
|---|---|
| TND | [Tkv,Nkv,8] |
| BNSD | [B,Nkv,Skv,8] |
| BSND | [B,Skv,Nkv,8] |
| PA_BBND | [numBlocks,128,Nkv,8] |
| PA_BNBD | [numBlocks,Nkv,128,8] |

The paged K/V caches and their scales use the same physical page mapping from blockTable. Paged K/V caches support non-contiguous first-axis strides with contiguous elements within each page.
The cache's first-axis stride must cover at least one page and be a multiple of Nkv×128 logical FP4 elements.
Paged BF16 K/V scales also support independent first-axis strides with contiguous elements within each page. Each scale stride is measured in BF16 elements, must cover at least one physical page, and must be aligned to Nkv×8. Nonpaged scales are handled as contiguous ND tensors.
Supported layout pairs are TND/TND, BNSD/BNSD, BSND/BSND and every Q layout with either paged KV layout.
Before each QK/PV multiply, decode FP4 E2M1, multiply by the corresponding scale in BF16, then round to nearest even and saturate to finite FP8 E4M3FN.
Both matrix products accumulate in FP32. ND online softmax, output rescaling, accumulation and normalization use FP32;
softmaxPrecision must be 0. Cast unnormalized exponentials to FP8 E4M3FN with scale 1 for P, while summing the original FP32
exponentials for the denominator. Q/P scale arguments must be nullptr and both scales are implicitly 1.
Outputs support FLOAT16 and BFLOAT16 equally; optional LSE uses FLOAT32.
Use blockShape=[1,128], pageSize=128, residualBlockMode=0 and maskType=0 (non-causal) or 1 (causal). Existing sparse-list ordering,
sequence-length and paging contracts apply. Other quantization modes retain their existing behavior.
Causal mode requires actual KV length to be at least actual Q length in each batch.
A8C4 uses one query/GQA-group task with independent sparse lists per query and KV head.
Q uses the existing loader; O/LSE are written directly to their target layouts without a query-batch GM staging tile.

On Ascend950, A8C4 uses the same sparse-index capacity limit as the nonquantized path (INT32_MAX). Existing index, count and scheduling overflow constraints apply.

<a name="a4c4quanttype4"></a>

## A4C4 on Ascend 950PR and 950DT (quantType=4)

A4C4 is the MXFP4 CX mode. Q/K/V use `FLOAT4_E2M1`; Q/K/P use groups of 32 elements, while V uses per-channel scales that remain constant across each complete effective sequence.
Use `quantType=4` in Metadata and Attention with matching library versions. Mode 6 is exclusively MXFP8; OCP mode 3 remains unsupported.

### Supported Specifications

| Parameter | Supported range |
| --- | --- |
| headDim | 192 or 256, expressed as logical dimension D |
| blockShape | [1,Y], Y in {4,8,16,32,64,128} |
| groupSize | Q head count/KV head count, in [1,16] |
| layoutQ/layoutKv | TND/TND, BNSD/BNSD, BSND/BSND, and each Q layout with PA_BBND or PA_BNBD |
| Paged KV blockSize | 128 |
| maskType | 0 (non-causal) or 1 (causal) |
| residualBlockMode | 0 or 1 |
| softmaxPrecision | 0, using FP32 Softmax |
| attentionOut | FLOAT16 or BFLOAT16, with the Q layout and logical final dimension D |
| returnSoftmaxlse | 0 or 1; enabled output uses FLOAT32 |
| dstTypeMax | 0 selects the default CX=6; explicit values must be finite and in [6,12] |

Each byte packs two E2M1 values: even D elements occupy the low four bits and odd elements occupy the high four bits.
ACLNN Tensor descriptors use logical D; packed Torch tensors use a physical final dimension D/2.
See the [Torch API](./torchapi_generic_block_sparse_attention_en.md#a4c4quantmode4).
In causal mode, actual KV length must be at least actual Q length in every batch.

### Quantization Parameters

`qDequantScaleOptional`, `kDequantScaleOptional` and `vDequantScaleOptional` are required `FLOAT8_E8M0` tensors.
Q/K scales retain the corresponding data prefix axes and replace logical D with [D/64,2].
T, N and S refer to the corresponding Q or K axes; Nkv denotes the KV head count.

| Data layout | Q/K scale shape | V scale shape |
| --- | --- | --- |
| TND | [T,N,D/64,2] | [sum_b ceil(storageKvLength[b]/64),Nkv,D,2] |
| BNSD | [B,N,S,D/64,2] | [B,Nkv,ceil(Skv/64),D,2] |
| BSND | [B,S,N,D/64,2] | [B,ceil(Skv/64),Nkv,D,2] |
| PA_BBND (K) | [numBlocks,128,Nkv,D/64,2] | [numBlocks,2,Nkv,D,2] |
| PA_BNBD (K) | [numBlocks,Nkv,128,D/64,2] | [numBlocks,Nkv,2,D,2] |

The final V scale dimension of 2 represents adjacent 32-token groups. Repeat the same per-channel V scale across all effective tokens and physical pages of one sequence and KV head.
For TND, round each batch's KV storage length up independently before concatenating V scales.
Do not align only the total length or use shorter effective lengths to determine batch offsets.
K/V and their scales share physical page IDs from blockTable, including non-contiguous or shuffled IDs; there is no independent scale page table.
For PA_BBND and PA_BNBD, K, V, K scale and V scale support independent first-axis (physical-page) strides with contiguous inner axes.
K/V strides are measured in logical FP4 elements, must cover at least one page and must be aligned to Nkv×D.
K scale and V scale strides are measured in E8M0 bytes, must cover their respective page payloads and must be aligned to Nkv×D/32 and Nkv×D×2, respectively.
ACLNN preserves these supported paged strides without a contiguous copy. Q and nonpaged inputs continue to be handled as contiguous tensors.

`pQuantScaleOptional` must be nullptr because P is dynamically quantized inside the operator.
For scaled logits x, the group exponent is `c=ceil(max(x)/ln(2)-log2(CX))`; convert `exp(x-c*ln(2)-ln(1.5))` to FP4 and compensate the running exponent in P scale.
The Softmax denominator sums the FP32 exponentials before quantization, and LSE uses that denominator.
PV uses quantized P in its numerator; no additional output dequantization is required.
Quantization error and paired-block order can prevent bitwise equality across layouts.

### Sequence Lengths, Outputs and Scheduling

TND Q requires INT64 `cuSeqLengthsQOptional`; TND KV requires INT64 `cuSeqLengthsKvOptional`.
Paged KV requires `blockTableOptional` and `sequsedKvOptional`, with no KV prefix array.
BNSD/BSND Q requires `sequsedQOptional`; BNSD/BSND KV requires `sequsedKvOptional`.
Follow the common storage/effective-length rules and pass identical values to Metadata and Attention.

Enabled LSE has shape [Tq,Nq,1] for TND or [B,Nq,Sq,1] for BNSD/BSND.
Metadata chooses regular or Flash Decoding scheduling from effective tasks and sparse-block workload; no extra interface argument is needed.
FD merges FP32 partial results before the final output cast. A changed accumulation order can prevent bitwise equality between FD and non-FD results.
