# aclnnGenericBlockSparseAttentionMetadata

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T10:22:58.323Z -->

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

- **Description**: Generates the `metadataOptional` required for the `aclnnGenericBlockSparseAttention` computation.
- The output `metadataOptional` must be used as the `metadataOptional` input of the primary operator `aclnnGenericBlockSparseAttention` and must be regenerated before each call to the primary operator.
- `metadataOptional` is opaque data. Callers must not parse or modify its content.

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). Call the `aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize` API to obtain the workspace size and the executor containing the operator computation process, and then call the `aclnnGenericBlockSparseAttentionMetadata` API to execute the computation.

```c++
aclnnStatus aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize(
  const aclTensor   *sparseBlockIdx,
  const aclTensor   *sparseBlockCount,
  const aclTensor   *cuSeqLengthsQOptional,
  const aclTensor   *cuSeqLengthsKvOptional,
  const aclTensor   *sequsedQOptional,
  const aclTensor   *sequsedKvOptional,
  int64_t            maxQSeqLen,
  int64_t            maxKvSeqLen,
  int64_t            numQHeads,
  int64_t            numKvHeads,
  int64_t            headDim,
  const aclIntArray *blockShape,
  const char         *layoutQ,
  const char         *layoutKv,
  int64_t            layoutSparsePattern,
  int64_t            maskType,
  int64_t            quantType,
  int64_t            softmaxPrecision,
  int64_t            winLeft,
  int64_t            winRight,
  int64_t            residualBlockMode,
  bool               isConsistentTopK,
  const aclTensor   *metadataOptional,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```c++
aclnnStatus aclnnGenericBlockSparseAttentionMetadata(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize

- **Parameters**

  See <a href="#baseline-description">Baseline Description</a> for the meaning of shape variables in the table.

  <table style="table-layout: fixed; width: 100%; word-break: break-word; overflow-wrap: anywhere;">
  <colgroup>
  <col style="width: 13%">
  <col style="width: 7%">
  <col style="width: 17%">
  <col style="width: 28%">
  <col style="width: 10%">
  <col style="width: 6%">
  <col style="width: 13%">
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
      <td>sparseBlockIdx</td>
      <td>Input</td>
      <td>Sparse block index array, specifying the KV block indices selected for each Q block.</td>
      <td>The value must be a valid KV block index (blocked by cu storage length); invalid positions can be filled with -1, and valid values must fall within the first sparseBlockCount positions. Detailed reference: <a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#layout-correspondence-description">Layout Correspondence Description</a>.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>[numKvHeads, totalQBlocks, maxSparseBlockCount]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sparseBlockCount</td>
      <td>Input</td>
      <td>Number of KV blocks actually selected for each Q block.</td>
      <td>For a detailed reference, see <a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#layout-correspondence-description">layout correspondence</a>.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>[numKvHeads, totalQBlocks]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cuSeqLengthsQOptional</td>
      <td>Input</td>
      <td>Describes the query sequence length corresponding to each batch, stored as prefix sums.</td>
      <td>        Optional input, used for variable-length sequence use cases.
        <ul>
          <li>Must be passed in when layoutQ is TND.</li>
          <li>When layoutQ is BNSD/BSND: this input is not used, and it is recommended to pass in nullptr; the actual length is specified by the mandatory sequsedQOptional.</li>
          <li>Elements are prefix sums: the 0th element is 0, the last element equals totalQTokens, and each element must be ≥ the previous element; differences between adjacent elements give the <strong>storage length</strong> qStorageLen_i of each batch, and Σ qStorageLen_i = totalQTokens.</li>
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
      <td>Describes the key/value sequence length for each batch, stored as prefix sums.</td>
      <td>        Optional input for variable-length sequence tasks.
        <ul>
          <li>Must be passed in when layoutKv is TND.</li>
          <li>Not passed in when layoutKv is PA_BBND/PA_BNBD (must be nullptr).</li>
          <li>When layoutKv is BNSD/BSND: this input is not used, and it is recommended to pass in nullptr; the actual length is specified by the mandatory sequsedKv.</li>
          <li>Elements are prefix sums: the 0th element is 0, the last element equals the sum of the KV storage lengths of all batches, and each element must be greater than or equal to the previous one.</li>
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
          <li>If the actual length is not specified, nullptr can be passed in, indicating that the storage length is the same as that obtained by differencing cuSeqLengthsQOptional. BSND/BNSD must pass sequsedQOptional and does not use the cu difference.</li>
          <li>When passed in, the shape is (B,), and each element must be ≥0 and ≤ the cu storage length of the corresponding batch for TND, or ≤Sq for BSND/BNSD. For the dual-length semantics when coexisting with cu, see <a href="#other-constraints">Other Constraints</a>.</li>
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
      <td>Actual sequence length of kv in each batch.</td>
      <td>
        <ul>
          <li>Must be passed in when layoutKv is BSND/BNSD, and the actual length must be in [0, Sk].</li>
          <li>Must be passed in when layoutKv is PA_BBND/PA_BNBD, the shape is (B,), and each element must be ≥ 0.</li>
          <li>When layoutKv is TND: pass in nullptr if the actual length is not specified, indicating that the storage length is the same as that obtained by differencing cuSeqLengthsKvOptional; if passed in, the shape is (B,), and each element must be ≥ 0 and ≤ the cu storage length of the corresponding batch. For dual-length semantics when coexisting with cu, see <a href="#other-constraints">Other Constraints</a>.</li>
        </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>maxQSeqLen</td>
      <td>Input</td>
      <td>Maximum Sequence Length of Query of the primary operator.</td>
      <td>
        <ul>
          <li>For TND, -1 or 0 indicates no upper-limit check; when a positive value is passed in, the effective Q length of each batch must not exceed this value.</li>
          <li>The effective Q length first takes sequsedQOptional; when not passed in, it equals the difference between adjacent elements of cuSeqLengthsQOptional, that is, the Q storage length. Therefore, when sequsedQOptional is not passed in, the positive maxQSeqLen must not be less than the storage length of each batch.</li>
          <li>When maskType=3, what is checked is the number of groups obtained by dividing the effective Q length by 8 and rounding up.</li>
          <li>For BSND/BNSD, this parameter must be greater than 0 and equal to the Q shape capacity Sq. For details, see <a href="#other-constraints">Other Constraints</a>.</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxKvSeqLen</td>
      <td>Input</td>
      <td>Maximum Sequence Length of Key/Value of the primary operator.</td>
      <td>Allows -1 or non-negative values; not used to derive the actual KV length of BSND/BNSD.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numQHeads</td>
      <td>Input</td>
      <td>Number of Query heads of the primary operator.</td>
      <td>Must be greater than 0 and consistent with the primary operator. For the Q/KV head count relationship, see <a href="#other-constraints">Other Constraints</a>. For A4C4 (quantType=4), numQHeads/numKvHeads must be in [1,16].</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numKvHeads</td>
      <td>Input</td>
      <td>Number of Key/Value heads of the primary operator.</td>
      <td>Must be greater than 0 and consistent with the primary operator. For the Q/KV head count relationship, see <a href="#other-constraints">Other Constraints</a>.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>headDim</td>
      <td>Input</td>
      <td>Feature dimension of each head of Query, Key, and Value of the Primary Operator.</td>
      <td>For the headDim range, see <a href="#product-difference-constraints">Product Difference Constraints</a>, and it must be consistent with the primary operator. A4C4 (quantType=4) supports only logical D=192 or 256.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blockShape</td>
      <td>Input</td>
      <td>Represents the array of sparse block shapes.</td>
      <td>Sparse block shape [blockShapeX, blockShapeY]. Non-union: [1,Y]; union (maskType=3): [X,Y] (X is an even integer from 2 to 16). Must match the primary operator. Non-quantized and regular FP8 (quantType=5, non-union) on <term>Ascend 950PR&950DT products</term> support any integer with 1≤blockShapeY≤128; when A8C8 is paired with the primary operator, blockShapeY supports only 4, 8, 16, 32, 64, or 128; non-quantized on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> supports 1, 2, 4, 8, 16, 32, 64, 128. A4C4 (quantType=4) uses [1,Y], with Y in {4,8,16,32,64,128}.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQ</td>
      <td>Input</td>
      <td>Represents the data layout format of the input query.</td>
      <td>Supports "TND", "BSND", and "BNSD". See <a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#layout-correspondence-description">Layout Correspondence Description</a> and <a href="#product-difference-constraints">Product Difference Constraints</a> for product scope.</td>
      <td>String</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKv</td>
      <td>Input</td>
      <td>Represents the data layout format of the input key and value.</td>
      <td>Supports "TND", "BSND", "BNSD", "PA_BBND", and "PA_BNBD". See <a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#layout-correspondence-description">Layout Correspondence Description</a> and <a href="#product-difference-constraints">Product Difference Constraints</a> for product scope.</td>
      <td>String</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutSparsePattern</td>
      <td>Input</td>
      <td>Represents the data layout format of the input sparseBlockIdx and sparseBlockCount.</td>
      <td>Currently only "4" is supported. For a detailed reference, see the <a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#layout-correspondence-description">Layout Correspondence Description</a>.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maskType</td>
      <td>Input</td>
      <td>Specifies the mask type in the attention computation.</td>
      <td>        Value: 0-5. For details, see <a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#mask-description">Mask Description</a>.<br>
        Supports 0 (non-causal) and 1 (causal); specific modes on <term>Ascend 950PR&950DT products</term> and <term>Atlas A2 products</term> and <term>Atlas A3 products</term> also support 3 (Union). For product scope, see <a href="#product-difference-constraints">Product Difference Constraints</a>.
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
      <td>Quantization type: 0 for non-quantized inputs, 4 for Ascend 950PR&950DT products A4C4 (MXFP4 CX), 5 for Ascend 950PR&950DT products FP8, 6 for Ascend 950PR&950DT products A8C8, 7 for <term>Atlas A2 products</term> and <term>Atlas A3 products</term> INT8, and 8 for Ascend 950PR&950DT products A8C4. Values 1, 2, and 3 are reserved and unsupported. See product-specific constraints.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>softmaxPrecision</td>
      <td>Input</td>
      <td>Precision level used for Softmax computation.</td>
      <td>        Controls the data type used for computation in the online softmax and rescale stages. Value: 0 or 1:
        <ul>
          <li>0: fp32 is used for both online softmax and rescale. Suitable for use cases that require high computation precision.</li>
          <li>1: Mixed precision; online softmax uses fp16/bf16 (the same as attentionOut) and rescale uses fp32. Numeric overflow may occur in the online softmax stage.</li>
        </ul>
        For the applicable scope of each precision mode, see <a href="#product-difference-constraints">Product Difference Constraints</a>.
       INT8 on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> (quantType=7) requires softmaxPrecision=0.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>winLeft</td>
      <td>Input</td>
      <td>Number of tokens that the sliding window needs to include forward in the sliding-window attention use case.</td>
      <td>Used for sliding-window attention; must be -1 when disabled, and must be used together with maskType. See <a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#mask-description">Mask Description</a>. Currently, only -1 can be passed in.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>winRight</td>
      <td>Input</td>
      <td>Number of tokens that the sliding window needs to include backward in the sliding window attention use case.</td>
      <td>Used for sliding window attention; must be -1 when not enabled and used together with maskType. See <a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#mask-description">Mask Description</a>. Currently, only -1 can be passed in.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>residualBlockMode</td>
      <td>Input</td>
      <td>Indicates the state of the trailing incomplete block after the KV sequence is sparsified in units of blockShapeY.</td>
      <td>Supports 0 or 1 (union supports only 0). For 0, whether the trailing incomplete block participates in the computation is determined by the value passed in through sparseBlockIdx. For 1, the trailing incomplete block must participate in the computation but is definitely excluded from sparseBlockIdx.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>isConsistentTopK</td>
      <td>Input</td>
      <td>Whether the maximum number of KV blocks selected by each Q block is the same within the same batch and head when the preceding operator performs sparse block selection.</td>
      <td>Only 0 or 1 is supported. 0 indicates inconsistency, and 1 indicates consistency.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>metadataOptional</td>
      <td>Output</td>
      <td>Core splitting result generated by the AICPU operator.</td>
      <td>Mandatory. The caller must pre-allocate a Device-side INT32 tensor with shape (1024,). Its content is in an opaque format and must not be parsed, modified, or reused across different inputs and attributes.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(1024,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the size of the workspace that needs to be applied for on the Device.</td>
      <td>Currently returns 0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor containing the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="A3,910b" id7 -->
  - The sparse block shape blockShape contains two elements, [blockShapeX, blockShapeY]. For non-union, blockShapeX=1; for union (maskType=3), blockShapeX is an even integer from 2 to 16. <term>Atlas A2 products</term> and <term>Atlas A3 products</term> support blockShapeY of 1, 2, 4, 8, 16, 32, 64, or 128.
  <!-- end id7 -->
  <!-- npu="950" id17 -->
  - <term>Ascend 950PR&950DT products</term> non-quantized and regular FP8: `X=1`, `1≤Y≤128`; for union (maskType=3), `blockShape=[X,Y]` (X is an even integer from 2 to 16, `1≤Y≤128`). For FP8 Union (quantType=5) with paged KV (PA_BBND/PA_BNBD), `Y` must also divide the page size 128 (that is, `Y∈{1,2,4,8,16,32,64,128}`).
  <!-- end id17 -->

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
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>A required tensor is not passed in, or the tensor data type, shape, layout, blockShape, head count relationship, maskType, quantType, softmaxPrecision, window attributes, etc. do not meet the current constraints.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_CREATE_EXECUTOR</td>
      <td>561101</td>
      <td>Failed to create aclOpExecutor inside the API.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>workspaceSize or executor is null, or a null pointer exception occurs when the API internally executes Contiguous or registers AICPU tasks.</td>
    </tr>
  </tbody>
  </table>

## aclnnGenericBlockSparseAttentionMetadata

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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the Device. Currently workspaceSize is 0, so nullptr can be passed in.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device, obtained by the first-phase API aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for task execution.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

### Product Difference Constraints

- A4C4 (quantType=4) on <term>Ascend 950PR&950DT products</term>: D=192/256, blockShape=[1,Y] with Y in {4,8,16,32,64,128}, GQA group size 1~16, maskType=0/1, residualBlockMode=0/1, and softmaxPrecision=0. Must be consistent with the inputs and attributes of the primary operator. For details, see [A4C4 API constraints](#a4c4metadataquanttype4).
<!-- npu="950" id8 -->
- Non-quantized FLOAT16/BFLOAT16 on <term>Ascend 950PR&950DT products</term>: `headDim` supports any value from 1~256; `layoutQ/layoutKv` supports `TND/PA_BBND`, `TND/PA_BNBD`, `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, `BSND/PA_BBND`, `BNSD/PA_BBND`, `BSND/PA_BNBD`, and `BNSD/PA_BNBD`, and does not support other combinations; `maskType` supports 0 (non-causal), 1 (causal), and 3 (union); non-union uses `blockShape=[1,Y]` (`1≤Y≤128`), and union uses `blockShape=[X,Y]`; `residualBlockMode` supports 0 or 1 (union supports only 0).
- Union (`maskType=3`) on <term>Ascend 950PR&950DT products</term> supports only `quantType=0` (FP16/BF16 non-quantized) and `quantType=5` (FP8); `blockShape=[X,Y]` (X is an even integer from 2 to 16, `1≤Y≤128`), `residualBlockMode=0`; FP8 Union also requires `headDim=128`. FP8 Union with paged KV also requires `Y` to divide the page size 128. Must be consistent with the primary operator.
- Regular FP8 (`quantType=5`) on <term>Ascend 950PR&950DT products</term> requires `headDim=128`, `maskType=1`, `residualBlockMode=0`, and `blockShape=[1,Y]` (`1≤Y≤128`).
- For regular FP8 (`quantType=5`, `maskType=1`) on <term>Ascend 950PR&950DT products</term>, high-precision mode (`softmaxPrecision=0`) supports only `headDim=128` and `1≤groupSize≤16`. Q/KV supports `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, and the three Q layouts above each paired with `PA_BBND` or `PA_BNBD`. Low-precision mode (`softmaxPrecision=1`) supports only `TND/PA_BBND`, with LSE disabled.
<!-- end id8 -->
<!-- npu="A3,910b" id9 -->
- Non-quantized FLOAT16/BFLOAT16 on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: `headDim` supports any value from 1~256; `layoutQ/layoutKv` supports `TND/PA_BBND`, `TND/PA_BNBD`, `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, `BSND/PA_BBND`, `BNSD/PA_BBND`, `BSND/PA_BNBD`, and `BNSD/PA_BNBD`; `blockShape=[1,Y]`, with Y supporting 1, 2, 4, 8, 16, 32, 64, 128; `maskType` supports 0 (non-causal), 1 (causal), and 3 (union, see the Union constraints below); `residualBlockMode` supports 0 or 1. For TND KV, `cuSeqLengthsKvOptional` must be passed in; in causal mode, each batch must satisfy that the actual KV length is not less than the actual Q length.
- Union (`maskType=3`) on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> supports `quantType=0` (non-quantized FP16/BF16) and `quantType=7` (INT8 full quantization). Non-quantized Union requires `residualBlockMode=0` and `blockShape=[X,Y]`, where X is an even integer from 2 to 16 and Y is 1, 2, 4, 8, 16, 32, 64, or 128. Supports same-layout dense KV (TND, BSND, BNSD) and paged KV (PA_BBND, PA_BNBD) with 128-token pages. INT8 Union requires `residualBlockMode=0`, `isConsistentTopk=false`, and `blockShape=[X,Y]`, where X is an even integer from 2 to 16 and Y is 4, 8, 16, 32, 64, or 128. The GQA group size must not exceed 16, and its product with X must not exceed 128. Supported `headDim` values are 128, 192, and 256. INT8 Union supports same-layout dense KV (TND, BSND, BNSD) and paged KV (PA_BBND, PA_BNBD) with 128-token pages. Group sparse indices by each batch’s effective Q length and use matching Union parameters for the attention operator.
<!-- end id9 -->
<!-- npu="950,A3,910b" id10 -->
- A8C8 (`quantType=6`) on <term>Ascend 950PR&950DT products</term> supports only `headDim=192/256`, `blockShape=[1,Y]` (Y=4/8/16/32/64/128), and `numQHeads/numKvHeads=1~64`. The Metadata API directly rejects other `headDim` values or sparse block sizes and returns `ACLNN_ERR_PARAM_INVALID`. Q supports `TND/BSND/BNSD`, and KV supports the same non-paged layout or `PA_BBND/PA_BNBD`; the primary operator requires a paged KV page size of 128. `maskType=0/1` and `softmaxPrecision=0` (FP32 score) are supported, and explicitly passing 1 reports an error; `residualBlockMode=0/1`, and the primary operator supports an optional FP32 LSE output. Metadata does not receive Q/K/V or scale, and passing parameter validation does not replace the primary operator's scale, address, and buffer capacity checks.

For A8C8 `residualBlockMode=1`, the explicit count only counts visible complete blocks; Metadata adds an optional virtual tail block based on the actual length without increasing the input index capacity. FD covers the explicit blocks and this tail block, and the workload estimate deducts the invisible tokens of the tail block. The mode and actual length of the primary operator and Metadata must be consistent. count=0 with a tail block is not an empty task.

- For `quantType=6`, Q/K use group-32, V uses per-channel, and P uses per-tensor scaling; the shape and dtype of scale are validated by the primary operator, and metadata does not read scale. When the shape, task count, and workload conditions are satisfied, Metadata can generate a Flash Decoding split schedule; the workload is estimated based on the actual effective sparse block count and `blockShapeY`, with tile workloads counted by KV512 for G≤32 and by KV256 for G 33~64; when the workload is insufficient, the regular schedule is retained.
- Regular FP8 (quantType=5, maskType≠3) on <term>Ascend 950PR&950DT products</term>: `headDim` supports only 128, with `maskType=1`, `residualBlockMode=0`, and `blockShape=[1,Y]` (`1≤Y≤128`). For FP8 Union, see the Union constraint above; Union does not support `quantType=6`.
- Capacity of the last dimension of the sparse index: non-quantized and INT8 full-quantization on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> support 1~INT32_MAX, and non-quantized FLOAT16/BFLOAT16, A8C8, and regular FP8 (including FP8 Union) on <term>Ascend 950PR&950DT products</term> support 1~INT32_MAX; the capacity must be no less than the maximum effective sparse block count.
- For regular FP8 (`quantType=5`, `maskType=1`) on <term>Ascend 950PR&950DT products</term>, high-precision mode (`softmaxPrecision=0`) supports only `headDim=128` and `1≤groupSize≤16`. Q/KV supports `TND/TND`, `BSND/BSND`, `BNSD/BNSD`, and the three Q layouts above each paired with `PA_BBND` or `PA_BNBD`. Low-precision mode (`softmaxPrecision=1`) supports only `TND/PA_BBND`, with LSE disabled.
- INT8 full-quantization on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: `quantType=7`, and the data type of Q/K/V is INT8; `headDim` is 1~256, the Q head count must be an integer multiple of the KV head count, and the group size is 1~16; Q supports TND, BSND, and BNSD, and KV uses the same non-PA layout as Q or PA_BBND/PA_BNBD; the PA `blockSize=128`; `blockShape=[1,Y]`, with Y being 1, 2, 4, 8, 16, 32, 64, 128; `maskType=0/1`, `residualBlockMode=0/1`, and `softmaxPrecision=0`. mode=1 implicitly appends the incomplete block at the end of the visible range, which does not occupy topK or `sparseBlockCount`.
<!-- end id10 -->
<!-- npu="950,A3,910b" id12 -->
- `quantType`: <term>Ascend 950PR&950DT products</term> support 0 (non-quantized), 4 (A4C4), 5 (FP8 quantization), 6 (A8C8), or 8 (A8C4); <term>Atlas A2 products</term> and <term>Atlas A3 products</term> support 0 (non-quantized) or 7 (INT8 full-quantization).
<!-- end id12 -->
<!-- npu="950,A3,910b" id13 -->
- `softmaxPrecision`: in non-Union scenarios (maskType=0/1) on <term>Ascend 950PR&950DT products</term>, non-quantized FLOAT16/BFLOAT16 supports 0 or 1, the quantType=5 FP8 quantization scenario supports 0 or 1, and `A8C8` supports only 0 (FP32 S/Softmax), with explicitly passing 1 reporting an error; in Union scenarios (maskType=3), both non-quantized and FP8 quantization support only 0; in non-Union scenarios on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, FLOAT16 supports 0 or 1, BFLOAT16 supports only 0, and Union scenarios (maskType=3) support only 0.
<!-- end id13 -->

### Baseline Description

<table style="undefined;table-layout: fixed; width: 1155px">
<colgroup>
  <col style="width: 260px">
  <col style="width: 895px">
</colgroup>
<thead>
  <tr>
    <th>Name</th>
    <th>Meaning</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>B</td>
    <td>Batch Size, the batch size of input samples.</td>
  </tr>
  <tr>
    <td>numQHeads</td>
    <td>Head Num of the query of the primary operator.</td>
  </tr>
  <tr>
    <td>numKvHeads</td>
    <td>Head Num of the key/value of the primary operator.</td>
  </tr>
  <tr>
    <td>headDim</td>
    <td>Head Dim of query, key, and value of the primary operator.</td>
  </tr>
  <tr>
    <td>qStorageLen_i</td>
    <td>Query storage length of the i-th batch, obtained by differencing adjacent elements of cuSeqLengthsQOptional.</td>
  </tr>
  <tr>
    <td>totalQBlocks</td>
    <td>Non-Union TND paths use the Q storage lengths, $\sum_i \mathrm{ceilDiv}(qStorageLen_i, blockShapeX)$. Union (`maskType=3`) actual group count is $G=\sum_i \mathrm{ceilDiv}(qEffectiveLen_i, 8)$; dim1 of `sparseBlockIdx`/`sparseBlockCount` is capacity and must satisfy $G\le\mathrm{dim1}$; valid groups must be densely packed from the front in batch order.</td>
  </tr>
  <tr>
    <td>maxSparseBlockCount</td>
    <td>Last dimension of sparseBlockIdx. It must be no less than the maximum of all elements in sparseBlockCount.</td>
  </tr>
</tbody>
</table>

### Other Constraints

- This API must be used together with `aclnnGenericBlockSparseAttention`. Shared tensors and attributes must be exactly the same as those of the subsequently called primary operator, and `metadataOptional` must be regenerated before each call to the primary operator. For the complete constraints of the primary operator, see [aclnnGenericBlockSparseAttention](../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#constraints).
<!-- npu="950,A3,910b" id14 -->
- For layout combinations and their applicable scope, see [Product Difference Constraints](#product-difference-constraints). `layoutSparsePattern=4`, `winLeft=winRight=-1`; non-union uses `blockShapeX=1`, union uses an even `blockShapeX` from 2 to 16; for the headDim range, see [Product Difference Constraints](#product-difference-constraints). maskType supports 0/1; specific modes on <term>Ascend 950PR&950DT products</term> and <term>Atlas A2 products</term> and <term>Atlas A3 products</term> also support 3 (Union); `A8C8` on <term>Ascend 950PR&950DT products</term> also supports 0 or 1; the FP8 regular path with quantType=5 supports only 1.
- The shape of `sparseBlockIdx` is `[numKvHeads, totalQBlocks, maxSparseBlockCount]`, and the shape of `sparseBlockCount` is `[numKvHeads, totalQBlocks]`. `maxSparseBlockCount` must be greater than 0 and no less than the maximum of all elements in `sparseBlockCount`. Capacity upper limit: non-quantized and INT8 full-quantization on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> is INT32_MAX, and non-quantized FLOAT16/BFLOAT16, A8C8, and regular FP8 (including FP8 Union) on <term>Ascend 950PR&950DT products</term> is INT32_MAX.
<!-- end id14 -->

- Each group of valid sparse indices must be non-negative, strictly ascending, and non-repeating, and located in the first `sparseBlockCount` positions; any ascending order is acceptable, and equal step or physically contiguous pages are not required.
<!-- npu="A3,910b" id16 -->
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, when maskType=1, the KV visible length of the q-th effective Q token is `kvLen-qLen+q+1`, where q starts from 0; when maskType=0, the visible length is `kvLen`. When residualBlockMode=1, the explicit list contains only the complete KV blocks within the visible range, and the trailing incomplete block is implicitly added by the primary operator and is not counted in the sparseBlockCount or maxSparseBlockCount capacity. The maskType, residualBlockMode, sequence length, and effective count of Metadata and the primary operator must be consistent.
<!-- end id16 -->
- For TND, `cuSeqLengthsQOptional` must be passed in; `sequsedQOptional` can be nullptr. When sequsedQOptional is passed in, each element must be within the range `[0, corresponding batch storage length]`. Non-Union (`maskType=0/1`) sparse slots are based on the Q storage length. Q padding still occupies sparse slots.
- Union (`maskType=3`) concatenates groups in batch order. For TND, use `sequsedQOptional` as the effective Q length when provided, or the difference between adjacent elements of `cuSeqLengthsQOptional` otherwise. `cuSeqLengthsQOptional` still determines where each batch starts in Q storage. A batch with zero effective Q length contributes no groups. A group with effective Q tokens and no selected KV blocks retains its slot with `sparseBlockCount=0`. The total group count `G` must be greater than zero, so at least one batch must have effective Q tokens. Sparse dim1 may be a capacity with `dim1 >= G`; only the first `G` groups are scheduled. `exactMask` dim1 must match the sparse capacity dim1.
- When layoutKv is PA_BBND/PA_BNBD, `sequsedKvOptional` must be passed in and `cuSeqLengthsKvOptional` must not be passed in. When layoutKv is TND, `sequsedKvOptional` can be used together with `cuSeqLengthsKvOptional`, and the dual-length semantics are the same as those on the Q side.
- `numQHeads >= numKvHeads` and `numQHeads % numKvHeads == 0` must be satisfied, and `groupSize = numQHeads / numKvHeads` must not exceed 128.
- The output `metadataOptional` is fixed to INT32 with a shape of `(1024,)`, and must not be parsed, modified, or reused across different inputs and attributes.

## Example

The following sample code is for reference only. For details, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```c++
#include "acl/acl.h"
#include "aclnnop/aclnn_generic_block_sparse_attention_metadata.h"

aclnnStatus RunMetadata(const aclTensor *sparseBlockIdx, const aclTensor *sparseBlockCount,
                        const aclTensor *cuSeqLengthsQOptional, const aclTensor *sequsedKvOptional,
                        aclTensor *metadataOptional, aclrtStream stream)
{
    const int64_t blockShapeData[] = {1, 128};
    aclIntArray *blockShape = aclCreateIntArray(blockShapeData, 2);
    if (blockShape == nullptr) {
        return ACL_ERROR_BAD_ALLOC;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    aclnnStatus ret = aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize(
        sparseBlockIdx, sparseBlockCount, cuSeqLengthsQOptional, nullptr, nullptr, sequsedKvOptional, 16, 2048,
        32, 8, 128, blockShape, "TND", "PA_BBND", 4, 1, 0, 0, -1, -1, 0, 0, metadataOptional, &workspaceSize,
        &executor);
    aclDestroyIntArray(blockShape);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            return ret;
        }
    }
    ret = aclnnGenericBlockSparseAttentionMetadata(workspace, workspaceSize, executor, stream);
    if (ret == ACL_SUCCESS) {
        ret = aclrtSynchronizeStream(stream);
    }
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    return ret;
}
```

### A8C4 metadata (quantType=8)

On Ascend 950PR and 950DT, use headDim=128, blockShape=[1,128], a GQA group size of 1 to 32, softmaxPrecision=0, and residualBlockMode=0. Both maskType=0 (non-causal) and maskType=1 (causal) are supported. Use the same quantType, mask, layouts, sparse inputs, and sequence lengths in Metadata and Attention. See the [Attention API](../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md) for the nine layout pairs.

A8C4 limits `maxQSeqLen` to 16. For TND, the actual Q sequence length is also limited to 16 per batch item. `numQHeads` must not exceed INT32_MAX. For PA_BBND, BSND, and TND KV layouts, `numKvHeads` must be at most five. This five-head limit does not apply to BNSD or PA_BNBD.

The sparse-index capacity limit is INT32_MAX. Existing index, count, and scheduling overflow constraints apply.

### A8C8 metadata (quantType=6)

On <term>Ascend 950PR&950DT products</term>, A8C8 supports `headDim=192/256`, `blockShape=[1,Y]` with Y in {4,8,16,32,64,128}, and a GQA group size of 1 to 64. Q supports `TND`, `BSND`, and `BNSD`; KV uses the same nonpaged layout or `PA_BBND`/`PA_BNBD` with 128-token pages. `maskType=0/1` and `residualBlockMode=0/1` are supported. Metadata rejects other head dimensions or sparse block sizes with `ACLNN_ERR_PARAM_INVALID`.

A8C8 requires `softmaxPrecision=0` (FP32 scores and Softmax); value 1 is rejected. The Attention operator optionally returns FP32 LSE with `returnSoftmaxlse=1`. Metadata has no LSE switch; use matching precision, layouts, sparse inputs, and sequence lengths in both APIs. Metadata does not read Q/K/V or their scales; its validation does not replace the Attention operator's scale, address, and buffer-capacity checks. See the [A8C8 quantization contract](../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#a8c8quanttype6) for scale shapes and types.

With `residualBlockMode=1`, the explicit count includes only visible complete blocks. Metadata adds an implicit partial tail when needed without increasing the sparse-index capacity. FD scheduling covers the explicit blocks and this tail, and estimates work from the actual effective count and blockShapeY. GQA group sizes of 1 to 32 use KV512; sizes of 33 to 64 use KV256. If the work is too small for FD, ordinary scheduling is retained.

<a name="a4c4metadataquanttype4"></a>

### A4C4 Metadata (quantType=4)

On <term>Ascend 950PR&950DT products</term>, A4C4 requires `headDim=192/256`, `blockShape=[1,Y]` with Y in {4,8,16,32,64,128},
`numQHeads/numKvHeads` in [1,16], and `softmaxPrecision=0`. Both `maskType=0/1` and `residualBlockMode=0/1` are supported.
See the [Attention A4C4 API](../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention_en.md#a4c4quanttype4) for the nine layout pairs and scales.

Pass logical D as `headDim`, not the packed dimension D/2. Metadata does not accept Q/K/V or scales; Attention validates their data types, shapes and storage.
Use matching library versions and identical quantization modes, masks, layouts, sparse inputs, residual modes and sequence lengths in Metadata and Attention.

Metadata selects regular or Flash Decoding scheduling from actual query/KV-head task counts and effective sparse-block workload, using each query's own count.
FD preserves the grouping boundaries required by P quantization, and Attention merges FP32 partial results.
The core count is queried from the runtime platform rather than fixed; no extra interface argument is required.
