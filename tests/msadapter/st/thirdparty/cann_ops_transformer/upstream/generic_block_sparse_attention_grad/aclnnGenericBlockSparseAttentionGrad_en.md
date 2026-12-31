# aclnnGenericBlockSparseAttentionGrad

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T10:08:35.517Z -->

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

- Description: aclnnGenericBlockSparseAttentionGrad is the backward computation operator for generic block sparse attention. Based on the indexes defined by `sparseBlockIdx`/`sparseBlockCount` (the sparse block index table), it computes and propagates gradients using the sparse block pattern and supports dynamic, variable-length block sparse patterns. For layoutSparsePattern=0, an incomplete visible KV tail block is also included automatically. For layoutSparsePattern=1, call `aclnnGenericBlockSparseAttentionGradMetadata` first to generate `metadataOptional`. For layoutSparsePattern=0, pass nullptr for `metadataOptional`.
- Formula:

$$
P = SimpleSoftmax(Mask(Q @ selectedK^{T} \cdot scale), lse)
$$

$$
dP = dO @ selectedV^{T}
$$

$$
dS = P \odot (dP - SoftmaxGrad(dO, O))
$$

$$
dQ = dS @ selectedK \cdot scale
$$

$$
dK = dS^{T} @ Q \cdot scale
$$

$$
dV = P^{T} @ dO
$$

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnGenericBlockSparseAttentionGradGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process. Then call the "aclnnGenericBlockSparseAttentionGrad" API to perform the computation.

```c++
aclnnStatus aclnnGenericBlockSparseAttentionGradGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key,
    const aclTensor *value,
    const aclTensor *dout,
    const aclTensor *out,
    const aclTensor *lse,
    const aclTensor *sparseBlockIdx,
    const aclTensor *sparseBlockCount,
    const aclTensor *metadataOptional,
    const aclTensor *attenMaskOptional,
    const aclTensor *cuSeqLengthsQOptional,
    const aclTensor *cuSeqLengthsKvOptional,
    const aclTensor *sequsedQOptional,
    const aclTensor *sequsedKvOptional,
    const aclIntArray *blockShape,
    char *layoutQ,
    char *layoutKv,
    int64_t layoutSparsePattern,
    double scaleValue,
    int64_t maskType,
    int64_t softmaxPrecision,
    int64_t winLeft,
    int64_t winRight,
    int64_t residualBlockMode,
    bool isConsistentTopk,
    aclTensor *dQuery,
    aclTensor *dKey,
    aclTensor *dValue,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```c++
aclnnStatus aclnnGenericBlockSparseAttentionGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream)
```

## aclnnGenericBlockSparseAttentionGradGetWorkspaceSize

- **Parameters**

  <table style="undefined; table-layout: fixed; width: 1567px">
          <colgroup>
              <col style="width: 220px">
              <col style="width: 120px">
              <col style="width: 300px">
              <col style="width: 400px">
              <col style="width: 212px">
              <col style="width: 100px">
              <col style="width: 190px">
              <col style="width: 145px">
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
                  <td>Input Q of the attention structure.</td>
                  <td>                      <ul>
                          <li>The data type must be consistent with key, value, dout, out, dQuery, dKey, and dValue.</li>
                          <li>Empty tensors are not supported.</li>
                      </ul>
                  </td>
                  <td>FLOAT16, BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S1,N1,D), (T1,N1,D), (B,N1,S1,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>key</td>
                  <td>Input</td>
                  <td>Input K of the attention structure.</td>
                  <td>                      <ul>
                          <li>Data type is consistent with query.</li>
                          <li>Empty tensors are not supported.</li>
                      </ul>
                  </td>
                  <td>FLOAT16, BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S2,N2,D), (T2,N2,D), (B,N2,S2,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>value</td>
                  <td>Input</td>
                  <td>Input V of the attention structure.</td>
                  <td>                      <ul>
                          <li>Shape is the same as key.</li>
                          <li>Empty tensors are not supported.</li>
                      </ul>
                  </td>
                  <td>FLOAT16, BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S2,N2,D), (T2,N2,D), (B,N2,S2,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>dout</td>
                  <td>Input</td>
                  <td>Gradient of the attention output matrix.</td>
                  <td>                      <ul>
                          <li>B, S1, N1, and D match query; see the constraints for the selected layoutSparsePattern for the supported D range.</li>
                          <li>Empty Tensor Not Supported.</li>
                      </ul>
                  </td>
                  <td>FLOAT16, BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S1,N1,D), (T1,N1,D), (B,N1,S1,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>out</td>
                  <td>Input</td>
                  <td>Attention output matrix.</td>
                  <td>                      <ul>
                          <li>Shape is consistent with dout.</li>
                          <li>Empty Tensor Not Supported.</li>
                      </ul>
                  </td>
                  <td>FLOAT16, BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S1,N1,D), (T1,N1,D), (B,N1,S1,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>lse</td>
                  <td>Input</td>
                  <td>lse output of forward attention computation, with layout consistent with the forward output.</td>
                  <td>                      <ul>
                          <li>The data type is FLOAT32.</li>
                          <li>Empty tensors are not supported.</li>
                      </ul>
                  </td>
                  <td>FLOAT32</td>
                  <td>ND</td>
                  <td>TND: (T1,N1,1); BNSD: (B,N1,S1,1); BSND: (B,S1,N1,1) or (B,N1,S1,1). See Constraints for details.</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>sparseBlockIdx</td>
                  <td>Input</td>
                  <td>Array of sparse block indices. The selected Q or KV blocks depend on layoutSparsePattern.</td>
                  <td>                      <ul>
                          <li>The storage order depends on layoutSparsePattern.</li>
                          <li>The fourth dimension must be at least the maximum value in sparseBlockCount.</li>
                          <li>Empty tensors are not supported.</li>
                      </ul>
                  </td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>layoutSparsePattern=0: (B,N2,maxQBlockCount,maxKvBlockCount). layoutSparsePattern=1: (B,N2,maxKvBlockCount,maxQBlockCount).</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>sparseBlockCount</td>
                  <td>Input</td>
                  <td>Specifies the number of blocks selected for each Q or KV block, depending on layoutSparsePattern.</td>
                  <td>Empty tensors are not supported.</td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>layoutSparsePattern=0: (B,N2,maxQBlockCount). layoutSparsePattern=1: (B,N2,maxKvBlockCount).</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>metadataOptional</td>
                  <td>Optional Input</td>
                  <td>Kernel splitting information generated by aclnnGenericBlockSparseAttentionGradMetadata.</td>
                  <td>
                      <ul>
                          <li>Required when layoutSparsePattern=1; must be nullptr when layoutSparsePattern=0. See <a href="#Constraints">Constraints</a>.</li>
                          <li>When layoutSparsePattern=1, supported metaSize lengths differ by product; see the notes below the table.</li>
                      </ul>
                  </td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>(x,)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>attenMaskOptional</td>
                  <td>Optional Input</td>
                  <td>atten_mask in the formula. Takes effect when overlaid with the sparse pattern.</td>
                  <td>Currently not supported. Pass nullptr.</td>
                  <td>BOOL</td>
                  <td>ND</td>
                  <td>-</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>cuSeqLengthsQOptional</td>
                  <td>Optional Input</td>
                  <td>Prefix sum of query sequence lengths corresponding to each batch.</td>
                  <td>Must be configured when layoutQ is "TND"; pass nullptr when layoutQ is "BNSD" or "BSND".</td>
                  <td>INT64</td>
                  <td>ND</td>
                  <td>(B+1,)</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>cuSeqLengthsKvOptional</td>
                  <td>Optional Input</td>
                  <td>Prefix sum of key/value sequence lengths corresponding to each batch.</td>
                  <td>Must be configured when layoutKv is "TND"; pass nullptr when layoutKv is "BNSD" or "BSND".</td>
                  <td>INT64</td>
                  <td>ND</td>
                  <td>(B+1,)</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>sequsedQOptional</td>
                  <td>Optional Input</td>
                  <td>Actual sequence length of the query in each batch. Takes effect only when layoutQ is "TND"; pass nullptr when layoutQ is "BNSD" or "BSND", and the actual length is obtained from the S dimension of query.</td>
                  <td>The length is B.</td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>(B,)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>sequsedKvOptional</td>
                  <td>Optional Input</td>
                  <td>Actual sequence length of kv in each batch. Takes effect when layoutKv is "TND"; pass nullptr when layoutKv is "BNSD" or "BSND", and the actual length is taken from the S dimension of key/value.</td>
                  <td>Length: B.</td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>(B,)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>blockShape</td>
                  <td>Input</td>
                  <td>Sparse block shape array.</td>
                  <td>                      <ul>
                          <li>Contains two elements [blockShapeX, blockShapeY].</li>
                          <li>blockShapeX currently only supports 1.</li>
                          <li>blockShapeY depends on layoutSparsePattern. See Constraints.</li>
                      </ul>
                  </td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>layoutQ</td>
                  <td>Input</td>
                  <td>Data layout format of the input query.</td>
                  <td>Currently Supports "TND", "BNSD", "BSND".</td>
                  <td>STRING</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>layoutKv</td>
                  <td>Input</td>
                  <td>Data layout format of the input key and value.</td>
                  <td>Currently Supports "TND", "BNSD", "BSND". Must be consistent with layoutQ.</td>
                  <td>STRING</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>layoutSparsePattern</td>
                  <td>Input</td>
                  <td>Sparse index layout.</td>
                  <td>0 selects KV blocks per query token; 1 selects query tokens per KV block.</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>scaleValue</td>
                  <td>Input</td>
                  <td>scale in the formula, representing the scaling factor.</td>
                  <td>Must be a finite value (not NaN/Inf). Suggested value: reciprocal of the square root of d in the formula.</td>
                  <td>FLOAT</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>maskType</td>
                  <td>Input</td>
                  <td>Mask type in the attention computation.</td>
                  <td>For supported mask modes, see <a href="#constraints">Constraints</a>. Currently only supports 1.</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>softmaxPrecision</td>
                  <td>Input</td>
                  <td>Precision level for the Softmax computation.</td>
                  <td>                      <ul>
                          <li>Currently Only Supports 0.</li>
                          <li>0: Both online softmax and rescale use fp32.</li>
                      </ul>
                  </td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>winLeft</td>
                  <td>Input</td>
                  <td>Number of tokens the sliding window needs to include backward in the sliding window attention use case.</td>
                  <td>Must be -1 when disabled, used together with maskType and mask.</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>winRight</td>
                  <td>Input</td>
                  <td>Number of tokens that the sliding window needs to contain backward in sliding window attention use cases.</td>
                  <td>Must be -1 when disabled, used together with maskType and mask.</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>residualBlockMode</td>
                  <td>Input</td>
                  <td>Residual block processing mode.</td>
                  <td>Use 0 for layoutSparsePattern=1 and 1 for layoutSparsePattern=0.</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>isConsistentTopk</td>
                  <td>Input</td>
                  <td>Whether query blocks in the same batch and head select a consistent maximum number of KV blocks.</td>
                  <td>Both false and true use the actual sparse indices and counts. Use the same value in the metadata and gradient calls where both are required.</td>
                  <td>BOOL</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>dQuery</td>
                  <td>Output</td>
                  <td>Gradient of query.</td>
                  <td>Data type and shape are consistent with query.</td>
                  <td>FLOAT16, BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S1,N1,D), (T1,N1,D), (B,N1,S1,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>dKey</td>
                  <td>Output</td>
                  <td>Gradient of key.</td>
                  <td>Data type and shape are consistent with key.</td>
                  <td>FLOAT16, BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S2,N2,D), (T2,N2,D), (B,N2,S2,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>dValue</td>
                  <td>Output</td>
                  <td>Gradient of value.</td>
                  <td>Data type and shape are consistent with those of value.</td>
                  <td>FLOAT16, BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S2,N2,D), (T2,N2,D), (B,N2,S2,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>workspaceSize</td>
                  <td>Output</td>
                  <td>Returns the size of the workspace that the user needs to allocate on the Device.</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>executor</td>
                  <td>Output</td>
                  <td>Op executor, containing the operator computation flow.</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
          </tbody>
      </table>

  <!-- npu="A3,910b" id10 -->
  - <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: `metadataOptional` must contain at least 198 INT32 elements.
  <!-- end id10 -->

  <!-- npu="950" id9 -->
  - <term>Ascend 950PR&950DT products</term>: `metadataOptional` must contain at least `80 + B * N1 * J * 4` INT32 elements.
  <!-- end id9 -->

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <div style="overflow-x: auto;">
    <table style="table-layout: fixed; width: 1100px">
      <colgroup>
        <col style="width: 250px">
        <col style="width: 130px">
        <col style="width: 720px">
      </colgroup>
      <thead>
        <tr>
          <th>Return Value</th>
          <th>Error Code</th>
          <th>Description</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>ACLNN_ERR_PARAM_NULLPTR</td>
          <td>161001</td>
          <td>A required input or output gradient tensor is null, or metadataOptional is missing when layoutSparsePattern is 1.</td>
        </tr>
        <tr>
          <td class="merged-cell" rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
          <td class="merged-cell" rowspan="2">161002</td>
          <td>The data type, data format, or value of inputs, outputs, or attributes is out of the supported range; layoutQ is inconsistent with layoutKv.</td>
        </tr>
        <tr>
          <td>layoutSparsePattern, residualBlockMode, isConsistentTopk, window bounds, or blockShape do not meet the constraints; cuSeqLengthsQ/KvOptional is not provided when layout is "TND"; scaleValue is not finite in float32.</td>
        </tr>
        <tr>
          <td>ACLNN_ERR_RUNTIME_ERROR</td>
          <td>361001</td>
          <td>An exception occurs when the API calls the npu runtime API for memory.</td>
        </tr>
        <tr>
          <td>ACLNN_ERR_INNER_NULLPTR</td>
          <td>561103</td>
          <td>workspaceSize or executor is null, or an internal operation returns a null pointer during gradient computation or output copying.</td>
        </tr>
      </tbody>
    </table>
  </div>

## aclnnGenericBlockSparseAttentionGrad

- **Parameters**

  <table><thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address requested on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device side, obtained by calling the first-phase API aclnnGenericBlockSparseAttentionGradGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>op executor that contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream for executing tasks.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- `aclnnGenericBlockSparseAttentionGrad` is non-deterministic by default. To enable deterministic computation, call `aclrtSetSysParamOpt(ACL_OPT_DETERMINISTIC, 1)` before `aclnnGenericBlockSparseAttentionGradGetWorkspaceSize`. After switching modes, call the workspace query again to obtain the required size and a new executor.
- For MSA (kv2q), set `layoutSparsePattern=1`, `residualBlockMode=0`, and `maskType=1`. Generate `metadataOptional` with `aclnnGenericBlockSparseAttentionGradMetadata` before calling the gradient operator.
- For QSA (q2kv), set `layoutSparsePattern=0` and `residualBlockMode=1`. Set `maskType` to 0 or 1. Pass `nullptr` for both `metadataOptional` and `attenMaskOptional`.

<!-- npu="950" id11 -->
- <term>Ascend 950PR&950DT products</term>: Deterministic computation requires unique Q indices within each KV block when `layoutSparsePattern=1`.
<!-- end id11 -->

<!-- npu="A3,910b" id12 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: In deterministic MSA (kv2q), each occurrence of a repeated Q index contributes to the gradient.
  - MSA (kv2q) in deterministic mode reserves an additional `4 * (C - 1) * Sq * (Nq / Nkv) * D` bytes for FP32 dQ partials compared with ordinary mode. Here C is the number of AI Cores used, Sq is the physical Q length (the Q capacity of the sparse index tensor for `TND`), Nq and Nkv are the head counts, and D is the head dimension. Allocate the size returned by `GetWorkspaceSize`.
  - For QSA (q2kv), ordinary mode reserves one FP32 accumulation buffer each for dK and dV. Deterministic mode groups cores by KV head and reserves `W` sets of partial sums per gradient. This adds `2 * (A(W * S) - A(S))` bytes, where `A(x)` rounds up to a multiple of 256 bytes and `S = 4 * Tkv * Nkv * (16 * ceil(D / 16))` is the size of one buffer.
    - Let `L = ceil(C / Nkv)` and `W = ceil(Tq / ceil(Tq / L))`. `Tq` and `Tkv` are the physical token counts of Q and KV across the batch (the first dimension for `TND`, or the batch size times the corresponding sequence length for `BNSD` and `BSND`). These buffers require no extra space when `W = 1`. Allocate the size returned by `GetWorkspaceSize`.
<!-- end id12 -->

- For layoutSparsePattern=1, call [aclnnGenericBlockSparseAttentionGradMetadata](../../generic_block_sparse_attention_grad_metadata/docs/aclnnGenericBlockSparseAttentionGradMetadata_en.md) to generate `metadataOptional` before calling this API.
- The data types of query, key, value, dout, out, dQuery, dKey, and dValue should be kept consistent; FLOAT16 and BFLOAT16 are supported.
- The data type of lse should be FLOAT32.
- The data types of sparseBlockIdx, sparseBlockCount, sequsedQOptional, and sequsedKvOptional should be INT32.
- The data types of cuSeqLengthsQOptional and cuSeqLengthsKvOptional should be INT64; the data type of metadataOptional should be INT32.
- layoutQ and layoutKv currently support TND, BNSD, and BSND, and must be kept consistent.
- cuSeqLengthsQOptional is required when layoutQ is TND; cuSeqLengthsKvOptional is required when layoutKv is TND.
- sequsedQOptional/sequsedKvOptional takes effect only when TND is used; for BNSD/BSND, nullptr must be passed, and the actual sequence length is obtained from the S dimension of Q/K.
- For layoutSparsePattern=1, headDim is 128 and N1 and N2 are in [1, 128], with N1 ≥ N2 and N1 divisible by N2. For layoutSparsePattern=0, headDim is in [1, 256] and N1 is divisible by N2 with N1/N2 ≤ 256.
- blockShape: blockShapeX supports only 1; For layoutSparsePattern=1, blockShapeY must be at least 128 and a multiple of 64. For layoutSparsePattern=0, use a positive blockShapeY of at most 128 if N1/N2 ≤ 128, or at most 64 otherwise; softmaxPrecision currently only supports 0.
- winLeft and winRight must be -1 when disabled; attenMaskOptional should currently be set to nullptr.
- For `layoutSparsePattern=1`, the Softmax LSE shape is `(T1,N1,1)` for `TND` and `(B,N1,S1,1)` for `BNSD`.

<!-- npu="950" id13 -->
- <term>Ascend 950PR&950DT products</term>: The Softmax LSE shape for `BSND` with `layoutSparsePattern=1` is `(B,N1,S1,1)`.
<!-- end id13 -->

<!-- npu="A3,910b" id14 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: The Softmax LSE shape for `BSND` with `layoutSparsePattern=1` is `(B,S1,N1,1)`.
<!-- end id14 -->

- For layoutSparsePattern=0 (QSAG), LSE follows the forward output: `(T1,N1)` or `(T1,N1,1)` for TND, and `(B,N1,S1)` or `(B,N1,S1,1)` for both BNSD and BSND.
- scaleValue must be finite in float32 (not NaN/Inf, and still finite after cast to float); this applies to both layoutSparsePattern=0 and layoutSparsePattern=1.
- For layoutSparsePattern=1, set residualBlockMode=0 and maskType=1. Use the same sparse-pattern parameters for the metadata and gradient calls. The fourth dimension of `sparseBlockIdx` must be at least the largest value in `sparseBlockCount`.
- For `layoutSparsePattern=1`, the fourth dimension of `sparseBlockIdx` (`maxQBlockCount`) must equal `S1` for `BNSD` and `BSND`. Only `TND` allows a larger capacity. For `BNSD` and `BSND`, `maxKvBlockCount` equals `ceilDiv(S2, blockShapeY)`. For `TND`, allocate enough KV blocks for the longest effective KV sequence in the batch, using `sequsedKvOptional` when provided.

<!-- npu="950" id15 -->
- <term>Ascend 950PR&950DT products</term>: When `layoutSparsePattern=1` and the layout is `TND`, `maxKvBlockCount` must not exceed `ceilDiv(T2, blockShapeY)`, where `T2` is the total KV token count.
<!-- end id15 -->

- For layoutSparsePattern=0, set residualBlockMode=1 and maskType to 0 (NONE) or 1 (CAUSAL). isConsistentTopk accepts false and true. Pass nullptr for `metadataOptional` and `attenMaskOptional`.
  - `maxQBlockCount` is the Q-index capacity. For BNSD/BSND, it equals S1. For TND, it must be at least ceil(T1/B) and no smaller than the actual Q length of each batch. `maxKvBlockCount` is the capacity for complete KV blocks selected by each Q token and must be in [1, INT32_MAX].
  - `sparseBlockCount` counts only selected complete visible KV blocks and must not exceed `maxKvBlockCount`. For each Q token, let `limit` be the visible KV length: it is the actual KV length for NONE, or max(0, min(klen, klen - qlen + q_index + 1)) for CAUSAL, where `q_index` is zero-based. Valid block indices are in [0, floor(limit / blockShapeY)). Do not include an incomplete tail block in the indices; the operator adds it automatically.
  - Actual values in cuSeqLengths, seqused, sparse indices, and counts are not checked during tiling; the caller must ensure that they satisfy these constraints.

### Layout Correspondence

The shapes of sparseBlockIdx and sparseBlockCount are determined by layoutSparsePattern, which currently supports only 0 and 1. When layoutQ is TND, BNSD, or BSND, the sparse index always retains the batch dimension.

| layoutSparsePattern | sparseBlockIdx | sparseBlockCount | Description |
| :--- | :--- | :--- | :--- |
| 0 | [batch, numKeyValueHeads, maxQBlockCount, maxKvBlockCount] | [batch, numKeyValueHeads, maxQBlockCount] | qHeads in the same group share the sparsePattern; indicates which KV blocks each Q block selects |
| 1 | [batch, numKeyValueHeads, maxKvBlockCount, maxQBlockCount] | [batch, numKeyValueHeads, maxKvBlockCount] | qHeads in the same group share the sparsePattern; indicates which Q blocks each KV block selects |
| 2 | [batch, headNum, maxQBlockCount, maxKvBlockCount] | [batch, headNum, maxQBlockCount] | qHeads in the same group have an independent sparsePattern; indicates which KV blocks each Q block selects |
| 3 | [batch, headNum, maxKvBlockCount, maxQBlockCount] | [batch, headNum, maxKvBlockCount] | qHeads in the same group have an independent sparsePattern; indicates which Q blocks each KV block selects |
| 4 | [numKeyValueHeads, totalQBlocks, maxKvBlockCount] | [numKeyValueHeads, totalQBlocks] | qHeads in the same group share the sparsePattern; indicates which KV blocks each Q block selects |
| 5 | [numKeyValueHeads, totalKBlocks, maxQBlockCount] | [numKeyValueHeads, totalKBlocks] | qHeads in the same group share the sparsePattern; indicates which Q blocks each KV block selects |
| 6 | [headNum, totalQBlocks, maxKvBlockCount] | [headNum, totalQBlocks] | qHeads in the same group have an independent sparsePattern; indicates which KV blocks each Q block selects |
| 7 | [headNum, totalKBlocks, maxQBlockCount] | [headNum, totalKBlocks] | qHeads in the same group have an independent sparsePattern; indicates which Q blocks each KV block selects |

Here, batch, headNum, and numKeyValueHeads correspond to B, N1, and N2, respectively; totalQBlocks and totalKBlocks are the total numbers of Q blocks and KV blocks obtained after each batch is divided by its storage length. When `layoutSparsePattern=1`, maxQBlockCount and maxKvBlockCount represent the capacities of the Q-block and KV-block dimensions, respectively. When blockShapeX=1, maxQBlockCount corresponds to maxS1 (equal to S1 for BNSD/BSND, and no less than the maximum value in sparseBlockCount for TND), and maxKvBlockCount is ceilDiv(maxS2, blockShapeY) (ceilDiv(S2, blockShapeY) for BNSD/BSND).

## Example

The following example uses layoutSparsePattern=1 and calls both the metadata and gradient interfaces. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

The example runs in non-deterministic mode by default. Pass `--deterministic` to enable deterministic computation.

```cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_generic_block_sparse_attention_grad.h"
#include "aclnnop/aclnn_generic_block_sparse_attention_grad_metadata.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, bool deterministic, aclrtContext *context, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    if (deterministic) {
        ret = aclrtSetSysParamOpt(ACL_OPT_DETERMINISTIC, 1);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetSysParamOpt failed. ERROR: %d\n", ret); return ret);
    }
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
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main(int argc, char* argv[])
{
    const bool deterministic = argc == 2 && std::strcmp(argv[1], "--deterministic") == 0;
    if (argc != 1 && !deterministic) {
        LOG_PRINT("Usage: %s [--deterministic]\n", argv[0]);
        return 1;
    }

    int32_t deviceId = 0;
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, deterministic, &context, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // BNSD smoke case
    const int64_t B = 1;
    const int64_t N1 = 1;
    const int64_t N2 = 1;
    const int64_t S1 = 128;
    const int64_t S2 = 128;
    const int64_t D = 128;
    const int64_t blockX = 1;
    const int64_t blockY = 128;
    const int64_t J = (S2 + blockY - 1) / blockY;
    const int64_t maskType = 1;
    const double scaleValue = 1.0 / std::sqrt(static_cast<double>(D));
    // Reserve enough INT32 elements for both metadata layouts.
    const int64_t metaSize = std::max<int64_t>(198, 80 + B * N1 * J * 4);

    std::vector<int64_t> qShape = {B, N1, S1, D};
    std::vector<int64_t> kvShape = {B, N2, S2, D};
    std::vector<int64_t> lseShape = {B, N1, S1};
    std::vector<int64_t> idxShape = {B, N2, J, S1};
    std::vector<int64_t> cntShape = {B, N2, J};
    std::vector<int64_t> metaShape = {metaSize};

    std::vector<uint16_t> qHost(GetShapeSize(qShape), 0x2E66); // ~0.1 fp16
    std::vector<uint16_t> kHost(GetShapeSize(kvShape), 0x2E66);
    std::vector<uint16_t> vHost(GetShapeSize(kvShape), 0x2E66);
    std::vector<uint16_t> doutHost(GetShapeSize(qShape), 0x211E); // ~0.01 fp16
    std::vector<uint16_t> outHost(GetShapeSize(qShape), 0x2E66);
    std::vector<float> lseHost(GetShapeSize(lseShape), 5.0f);
    std::vector<int32_t> idxHost(GetShapeSize(idxShape), -1);
    std::vector<int32_t> cntHost(GetShapeSize(cntShape), 0);
    std::vector<int32_t> metaHost(metaSize, 0);
    std::vector<uint16_t> dqHost(GetShapeSize(qShape), 0);
    std::vector<uint16_t> dkHost(GetShapeSize(kvShape), 0);
    std::vector<uint16_t> dvHost(GetShapeSize(kvShape), 0);

    // A single KV block selects all Q tokens
    for (int64_t q = 0; q < S1; ++q) {
        idxHost[q] = static_cast<int32_t>(q);
    }
    cntHost[0] = static_cast<int32_t>(S1);

    void *qAddr = nullptr, *kAddr = nullptr, *vAddr = nullptr;
    void *doutAddr = nullptr, *outAddr = nullptr, *lseAddr = nullptr;
    void *idxAddr = nullptr, *cntAddr = nullptr, *metaAddr = nullptr;
    void *dqAddr = nullptr, *dkAddr = nullptr, *dvAddr = nullptr;

    aclTensor *q = nullptr, *k = nullptr, *v = nullptr;
    aclTensor *dout = nullptr, *out = nullptr, *lse = nullptr;
    aclTensor *idx = nullptr, *cnt = nullptr, *metadata = nullptr;
    aclTensor *dq = nullptr, *dk = nullptr, *dv = nullptr;

    ret = CreateAclTensor(qHost, qShape, &qAddr, aclDataType::ACL_FLOAT16, &q);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(kHost, kvShape, &kAddr, aclDataType::ACL_FLOAT16, &k);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vHost, kvShape, &vAddr, aclDataType::ACL_FLOAT16, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(doutHost, qShape, &doutAddr, aclDataType::ACL_FLOAT16, &dout);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outHost, qShape, &outAddr, aclDataType::ACL_FLOAT16, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(lseHost, lseShape, &lseAddr, aclDataType::ACL_FLOAT, &lse);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(idxHost, idxShape, &idxAddr, aclDataType::ACL_INT32, &idx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(cntHost, cntShape, &cntAddr, aclDataType::ACL_INT32, &cnt);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(metaHost, metaShape, &metaAddr, aclDataType::ACL_INT32, &metadata);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dqHost, qShape, &dqAddr, aclDataType::ACL_FLOAT16, &dq);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dkHost, kvShape, &dkAddr, aclDataType::ACL_FLOAT16, &dk);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dvHost, kvShape, &dvAddr, aclDataType::ACL_FLOAT16, &dv);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    const int64_t blockShapeData[] = {blockX, blockY};
    aclIntArray *blockShape = aclCreateIntArray(blockShapeData, 2);
    char qLayout[] = "BNSD";
    char kvLayout[] = "BNSD";

    // 1) Metadata
    uint64_t metaWsSize = 0;
    aclOpExecutor *metaExecutor = nullptr;
    ret = aclnnGenericBlockSparseAttentionGradMetadataGetWorkspaceSize(
        idx, cnt, nullptr, nullptr, nullptr, nullptr, S1, S2, N1, N2, D, blockShape, qLayout, kvLayout, 1, maskType, 0,
        -1, -1, 0, false, metadata, &metaWsSize, &metaExecutor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnGenericBlockSparseAttentionGradMetadataGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    void *metaWs = nullptr;
    if (metaWsSize > 0) {
        ret = aclrtMalloc(&metaWs, metaWsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    ret = aclnnGenericBlockSparseAttentionGradMetadata(metaWs, metaWsSize, metaExecutor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Metadata failed. ERROR: %d\n", ret); return ret);

    // 2) Grad
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    ret = aclnnGenericBlockSparseAttentionGradGetWorkspaceSize(
        q, k, v, dout, out, lse, idx, cnt, metadata, nullptr, nullptr, nullptr, nullptr, nullptr, blockShape,
        qLayout, kvLayout, 1, scaleValue, maskType, 0, -1, -1, 0, false, dq, dk, dv, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnGenericBlockSparseAttentionGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    ret = aclnnGenericBlockSparseAttentionGrad(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGenericBlockSparseAttentionGrad failed. ERROR: %d\n", ret);
              return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    LOG_PRINT("GenericBlockSparseAttentionGrad finished successfully.\n");

    aclDestroyIntArray(blockShape);
    aclDestroyTensor(q);
    aclDestroyTensor(k);
    aclDestroyTensor(v);
    aclDestroyTensor(dout);
    aclDestroyTensor(out);
    aclDestroyTensor(lse);
    aclDestroyTensor(idx);
    aclDestroyTensor(cnt);
    aclDestroyTensor(metadata);
    aclDestroyTensor(dq);
    aclDestroyTensor(dk);
    aclDestroyTensor(dv);
    aclrtFree(qAddr);
    aclrtFree(kAddr);
    aclrtFree(vAddr);
    aclrtFree(doutAddr);
    aclrtFree(outAddr);
    aclrtFree(lseAddr);
    aclrtFree(idxAddr);
    aclrtFree(cntAddr);
    aclrtFree(metaAddr);
    aclrtFree(dqAddr);
    aclrtFree(dkAddr);
    aclrtFree(dvAddr);
    if (metaWsSize > 0) {
        aclrtFree(metaWs);
    }
    if (workspaceSize > 0) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
