# aclnnSparseLightningIndexerKLLossGrad

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T13:34:55.934Z -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- Description: SparseLightningIndexerKLLossGrad is the backward computation operator of LightningIndexer KL Loss. This API takes q, k, w, and sparseIndices from the Lightning Indexer branch, and attnSoftmaxL1Norm precomputed by the main attention branch. It computes and outputs dq, dk, dw, and softmaxOut. Unlike SparseLightningIndexerGradKLLoss, this API does not recompute `Q @ K -> softmax -> reduce/l1 norm` of the main attention in the kernel or output the loss. The target distribution of the main attention is provided by the attnSoftmaxL1Norm input, and softmaxOut can be used for subsequent loss computation.

- Formula:
   The Indexer logits used to obtain the Top-k values can be expressed as:

   $$
   S_{t,:}=q_{t,:}@K_{\operatorname{topk}(t),:}^{T}
   $$

   $$
   I_{t,:}=W_{t,:}@\mathrm{ReLU}(S_{t,:})
   $$

   Here, $q$ and $K$ correspond to q and k of this API respectively, $W$ corresponds to w, and $\operatorname{topk}(t)$ is given by sparseIndices. The softmax output of the Indexer branch is:

   $$
   y_{t,:}=\operatorname{Softmax}(I_{t,:})
   $$

   This API writes $y$ to softmaxOut. The target distribution $p$ is provided by the attnSoftmaxL1Norm input, obtained by averaging the main attention score over the heads without L1 normalization over the context. Let $Z_{t}$ be the sum of $p$ over the context and $t$ be the target distribution after L1 normalization:

   $$
   Z_{t}=\sum_{j}p_{t,j},\quad t_{t,:}=\frac{p_{t,:}}{Z_{t}}
   $$

   If KL Loss is further computed, the corresponding loss function is:

   $$
   L_{t}=Z_{t}\,D_{KL}(t_{t,:}||y_{t,:})=\sum_{j}p_{t,j}(\log t_{t,j}-\log y_{t,j})
   $$

   $$
   D_{KL}(a||b){=}\sum_ia_i\mathrm{log}{\left(\frac{a_i}{b_i}\right)}
   $$

   The gradient expression of the loss can be obtained by derivation:

   $$
   dI_{t,:}=y_{t,:}\cdot Z_{t}-p_{t,:}
   $$

   The chain rule is used to compute the gradients of the w, q, and k matrices:

   $$
   dW_{t,:}=dI_{t,:}\text{@}\left(\mathrm{ReLU}(S_{t,:})\right)^{T}
   $$

   $$
   dq_{t,:}=dS_{t,:}@K_{\operatorname{topk}(t),:}
   $$

   $$
   dK_{\operatorname{topk}(t),:}=\left(dS_{t,:}\right)^{T}@q_{t,:}
   $$

   dK is written back via scatter-add at the key positions specified by sparseIndices. Invalid top-k positions are excluded from the computation.

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize" API to obtain the input parameters and compute the required workspace size according to the computation process. Then call the "aclnnSparseLightningIndexerKLLossGrad" API to perform the computation.

```c++
aclnnStatus aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize(
    const aclTensor     *q,
    const aclTensor     *k,
    const aclTensor     *w,
    const aclTensor     *sparseIndices,
    const aclTensor     *attnSoftmaxL1Norm,
    const aclTensor     *cuSeqLensQOptional,
    const aclTensor     *cuSeqLensKOptional,
    const aclTensor     *seqUsedQOptional,
    const aclTensor     *seqUsedKOptional,
    const aclTensor     *cmpResidualKOptional,
    const aclTensor     *metadataOptional,
    char                *layoutQ,
    char                *layoutK,
    int64_t              maskMode,
    int64_t              cmpRatio,
    const aclTensor     *dq,
    const aclTensor     *dk,
    const aclTensor     *dw,
    const aclTensor     *softmaxOut,
    uint64_t            *workspaceSize,
    aclOpExecutor       **executor);
```

```c++
aclnnStatus aclnnSparseLightningIndexerKLLossGrad(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream stream);
```

## aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize

- **Parameters:**

    <table style="undefined;table-layout: fixed; width: 1550px">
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
                <td>q</td>
                <td>Input</td>
                <td>Query input of the Lightning Indexer branch.</td>
                <td>                    <ul>
                        <li>The data type must be consistent with that of k, dq, and dk.</li>
                        <li>Empty tensor not supported.</li>
                    </ul>
                </td>
                <td>FLOAT16, BFLOAT16</td>
                <td>ND</td>
                <td>(B,S1,N1,D), (T1,N1,D)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>k</td>
                <td>Input</td>
                <td>Key input of the Lightning Indexer branch.</td>
                <td>                    <ul>
                        <li>The data type must be consistent with q, dq, and dk.</li>
                        <li>Currently, only N2=1 is supported.</li>
                        <li>Empty tensors are not supported.</li>
                    </ul>
                </td>
                <td>FLOAT16, BFLOAT16</td>
                <td>ND</td>
                <td>(B,S2,N2,D), (T2,N2,D)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>w</td>
                <td>Input</td>
                <td>Head weights for the Indexer logits.</td>
                <td>Empty tensors are not supported.</td>
                <td>FLOAT32</td>
                <td>ND</td>
                <td>(B,S1,N1), (T1,N1)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>sparseIndices</td>
                <td>Input</td>
                <td>Top-k key indices corresponding to each query.</td>
                <td>                    <ul>
                        <li>In each row, valid values come first and invalid values come last. Valid key indices are stored consecutively starting from column 0 of the last dimension, and invalid positions are filled with -1 only at the tail.</li>
                        <li>Valid key indices within the same row (last dimension) must not be duplicated, while the -1 padding at the tail can be duplicated.</li>
                        <li>Empty tensor not supported.</li>
                    </ul>
                </td>
                <td>INT32</td>
                <td>ND</td>
                <td>(B,S1,N2,K), (T1,N2,K)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>attnSoftmaxL1Norm</td>
                <td>Input</td>
                <td>Target distribution precomputed by the main Attention branch.</td>
                <td>                    <ul>
                        <li>Replaces the main Attention recomputation result inside the old kernel.</li>
                        <li>Dimensions must be consistent with sparseIndices.</li>
                        <li>Empty tensors are not supported.</li>
                    </ul>
                </td>
                <td>FLOAT32</td>
                <td>ND</td>
                <td>(B,S1,N2,K), (T1,N2,K)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>cuSeqLensQOptional</td>
                <td>Optional Input</td>
                <td>Cumulative sequence length of q in TND layout.</td>
                <td>Required when layoutQ is TND. The length is B+1 and the first element is 0.</td>
                <td>INT32</td>
                <td>ND</td>
                <td>(B+1,)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>cuSeqLensKOptional</td>
                <td>Optional Input</td>
                <td>Cumulative sequence length of k in TND layout.</td>
                <td>Required when layoutK is TND. The length is B+1, and the first element is 0.</td>
                <td>INT32</td>
                <td>ND</td>
                <td>(B+1,)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>seqUsedQOptional</td>
                <td>Optional Input</td>
                <td>Indicates the actual q length used in each batch.</td>
                <td>The length is B. Each value must be greater than or equal to 0 and must not exceed the allocated q length of the corresponding batch. Zero values are allowed for multiple batches, but not for all batches.</td>
                <td>INT32</td>
                <td>ND</td>
                <td>(B,)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>seqUsedKOptional</td>
                <td>Optional Input</td>
                <td>Indicates the actual k length used for each batch.</td>
                <td>The size is B. Each value must be greater than or equal to 0 and must not exceed the allocated k length of the corresponding batch.</td>
                <td>INT32</td>
                <td>ND</td>
                <td>(B,)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>cmpResidualKOptional</td>
                <td>Optional Input</td>
                <td>Required when maskMode=3 and cmpRatio!=1.</td>
                <td>Length: B.</td>
                <td>INT32</td>
                <td>ND</td>
                <td>(B,)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>metadataOptional</td>
                <td>Input</td>
                <td>Core splitting information generated by aclnnSparseLightningIndexerKLLossGradMetadata.</td>
                <td>Optional Input. If provided, the kernel uses the core splitting defined in the metadata. When seqUsedQOptional or seqUsedKOptional is passed in on <term>Atlas A2 products</term> or <term>Atlas A3 products</term>, this parameter must be passed in as well.</td>
                <td>INT32</td>
                <td>ND</td>
                <td>(x,)</td>
                <td>√</td>
            </tr>
            <tr>
                <td>layoutQ</td>
                <td>Input</td>
                <td>The layout of q, w, sparseIndices, attnSoftmaxL1Norm, dq, dw, and softmaxOut.</td>
                <td>Only BSND and TND are supported.</td>
                <td>STRING</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
            </tr>
            <tr>
                <td>layoutK</td>
                <td>Input</td>
                <td>Layout of k and dk.</td>
                <td>Only BSND and TND are supported.</td>
                <td>STRING</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
            </tr>
            <tr>
                <td>maskMode</td>
                <td>Input</td>
                <td>mask mode.</td>
                <td>For supported mask modes, see <a href="#constraints">Constraints</a>.</td>
                <td>INT64</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
            </tr>
            <tr>
                <td>cmpRatio</td>
                <td>Input</td>
                <td>Compression ratio.</td>
                <td>Value range: 1-128.</td>
                <td>INT64</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
            </tr>
            <tr>
                <td>dq</td>
                <td>Output</td>
                <td>Gradient of q.</td>
                <td>Data type and shape are consistent with q.</td>
                <td>FLOAT16, BFLOAT16</td>
                <td>ND</td>
                <td>(B,S1,N1,D), (T1,N1,D)</td>
                <td>x</td>
            </tr>
            <tr>
                <td>dk</td>
                <td>Output</td>
                <td>Gradient of k.</td>
                <td>Data type and shape are consistent with k.</td>
                <td>FLOAT16, BFLOAT16</td>
                <td>ND</td>
                <td>(B,S2,N2,D), (T2,N2,D)</td>
                <td>x</td>
            </tr>
            <tr>
                <td>dw</td>
                <td>Output</td>
                <td>Gradient of w.</td>
                <td>Data type and shape are consistent with w.</td>
                <td>FLOAT32</td>
                <td>ND</td>
                <td>(B,S1,N1), (T1,N1)</td>
                <td>x</td>
            </tr>
            <tr>
                <td>softmaxOut</td>
                <td>Output</td>
                <td>Softmax output of the Indexer branch.</td>
                <td>Shape consistent with attnSoftmaxL1Norm.</td>
                <td>FLOAT32</td>
                <td>ND</td>
                <td>(B,S1,N2,K), (T1,N2,K)</td>
                <td>x</td>
            </tr>
            <tr>
                <td>workspaceSize</td>
                <td>Output</td>
                <td>Returns the workspace size that the user needs to allocate on the Device.</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
            </tr>
            <tr>
                <td>executor</td>
                <td>Output</td>
                <td>Executor that contains the operator computation process.</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
            </tr>
        </tbody>
    </table>

- **Return value**

    aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

    The first-phase API performs input parameter validation and returns an error in the following scenarios:

    <table style="undefined;table-layout: fixed;width: 1155px">
        <colgroup>
            <col style="width: 319px">
            <col style="width: 144px">
            <col style="width: 671px">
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
                <td>A required parameter or output is a null pointer.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>The data type, data format, or value of an input, output, or attribute is out of the supported range.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_RUNTIME_ERROR</td>
                <td>361001</td>
                <td>An exception occurs when the API calls the NPU runtime interface for memory.</td>
            </tr>
        </tbody>
    </table>

## aclnnSparseLightningIndexerKLLossGrad

- **Parameters:**

    <table style="undefined;table-layout: fixed; width: 1155px">
        <colgroup>
            <col style="width: 144px">
            <col style="width: 125px">
            <col style="width: 700px">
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
                <td>Workspace memory address allocated on the Device.</td>
            </tr>
            <tr>
                <td>workspaceSize</td>
                <td>Input</td>
                <td>Workspace size allocated on the Device, obtained by the first-phase API aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize.</td>
            </tr>
            <tr>
                <td>executor</td>
                <td>Input</td>
                <td>Executor of the op, containing the operator computation flow.</td>
            </tr>
            <tr>
                <td>stream</td>
                <td>Input</td>
                <td>Specifies the Stream for executing tasks.</td>
            </tr>
        </tbody>
    </table>

- **Return value**

    aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnSparseLightningIndexerKLLossGrad defaults to a non-deterministic implementation. Deterministic computation can be enabled through aclrtSetSysParamOpt.
- Common constraints:
  - This API does not support non-contiguous output.
  - The data types of q, k, dq, and dk must be consistent. FLOAT16 and BFLOAT16 are supported.
  - The data types of w, dw, attnSoftmaxL1Norm, and softmaxOut must be FLOAT32.
  - The data types of sparseIndices, cuSeqLensQOptional, cuSeqLensKOptional, seqUsedQOptional, seqUsedKOptional, cmpResidualKOptional, and metadataOptional must be INT32.
  - Currently, layoutQ and layoutK support BSND and TND.
  - If layoutQ is TND, cuSeqLensQOptional is required. If layoutK is TND, cuSeqLensKOptional is required.
  - The internal value constraints of sparseIndices, cuSeqLensQOptional, cuSeqLensKOptional, seqUsedQOptional, seqUsedKOptional, and cmpResidualKOptional cannot be validated. The caller must ensure that the passed-in values satisfy the constraints. If invalid values are passed in, the operator behavior is undefined, and no error code or correct result is guaranteed.
  - cuSeqLensQOptional and cuSeqLensKOptional represent the prefix sums of the allocated lengths of each batch. Each element must be greater than or equal to 0. The first element is fixed to 0, and each subsequent element must be greater than or equal to the previous one.
  - When seqUsedQOptional and seqUsedKOptional exist, each value must be greater than or equal to 0 and must not exceed the allocated length of the corresponding batch. For BSND, the allocated lengths are S1 and S2 respectively. For TND, the following must be satisfied: 0 <= seqUsedQOptional[b] <= cuSeqLensQOptional[b+1] - cuSeqLensQOptional[b] and 0 <= seqUsedKOptional[b] <= cuSeqLensKOptional[b+1] - cuSeqLensKOptional[b].
  - When cmpResidualKOptional exists, each value must satisfy 0 <= cmpResidualKOptional[b] < cmpRatio.
  - The values of sparseIndices must be -1 or satisfy 0 <= index < the number of valid keys in the current batch. The number of valid keys is seqUsedKOptional[b] (when passed in), otherwise S2 (BSND) or cuSeqLensKOptional[b+1] - cuSeqLensKOptional[b] (TND). The index is a local index within the current batch. In each row, valid key indices are stored consecutively starting from column 0 of the last dimension, and invalid positions are filled with -1 only at the tail. Padding -1 before or between valid positions is not supported.
  - Valid key indices within the same row (last dimension) of sparseIndices must not be duplicated, while the -1 padding at the tail can be duplicated.
  - Invalid top-k positions in attnSoftmaxL1Norm should be set to zero and kept consistent with the valid positions in sparseIndices.

    <table style="undefined;table-layout: fixed; width: 942px">
        <colgroup>
            <col style="width: 100px">
            <col style="width: 740px">
            <col style="width: 360px">
        </colgroup>
        <thead>
            <tr>
                <th>maskMode</th>
                <th>Meaning</th>
                <th>Description</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td>0</td>
                <td>defaultMask mode without causal mask.</td>
                <td>Supported</td>
            </tr>
            <tr>
                <td>1</td>
                <td>allMask, the complete attenmask matrix must be passed in.</td>
                <td>Not Supported</td>
            </tr>
            <tr>
                <td>2</td>
                <td>leftUpCausal mode mask.</td>
                <td>Not Supported</td>
            </tr>
            <tr>
                <td>3</td>
                <td>The mask in rightDownCausal mode corresponds to the lower triangle scenario divided by the right vertex.</td>
                <td>Supported</td>
            </tr>
            <tr>
                <td>4</td>
                <td>The mask in band mode.</td>
                <td>Not Supported</td>
            </tr>
            <tr>
                <td>5</td>
                <td>Prefix mode.</td>
                <td>Not Supported</td>
            </tr>
            <tr>
                <td>6</td>
                <td>Global mode.</td>
                <td>Not Supported</td>
            </tr>
            <tr>
                <td>7</td>
                <td>Dilated mode.</td>
                <td>Not Supported</td>
            </tr>
            <tr>
                <td>8</td>
                <td>block_local mode.</td>
                <td>Not Supported</td>
            </tr>
        </tbody>
    </table>

- Specification constraints:
    <table style="undefined;table-layout: fixed; width: 942px">
        <colgroup>
            <col style="width: 100px">
            <col style="width: 300px">
            <col style="width: 360px">
        </colgroup>
        <thead>
            <tr>
                <th>Specification Item</th>
                <th>Specification</th>
                <th>Description</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td>N2</td>
                <td>1</td>
                <td>Currently only N2=1 is supported.</td>
            </tr>
            <tr>
                <td>D</td>
                <td>128</td>
                <td>The last dimensions of q and k must be consistent.</td>
            </tr>
            <tr>
                <td>cmpRatio</td>
                <td>1-128</td>
                <td>-</td>
            </tr>
        </tbody>
    </table>

  - Support for parameter B:

    <!-- npu="A3,910b" id8 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: B supports 1-256.
    <!-- end id8 -->
    <!-- npu="960" id9 -->
    - <term>Ascend 960DT products</term>: B>0.
    <!-- end id9 -->

    <!-- npu="950" id10 -->
    - <term>Ascend 950PR&950DT products</term>: B>0.
    <!-- end id10 -->

  - Support for parameters S1 and S2:

    <!-- npu="A3,910b" id11 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: S1 supports 1-8k, and S2 supports 1-512k.
    <!-- end id11 -->
    <!-- npu="960" id12 -->
    - <term>Ascend 960DT products</term>: S1>0 and S2>0.
    <!-- end id12 -->

    <!-- npu="950" id13 -->
    - <term>Ascend 950PR&950DT products</term>: S1>0 and S2>0.
    <!-- end id13 -->

  - Support for parameter N1:

    <!-- npu="A3,910b" id14 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: N1 supports 8, 16, 32, and 64.
    <!-- end id14 -->
    <!-- npu="960" id15 -->
    - <term>Ascend 960DT products</term>: N1 supports 1-128.
    <!-- end id15 -->

    <!-- npu="950" id16 -->
    - <term>Ascend 950PR&950DT products</term>: N1 supports 1-128.
    <!-- end id16 -->

  - Support for parameter K:

    <!-- npu="A3,910b" id17 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: K: range 1-8192.
    <!-- end id17 -->
    <!-- npu="960" id18 -->
    - <term>Ascend 960DT products</term>: K: range 1-2048.

    <!-- end id18 -->

    <!-- npu="950" id19 -->
    - <term>Ascend 950PR&950DT products</term>: K: range 1-2048.

    <!-- end id19 -->

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```c++
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_sparse_lightning_indexer_kl_loss_grad.h"
#include "aclnnop/aclnn_sparse_lightning_indexer_kl_loss_grad_metadata.h"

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

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  for (int64_t i = 0; i < std::min<int64_t>(size, 5); i++) {
    LOG_PRINT("softmaxOut[%ld] is: %f\n", i, resultData[i]);
  }
}

int Init(int32_t deviceId, aclrtContext* context, aclrtStream* stream) {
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

int main() {
  int32_t deviceId = 0;
  aclrtContext context;
  aclrtStream stream;
  auto ret = Init(deviceId, &context, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  const int64_t batchSize = 1;
  const int64_t t1 = 16;
  const int64_t t2 = 4;
  const int64_t numHeadsQ = 8;
  const int64_t numHeadsK = 1;
  const int64_t headDim = 128;
  const int64_t topk = 512;
  const int64_t maskMode = 3;
  const int64_t cmpRatio = 1;

  std::vector<int64_t> qShape = {t1, numHeadsQ, headDim};
  std::vector<int64_t> kShape = {t2, numHeadsK, headDim};
  std::vector<int64_t> wShape = {t1, numHeadsQ};
  std::vector<int64_t> sparseShape = {t1, numHeadsK, topk};
  std::vector<int64_t> softmaxShape = {t1, numHeadsK, topk};
  std::vector<int64_t> cuSeqLensShape = {batchSize + 1};
  std::vector<int64_t> metadataShape = {64};

  std::vector<uint16_t> qHostData(GetShapeSize(qShape), 0x3C00);
  std::vector<uint16_t> kHostData(GetShapeSize(kShape), 0x3C00);
  std::vector<float> wHostData(GetShapeSize(wShape), 1.0f);
  std::vector<int32_t> sparseHostData(GetShapeSize(sparseShape), -1);
  std::vector<float> attnSoftmaxL1NormHostData(GetShapeSize(softmaxShape), 0.0f);
  for (int64_t t = 0; t < t1; ++t) {
    auto validK = std::min<int64_t>(std::max<int64_t>(1, (t + 1) / cmpRatio), t2);
    for (int64_t kIdx = 0; kIdx < validK; ++kIdx) {
      sparseHostData[t * numHeadsK * topk + kIdx] = static_cast<int32_t>(kIdx);
      attnSoftmaxL1NormHostData[t * numHeadsK * topk + kIdx] = 1.0f / static_cast<float>(validK);
    }
  }
  std::vector<int32_t> cuSeqLensQHostData = {0, static_cast<int32_t>(t1)};
  std::vector<int32_t> cuSeqLensKHostData = {0, static_cast<int32_t>(t2)};
  std::vector<int32_t> metadataHostData(GetShapeSize(metadataShape), 0);
  std::vector<uint16_t> dqHostData(GetShapeSize(qShape), 0);
  std::vector<uint16_t> dkHostData(GetShapeSize(kShape), 0);
  std::vector<float> dwHostData(GetShapeSize(wShape), 0.0f);
  std::vector<float> softmaxOutHostData(GetShapeSize(softmaxShape), 0.0f);

  void* qDeviceAddr = nullptr;
  void* kDeviceAddr = nullptr;
  void* wDeviceAddr = nullptr;
  void* sparseDeviceAddr = nullptr;
  void* attnSoftmaxL1NormDeviceAddr = nullptr;
  void* cuSeqLensQDeviceAddr = nullptr;
  void* cuSeqLensKDeviceAddr = nullptr;
  void* metadataDeviceAddr = nullptr;
  void* dqDeviceAddr = nullptr;
  void* dkDeviceAddr = nullptr;
  void* dwDeviceAddr = nullptr;
  void* softmaxOutDeviceAddr = nullptr;

  aclTensor* q = nullptr;
  aclTensor* k = nullptr;
  aclTensor* w = nullptr;
  aclTensor* sparseIndices = nullptr;
  aclTensor* attnSoftmaxL1Norm = nullptr;
  aclTensor* cuSeqLensQ = nullptr;
  aclTensor* cuSeqLensK = nullptr;
  aclTensor* metadata = nullptr;
  aclTensor* dq = nullptr;
  aclTensor* dk = nullptr;
  aclTensor* dw = nullptr;
  aclTensor* softmaxOut = nullptr;

  ret = CreateAclTensor(qHostData, qShape, &qDeviceAddr, aclDataType::ACL_FLOAT16, &q);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(kHostData, kShape, &kDeviceAddr, aclDataType::ACL_FLOAT16, &k);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(wHostData, wShape, &wDeviceAddr, aclDataType::ACL_FLOAT, &w);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(sparseHostData, sparseShape, &sparseDeviceAddr, aclDataType::ACL_INT32, &sparseIndices);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(attnSoftmaxL1NormHostData, softmaxShape, &attnSoftmaxL1NormDeviceAddr,
                        aclDataType::ACL_FLOAT, &attnSoftmaxL1Norm);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuSeqLensQHostData, cuSeqLensShape, &cuSeqLensQDeviceAddr, aclDataType::ACL_INT32, &cuSeqLensQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuSeqLensKHostData, cuSeqLensShape, &cuSeqLensKDeviceAddr, aclDataType::ACL_INT32, &cuSeqLensK);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(metadataHostData, metadataShape, &metadataDeviceAddr, aclDataType::ACL_INT32, &metadata);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dqHostData, qShape, &dqDeviceAddr, aclDataType::ACL_FLOAT16, &dq);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dkHostData, kShape, &dkDeviceAddr, aclDataType::ACL_FLOAT16, &dk);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dwHostData, wShape, &dwDeviceAddr, aclDataType::ACL_FLOAT, &dw);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(softmaxOutHostData, softmaxShape, &softmaxOutDeviceAddr, aclDataType::ACL_FLOAT, &softmaxOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  char layoutQ[4] = {'T', 'N', 'D', 0};
  char layoutK[4] = {'T', 'N', 'D', 0};

  uint64_t metadataWorkspaceSize = 0;
  aclOpExecutor* metadataExecutor = nullptr;
  ret = aclnnSparseLightningIndexerKLLossGradMetadataGetWorkspaceSize(
      cuSeqLensQ, cuSeqLensK, nullptr, nullptr, nullptr, batchSize, t1, t2, numHeadsQ, numHeadsK, headDim, topk,
      layoutQ, layoutK, maskMode, cmpRatio, metadata, &metadataWorkspaceSize, &metadataExecutor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnSparseLightningIndexerKLLossGradMetadataGetWorkspaceSize failed. ERROR: %d\n", ret);
            return ret);

  void* metadataWorkspaceAddr = nullptr;
  if (metadataWorkspaceSize > 0) {
    ret = aclrtMalloc(&metadataWorkspaceAddr, metadataWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate metadata workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnSparseLightningIndexerKLLossGradMetadata(metadataWorkspaceAddr, metadataWorkspaceSize,
                                                     metadataExecutor, stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnSparseLightningIndexerKLLossGradMetadata failed. ERROR: %d\n", ret); return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize(
      q, k, w, sparseIndices, attnSoftmaxL1Norm, cuSeqLensQ, cuSeqLensK, nullptr, nullptr, nullptr, metadata,
      layoutQ, layoutK, maskMode, cmpRatio, dq, dk, dw, softmaxOut, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize failed. ERROR: %d\n", ret);
            return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnSparseLightningIndexerKLLossGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnSparseLightningIndexerKLLossGrad failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  PrintOutResult(softmaxShape, &softmaxOutDeviceAddr);

  aclDestroyTensor(q);
  aclDestroyTensor(k);
  aclDestroyTensor(w);
  aclDestroyTensor(sparseIndices);
  aclDestroyTensor(attnSoftmaxL1Norm);
  aclDestroyTensor(cuSeqLensQ);
  aclDestroyTensor(cuSeqLensK);
  aclDestroyTensor(metadata);
  aclDestroyTensor(dq);
  aclDestroyTensor(dk);
  aclDestroyTensor(dw);
  aclDestroyTensor(softmaxOut);

  aclrtFree(qDeviceAddr);
  aclrtFree(kDeviceAddr);
  aclrtFree(wDeviceAddr);
  aclrtFree(sparseDeviceAddr);
  aclrtFree(attnSoftmaxL1NormDeviceAddr);
  aclrtFree(cuSeqLensQDeviceAddr);
  aclrtFree(cuSeqLensKDeviceAddr);
  aclrtFree(metadataDeviceAddr);
  aclrtFree(dqDeviceAddr);
  aclrtFree(dkDeviceAddr);
  aclrtFree(dwDeviceAddr);
  aclrtFree(softmaxOutDeviceAddr);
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
