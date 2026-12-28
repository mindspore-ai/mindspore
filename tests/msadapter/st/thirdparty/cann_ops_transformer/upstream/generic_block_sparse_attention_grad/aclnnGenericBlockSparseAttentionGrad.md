# aclnnGenericBlockSparseAttentionGrad

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：aclnnGenericBlockSparseAttentionGrad是通用块稀疏注意力的反向计算算子，支持`layoutSparsePattern=1`与`layoutSparsePattern=0`两种稀疏索引排布。`layoutSparsePattern=1`按KV块选择Q块/token，调用前须通过`aclnnGenericBlockSparseAttentionGradMetadata`生成`metadataOptional`；`layoutSparsePattern=0`按Q token选择KV块，不调用`aclnnGenericBlockSparseAttentionGradMetadata`接口，`metadataOptional`必须传nullptr。具体限制见下文“约束说明”。
- 计算公式：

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

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnGenericBlockSparseAttentionGradGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnGenericBlockSparseAttentionGrad”接口执行计算。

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

- **参数说明**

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
                  <th>参数名</th>
                  <th>输入/输出</th>
                  <th>描述</th>
                  <th>使用说明</th>
                  <th>数据类型</th>
                  <th>数据格式</th>
                  <th>维度(shape)</th>
                  <th>非连续Tensor</th>
              </tr>
          </thead>
          <tbody>
              <tr>
                  <td>query</td>
                  <td>输入</td>
                  <td>attention结构的输入Q。</td>
                  <td>
                      <ul>
                          <li>数据类型与key、value、dout、out、dQuery、dKey、dValue保持一致。</li>
                          <li>不支持空Tensor。</li>
                      </ul>
                  </td>
                  <td>FLOAT16、BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S1,N1,D)、(T1,N1,D)、(B,N1,S1,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>key</td>
                  <td>输入</td>
                  <td>attention结构的输入K。</td>
                  <td>
                      <ul>
                          <li>数据类型与query保持一致。</li>
                          <li>不支持空Tensor。</li>
                      </ul>
                  </td>
                  <td>FLOAT16、BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S2,N2,D)、(T2,N2,D)、(B,N2,S2,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>value</td>
                  <td>输入</td>
                  <td>attention结构的输入V。</td>
                  <td>
                      <ul>
                          <li>Shape与key相同。</li>
                          <li>不支持空Tensor。</li>
                      </ul>
                  </td>
                  <td>FLOAT16、BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S2,N2,D)、(T2,N2,D)、(B,N2,S2,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>dout</td>
                  <td>输入</td>
                  <td>注意力输出矩阵的梯度。</td>
                  <td>
                      <ul>
                          <li>B、S1、N1、D与query保持一致；D的取值范围见对应layoutSparsePattern的约束。</li>
                          <li>不支持空Tensor。</li>
                      </ul>
                  </td>
                  <td>FLOAT16、BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S1,N1,D)、(T1,N1,D)、(B,N1,S1,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>out</td>
                  <td>输入</td>
                  <td>注意力输出矩阵。</td>
                  <td>
                      <ul>
                          <li>Shape与dout保持一致。</li>
                          <li>不支持空Tensor。</li>
                      </ul>
                  </td>
                  <td>FLOAT16、BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S1,N1,D)、(T1,N1,D)、(B,N1,S1,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>lse</td>
                  <td>输入</td>
                  <td>注意力正向计算的输出lse，layout与正向输出保持一致。</td>
                  <td>
                      <ul>
                          <li>数据类型为FLOAT32。</li>
                          <li>不支持空Tensor。</li>
                      </ul>
                  </td>
                  <td>FLOAT32</td>
                  <td>ND</td>
                  <td>TND：(T1,N1,1)；BNSD：(B,N1,S1,1)；BSND：(B,S1,N1,1)或(B,N1,S1,1)，详见约束说明。</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>sparseBlockIdx</td>
                  <td>输入</td>
                  <td>稀疏块索引数组。layoutSparsePattern为0时指定每个Q token选择的KV块索引；为1时指定每个KV块选择的Q块/token索引。</td>
                  <td>
                      <ul>
                          <li>详细参考<a href="#layout对应关系说明">layout对应关系说明</a>。</li>
                          <li>第4维容量须≥sparseBlockCount中所有元素的最大值；layoutSparsePattern为0时对应maxKvBlockCount，为1时对应maxS1，具体限制见约束说明。</li>
                          <li>不支持空Tensor。</li>
                      </ul>
                  </td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>layoutSparsePattern=0：(B,N2,maxQBlockCount,maxKvBlockCount)；=1：(B,N2,maxKvBlockCount,maxQBlockCount)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>sparseBlockCount</td>
                  <td>输入</td>
                  <td>layoutSparsePattern为0时表示每个Q token选择的KV块数量；为1时表示每个KV块实际选择的Q数量。</td>
                  <td>详细参考<a href="#layout对应关系说明">layout对应关系说明</a>。不支持空Tensor。</td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>layoutSparsePattern=0：(B,N2,maxQBlockCount)；=1：(B,N2,maxKvBlockCount)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>metadataOptional</td>
                  <td>可选输入</td>
                  <td>由aclnnGenericBlockSparseAttentionGradMetadata生成的分核信息。</td>
                  <td>
                      <ul>
                          <li>layoutSparsePattern=1时须传入；layoutSparsePattern=0时须传nullptr。详见<a href="#约束说明">约束说明</a>。</li>
                          <li>layoutSparsePattern=1时不同产品metaSize支持长度不一样，具体见表格下方说明。</li>
                      </ul>
                  </td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>(x,)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>attenMaskOptional</td>
                  <td>可选输入</td>
                  <td>公式中的atten_mask，与稀疏pattern叠加产生作用。</td>
                  <td>当前暂不支持，应传nullptr。</td>
                  <td>BOOL</td>
                  <td>ND</td>
                  <td>-</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>cuSeqLengthsQOptional</td>
                  <td>可选输入</td>
                  <td>每个batch对应的query序列长度前缀和。</td>
                  <td>layoutQ为"TND"时必须配置；为"BNSD"或"BSND"时传nullptr。</td>
                  <td>INT64</td>
                  <td>ND</td>
                  <td>(B+1,)</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>cuSeqLengthsKvOptional</td>
                  <td>可选输入</td>
                  <td>每个batch对应的key/value序列长度前缀和。</td>
                  <td>layoutKv为"TND"时必须配置；为"BNSD"或"BSND"时传nullptr。</td>
                  <td>INT64</td>
                  <td>ND</td>
                  <td>(B+1,)</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>sequsedQOptional</td>
                  <td>可选输入</td>
                  <td>各batch中query的实际序列长度。仅layoutQ为"TND"时生效；为"BNSD"或"BSND"时须传nullptr，实际长度取自query的S维。</td>
                  <td>长度为B。</td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>(B,)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>sequsedKvOptional</td>
                  <td>可选输入</td>
                  <td>各batch中kv的实际序列长度。仅layoutKv为"TND"时生效；为"BNSD"或"BSND"时须传nullptr，实际长度取自key/value的S维。</td>
                  <td>长度为B。</td>
                  <td>INT32</td>
                  <td>ND</td>
                  <td>(B,)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>blockShape</td>
                  <td>输入</td>
                  <td>稀疏块形状数组。</td>
                  <td>
                      <ul>
                          <li>含两个元素[blockShapeX, blockShapeY]。</li>
                          <li>blockShapeX当前仅支持1。</li>
                          <li>blockShapeY的取值由layoutSparsePattern决定，详见约束说明。</li>
                      </ul>
                  </td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>layoutQ</td>
                  <td>输入</td>
                  <td>输入query的数据排布格式。</td>
                  <td>当前支持"TND"、"BNSD"、"BSND"。</td>
                  <td>STRING</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>layoutKv</td>
                  <td>输入</td>
                  <td>输入key、value的数据排布格式。</td>
                  <td>当前支持"TND"、"BNSD"、"BSND"，须与layoutQ一致。</td>
                  <td>STRING</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>layoutSparsePattern</td>
                  <td>输入</td>
                  <td>代表输入的sparseBlockIdx、sparseBlockCount的数据排布格式。</td>
                  <td>当前支持取0和1，详细参考<a href="#layout对应关系说明">layout对应关系说明</a>及<a href="#约束说明">约束说明</a>。</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>scaleValue</td>
                  <td>输入</td>
                  <td>公式中的scale，代表缩放系数。</td>
                  <td>须为有限值（非NaN/Inf）。建议值：公式中d开根号的倒数。</td>
                  <td>FLOAT</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>maskType</td>
                  <td>输入</td>
                  <td>attention计算中的掩码类型。</td>
                  <td>支持的mask模式详见<a href="#约束说明">约束说明</a>。当前仅支持0或1。</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>softmaxPrecision</td>
                  <td>输入</td>
                  <td>Softmax计算采用的精度级别。</td>
                  <td>
                      <ul>
                          <li>当前仅支持0。</li>
                          <li>0：online softmax和rescale均使用FLOAT32。</li>
                      </ul>
                  </td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>winLeft</td>
                  <td>输入</td>
                  <td>滑窗attention场景下，滑窗需要向前包含多少个token。</td>
                  <td>不使能时必须为-1，需要与maskType、mask配合使用。</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>winRight</td>
                  <td>输入</td>
                  <td>滑窗attention场景下，滑窗需要向后包含多少个token。</td>
                  <td>不使能时必须为-1，需要与maskType、mask配合使用。</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>residualBlockMode</td>
                  <td>输入</td>
                  <td>表示KV序列以blockShapeY为单位进行稀疏后，尾部不完整块的状态。</td>
                  <td>layoutSparsePattern为1时取0，尾部不完整块是否参与运算由sparseBlockIdx决定；layoutSparsePattern为0时取1，尾部不完整块自动参与运算且不包含在sparseBlockIdx中。</td>
                  <td>INT64</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>isConsistentTopk</td>
                  <td>输入</td>
                  <td>前置算子进行稀疏块选择时，同一batch同一head内每个Q块选择的KV块最大数量是否一致。</td>
                  <td>仅支持0或1。0代表不一致，1代表一致；当前两种取值均使用按实际稀疏索引和数量计算的通用实现。</td>
                  <td>BOOL</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>dQuery</td>
                  <td>输出</td>
                  <td>query的梯度。</td>
                  <td>数据类型和shape与query一致。</td>
                  <td>FLOAT16、BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S1,N1,D)、(T1,N1,D)、(B,N1,S1,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>dKey</td>
                  <td>输出</td>
                  <td>key的梯度。</td>
                  <td>数据类型和shape与key一致。</td>
                  <td>FLOAT16、BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S2,N2,D)、(T2,N2,D)、(B,N2,S2,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>dValue</td>
                  <td>输出</td>
                  <td>value的梯度。</td>
                  <td>数据类型和shape与value一致。</td>
                  <td>FLOAT16、BFLOAT16</td>
                  <td>ND</td>
                  <td>(B,S2,N2,D)、(T2,N2,D)、(B,N2,S2,D)</td>
                  <td>√</td>
              </tr>
              <tr>
                  <td>workspaceSize</td>
                  <td>输出</td>
                  <td>返回用户需要在Device侧申请的workspace大小。</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
              <tr>
                  <td>executor</td>
                  <td>输出</td>
                  <td>op执行器，包含算子计算流程。</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
              </tr>
          </tbody>
      </table>

  <!-- npu="A3,910b" id10 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：`metadataOptional`的长度至少为198个INT32元素。
  <!-- end id10 -->

  <!-- npu="950" id9 -->
  - <term>Ascend 950PR&950DT系列产品</term>：`metadataOptional`的长度至少为`80 + B * N1 * J * 4`个INT32元素。
  <!-- end id9 -->

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <div style="overflow-x: auto;">
    <table style="table-layout: fixed; width: 1100px">
      <colgroup>
        <col style="width: 250px">
        <col style="width: 130px">
        <col style="width: 720px">
      </colgroup>
      <thead>
        <tr>
          <th>返回值</th>
          <th>错误码</th>
          <th>描述</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>ACLNN_ERR_PARAM_NULLPTR</td>
          <td>161001</td>
          <td>必选输入或梯度输出Tensor为空指针，或layoutSparsePattern=1时未传入metadataOptional。</td>
        </tr>
        <tr>
          <td class="merged-cell" rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
          <td class="merged-cell" rowspan="2">161002</td>
          <td>输入、输出、属性的数据类型、数据格式或取值不在支持范围内；layoutQ与layoutKv不一致。</td>
        </tr>
        <tr>
          <td>layoutSparsePattern、residualBlockMode、isConsistentTopk、winLeft/Right、blockShape不满足约束；layout为"TND"时未提供cuSeqLengthsQ/KvOptional；scaleValue非FLOAT32可表示有限值。</td>
        </tr>
        <tr>
          <td>ACLNN_ERR_RUNTIME_ERROR</td>
          <td>361001</td>
          <td>API内部调用NPU Runtime的接口异常。</td>
        </tr>
        <tr>
          <td>ACLNN_ERR_INNER_NULLPTR</td>
          <td>561103</td>
          <td>workspaceSize或executor为空指针，或梯度计算或输出拷贝操作返回空指针。</td>
        </tr>
      </tbody>
    </table>
  </div>

## aclnnGenericBlockSparseAttentionGrad

- **参数说明**

  <table><thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnGenericBlockSparseAttentionGradGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：`aclnnGenericBlockSparseAttentionGrad`默认非确定性实现，支持通过`aclrtSetSysParamOpt`开启确定性。请在查询工作区前调用`aclrtSetSysParamOpt(ACL_OPT_DETERMINISTIC, 1)`。切换模式后，须重新调用`aclnnGenericBlockSparseAttentionGradGetWorkspaceSize`获取工作区大小和执行器。
- MSA（kv2q）要求`layoutSparsePattern=1`、`residualBlockMode=0`、`maskType=1`。调用反向算子前，须先调用`aclnnGenericBlockSparseAttentionGradMetadata`生成`metadataOptional`。
- QSA（q2kv）要求`layoutSparsePattern=0`、`residualBlockMode=1`，`maskType`取0或1。`metadataOptional`和`attenMaskOptional`均须传入`nullptr`。

<!-- npu="950" id11 -->
- <term>Ascend 950PR&950DT系列产品</term>：当`layoutSparsePattern=1`且开启确定性计算时，单个KV块内的Q索引必须唯一。
<!-- end id11 -->

<!-- npu="A3,910b" id12 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：开启确定性计算后，MSA（kv2q）中重复的Q索引按出现次数累加。
  - MSA（kv2q）在确定性模式下比普通模式额外预留`4 * (C - 1) * Sq * (Nq / Nkv) * D`字节，用于存放FP32类型的dQ部分和。C为使用的AI Core数，Sq为Q的物理序列长度（`TND`取稀疏索引的Q维容量），Nq、Nkv为两侧头数，D为头维度。实际按`GetWorkspaceSize`返回值分配。
  - QSA（q2kv）在普通模式下为dK、dV各预留一份FP32累加空间。确定性模式按KV头分组，为dK、dV各预留`W`份部分和，额外占用`2 * (A(W * S) - A(S))`字节。`A(x)`将字节数向上对齐到256的倍数，`S = 4 * Tkv * Nkv * (16 * ceil(D / 16))`为单份大小。
    - 设`L = ceil(C / Nkv)`，则`W = ceil(Tq / ceil(Tq / L))`。`Tq`、`Tkv`为Q、KV的物理token总数（`TND`取张量第一维，`BNSD`、`BSND`取批次大小乘对应序列长度）。`W = 1`时这两项不增加。实际按`GetWorkspaceSize`返回值分配。
<!-- end id12 -->

- 参数query、key、value、dout、out、dQuery、dKey、dValue的数据类型应保持一致，支持FLOAT16和BFLOAT16；lse为FLOAT32，sparseBlockIdx、sparseBlockCount为INT32，cuSeqLengthsQOptional/cuSeqLengthsKvOptional为INT64，sequsedQOptional/sequsedKvOptional为INT32。
- layoutQ和layoutKv须相同，支持TND、BNSD、BSND。TND布局须传入对应的INT64 `(B+1,)` cuSeqLengths；BNSD/BSND布局下seqused须传nullptr。
- softmaxPrecision仅支持0；winLeft和winRight不使能时必须为-1；attenMaskOptional当前应传nullptr。
- scaleValue须为FLOAT32可表示的有限值（非NaN/Inf，且转float后仍有限），对`layoutSparsePattern=0`与`layoutSparsePattern=1`均生效。

**`layoutSparsePattern=1`：**

- 要求`residualBlockMode=0`、`maskType=1`，须先调用[aclnnGenericBlockSparseAttentionGradMetadata](../../generic_block_sparse_attention_grad_metadata/docs/aclnnGenericBlockSparseAttentionGradMetadata.md)生成INT32的`metadataOptional`；两次调用的`layoutSparsePattern`、`residualBlockMode`、`isConsistentTopk`须保持一致。
- HeadDim固定为128，N1/N2取值范围为[1,128]且N1≥N2、N1%N2=0；blockShapeX=1，blockShapeY≥128且为64的倍数。
- Softmax LSE在`TND`布局下的形状为`(T1,N1,1)`，在`BNSD`布局下的形状为`(B,N1,S1,1)`。

<!-- npu="950" id13 -->
- <term>Ascend 950PR&950DT系列产品</term>：`BSND`布局下的Softmax LSE形状为`(B,N1,S1,1)`。
<!-- end id13 -->

<!-- npu="A3,910b" id14 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：`BSND`布局下的Softmax LSE形状为`(B,S1,N1,1)`。
<!-- end id14 -->

- `sparseBlockIdx`第4维maxS1：**BNSD/BSND布局下必须等于`S1`**；**仅TND布局**允许大于等于`S1`方向的容量，且须≥`sparseBlockCount`中所有元素的最大值（TND各batch实际长度不同，容量需按最长样本预留）。

<!-- npu="950" id15 -->
- <term>Ascend 950PR&950DT系列产品</term>：`TND`布局下`sparseBlockIdx`的第3维`maxKvBlockCount`不能超过`ceilDiv(T2, blockShapeY)`。其中，`T2`为KV的token总数。
<!-- end id15 -->

**`layoutSparsePattern=0`：**

- 要求`residualBlockMode=1`、`maskType=0`（NONE）或`1`（CAUSAL）；`isConsistentTopk`支持false和true，两种取值均走通用计算路径。该排布不调用`aclnnGenericBlockSparseAttentionGradMetadata`接口，`metadataOptional`、`attenMaskOptional`须传nullptr。
- TND布局可选传入INT32 `(B,)` sequsedQOptional/sequsedKvOptional；BNSD/BSND布局下cuSeqLengths须传nullptr。
- 要求D在[1,256]，N1%N2=0、G=N1/N2≤256；blockShape=[1,Bs]，0<Bs≤baseKtile（G≤128时baseKtile为128，否则为64）。
- `sparseBlockIdx`为`(B,N2,maxQBlockCount,maxKvBlockCount)`，`sparseBlockCount`为`(B,N2,maxQBlockCount)`；`maxQBlockCount`是Q方向的索引容量，BNSD/BSND布局下等于`S1`，TND布局下须≥`ceil(T1/B)`且不小于每个batch的实际Q长度。`maxKvBlockCount`是每个Q token可保存的完整KV块数容量，取值为[1,INT32_MAX]。
- `sparseBlockCount`仅统计选中的完整可见KV块，不得超过`maxKvBlockCount`。当前Q token可见KV长度为`limit`：NONE时为实际KV长度，CAUSAL时为`max(0,min(klen,klen-qlen+q_index+1))`，其中`q_index`从0开始；有效块索引范围为`[0,floor(limit/blockShapeY))`。尾部不完整块不写入索引，由算子自动加入计算。
- 要求B、N1、N2为正数；value与key同shape，dout、out、dQuery与query同shape，dKey、dValue与key同shape；BNSD/BSND布局下lse的shape为(B,N1,S1)或(B,N1,S1,1)；TND布局下为(T1,N1)或(T1,N1,1)。必选张量不支持零维长度或负维度。
- cuSeqLengths、seqused、稀疏索引和计数的实际数值不在tiling阶段校验，调用方须保证符合上述语义。

### layout对应关系说明

sparseBlockIdx、sparseBlockCount的shape由layoutSparsePattern决定，当前layoutSparsePattern仅支持0和1。layoutQ为TND、BNSD或BSND时，稀疏索引均保留batch维。

| layoutSparsePattern | sparseBlockIdx | sparseBlockCount | 描述 |
| :--- | :--- | :--- | :--- |
| 0 | [batch, numKeyValueHeads, maxQBlockCount, maxKvBlockCount] | [batch, numKeyValueHeads, maxQBlockCount] | 同一个Group中的qHead共享sparsePattern；表示每个Q块选择了哪些KV块 |
| 1 | [batch, numKeyValueHeads, maxKvBlockCount, maxQBlockCount] | [batch, numKeyValueHeads, maxKvBlockCount] | 同一个Group中的qHead共享sparsePattern；表示每个KV块选择了哪些Q块 |
| 2 | [batch, headNum, maxQBlockCount, maxKvBlockCount] | [batch, headNum, maxQBlockCount] | 同一个Group中的qHead有独立的sparsePattern；表示每个Q块选择了哪些KV块 |
| 3 | [batch, headNum, maxKvBlockCount, maxQBlockCount] | [batch, headNum, maxKvBlockCount] | 同一个Group中的qHead有独立的sparsePattern；表示每个KV块选择了哪些Q块 |
| 4 | [numKeyValueHeads, totalQBlocks, maxKvBlockCount] | [numKeyValueHeads, totalQBlocks] | 同一个Group中的qHead共享sparsePattern；表示每个Q块选择了哪些KV块 |
| 5 | [numKeyValueHeads, totalKBlocks, maxQBlockCount] | [numKeyValueHeads, totalKBlocks] | 同一个Group中的qHead共享sparsePattern；表示每个KV块选择了哪些Q块 |
| 6 | [headNum, totalQBlocks, maxKvBlockCount] | [headNum, totalQBlocks] | 同一个Group中的qHead有独立的sparsePattern；表示每个Q块选择了哪些KV块 |
| 7 | [headNum, totalKBlocks, maxQBlockCount] | [headNum, totalKBlocks] | 同一个Group中的qHead有独立的sparsePattern；表示每个KV块选择了哪些Q块 |

其中，batch、headNum、numKeyValueHeads分别对应B、N1、N2；totalQBlocks、totalKBlocks分别为各batch按存储长度分块后的Q块、KV块总数。`layoutSparsePattern=1`时，maxQBlockCount、maxKvBlockCount分别表示Q块、KV块维度的容量；blockShapeX=1时，maxQBlockCount对应maxS1（BNSD/BSND时必须等于S1；TND时须不小于sparseBlockCount中所有元素的最大值），maxKvBlockCount为ceilDiv(maxS2,blockShapeY)（BNSD/BSND时为ceilDiv(S2,blockShapeY)）。

## 调用示例

以下示例演示`layoutSparsePattern=1`时的`aclnnGenericBlockSparseAttentionGradMetadata`与`aclnnGenericBlockSparseAttentionGrad`接口调用。`layoutSparsePattern=0`时不调用`aclnnGenericBlockSparseAttentionGradMetadata`接口，须按“约束说明”配置参数。具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

示例默认使用非确定性模式。运行时传入`--deterministic`可开启确定性计算。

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

    // 单个KV块选中全部Q token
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

    // 1) aclnnGenericBlockSparseAttentionGradMetadata
    uint64_t metaWsSize = 0;
    aclOpExecutor *metaExecutor = nullptr;
    ret = aclnnGenericBlockSparseAttentionGradMetadataGetWorkspaceSize(
        idx, cnt, nullptr, nullptr, nullptr, nullptr, S1, S2, N1, N2, D, blockShape, qLayout, kvLayout, 1, maskType, 0,
        -1, -1, 0, 0, metadata, &metaWsSize, &metaExecutor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnGenericBlockSparseAttentionGradMetadataGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    void *metaWs = nullptr;
    if (metaWsSize > 0) {
        ret = aclrtMalloc(&metaWs, metaWsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    ret = aclnnGenericBlockSparseAttentionGradMetadata(metaWs, metaWsSize, metaExecutor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGenericBlockSparseAttentionGradMetadata failed. ERROR: %d\n", ret); return ret);

    // 2) Grad
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    ret = aclnnGenericBlockSparseAttentionGradGetWorkspaceSize(
        q, k, v, dout, out, lse, idx, cnt, metadata, nullptr, nullptr, nullptr, nullptr, nullptr, blockShape,
        qLayout, kvLayout, 1, scaleValue, maskType, 0, -1, -1, 0, 0, dq, dk, dv, &workspaceSize, &executor);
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
