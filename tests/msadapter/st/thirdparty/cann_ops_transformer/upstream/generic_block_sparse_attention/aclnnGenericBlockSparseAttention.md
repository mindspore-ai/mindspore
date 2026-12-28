# aclnnGenericBlockSparseAttention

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

- **接口功能**：GenericBlockSparseAttention稀疏注意力计算，支持沿着S轴任意粒度的块稀疏模式，通过sparseBlockIdx指定每个Q块选择的KV块，sparseBlockCount指定每个Q块保留的KV块数量，实现高效的稀疏注意力计算。须先调用aclnnGenericBlockSparseAttentionMetadata生成metadata。

- **计算公式**：稀疏块大小：$blockShapeX \times blockShapeY$

  $$
  attentionOut = Softmax(scaleValue \cdot query \cdot key_{sparse}^{T} + atten\_mask) \cdot value_{sparse}
  $$

  输入排布由layoutQ、layoutKv指定。支持的布局组合为TND/PA_BBND、TND/PA_BNBD、TND/TND、BSND/BSND、BNSD/BNSD、BSND/PA_BBND、BNSD/PA_BBND、BSND/PA_BNBD和BNSD/PA_BNBD，适用范围见[产品差异约束](#产品差异约束)。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnGenericBlockSparseAttentionGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnGenericBlockSparseAttention"接口执行计算。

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
  bool               isConsistentTopk,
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

- **参数说明**

  表格中shape变量含义见<a href="#基准说明">基准说明</a>。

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
      <td>公式中的query。</td>
      <td>layoutQ支持TND、BSND或BNSD，适用范围见<a href="#产品差异约束">产品差异约束</a>。其他layout的shape见<a href="#layout对应关系说明">layout对应关系说明</a>。</td>
      <td>FLOAT16、BFLOAT16、FLOAT8_E4M3FN、INT8、FLOAT4_E2M1</td>
      <td>ND</td>
      <td>TND: [totalQTokens,headNum,headDim]；BSND: [B,Sq,headNum,headDim]；BNSD: [B,headNum,Sq,headDim]。</td>
      <td>×</td>
    </tr>
    <tr>
      <td>key</td>
      <td>输入</td>
      <td>公式中的key。</td>
      <td>可作为原始Key或Paged KV Cache。layoutKv支持"PA_BBND"、"PA_BNBD"、"TND"、"BSND"或"BNSD"，适用范围见<a href="#产品差异约束">产品差异约束</a>。其余layout及原始KV的shape见<a href="#layout对应关系说明">layout对应关系说明</a>、<a href="#paged-attention相关说明">Paged Attention相关说明</a>；dim0非连续见<a href="#其他约束">其他约束</a>。</td>
      <td>FLOAT16、BFLOAT16、FLOAT8_E4M3FN、INT8、FLOAT4_E2M1</td>
      <td>ND</td>
      <td>PA_BBND: [numBlocks,blockSize,numKeyValueHeads,headDim]；PA_BNBD: [numBlocks,numKeyValueHeads,blockSize,headDim]；TND: [Tkv,numKeyValueHeads,headDim]；BSND: [B,Sk,numKeyValueHeads,headDim]；BNSD: [B,numKeyValueHeads,Sk,headDim]。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>value</td>
      <td>输入</td>
      <td>公式中的value。</td>
      <td>可作为原始Value输入或Paged KV Cache输入，shape与key一致。layoutKv支持"PA_BBND"、"PA_BNBD"、"TND"、"BSND"或"BNSD"，适用范围见<a href="#产品差异约束">产品差异约束</a>。</td>
      <td>FLOAT16、BFLOAT16、FLOAT8_E4M3FN、INT8、FLOAT4_E2M1</td>
      <td>ND</td>
      <td>与key一致</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sparseBlockIdx</td>
      <td>输入</td>
      <td>稀疏块索引数组，指定每个Q块选择的KV块索引。</td>
      <td>取值须为合法KV块索引（TND按cu存储长度、BSND/BNSD按shape容量分块）；无效位置可用-1填充，有效值须落在前sparseBlockCount个位置。详细参考<a href="#layout对应关系说明">layout对应关系说明</a>。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>[numKeyValueHeads, totalQBlocks, maxKvBlockCount]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sparseBlockCount</td>
      <td>输入</td>
      <td>每个Q块实际选择的KV块数量。</td>
      <td>详细参考<a href="#layout对应关系说明">layout对应关系说明</a>。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>[numKeyValueHeads, totalQBlocks]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>metadataOptional</td>
      <td>输入</td>
      <td>AI CPU算子aclnnGenericBlockSparseAttentionMetadata的分核结果。</td>
      <td>
        必须传入。由aclnnGenericBlockSparseAttentionMetadata生成，每次调用须重新生成。
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(1024,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>attenMaskOptional</td>
      <td>输入</td>
      <td>公式中的atten_mask。</td>
      <td>
        详见<a href="#掩码说明">掩码说明</a>。<br>
        maskType=0/1：必须传入nullptr。<br>
        maskType=3（Union）：必须传入INT32 exactMask，shape为[kvHeads, dim1, U×blockShapeY]，dim1与稀疏第二维（容量）一致。
        每个INT32的bit <code>i</code>（低位起，i&lt;unionSize）表示组内第i个Q对该KV列是否可见。
      </td>
      <td>BOOL、INT32</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>qDequantScaleOptional</td>
      <td>输入</td>
      <td>query的反量化缩放因子。</td>
      <td>INT8量化（quantType=7）必传，要求FLOAT32、连续存储、有限且大于0。INT8场景：TND：[Tq,qHeadNum]；BSND：[B,Sq,qHeadNum]；BNSD：[B,qHeadNum,Sq]。A8C8（quantType=6）须传E8M0，shape见A8C8量化契约；quantType=0/5/8传入nullptr。A4C4（quantType=4）必传FLOAT8_E8M0，shape见<a href="#a4c4quanttype4">A4C4</a>量化参数说明。</td>
      <td>FLOAT32（INT8）或FLOAT8_E8M0（A8C8/A4C4）</td>
      <td>ND</td>
      <td>INT8：TND：[Tq,qHeadNum]；BSND：[B,Sq,qHeadNum]；BNSD：[B,qHeadNum,Sq]；A8C8见量化契约A4C4：<a href="#a4c4quanttype4">A4C4</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>kDequantScaleOptional</td>
      <td>输入</td>
      <td>key的反量化缩放因子。</td>
      <td>INT8量化（quantType=7）必传，要求FLOAT32、有限且大于0。PA_BBND/PA_BNBD下仅物理页轴（首轴）允许非连续，页内各轴须连续；TND/BSND/BNSD须连续存储。INT8场景：PA_BBND/PA_BNBD：[numBlocks,kvHeadNum,128]；TND：[kvHeadNum,Tkv]；BSND/BNSD：[B,kvHeadNum,Sk]。A8C8（quantType=6）须传E8M0，shape见A8C8量化契约；quantType=0/5传入nullptr。<br>A8C4（quantType=8）须传独立的BFLOAT16 K scale，每token、每KV head、每16个D元素一份。A4C4（quantType=4）必传FLOAT8_E8M0，shape见<a href="#a4c4quanttype4">A4C4</a>量化参数说明。</td>
      <td>FLOAT32（INT8）或FLOAT8_E8M0（A8C8/A4C4）或BFLOAT16（A8C4）</td>
      <td>ND</td>
      <td>INT8：PA_BBND/PA_BNBD：[numBlocks,kvHeadNum,128]；TND：[kvHeadNum,Tkv]；BSND/BNSD：[B,kvHeadNum,Sk]；A8C8见量化契约A4C4：<a href="#a4c4quanttype4">A4C4</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>vDequantScaleOptional</td>
      <td>输入</td>
      <td>value的反量化缩放因子。</td>
      <td>INT8量化（quantType=7）必传，要求FLOAT32、有限且大于0。PA布局下仅KV head轴（首轴）允许非连续，其余轴须连续；非PA布局须连续存储。INT8场景：[kvHeadNum,D]。A8C8（quantType=6）须传E8M0，shape见A8C8量化契约；quantType=0/5传入nullptr。<br>A8C4（quantType=8）须传独立的BFLOAT16 V scale，布局与K scale相同。A4C4（quantType=4）必传FLOAT8_E8M0，shape见<a href="#a4c4quanttype4">A4C4</a>量化参数说明。</td>
      <td>FLOAT32（INT8）或FLOAT8_E8M0（A8C8/A4C4）或BFLOAT16（A8C4）</td>
      <td>ND</td>
      <td>INT8：[kvHeadNum,D]；A8C8见量化契约A4C4：<a href="#a4c4quanttype4">A4C4</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>pQuantScaleOptional</td>
      <td>输入</td>
      <td>quantType=6/7时P的量化系数。</td>
      <td>INT8量化（quantType=7）必传，要求FLOAT32、连续存储、有限且大于0。INT8场景：FLOAT32 [1]。A8C8（quantType=6）的P scale为可选FLOAT32 [1]，缺省16.0；quantType=0/4/5/8传入nullptr。</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>INT8：[1]；A8C8见量化契约</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cuSeqLengthsQOptional</td>
      <td>输入</td>
      <td>描述每个Batch对应的query序列长度，以前缀和形式存储。</td>
      <td>
        可选输入，用于变长序列场景。
        <ul>
          <li>layoutQ为TND时必须传入。</li>
          <li>layoutQ为BNSD/BSND时：不使用该输入，建议传入nullptr；实际长度由必传的sequsedQ指定。</li>
          <li>TND布局下，元素为存储长度前缀和：第0个元素为0，最后一个元素等于totalQTokens，后一个元素须≥前一个元素；相邻差分得到各batch的<strong>存储长度</strong> qStorageLen_i，且满足 Σ qStorageLen_i = totalQTokens。</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>ND</td>
      <td>(B+1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cuSeqLengthsKvOptional</td>
      <td>输入</td>
      <td>描述每个Batch对应的key/value序列长度，以前缀和形式存储。</td>
      <td>
        可选输入，用于变长序列场景。
        <ul>
          <li>layoutKv为TND时必须传入。</li>
          <li>layoutKv为PA_BBND/PA_BNBD时不传（须为nullptr）。</li>
          <li>layoutKv为BNSD/BSND时：不使用该输入，建议传入nullptr；实际长度由必传的sequsedKv指定。</li>
          <li>TND布局下，元素为存储长度前缀和：第0个元素为0，最后一个元素等于各batch KV存储长度之和，后一个元素须≥前一个元素。</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>ND</td>
      <td>(B+1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sequsedQOptional</td>
      <td>输入</td>
      <td>各batch中query的实际序列长度。</td>
      <td>
        <ul>
          <li>TND下不指定实际长度可传入nullptr，表示与cuSeqLengthsQOptional差分得到的存储长度相同；BSND/BNSD下必须传入sequsedQ，不使用cu差分。</li>
          <li>传入时shape为(B,)，每个元素须≥0；TND下须≤对应batch的cu存储长度，BSND/BNSD下须≤Sq。与cu并存时的双长度语义见<a href="#其他约束">其他约束</a>。</li>
        </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sequsedKvOptional</td>
      <td>输入</td>
      <td>各batch中kv的实际序列长度。</td>
      <td>
        <ul>
          <li>layoutKv为BSND/BNSD时必须传入，实际长度须在[0,Sk]内。</li>
          <li>layoutKv为PA_BBND/PA_BNBD时必须传入，shape为(B,)，每个元素须≥0。</li>
          <li>layoutKv为TND时：不指定实际长度可传入nullptr，表示与cuSeqLengthsKvOptional差分得到的存储长度相同；传入时shape为(B,)，每个元素须≥0且≤对应batch的cu存储长度。与cu并存时的双长度语义见<a href="#其他约束">其他约束</a>。</li>
        </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>blockTableOptional</td>
      <td>输入</td>
      <td>Block表用于PagedAttention。</td>
      <td>layoutKv为PA_BBND/PA_BNBD时必须传入此参数；非PA_BBND/PA_BNBD必须传入nullptr。详见<a href="#paged-attention相关说明">Paged Attention相关说明</a>。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B, maxNumBlocksPerBatch)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>blockShape</td>
      <td>输入</td>
      <td>代表稀疏块形状数组。</td>
      <td>稀疏块形状[blockShapeX, blockShapeY]。非union为[1,Y]；union（maskType=3）为[X,Y]（X 为 2 至 16 的偶数，且 X × groupSize ≤ 128）。blockShapeY的取值范围见表后说明。A4C4（quantType=4）使用[1,Y]，Y∈{4,8,16,32,64,128}。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQ</td>
      <td>输入</td>
      <td>代表输入query的数据排布格式。</td>
      <td>当前支持"TND"、"BNSD"、"BSND"，详见<a href="#layout对应关系说明">layout对应关系说明</a>。支持"TND"、"BSND"和"BNSD"，适用范围见<a href="#产品差异约束">产品差异约束</a>。</td>
      <td>String</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKv</td>
      <td>输入</td>
      <td>代表输入key、value的数据排布格式。</td>
      <td>当前支持"TND"、"BNSD"、"BSND"、"PA_BBND"、"PA_BNBD"，详见<a href="#layout对应关系说明">layout对应关系说明</a>。当前支持"PA_BBND"、"PA_BNBD"、"TND"、"BSND"和"BNSD"，适用范围见<a href="#产品差异约束">产品差异约束</a>。</td>
      <td>String</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutSparsePattern</td>
      <td>输入</td>
      <td>代表输入的sparseBlockIdx、sparseBlockCount的数据排布格式。</td>
      <td>当前仅支持取"4"，详细参考<a href="#layout对应关系说明">layout对应关系说明</a>。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleValue</td>
      <td>输入</td>
      <td>公式中的scale，代表缩放系数。</td>
      <td>一般设置为D^-0.5；传0时算子内按1/√D处理。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maskType</td>
      <td>输入</td>
      <td>表示attention计算中的掩码类型。</td>
      <td>
        取值0~5，含义见<a href="#掩码说明">掩码说明</a>。<br>
        当前支持0（非因果）、1（causal）。模式3（Union exactMask）的适用范围见表后说明。
        适用范围见<a href="#产品差异约束">产品差异约束</a>。
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantType</td>
      <td>输入</td>
      <td>代表采用的量化手段。</td>
      <td>量化类型：0为非量化；4为A4C4（MXFP4 CX）；5为常规FP8；6为A8C8；7为INT8；8为A8C4。1、2、3为预留值，当前不支持。各产品支持的取值见表后说明。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax</td>
      <td>输入</td>
      <td>MXFP4 CX量化时传入的自定义量化量程。</td>
      <td>A4C4（quantType=4）中，0表示默认CX=6，显式值须有限且在[6,12]范围内；其他模式须为0。</td>
      <td>double</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>softmaxPrecision</td>
      <td>输入</td>
      <td>Softmax计算采取的精度级别。</td>
      <td>
        控制online softmax阶段以及rescale阶段运算使用的数据类型。取值0或1：
        <ul>
          <li>0：online softmax和rescale全部采取FLOAT32，适合追求计算精度的场景。</li>
          <li>1：混合精度；online softmax采取FLOAT16/BFLOAT16（与attentionOut相同），rescale采取FLOAT32，online softmax阶段可能数值溢出。</li>
        </ul>
        A8C8（quantType=6）仅支持0，使用FLOAT32 S及Softmax，显式传入1会报错；P仍按p_quant_scale量化为FP8。各精度模式的适用范围见<a href="#产品差异约束">产品差异约束</a>。
       INT8（quantType=7）要求softmaxPrecision=0。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>winLeft</td>
      <td>输入</td>
      <td>滑窗attention场景下，滑窗需要向前包含多少个token。</td>
      <td>用于滑窗attention；不使能时必须为-1，需与maskType配合，见<a href="#掩码说明">掩码说明</a>。当前只支持传入-1。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>winRight</td>
      <td>输入</td>
      <td>滑窗attention场景下，滑窗需要向后包含多少个token。</td>
      <td>用于滑窗attention；不使能时必须为-1，需与maskType配合，见<a href="#掩码说明">掩码说明</a>。当前只支持传入-1。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>returnSoftmaxlse</td>
      <td>输入</td>
      <td>是否使能softmaxLse输出的标志位。</td>
      <td>
        非量化（quantType=0）、A4C4（quantType=4）、INT8（quantType=7），以及高精FP8（含常规和Union，quantType=5、softmaxPrecision=0、D=128）、A8C8（quantType=6）和A8C4（quantType=8）支持0或1；常规低精FP8（quantType=5、softmaxPrecision=1）仅支持0。
        <ul>
          <li>0：表示不输出softmaxLse，softmaxLseOptional须传入nullptr</li>
          <li>1：表示输出softmaxLse，softmaxLseOptional必传</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>residualBlockMode</td>
      <td>输入</td>
      <td>表示KV序列以blockShapeY为单位进行稀疏后，末尾块的状态。</td>
      <td>支持0或1（union仅支持0）。0代表末尾块是否参与运算由sparseBlockIdx传入的值决定，1表示尾部不完整块必定参与运算，但必定不包含在sparseBlockIdx中。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>isConsistentTopk</td>
      <td>输入</td>
      <td>前置算子进行稀疏块选择时，同一batch同一head内每个Q块选择的KV块最大数量是否一致。</td>
      <td>仅支持0或1。0代表不一致，1代表一致。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>attentionOut</td>
      <td>输出</td>
      <td>计算输出，shape与query一致；非量化时数据类型与query一致，量化时由调用方指定FLOAT16或BFLOAT16输出。</td>
      <td>shape与query保持一致；非量化时数据类型与query一致，量化时输出为FLOAT16或BFLOAT16。layoutQ支持TND、BSND或BNSD，适用范围见<a href="#产品差异约束">产品差异约束</a>。</td>
      <td>FLOAT16、BFLOAT16（INT8/FP8输入时由本tensor指定）</td>
      <td>ND</td>
      <td>与query一致</td>
      <td>√</td>
    </tr>
    <tr>
      <td>softmaxLseOptional</td>
      <td>输出</td>
      <td>Softmax计算的log-sum-exp中间结果。</td>
      <td>Softmax的log-sum-exp结果。非量化（quantType=0）、A4C4（quantType=4）、INT8（quantType=7），以及高精FP8（含常规和Union，quantType=5、softmaxPrecision=0、D=128）、A8C8（quantType=6）和A8C4（quantType=8）支持输出。returnSoftmaxlse=1时必传FLOAT32 Tensor，shape为TND：[Tq,qHeadNum,1]，BSND/BNSD：[B,qHeadNum,Sq,1]；returnSoftmaxlse=0时传入nullptr。常规低精FP8（quantType=5、softmaxPrecision=1）不支持输出LSE。</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>3或4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="A3,910b" id7 -->
  - <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>：
    - `quantType`支持0（非量化）和7（INT8全量化）。
    - 非量化场景下，blockShapeY支持1、2、4、8、16、32、64、128，maskType另支持3（Union）。
  <!-- end id7 -->
  <!-- npu="950" id8 -->
  - <term>Ascend 950PR&950DT系列产品</term>：
    - `quantType`支持0（非量化）、4（A4C4）、5（FP8）、6（A8C8）和8（A8C4）。
    - 非Union的非量化和常规FP8场景下，blockShapeY支持1～128的任意整数。Union（maskType=3）采用`blockShape=[X,Y]`（X 为 2 至 16 的偶数，`1≤Y≤128`）。A8C8仅支持符合完整tile条件的`blockShape=[1,Y]`（Y为4、8、16、32、64或128），不支持Union。
  <!-- end id8 -->
  <!-- npu="950,A3,910b" id9 -->
  - returnSoftmaxlse：非量化（quantType=0）、A4C4（quantType=4）、<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term> INT8（quantType=7）和 <term>Ascend 950PR&950DT系列产品</term> A8C4（quantType=8）支持0或1；<term>Ascend 950PR&950DT系列产品</term> 高精FP8（含常规和Union，quantType=5、softmaxPrecision=0、D=128）支持0或1；<term>Ascend 950PR&950DT系列产品</term> 常规低精FP8（quantType=5、softmaxPrecision=1）仅支持0。A8C8（quantType=6）支持可选FLOAT32 LSE输出。
  <!-- end id9 -->

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 280px">
  <col style="width: 90px">
  <col style="width: 785px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>query、key、value、sparseBlockIdx、sparseBlockCount、metadataOptional或attentionOut等必传参数为空指针。<br>layoutKv为PA_BBND或PA_BNBD时，blockTableOptional为空指针。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>layout、maskType、blockShape、softmaxPrecision、quantType、returnSoftmaxlse、layoutSparsePattern、residualBlockMode、isConsistentTopk等与约束不匹配。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>内部算子返回空指针，例如输出拷贝失败。</td>
    </tr>
  </tbody>
  </table>

## aclnnGenericBlockSparseAttention

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 168px">
  <col style="width: 128px">
  <col style="width: 854px">
  </colgroup>
  <thead>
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnGenericBlockSparseAttentionGetWorkspaceSize获取。</td>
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

  返回aclnnStatus状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

### 产品差异约束

<!-- npu="950" id22 -->
- <term>Ascend 950PR&950DT系列产品</term>的A4C4（quantType=4）：D=192/256，blockShape=[1,Y]，Y∈{4,8,16,32,64,128}，GQA分组大小1～16，maskType=0/1、residualBlockMode=0/1、softmaxPrecision=0。Q/K/V使用FLOAT4_E2M1，scale为E8M0，输出FLOAT16/BFLOAT16，可选输出FLOAT32 LSE。详见[A4C4接口约束](#a4c4quanttype4)。
<!-- end id22 -->
<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT系列产品</term>非量化FLOAT16/BFLOAT16场景：`headDim`支持1～256的任意值；`layoutQ/layoutKv`支持`TND/PA_BBND`、`TND/PA_BNBD`、`TND/TND`、`BSND/BSND`、`BNSD/BNSD`、`BSND/PA_BBND`、`BNSD/PA_BBND`、`BSND/PA_BNBD`和`BNSD/PA_BNBD`，不支持其他组合；`maskType`支持0（非因果）、1（causal）和3（union）；非union时`blockShape=[1,Y]`（`1≤Y≤128`），union时`blockShape=[X,Y]`（`unionSize`取自`blockShape[0]`，支持2至16的偶数）；`residualBlockMode`支持0或1（union仅支持0）。
- <term>Ascend 950PR&950DT系列产品</term> Union（`maskType=3`）仅支持 `quantType=0`（FLOAT16/BFLOAT16非量化）和 `quantType=5`（FP8）。Q支持 `TND`、`BSND`、`BNSD`，分页K/V支持 `PA_BBND` 和 `PA_BNBD`，非分页K/V使用与Q相同的布局；`blockShape=[X,Y]`（X 为 2 至 16 的偶数，`1≤Y≤128`），`residualBlockMode=0`，`isConsistentTopk=false`；须传入INT32 exactMask。FP8 Union另要求 `headDim=128`；分页KV下另要求 `Y` 整除页大小128（`Y∈{1,2,4,8,16,32,64,128}`）。稀疏张量的group轴按batch顺序拼接，每个batch按实际Q长度每X个token分一组。
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8（`quantType=5`）要求 `headDim=128`、`maskType=1`、`residualBlockMode=0`、`blockShape=[1,Y]`（`1≤Y≤128`）。
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8（`quantType=5`、`maskType=1`）高精模式（`softmaxPrecision=0`）仅支持 `headDim=128` 和 `1≤groupSize≤16`。Q/KV支持 `TND/TND`、`BSND/BSND`、`BNSD/BNSD`，以及上述三种Q布局分别搭配 `PA_BBND` 或 `PA_BNBD`。`returnSoftmaxlse` 支持0或1。低精模式（`softmaxPrecision=1`）仅支持 `TND/PA_BBND`，且关闭LSE。
<!-- end id10 -->
<!-- npu="A3,910b" id11 -->
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>非量化FLOAT16/BFLOAT16场景：`headDim`支持1～256的任意值；`layoutQ/layoutKv`支持`TND/PA_BBND`、`TND/PA_BNBD`、`TND/TND`、`BSND/BSND`、`BNSD/BNSD`、`BSND/PA_BBND`、`BNSD/PA_BBND`、`BSND/PA_BNBD`和`BNSD/PA_BNBD`；`blockShape=[1,Y]`，Y支持1、2、4、8、16、32、64、128；`maskType`支持0（非因果）、1（causal）和3（union，见下方Union约束）；`residualBlockMode`支持0或1。TND KV须传入`cuSeqLengthsKvOptional`，dense Q/K/V按对应布局连续存储；causal模式下各batch须满足实际KV长度不小于实际Q长度。
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term> Union（`maskType=3`）支持 `quantType=0`（FP16/BF16 非量化）和 `quantType=7`（INT8 全量化）。其中，非量化要求 `residualBlockMode=0`、`blockShape=[X,Y]`（X 为 2 至 16 的偶数），Y 支持 1、2、4、8、16、32、64、128，GQA 分组大小与 `blockShapeX` 的乘积须不大于 128，支持 TND、BSND、BNSD 的同布局 dense KV，以及页大小为 128 的 PA_BBND、PA_BNBD 分页 KV；INT8 全量化要求 `residualBlockMode=0`、`isConsistentTopk=false`，`headDim` 支持 128、192、256，`blockShape=[X,Y]`（X 为 2 至 16 的偶数，Y 支持 4、8、16、32、64、128），GQA 分组大小不得超过 16，且与 X 的乘积不得超过 128，支持 TND、BSND、BNSD 的同布局 dense KV，以及页大小为 128 的 PA_BBND、PA_BNBD 分页 KV。Union 须传 INT32 exactMask。
<!-- end id11 -->
<!-- npu="950,A3,910b" id12 -->
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8量化要求 `headDim=128`、`maskType=1`、`residualBlockMode=0`、`blockShape=[1,Y]`（`1≤Y≤128`）。
- <term>Ascend 950PR&950DT系列产品</term> `A8C8`（`quantType=6`）使用Q32/KV512或Q64/KV256完整tile路径：Q为TND/`BSND`/BNSD，KV为同布局dense或`PA_BBND`/`PA_BNBD`（页大小128），D=192/256且blockShape=[1,4/8/16/32/64/128]，groupSize=1～64，softmaxPrecision=0（FLOAT32 S），可选输出FLOAT32 LSE；D128不支持。完整条件见`A8C8`量化契约，`residualBlockMode=0/1`，不满足完整tile条件直接报不支持。
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8（quantType=5，maskType≠3）：`headDim`仅支持128，`maskType=1`、`residualBlockMode=0`、`blockShape=[1,Y]`（`1≤Y≤128`）。FP8 Union见上条Union约束；Union不支持 `quantType=6`。
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8（`quantType=5`、`maskType=1`）高精模式（`softmaxPrecision=0`）仅支持 `headDim=128` 和 `1≤groupSize≤16`。Q/KV支持 `TND/TND`、`BSND/BSND`、`BNSD/BNSD`，以及上述三种Q布局分别搭配 `PA_BBND` 或 `PA_BNBD`。`returnSoftmaxlse` 支持0或1。低精模式（`softmaxPrecision=1`）仅支持 `TND/PA_BBND`，且关闭LSE。
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>的INT8全量化场景：`quantType=7`，Q/K/V的数据类型为INT8；`headDim`为1～256，Q head数必须是KV head数的整数倍，分组大小为1～128；Q支持TND、BSND、BNSD，KV为与Q相同的非PA布局或PA_BBND/PA_BNBD；PA的`blockSize=128`；`blockShape=[1,Y]`，Y为1、2、4、8、16、32、64、128；`maskType=0/1`、`residualBlockMode=0/1`、`softmaxPrecision=0`。mode=1隐式追加可见范围末尾的不完整块，不占用topK及`sparseBlockCount`。
<!-- end id12 -->
<!-- npu="950,A3,910b" id13 -->
- 稀疏索引最后一维容量：<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>非量化和INT8全量化支持1～INT32_MAX，<term>Ascend 950PR&950DT系列产品</term>非量化FLOAT16/BFLOAT16、A8C8及常规FP8（含FP8 Union）支持1～INT32_MAX；容量均须不小于稀疏块有效计数的最大值。
<!-- end id13 -->
<!-- npu="950,A3,910b" id14 -->
- `quantType`：<term>Ascend 950PR&950DT系列产品</term>支持0（非量化）、5（FP8量化）、6（A8C8）或8（A8C4）；<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>支持0（非量化）或7（INT8全量化）。
<!-- end id14 -->
<!-- npu="950,A3,910b" id15 -->
- `softmaxPrecision`：<term>Ascend 950PR&950DT系列产品</term>非Union场景（maskType=0/1）下，非量化FLOAT16/BFLOAT16支持0或1，quantType=5的FP8量化场景支持0或1，`A8C8`仅支持0（FLOAT32 S/Softmax），显式传入1会报错；Union场景（maskType=3）下，非量化与FP8量化均仅支持0；<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>非Union场景下FLOAT16支持0或1，BFLOAT16仅支持0，Union场景（maskType=3）下仅支持0。
<!-- end id15 -->
<!-- npu="A3,910b" id16 -->
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>非量化场景支持在上述布局组合及`residualBlockMode=0`或1时输出LSE。
<!-- end id16 -->

### 基准说明

资料中，常见字段释义如下：

| 命名 | 含义 |
| :---: | :--- |
| B | Batch Size，输入样本批量大小 |
| S | Sequence Length，序列长度 |
| H | Head Size，hidden层大小 |
| N | Head Num，多头数 |
| D | Head Dim，head维度，且满足D=H/N |
| T | 所有Batch序列长度的累加和 |
| totalQTokens | query的T |
| totalKTokens | key的T |
| totalVTokens | value的T |
| headNum | query的N |
| numKeyValueHeads | key/value的N |
| headDim | D |
| batch | B |
| maxQSeqLength | query在BNSD/BSND下的S |
| maxKvSeqLength | key/value在BNSD/BSND下的S |
| numBlocks | Paged KV Cache的物理页数 |
| blockSize | 每一页容纳的token数 |
| maxNumBlocksPerBatch | blockTable第二维，须≥ceilDiv(maxKvSeqLength, blockSize) |
| qStorageLen_i | cuSeqLengthsQ前缀和差分得到的各batch存储长度 |
| totalQBlocks | 非Union的TND路径按Q存储长度分块，$\sum_i \mathrm{ceilDiv}(qStorageLen_i, blockShapeX)$。Union（`maskType=3`）实际组数$G=\sum_i \mathrm{ceilDiv}(qEffectiveLen_i, blockShapeX)$；`sparseBlockIdx`/`sparseBlockCount`/`exactMask` 第二维为容量，须满足$G\le\mathrm{dim1}$；有效组须从前部按batch顺序紧密排布。 |
| totalKBlocks | 按存储长度分块后的KV块总数，即$\sum_i \mathrm{ceilDiv}(kvStorageLen_i, blockShapeY)$ |
| maxKvBlockCount | sparseBlockIdx最后一维，须不小于sparseBlockCount中所有元素的最大值，容量上限见<a href="#产品差异约束">产品差异约束</a> |
| blockShapeX / blockShapeY | 稀疏块在Q方向、KV方向的块大小 |

### layout对应关系说明

| layoutQ | layoutKv | 描述 |
| --- | --- | --- |
| TND | TND | 原始KV，各batch的存储序列拼接。 |
| TND | PA_BBND | 分页KV，缓存按[numBlocks,blockSize,kvHeadNum,D]排布。 |
| TND | PA_BNBD | 分页KV，缓存按[numBlocks,kvHeadNum,blockSize,D]排布。 |
| BSND | PA_BBND | Q为[B,Sq,qHeadNum,D]，KV使用分页缓存。 |
| BNSD | PA_BBND | Q为[B,qHeadNum,Sq,D]，KV使用分页缓存。 |
| BSND | PA_BNBD | Q为[B,Sq,qHeadNum,D]，KV缓存按[numBlocks,kvHeadNum,blockSize,D]排布。 |
| BNSD | PA_BNBD | Q为[B,qHeadNum,Sq,D]，KV缓存按[numBlocks,kvHeadNum,blockSize,D]排布。 |
| BSND | BSND | 原始KV，Q/K/V均按[B,S,N,D]排布。 |
| BNSD | BNSD | 原始KV，Q/K/V均按[B,N,S,D]排布。 |

适用范围见[产品差异约束](#产品差异约束)，不支持其他布局组合。

query、attentionOut的shape由layoutQ决定：

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 160px">
  <col style="width: 815px">
  <col style="width: 180px">
  </colgroup>
  <thead>
    <tr>
      <th>layoutQ</th>
      <th>shape</th>
      <th>当前支持</th>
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

sparseBlockIdx、sparseBlockCount的shape由layoutSparsePattern决定，当前layoutSparsePattern值仅支持传4。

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
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0</td>
      <td>[batch, numKeyValueHeads, maxQBlockCount, maxKvBlockCount]</td>
      <td>[batch, numKeyValueHeads, maxQBlockCount]</td>
      <td><ul><li>同一个Group中的qHead共享sparsePattern</li><li>表示每个Q块选择了哪些KV块</li></ul></td>
    </tr>
    <tr>
      <td>1</td>
      <td>[batch, numKeyValueHeads, maxKvBlockCount, maxQBlockCount]</td>
      <td>[batch, numKeyValueHeads, maxKvBlockCount]</td>
      <td><ul><li>同一个Group中的qHead共享sparsePattern</li><li>表示每个KV块选择了哪些Q块</li></ul></td>
    </tr>
    <tr>
      <td>2</td>
      <td>[batch, headNum, maxQBlockCount, maxKvBlockCount]</td>
      <td>[batch, headNum, maxQBlockCount]</td>
      <td><ul><li>同一个Group中的qHead有独立的sparsePattern</li><li>表示每个Q块选择了哪些KV块</li></ul></td>
    </tr>
    <tr>
      <td>3</td>
      <td>[batch, headNum, maxKvBlockCount, maxQBlockCount]</td>
      <td>[batch, headNum, maxKvBlockCount]</td>
      <td><ul><li>同一个Group中的qHead有独立的sparsePattern</li><li>表示每个KV块选择了哪些Q块</li></ul></td>
    </tr>
    <tr>
      <td>4</td>
      <td>[numKeyValueHeads, totalQBlocks, maxKvBlockCount]</td>
      <td>[numKeyValueHeads, totalQBlocks]</td>
      <td><ul><li>同一个Group中的qHead共享sparsePattern</li><li>表示每个Q块选择了哪些KV块</li></ul></td>
    </tr>
    <tr>
      <td>5</td>
      <td>[numKeyValueHeads, totalKBlocks, maxQBlockCount]</td>
      <td>[numKeyValueHeads, totalKBlocks]</td>
      <td><ul><li>同一个Group中的qHead共享sparsePattern</li><li>表示每个KV块选择了哪些Q块</li></ul></td>
    </tr>
    <tr>
      <td>6</td>
      <td>[headNum, totalQBlocks, maxKvBlockCount]</td>
      <td>[headNum, totalQBlocks]</td>
      <td><ul><li>同一个Group中的qHead有独立的sparsePattern</li><li>表示每个Q块选择了哪些KV块</li></ul></td>
    </tr>
    <tr>
      <td>7</td>
      <td>[headNum, totalKBlocks, maxQBlockCount]</td>
      <td>[headNum, totalKBlocks]</td>
      <td><ul><li>同一个Group中的qHead有独立的sparsePattern</li><li>表示每个KV块选择了哪些Q块</li></ul></td>
    </tr>
  </tbody>
  </table>

key、value的shape由layoutKv及是否使能Paged Cache决定，见<a href="#paged-attention相关说明">Paged Attention相关说明</a>。

### Paged Attention相关说明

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
      <td rowspan="2">非空，shape为[batch, maxNumBlocksPerBatch]，代表使能paged cache</td>
      <td>PA_BBND</td>
      <td>PA_BBND: [numBlocks,blockSize,numKeyValueHeads,headDim]；TND: [Tkv,numKeyValueHeads,headDim]；BSND: [B,Sk,numKeyValueHeads,headDim]；BNSD: [B,numKeyValueHeads,Sk,headDim]</td>
    </tr>
    <tr>
      <td>PA_BNBD</td>
      <td>[numBlocks, numKeyValueHeads, blockSize, headDim]</td>
    </tr>
    <tr>
      <td rowspan="3">空，代表不使能paged cache，算子接收原始KV输入</td>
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

PA_BBND/PA_BNBD必须传入非空blockTable。TND/BSND/BNSD必须传入nullptr。

### 量化相关说明

<!-- npu="A3,910b" id23 -->
<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term> INT8全量化使用`quantType=7`，Q/K/V均为INT8，输出为调用方指定的FLOAT16或BFLOAT16。四个scale均必传，数据类型为FLOAT32，取值须有限且大于0，不使用zero-point。PA_BBND/PA_BNBD下，K scale按物理页、V scale按KV head独立取首轴步长（分别不小于kvHeadNum×128、D），页内/head内连续；其余布局和scale须连续。Tq/Tkv表示Q/KV总token数，qHeadNum/kvHeadNum表示Q/KV head数，Sq/Sk表示单batch的存储容量。
<!-- end id23 -->

INT8计算中，`S=scaleValue×(Q_int8×K_int8ᵀ)×q_scale×k_scale`，`E=exp(S−row_max)`；q_scale按Q token/head应用，k_scale按K token/KV head应用。

| 参数 | INT8场景的shape | 作用 |
| --- | --- | --- |
| qDequantScaleOptional | TND：[Tq,qHeadNum]；BSND：[B,Sq,qHeadNum]；BNSD：[B,qHeadNum,Sq] | 每个Q token、head的反量化乘数 |
| kDequantScaleOptional | PA_BBND/PA_BNBD：[numBlocks,kvHeadNum,128]；TND：[kvHeadNum,Tkv]；BSND/BNSD：[B,kvHeadNum,Sk] | 每个K token、head的反量化乘数；同一head的token连续存储 |
| vDequantScaleOptional | [kvHeadNum,D] | 每个KV head、通道的反量化乘数 |
| pQuantScaleOptional | [1] | 未归一化指数权重E的量化乘数：P=clip(round_even(E×p_scale),0,127) |

PA下K scale的第一维与K/V的物理页编号一致，两种PA布局均使用[numBlocks,kvHeadNum,128]。例如B=4、kvHeadNum=2、Sk=16384、D=64时，BSND/BNSD的K scale为[4,2,16384]，TND的K scale为[2,65536]，V scale均为[2,64]；使用128-token分页、共512个物理页时，K scale为[512,2,128]。
INT8使用FLOAT32 Softmax（`softmaxPrecision=0`）。PV结果乘V scale并除以P scale，最终用P量化前的指数权重E之和归一化；P的取整会引入量化误差。TND Q可通过`sequsedQOptional`指定各batch的有效长度，BSND/BNSD必须提供`sequsedQOptional`和`sequsedKvOptional`。支持`returnSoftmaxlse=0/1`；LSE基于QK反量化后的Softmax分数计算，不受P的INT8取整影响。

<!-- npu="950" id17 -->
下列量化配置按<term>Ascend 950PR&950DT系列产品</term>代际描述；当前可用quantType=0，<term>Ascend 950PR&950DT系列产品</term>上可选quantType=4、5、6或8；下表中1~3仅为预留配置。
<!-- end id17 -->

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
        <th>QKV的数据类型</th>
        <th>对称/非对称</th>
        <th>P量化动态/静态</th>
        <th>量化粒度</th>
        <th>量化参数shape</th>
        <th>量化参数dType</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0</td>
      <td>非量化，QKV直接作为输入进行计算</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>
        qDequantScaleOptional(不传)<br>
        kDequantScaleOptional(不传)<br>
        vDequantScaleOptional(不传)<br>
        pQuantScaleOptional(不传)
      </td>
      <td>-</td>
    </tr>
    <tr>
      <td>1</td>
      <td rowspan="2">FLOAT8_E4M3FN</td>
      <td rowspan="3">对称</td>
      <td>静态</td>
      <td>perGroup，QKV均沿S维度分组，group大小和稀疏块尺寸必须相同；<br>特别地，当KV为paged cache时，blockSize需要为blockShapeY的整数倍</td>
      <td>
        qDequantScaleOptional(必选)：
        <ul>
          <li>TND: [batch*ceilDiv(qSeqLength, blockShapeX), headNum, 1]。</li>
          <li>BNSD: [batch, headNum, ceilDiv(maxQSeqLength, blockShapeX), 1]。</li>
          <li>BSND: [batch, ceilDiv(maxQSeqLength, blockShapeX), headNum, 1]。</li>
        </ul>
        kDequantScaleOptional(必选)：
        <ul>
          <li>TND: [batch*ceilDiv(qSeqLength, blockShapeY), kvHeadNum, 1]。</li>
          <li>BNSD: [batch, kvHeadNum, ceilDiv(maxKvSeqLength, blockShapeY), 1]。</li>
          <li>BSND: [batch, ceilDiv(maxKvSeqLength, blockShapeY), kvHeadNum, 1]。</li>
          <li>PA_BBND: [batch, ceilDiv(blockSize, blockShapeY), kvHeadNum, 1]。</li>
          <li>PA_BNBD: [batch, kvHeadNum, ceilDiv(blockSize, blockShapeY), 1]。</li>
        </ul>
        vDequantScaleOptional(必选)：
        <ul>
          <li>TND: [batch*ceilDiv(qSeqLength, blockShapeY), kvHeadNum, 1]。</li>
          <li>BNSD: [batch, kvHeadNum, ceilDiv(maxKvSeqLength, blockShapeY), 1]。</li>
          <li>BSND: [batch, ceilDiv(maxKvSeqLength, blockShapeY), kvHeadNum, 1]。</li>
          <li>PA_BBND: [batch, ceilDiv(blockSize, blockShapeY), kvHeadNum, 1]。</li>
          <li>PA_BNBD: [batch, kvHeadNum, ceilDiv(blockSize, blockShapeY), 1]。</li>
        </ul>
        pQuantScaleOptional(可选)：
        <ul>
          <li>输入时，仅包含单一元素，用于用户控制P的静态量化系数：[1]。</li>
          <li>nullptr：算子默认P的静态量化系数为448.0。</li>
        </ul>
      </td>
      <td>FLOAT32</td>
    </tr>
    <tr>
      <td>2</td>
      <td>动态</td>
      <td rowspan="2">micro scaling，QKV沿着矩阵乘累加轴，按固定大小32进行分组；<br>特别地，当KV为paged cache时，blockSize需要为64的整数倍</td>
      <td rowspan="2">
        qDequantScaleOptional(必选)：
        <ul>
          <li>TND: [totalQTokens, headNum, ceilDiv(headDim, 64), 2]。</li>
          <li>BNSD: [batch, headNum, maxQSeqLength, ceilDiv(headDim, 64), 2]。</li>
          <li>BSND: [batch, maxQSeqLength, headNum, ceilDiv(headDim, 64), 2]。</li>
        </ul>
        kDequantScaleOptional(必选)：
        <ul>
          <li>TND: [totalKTokens, kvHeadNum, ceilDiv(headDim, 64), 2]。</li>
          <li>BNSD: [batch, kvHeadNum, maxKvSeqLength, ceilDiv(headDim, 64), 2]。</li>
          <li>BSND: [batch, maxKvSeqLength, kvHeadNum, ceilDiv(headDim, 64), 2]。</li>
          <li>PA_BBND: [batch, blockSize, kvHeadNum, ceilDiv(headDim, 64), 2]。</li>
          <li>PA_BNBD: [batch, kvHeadNum, blockSize, ceilDiv(headDim, 64), 2]。</li>
        </ul>
        vDequantScaleOptional(必选)：
        <ul>
          <li>TND: [batch*ceilDiv(kvSeqLength, 64), kvHeadNum, headDim, 2]。</li>
          <li>BNSD: [batch, kvHeadNum, ceilDiv(maxKvSeqLength, 64), headDim, 2]。</li>
          <li>BSND: [batch, ceilDiv(maxKvSeqLength, 64), kvHeadNum, headDim, 2]。</li>
          <li>PA_BBND: [batch, ceilDiv(blockSize, 64), kvHeadNum, headDim, 2]。</li>
          <li>PA_BNBD: [batch, kvHeadNum, ceilDiv(blockSize, 64), headDim, 2]。</li>
        </ul>
      </td>
      <td rowspan="2">FLOAT8_E4M3FN</td>
    </tr>
    <tr>
      <td>3</td>
      <td>FLOAT4_E2M1</td>
      <td>动态OCP</td>
    </tr>
    <tr>
      <td>4</td>
      <td>FLOAT4_E2M1</td>
      <td>对称</td>
      <td>动态CX</td>
      <td>Q/K/P按32元素分组；V为完整有效序列上保持一致的per-channel scale。</td>
      <td>Q/K/V反量化scale均必传，pQuantScaleOptional为nullptr；<a href="#a4c4quanttype4">A4C4 scale形状</a>。</td>
      <td>FLOAT8_E8M0</td>
    </tr>
    <tr>
      <td>5</td>
      <td>FLOAT8_E4M3</td>
      <td>对称</td>
      <td>静态</td>
      <td>不传入量化系数，而是在算子内直接将P cast成FP8</td>
      <td>
        qDequantScaleOptional(不传)<br>
        kDequantScaleOptional(不传)<br>
        vDequantScaleOptional(不传)<br>
        pQuantScaleOptional(不传)
      </td>
      <td>FLOAT32</td>
    </tr>
  </tbody>
  </table>

<!-- npu="950,A3,910b" id18 -->
当前可用quantType=0；<term>Ascend 950PR&950DT系列产品</term>上可选quantType=5、6或8；<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term> INT8使用quantType=7。quantType=1~4当前不支持。

### A8C8（quantType=6）

A8C8（quantType=6）的Q/K/V输入均为8位FLOAT8_E4M3FN，输出为FLOAT16或BFLOAT16。Q/K沿D维每32个元素共享一个E8M0反量化scale；V为每个逻辑KV序列、每个KV head、每个channel共享scale，由调用方沿序列分组repeat后传入。P采用外部静态per-tensor系数，不在线计算group scale。它与常规FP8（quantType=5）的scale契约不同。

| 输入 | dtype | shape |
| --- | --- | --- |
| `qDequantScaleOptional`（必传） | FLOAT8_E8M0 | query.shape[:-1] + [ceil(D/64), 2] |
| `kDequantScaleOptional`（必传） | FLOAT8_E8M0 | key.shape[:-1] + [ceil(D/64), 2] |
| `vDequantScaleOptional`（必传） | FLOAT8_E8M0 | dense: [B,N2,D,2]；`PA_BBND`: [Np,2,N2,D,2]；`PA_BNBD`: [Np,N2,2,D,2] |
| pQuantScaleOptional（可选） | FLOAT32 | [1]，缺省16.0 |

- E8M0字节e表示`2**(e-127)`；scale必须有限，不能使用NaN编码255。Q/K最后一维分别存放连续两个32元素组的scale；D不整除64时最后一对向上补齐，超出D的组不参与计算，仍须使用有限编码。Q/K的其余scale轴严格跟随各自数据布局。
- V scale使用[B,N2,D,2]，与TND/`BSND`/BNSD数据布局无关，最后两个字节必须相同；B与数据或cu前缀定义的batch一致。分页KV的V scale为`PA_BBND` `[Np,2,N2,D,2]` 或`PA_BNBD` `[Np,N2,2,D,2]`；Np为物理页数。调用方须保证同一逻辑序列/head/channel在所有页和64-token组上的scale一致。
- 在 `PA_BBND` 和 `PA_BNBD` 下，A8C8的K、V、K scale和V scale共用物理页表。四个张量可各自设置首轴步长，页内各轴须连续。步长按各自张量的元素计，至少覆盖一页。K/V的步长须按 `Nkv × D` 对齐，K scale按 `Nkv × D/32` 对齐，V scale按 `Nkv × D × 2` 对齐。
- `pQuantScaleOptional`为有限正数alpha，`Pq=cast_fp8(P*alpha)`，PV输出按`1/alpha`还原。P是online-softmax产生的未归一化指数值，保持原有在线归一化流程。
- 仅支持<term>Ascend 950PR&950DT系列产品</term>。Q布局为`TND/BSND/BNSD`，KV为同布局非分页输入或`PA_BBND/PA_BNBD`（页大小128）；`D=192/256`、`Nq/Nkv=1～64`、`blockShape=[1,Y]`（Y=4/8/16/32/64/128），输出为FLOAT16/BFLOAT16。
- 要求`B>0`、KV物理容量大于0、`maskType=0/1`、`residualBlockMode=0/1`、`softmaxPrecision=0`；`1≤topK≤INT32_MAX`且不小于实际count。Metadata与主算子均须使用`quantType=6`。
- `returnSoftmaxlse`默认为0；设为1时输出FLOAT32 LSE，TND的shape为`[Tq,Nq,1]`，BSND/BNSD为`[B,Nq,Sq,1]`。空有效行及padding的LSE为`-FLT_MAX`，对应O为0。
- scale张量须使用连续ND存储，并满足上述shape、dtype及数值约束。
<!-- end id18 -->

### 掩码说明

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 160px">
  <col style="width: 140px">
  <col style="width: 655px">
  <col style="width: 200px">
  </colgroup>
  <thead>
    <tr>
        <th>maskType</th>
        <th>含义</th>
        <th>attenMaskOptional</th>
        <th>winLeft/winRight</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0</td>
      <td>不加mask</td>
      <td>不传</td>
      <td>-1/-1</td>
    </tr>
    <tr>
      <td>1</td>
      <td>causal mask</td>
      <td>不传attenMaskOptional（内置causal）；规划BOOL [2048,2048] 下三角</td>
      <td>-1/-1</td>
    </tr>
    <tr>
      <td>2</td>
      <td>window mask</td>
      <td>规划：BOOL [2048,2048] 下三角，与winLeft/winRight配合</td>
      <td>实际window包括的向前/向后看的token数</td>
    </tr>
    <tr>
      <td>3</td>
      <td>Union exactMask</td>
      <td>传INT32 exactMask，shape [kvHeads, dim1, U×blockShapeY]，dim1与稀疏第二维（容量）一致；bit i表示组内第i个Q对该列可见</td>
      <td>-1/-1</td>
    </tr>
    <tr>
      <td>4~5</td>
      <td>各类特化mask</td>
      <td>后续补充mask描述</td>
      <td>-1/-1</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="950,A3,910b" id19 -->
  <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>及<term>Ascend 950PR&950DT系列产品</term>非量化FLOAT16/BFLOAT16场景支持maskType=0（非因果）或1（算子内置causal）；<term>Ascend 950PR&950DT系列产品</term> `A8C8` 和 A8C4 也支持 maskType=0 或 1；quantType=5的FP8常规路径仅支持1。maskType=0/1均要求attenMaskOptional为nullptr、winLeft/winRight为-1。<term>Ascend 950PR&950DT系列产品</term>及<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>的相应量化模式另支持maskType=3（Union），须传INT32 exactMask（见上表），且winLeft/winRight为-1；maskType=2/4/5不支持。
  <!-- end id19 -->

### 其他约束

- 确定性计算：aclnnGenericBlockSparseAttention默认确定性实现。
- 调用前须先执行aclnnGenericBlockSparseAttentionMetadata生成metadataOptional，再调用本接口；metadata须与当前输入/属性配套，每次调用须重新生成。
<!-- npu="950,A3,910b" id20 -->
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>及<term>Ascend 950PR&950DT系列产品</term>非量化FLOAT16/BFLOAT16场景支持1～256的任意headDim，<term>Ascend 950PR&950DT系列产品</term> `A8C8`仅支持下述KV512条件中的D=192/256；<term>Ascend 950PR&950DT系列产品</term> quantType=5的FP8量化场景仅支持128。PA的KV页blockSize固定为128，与稀疏blockShapeY独立。
<!-- end id20 -->
- 每组有效稀疏索引须非负、严格升序且不重复，位于前`sparseBlockCount`个位置；填充位置不计入有效计数。索引可随机选取，不要求等步长或物理页连续。
<!-- npu="A3,910b" id21 -->
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>在`maskType=1`时，第q个有效Q token的KV可见长度为`kvLen-qLen+q+1`，q从0开始；`maskType=0`时可见长度为`kvLen`。`residualBlockMode=1`时显式列表只包含可见范围内的完整KV块；当可见长度不是Y的整数倍时，算子隐式加入最后的不完整块，该块不计入`sparseBlockCount`，也不占用topK容量。
<!-- end id21 -->
- TND非Union（`maskType=0/1`）按 `cuSeqLengthsQOptional` 的相邻差值计算各batch的稀疏槽位数，Q的padding仍占用稀疏槽位。
- Union（`maskType=3`）按batch顺序拼接各batch的组。TND优先用 `sequsedQOptional` 作为有效Q长度，未传时取 `cuSeqLengthsQOptional` 的相邻差值。`cuSeqLengthsQOptional` 仍用于确定各batch的Q存储起点。有效Q长度为0的batch不产生组。有有效Q但未选中任何KV块的组仍保留，`sparseBlockCount=0`。要求总组数 `G > 0`，即至少一个batch有有效Q。稀疏张量第二维可为容量：`dim1 >= G`，仅前 `G` 组参与调度；`exactMask` 第二维须与稀疏张量第二维（容量）一致。
- layoutKv为PA_BBND/PA_BNBD时须传sequsedKvOptional，不传cuSeqLengthsKvOptional。
- seqused与对应cu前缀和同时传入时（layoutQ为TND时的Q侧，及layoutKv为TND时的KV侧）：各batch的seqused元素须≤对应cu存储长度，且须与Metadata侧完全一致。
- quantType=8 时Q使用FLOAT8_E4M3FN，K/V使用FLOAT4_E2M1。其他模式要求Q/K/V的数据类型一致。
- `PA_BBND`/`PA_BNBD`下key/value仅dim0（物理页轴）可非连续；页内元素须连续（`PA_BBND`为blockSize×numKeyValueHeads×headDim，`PA_BNBD`为numKeyValueHeads×blockSize×headDim，两者元素数相同）；stride0 ≥ blockSize×numKeyValueHeads×headDim且按numKeyValueHeads×headDim对齐。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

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
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtContext context = nullptr;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &context, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // Regular path smoke case: TND query + PA_BBND KV
  int64_t B = 1;
  int64_t S1 = 4;
  int64_t S2 = 256;
  int64_t qHeadNum = 4;
  int64_t kvHeadNum = 1;
  int64_t D = 128;
  int64_t topK = 2;
  int64_t blockSize = 128;
  int64_t blockShapeX = 1;
  double scaleValue = 1.0 / sqrt(static_cast<double>(D));

  int64_t T = B * S1;
  int64_t maxBlocks = (S2 + blockSize - 1) / blockSize;
  int64_t totalQBlocks = T;  // blockShapeX == 1

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> qShape = {T, qHeadNum, D};
  std::vector<int64_t> kvShape = {maxBlocks, blockSize, kvHeadNum, D};
  std::vector<int64_t> sparseIdxShape = {kvHeadNum, totalQBlocks, topK};
  std::vector<int64_t> sparseCountShape = {kvHeadNum, totalQBlocks};
  std::vector<int64_t> blockTableShape = {B, maxBlocks};
  std::vector<int64_t> cuSeqQShape = {B + 1};
  std::vector<int64_t> sequsedKvShape = {B};
  std::vector<int64_t> metadataShape = {1024};
  std::vector<int64_t> attnOutShape = {T, qHeadNum, D};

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

  // 3. 先调用 Metadata，再调用主算子
  uint64_t metadataWorkspaceSize = 0;
  aclOpExecutor* metadataExecutor = nullptr;
  ret = aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize(
      sparseIdx, sparseCount, cuSeqQ, nullptr, nullptr, sequsedKv, S1, S2, qHeadNum, kvHeadNum, D, blockShape, layoutQ, layoutKv, 4, 1,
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

  // 4. （固定写法）同步等待任务执行结束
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

  // 5.获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  PrintOutResult(attnOutShape, &attnOutDeviceAddr);

  // 6. 释放aclTensor，需要根据具体API的接口定义修改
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

  // 7. 释放device资源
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

<!-- npu="950" id24 -->
## A8C4（<term>Ascend 950PR&950DT系列产品</term>，quantType=8）
<!-- end id24 -->

A8C4的GQA分组大小为1～32。每个batch的实际Q序列长度不超过16。Q布局为BSND或BNSD时，Q张量的序列轴长度也不超过16。KV布局为PA_BBND、BSND或TND时，KV head数不超过5。BNSD和PA_BNBD不受此5个KV head的限制。

A8C4的Q采用静态per-tensor FP8 E4M3FN（FLOAT8_E4M3FN），scale固定为1。K/V使用打包的FP4 E2M1（FLOAT4_E2M1），headDim固定为128。
key/value的ACL tensor逻辑D为128，每行实际存储64字节，两个FP4 E2M1值打包在一个字节中，偶数D元素位于低4 bit，奇数D元素位于高4 bit。

kDequantScaleOptional、vDequantScaleOptional在本模式下必传，dtype为BFLOAT16。
每token、每KV head沿D每16元素对应一份scale，K/V分别独立：

| layoutKv | 两份scale的shape |
|---|---|
| TND | [Tkv,Nkv,8] |
| BNSD | [B,Nkv,Skv,8] |
| BSND | [B,Skv,Nkv,8] |
| PA_BBND | [numBlocks,128,Nkv,8] |
| PA_BNBD | [numBlocks,Nkv,128,8] |

分页K/V cache与K/V scale使用同一blockTable的物理页映射。分页K/V cache支持首轴非连续，页内元素须连续。
K/V cache的首轴stride按逻辑FP4元素计，至少覆盖一个物理页，且按Nkv×128 对齐。
分页K/V的BFLOAT16 scale也支持首轴非连续，页内元素须连续。两份scale的首轴stride独立，按BFLOAT16元素计，至少覆盖一个物理页，且按Nkv×8 对齐。非分页scale按连续ND张量处理。
支持TND/TND、BNSD/BNSD、BSND/BSND，以及三种Q布局搭配PA_BBND/PA_BNBD。

QK/PV前，先解码FP4 E2M1，再乘以对应BFLOAT16 scale，最后将BFLOAT16乘积按最近偶数舍入并饱和转换为FP8 E4M3FN。
QK/PV使用FLOAT32累加；online softmax和输出rescale均为FLOAT32，softmaxPrecision必须为0。
P为未归一化指数值转FP8 E4M3FN，分母使用转换前指数值的FLOAT32求和。
qDequantScaleOptional、pQuantScaleOptional必须传nullptr，对应scale固定为1。
attentionOut支持FLOAT16/BFLOAT16，两者共享FLOAT32计算主体；可选softmaxLse为FLOAT32。

本模式blockShape=[1,128]，pageSize=128，residualBlockMode=0，maskType支持0（非因果）和1（causal），
causal模式各batch的实际KV长度须不小于实际Q长度。
scaleValue保留attention缩放语义，默认1/sqrt(128)。其余长度、排序和分页输入约定沿用GBSA。
quantType=0、5 的既有dtype、scale与计算语义不变。

A8C4沿用单query/GQA组任务划分：每个query和KV head独立读取其稀疏列表，不合并相邻query。Q使用现有加载路径，O/LSE直接按目标布局写出，不使用合批GM中转区。

A8C4的稀疏索引容量上限与Ascend950非量化一致，为INT32_MAX；有效索引、计数和调度溢出约束保持不变。

<a name="a4c4quanttype4"></a>

## A4C4（Ascend 950，quantType=4）

A4C4为MXFP4 CX量化模式，Q/K/V使用 `FLOAT4_E2M1`，Q/K/P按32个元素分组量化，V使用沿完整有效序列保持一致的per-channel scale。
本模式使用 `quantType=4`；`quantType=6` 仅用于MXFP8，OCP模式3尚不支持。Metadata和主算子必须使用相同的模式及配套版本。

### 支持规格

| 参数 | 支持范围 |
| --- | --- |
| headDim | 192、256，均为逻辑维度D |
| blockShape | [1,Y]，Y∈{4,8,16,32,64,128} |
| groupSize | Q head数/KV head数，范围为[1,16] |
| layoutQ/layoutKv | TND/TND、BNSD/BNSD、BSND/BSND，以及三种Q布局搭配PA_BBND或PA_BNBD |
| 分页KV的blockSize | 128 |
| maskType | 0（非因果）、1（因果） |
| residualBlockMode | 0、1 |
| softmaxPrecision | 0，使用FLOAT32 Softmax |
| attentionOut | FLOAT16或BFLOAT16，与Q布局一致，末维为逻辑D |
| returnSoftmaxlse | 0或1；启用时输出FLOAT32 |
| dstTypeMax | 0表示默认CX=6；显式值须有限且在[6,12]范围内 |

Q/K/V每字节打包两个E2M1值，偶数D元素位于低4 bit，奇数D元素位于高4 bit。ACLNN Tensor描述符使用逻辑D。
Torch打包张量的物理末维为D/2，见[Torch接口](./torchapi_generic_block_sparse_attention.md#a4c4quantmode4)。
因果模式下，各batch的实际KV长度须不小于实际Q长度。

### 量化参数

`qDequantScaleOptional`、`kDequantScaleOptional`、`vDequantScaleOptional` 均必传，数据类型为 `FLOAT8_E8M0`。
Q/K scale保持对应数据的前缀轴，将逻辑D轴替换为[D/64,2]；V scale按下表存储。T、N、S取对应Q或K的轴，Nkv表示KV head数。

| 数据布局 | Q/K scale的shape | V scale的shape |
| --- | --- | --- |
| TND | [T,N,D/64,2] | [sum_b ceil(storageKvLength[b]/64),Nkv,D,2] |
| BNSD | [B,N,S,D/64,2] | [B,Nkv,ceil(Skv/64),D,2] |
| BSND | [B,S,N,D/64,2] | [B,ceil(Skv/64),Nkv,D,2] |
| PA_BBND（K） | [numBlocks,128,Nkv,D/64,2] | [numBlocks,2,Nkv,D,2] |
| PA_BNBD（K） | [numBlocks,Nkv,128,D/64,2] | [numBlocks,Nkv,2,D,2] |

V scale的最后一维2对应相邻两个32-token组。同一有效序列、KV head和channel在所有token及物理页上的V scale必须一致，调用者须按表中格式重复存储。
TND V scale按每个batch的KV存储长度分别向上对齐后拼接，不能对总长度一次对齐，也不能按较短的实际有效长度重新确定batch起点。
K/V和对应scale使用同一blockTable的物理页编号，允许物理页编号不连续或乱序，不使用独立scale页表。
PA_BBND、PA_BNBD下，K、V、K scale、V scale分别支持独立的首轴（物理页轴）步长，页内各轴须连续。
K/V首轴stride按逻辑FP4元素计，须至少覆盖一页并按Nkv×D对齐；K scale、V scale首轴stride按E8M0字节计，须至少覆盖各自一页，分别按Nkv×D/32、Nkv×D×2对齐。
符合上述要求的分页输入由ACLNN保留原步长，不进行连续化拷贝。Q及非分页输入仍按连续张量处理。

`pQuantScaleOptional` 必须为nullptr，P在算子内部动态量化。令x为缩放后的logits，组指数为
`c=ceil(max(x)/ln(2)-log2(CX))`，P由 `exp(x-c*ln(2)-ln(1.5))` 转换为FP4，P scale同步补偿运行基准。
Softmax分母使用量化前FLOAT32指数求和，LSE基于该分母；PV分子使用量化P，调用者无需额外反量化。
量化误差及块配对顺序可能使不同布局的输出不逐位一致。

### 序列长度、输出与调度

TND Q须传 `cuSeqLengthsQOptional`，TND KV须传 `cuSeqLengthsKvOptional`，均使用INT64前缀和。
PA KV须传 `blockTableOptional` 和 `sequsedKvOptional`，不传KV前缀和。BNSD/BSND Q须传 `sequsedQOptional`。
BNSD/BSND KV须传 `sequsedKvOptional`。有效长度与存储长度的约定沿用公共参数说明，并须与Metadata一致。

启用LSE时，TND输出shape为[Tq,Nq,1]，BNSD/BSND均为[B,Nq,Sq,1]。
Metadata根据实际有效任务和稀疏块工作量选择普通或Flash Decoding调度，无需额外接口参数。
FD保存并合并FLOAT32部分结果，最终再转换为输出类型；累加顺序变化可能导致FD与非FD结果不逐位一致。
