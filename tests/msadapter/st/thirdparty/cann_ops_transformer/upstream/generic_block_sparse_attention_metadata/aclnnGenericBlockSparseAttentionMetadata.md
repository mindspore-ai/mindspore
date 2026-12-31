# aclnnGenericBlockSparseAttentionMetadata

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

- **接口功能**：生成`aclnnGenericBlockSparseAttention`计算所需的`metadataOptional`。
- 输出`metadataOptional`必须作为主算子`aclnnGenericBlockSparseAttention`的`metadataOptional`输入使用，每次调用主算子前均须重新生成。
- `metadataOptional`为不透明数据，调用者不应解析或修改其中的内容。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize`接口获取workspace大小以及包含算子计算流程的执行器，再调用`aclnnGenericBlockSparseAttentionMetadata`接口执行计算。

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
  bool               isConsistentTopk,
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

- **参数说明**

  表格中shape变量含义见<a href="#基准说明">基准说明</a>。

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
      <td>sparseBlockIdx</td>
      <td>输入</td>
      <td>稀疏块索引数组，指定每个Q块选择的KV块索引。</td>
      <td>取值须为合法KV块索引（TND按cu存储长度、BSND/BNSD按shape容量分块）；无效位置可用-1填充，有效值须落在前sparseBlockCount个位置。详细参考<a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#layout对应关系说明">layout对应关系说明</a>。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>[numKvHeads, totalQBlocks, maxSparseBlockCount]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sparseBlockCount</td>
      <td>输入</td>
      <td>每个Q块实际选择的KV块数量。</td>
      <td>详细参考<a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#layout对应关系说明">layout对应关系说明</a>。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>[numKvHeads, totalQBlocks]</td>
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
          <li>layoutQ为BNSD/BSND时：不使用该输入，建议传入nullptr；实际长度由必传的sequsedQOptional指定。</li>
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
          <li>TND下不指定实际长度可传入nullptr，表示与cuSeqLengthsQOptional差分得到的存储长度相同；BSND/BNSD下必须传入sequsedQOptional，不使用cu差分。</li>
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
      <td>maxQSeqLen</td>
      <td>输入</td>
      <td>主算子Query的最大Sequence Length。</td>
      <td>
        <ul>
          <li>TND下，-1或0表示不检查上限；传正数时，各batch的有效Q长度均不能超过该值。</li>
          <li>有效Q长度优先取sequsedQOptional；未传时，等于cuSeqLengthsQOptional相邻元素的差值，即Q的存储长度。因此，未传sequsedQOptional时，正数maxQSeqLen不得小于各batch的存储长度。</li>
          <li>maskType=3时，检查的是有效Q长度除以blockShapeX并向上取整后的组数。</li>
          <li>BSND/BNSD下，本参数必须大于0，且等于Q的shape容量Sq，详见<a href="#其他约束">其他约束</a>。</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxKvSeqLen</td>
      <td>输入</td>
      <td>主算子Key/Value的最大Sequence Length。</td>
      <td>允许-1或非负值；不用于推导BSND/BNSD的实际KV长度。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numQHeads</td>
      <td>输入</td>
      <td>主算子Query的head数。</td>
      <td>必须大于0，并与主算子保持一致。Q/KV头数关系见<a href="#其他约束">其他约束</a>。A4C4（quantType=4）的numQHeads/numKvHeads须在[1,16]范围内。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numKvHeads</td>
      <td>输入</td>
      <td>主算子Key/Value的head数。</td>
      <td>必须大于0，并与主算子保持一致。Q/KV头数关系见<a href="#其他约束">其他约束</a>。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>headDim</td>
      <td>输入</td>
      <td>主算子Query、Key和Value每个head的特征维度。</td>
      <td>headDim取值范围见<a href="#产品差异约束">产品差异约束</a>，并须与主算子保持一致。A4C4（quantType=4）仅支持逻辑D=192或256。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blockShape</td>
      <td>输入</td>
      <td>代表稀疏块形状数组。</td>
      <td>稀疏块形状[blockShapeX, blockShapeY]。非union为[1,Y]；union（maskType=3）为[X,Y]（X 为 2 至 16 的偶数，且 X × groupSize ≤ 128）。须与主算子一致。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQ</td>
      <td>输入</td>
      <td>代表输入query的数据排布格式。</td>
      <td>当前支持"TND"、"BNSD"、"BSND"，详见<a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#layout对应关系说明">layout对应关系说明</a>。支持"TND"、"BSND"和"BNSD"，适用范围见<a href="#产品差异约束">产品差异约束</a>。</td>
      <td>String</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKv</td>
      <td>输入</td>
      <td>代表输入key、value的数据排布格式。</td>
      <td>当前支持"TND"、"BNSD"、"BSND"、"PA_BBND"、"PA_BNBD"，详见<a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#layout对应关系说明">layout对应关系说明</a>。当前支持"PA_BBND"、"PA_BNBD"、"TND"、"BSND"或"BNSD"，适用范围见<a href="#产品差异约束">产品差异约束</a>。</td>
      <td>String</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutSparsePattern</td>
      <td>输入</td>
      <td>代表输入的sparseBlockIdx、sparseBlockCount的数据排布格式。</td>
      <td>当前仅支持取"4"，详细参考<a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#layout对应关系说明">layout对应关系说明</a>。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maskType</td>
      <td>输入</td>
      <td>表示attention计算中的掩码类型。</td>
      <td>
        取值0~5，含义见<a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#掩码说明">掩码说明</a>。<br>
        支持0（非因果）、1（causal），适用范围见<a href="#产品差异约束">产品差异约束</a>。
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
      <td>量化类型：0为非量化；1、2、3为预留值，当前不支持。具体规格见产品差异约束。</td>
      <td>INT64</td>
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
        各精度模式的适用范围见<a href="#产品差异约束">产品差异约束</a>。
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
      <td>用于滑窗attention；不使能时必须为-1，需与maskType配合，见<a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#掩码说明">掩码说明</a>。当前只支持传入-1。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>winRight</td>
      <td>输入</td>
      <td>滑窗attention场景下，滑窗需要向后包含多少个token。</td>
      <td>用于滑窗attention；不使能时必须为-1，需与maskType配合，见<a href="../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#掩码说明">掩码说明</a>。当前只支持传入-1。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>residualBlockMode</td>
      <td>输入</td>
      <td>表示KV序列以blockShapeY为单位进行稀疏后，尾部不完整块的状态。</td>
      <td>支持0或1（union仅支持0）。0代表尾部不完整块是否参与运算由sparseBlockIdx传入的值决定，1表示尾部不完整块必定参与运算，但必定不包含在sparseBlockIdx中。</td>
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
      <td>-</td>
    </tr>
    <tr>
      <td>metadataOptional</td>
      <td>输出</td>
      <td>AI CPU算子生成的分核结果。</td>
      <td>必须传入。调用者须预先申请INT32、shape为(1024,)的Device侧Tensor；其内容为不透明格式，不应解析、修改或跨不同输入和属性复用。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(1024,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>当前返回0。</td>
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
  - 稀疏块形状blockShape含两个元素[blockShapeX, blockShapeY]。非union时blockShapeX=1，union（maskType=3）时blockShapeX为2至16的偶数。<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>支持blockShapeY为1、2、4、8、16、32、64、128。
  <!-- end id7 -->
  <!-- npu="950" id17 -->
  - <term>Ascend 950PR&950DT系列产品</term>非量化与常规FP8：`X=1`，`1≤Y≤128`；union（maskType=3）时`blockShape=[X,Y]`（X 为 2 至 16 的偶数，`1≤Y≤128`）。FP8 Union（quantType=5）在分页KV（PA_BBND/PA_BNBD）下另要求 `Y` 整除页大小128（即 `Y∈{1,2,4,8,16,32,64,128}`）。
  <!-- end id17 -->
  <!-- npu="950" id18 -->
  - <term>Ascend 950PR&950DT系列产品</term>：
    - blockShape：非量化与常规FP8（quantType=5，非union）支持1≤blockShapeY≤128的任意整数；A8C8与主算子配套时blockShapeY仅支持4、8、16、32、64或128；A4C4（quantType=4）使用[1,Y]，Y∈{4,8,16,32,64,128}。
    - maskType：另支持3（union）。
    - quantType：4为A4C4（MXFP4 CX）；5为常规FP8；6为A8C8；8为A8C4。
  <!-- end id18 -->
  <!-- npu="A3,910b" id19 -->
  - <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>：
    - blockShape：非量化支持1、2、4、8、16、32、64、128。
    - maskType：非量化和INT8全量化另支持3（union）。
    - quantType：7为INT8。
    - softmaxPrecision：INT8（quantType=7）要求softmaxPrecision=0。
  <!-- end id19 -->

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
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>必选Tensor未传入，或Tensor类型、shape、layout、blockShape、头数关系、maskType、quantType、softmaxPrecision、窗口属性等不满足当前约束。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_CREATE_EXECUTOR</td>
      <td>561101</td>
      <td>API内部创建aclOpExecutor失败。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>workspaceSize或executor为空，或API内部执行Contiguous、注册AI CPU任务时出现空指针异常。</td>
    </tr>
  </tbody>
  </table>

## aclnnGenericBlockSparseAttentionMetadata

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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。当前workspaceSize为0，可传入nullptr。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize获取。</td>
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

<!-- npu="950" id20 -->
- <term>Ascend 950PR&950DT系列产品</term>的A4C4（quantType=4）：D=192/256，blockShape=[1,Y]，Y∈{4,8,16,32,64,128}，GQA分组大小1～16，maskType=0/1、residualBlockMode=0/1、softmaxPrecision=0。须与主算子的输入及属性一致。详见[A4C4接口约束](#a4c4metadataquanttype4)。
<!-- end id20 -->
<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT系列产品</term>非量化FLOAT16/BFLOAT16场景：`headDim`支持1～256的任意值；`layoutQ/layoutKv`支持`TND/PA_BBND`、`TND/PA_BNBD`、`TND/TND`、`BSND/BSND`、`BNSD/BNSD`、`BSND/PA_BBND`、`BNSD/PA_BBND`、`BSND/PA_BNBD`和`BNSD/PA_BNBD`，不支持其他组合；`maskType`支持0（非因果）、1（causal）和3（union）；非union时`blockShape=[1,Y]`（`1≤Y≤128`），union时`blockShape=[X,Y]`（X 为 2 至 16 的偶数）；`residualBlockMode`支持0或1（union仅支持0）。
- <term>Ascend 950PR&950DT系列产品</term> Union（`maskType=3`）仅支持 `quantType=0`（FLOAT16/BFLOAT16非量化）和 `quantType=5`（FP8）；`blockShape=[X,Y]`（X 为 2 至 16 的偶数，`1≤Y≤128`），`residualBlockMode=0`；FP8 Union另要求 `headDim=128`。FP8 Union分页KV另要求 `Y` 整除页大小128。须与主算子一致。
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8（`quantType=5`）要求 `headDim=128`、`maskType=1`、`residualBlockMode=0`、`blockShape=[1,Y]`（`1≤Y≤128`）。
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8（`quantType=5`、`maskType=1`）高精模式（`softmaxPrecision=0`）仅支持 `headDim=128` 和 `1≤groupSize≤16`。Q/KV支持 `TND/TND`、`BSND/BSND`、`BNSD/BNSD`，以及上述三种Q布局分别搭配 `PA_BBND` 或 `PA_BNBD`。低精模式（`softmaxPrecision=1`）仅支持 `TND/PA_BBND`，且关闭LSE。
<!-- end id8 -->
<!-- npu="A3,910b" id9 -->
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>非量化FLOAT16/BFLOAT16场景：`headDim`支持1～256的任意值；`layoutQ/layoutKv`支持`TND/PA_BBND`、`TND/PA_BNBD`、`TND/TND`、`BSND/BSND`、`BNSD/BNSD`、`BSND/PA_BBND`、`BNSD/PA_BBND`、`BSND/PA_BNBD`和`BNSD/PA_BNBD`；`blockShape=[1,Y]`，Y支持1、2、4、8、16、32、64、128；`maskType`支持0（非因果）、1（causal）和3（union，见下方Union约束）；`residualBlockMode`支持0或1。TND KV须传入`cuSeqLengthsKvOptional`；causal模式下各batch须满足实际KV长度不小于实际Q长度。
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term> Union（`maskType=3`）支持 `quantType=0`（FP16/BF16 非量化）和 `quantType=7`（INT8 全量化）。其中，非量化要求 `residualBlockMode=0`、`blockShape=[X,Y]`（X 为 2 至 16 的偶数），Y 支持 1、2、4、8、16、32、64、128，支持 TND、BSND、BNSD 的同布局 dense KV，以及页大小为 128 的 PA_BBND、PA_BNBD 分页 KV；INT8 全量化要求 `residualBlockMode=0`、`isConsistentTopk=false`，`headDim` 支持 128、192、256，`blockShape=[X,Y]`（X 为 2 至 16 的偶数，Y 支持 4、8、16、32、64、128），GQA 分组大小不得超过 16，且与 X 的乘积不得超过 128，支持 TND、BSND、BNSD 的同布局 dense KV，以及页大小为 128 的 PA_BBND、PA_BNBD 分页 KV。稀疏索引按各 batch 的有效 Q 长度分组，Union 参数须与主算子一致。
<!-- end id9 -->
<!-- npu="950,A3,910b" id10 -->
- <term>Ascend 950PR&950DT系列产品</term> A8C8（`quantType=6`）仅支持`headDim=192/256`、`blockShape=[1,Y]`（Y=4/8/16/32/64/128）、`numQHeads/numKvHeads=1～64`。Metadata接口直接拒绝其他`headDim`或稀疏块大小，返回`ACLNN_ERR_PARAM_INVALID`。Q支持`TND/BSND/BNSD`，KV支持同布局非分页输入或`PA_BBND/PA_BNBD`；主算子要求分页KV的页大小为128。支持`maskType=0/1`、`softmaxPrecision=0`（FLOAT32 score），显式传入1会报错；`residualBlockMode=0/1`，主算子支持可选FLOAT32 LSE输出。Metadata不接收Q/K/V及scale，参数校验通过不替代主算子的scale、地址及缓冲容量检查。

A8C8的 `residualBlockMode=1` 要求显式count只统计可见完整块；Metadata按实际长度添加可选虚拟尾块，不增加输入索引容量。FD覆盖显式块和该尾块，工作量估算扣除尾块不可见token。主算子与Metadata的模式及实际长度必须一致。count=0 且有尾块时不属于空任务。

- `quantType=6`的Q/K使用group-32、V使用per-channel、P使用per-tensor缩放；scale的shape和dtype由主算子校验，metadata不读取scale。满足形状、任务数及工作量条件时，Metadata可生成Flash Decoding分裂调度；工作量根据实际有效稀疏块计数与`blockShapeY`估算，G≤32按KV512、G33～64按KV256统计tile工作量；工作量不足时保留常规调度。
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8（quantType=5，maskType≠3）：`headDim`仅支持128，`maskType=1`、`residualBlockMode=0`、`blockShape=[1,Y]`（`1≤Y≤128`）。FP8 Union见上条Union约束；Union不支持 `quantType=6`。
- 稀疏索引最后一维容量：<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>非量化和INT8全量化支持1～INT32_MAX，<term>Ascend 950PR&950DT系列产品</term>非量化FLOAT16/BFLOAT16、A8C8及常规FP8（含FP8 Union）支持1～INT32_MAX；容量均须不小于稀疏块有效计数的最大值。
- <term>Ascend 950PR&950DT系列产品</term> 常规FP8（`quantType=5`、`maskType=1`）高精模式（`softmaxPrecision=0`）仅支持 `headDim=128` 和 `1≤groupSize≤16`。Q/KV支持 `TND/TND`、`BSND/BSND`、`BNSD/BNSD`，以及上述三种Q布局分别搭配 `PA_BBND` 或 `PA_BNBD`。低精模式（`softmaxPrecision=1`）仅支持 `TND/PA_BBND`，且关闭LSE。
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>的INT8全量化场景：`quantType=7`，Q/K/V的数据类型为INT8；`headDim`为1～256，Q head数必须是KV head数的整数倍，分组大小为1～16；Q支持TND、BSND、BNSD，KV为与Q相同的非PA布局或PA_BBND/PA_BNBD；PA的`blockSize=128`；`blockShape=[1,Y]`，Y为1、2、4、8、16、32、64、128；`maskType=0/1`、`residualBlockMode=0/1`、`softmaxPrecision=0`。mode=1隐式追加可见范围末尾的不完整块，不占用topK及`sparseBlockCount`。
<!-- end id10 -->

<!-- npu="950,A3,910b" id12 -->
- `quantType`：<term>Ascend 950PR&950DT系列产品</term>支持0（非量化）、4（A4C4）、5（FP8量化）、6（A8C8）或8（A8C4）；<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>支持0（非量化）或7（INT8全量化）。
<!-- end id12 -->
<!-- npu="950,A3,910b" id13 -->
- `softmaxPrecision`：<term>Ascend 950PR&950DT系列产品</term>非Union场景（maskType=0/1）下，非量化FLOAT16/BFLOAT16支持0或1，quantType=5的FP8量化场景支持0或1，`A8C8`仅支持0（FLOAT32 S/Softmax），显式传入1会报错；Union场景（maskType=3）下，非量化与FP8量化均仅支持0；<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>非Union场景下FLOAT16支持0或1，BFLOAT16仅支持0，Union场景（maskType=3）下仅支持0。
<!-- end id13 -->

### 基准说明

<table style="undefined;table-layout: fixed; width: 1155px">
<colgroup>
  <col style="width: 260px">
  <col style="width: 895px">
</colgroup>
<thead>
  <tr>
    <th>命名</th>
    <th>含义</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>B</td>
    <td>Batch Size，输入样本批量大小</td>
  </tr>
  <tr>
    <td>numQHeads</td>
    <td>主算子query的Head Num</td>
  </tr>
  <tr>
    <td>numKvHeads</td>
    <td>主算子key/value的Head Num</td>
  </tr>
  <tr>
    <td>headDim</td>
    <td>主算子query、key和value的Head Dim</td>
  </tr>
  <tr>
    <td>qStorageLen_i</td>
    <td>cuSeqLengthsQOptional相邻元素差分得到的第i个Batch的Query存储长度</td>
  </tr>
  <tr>
    <td>totalQBlocks</td>
    <td>非Union的TND路径按Q存储长度分块，$\sum_i \mathrm{ceilDiv}(qStorageLen_i, blockShapeX)$。Union（`maskType=3`）实际组数$G=\sum_i \mathrm{ceilDiv}(qEffectiveLen_i, blockShapeX)$；`sparseBlockIdx`/`sparseBlockCount` 第二维为容量，须满足$G\le\mathrm{dim1}$；有效组须从前部按batch顺序紧密排布。</td>
  </tr>
  <tr>
    <td>maxSparseBlockCount</td>
    <td>sparseBlockIdx最后一维，须不小于sparseBlockCount中所有元素的最大值</td>
  </tr>
</tbody>
</table>

### 其他约束

- 本接口必须与`aclnnGenericBlockSparseAttention`配套使用。公共Tensor和属性须与随后调用的主算子完全一致，每次调用主算子前均须重新生成`metadataOptional`。主算子的完整约束见[aclnnGenericBlockSparseAttention](../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#约束说明)。
<!-- npu="950,A3,910b" id14 -->
- 布局组合及适用范围见[产品差异约束](#产品差异约束)。`layoutSparsePattern=4`、`winLeft=winRight=-1`；非union时`blockShapeX=1`，union时`blockShapeX`为2至16的偶数；headDim范围见[产品差异约束](#产品差异约束)。maskType支持0/1；<term>Ascend 950PR&950DT系列产品</term>及<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>的特定模式另支持3（union）；<term>Ascend 950PR&950DT系列产品</term> `A8C8`亦支持0或1；quantType=5的FP8常规路径仅支持1。
- `sparseBlockIdx`的shape为`[numKvHeads, totalQBlocks, maxSparseBlockCount]`，`sparseBlockCount`的shape为`[numKvHeads, totalQBlocks]`。`maxSparseBlockCount`须大于0，且须不小于`sparseBlockCount`中所有元素的最大值。容量上限：<term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>非量化和INT8全量化为INT32_MAX，<term>Ascend 950PR&950DT系列产品</term>非量化FLOAT16/BFLOAT16、A8C8及常规FP8（含FP8 Union）为INT32_MAX。
<!-- end id14 -->

- 每组有效稀疏索引须非负、严格升序且不重复，位于前`sparseBlockCount`个位置；随机升序即可，不要求等步长或物理页连续。
<!-- npu="A3,910b" id16 -->
- <term>Atlas A2系列产品</term>和<term>Atlas A3系列产品</term>在maskType=1时，第q个有效Q token的KV可见长度为`kvLen-qLen+q+1`，q从0开始；maskType=0时可见长度为`kvLen`。residualBlockMode=1时显式列表只包含可见范围内的完整KV块，尾部不完整块由主算子隐式加入，不计入sparseBlockCount及maxSparseBlockCount容量。Metadata与主算子的maskType、residualBlockMode、序列长度和有效计数须一致。
<!-- end id16 -->
- TND布局下，`cuSeqLengthsQOptional`必须传入；`sequsedQOptional`可传入`nullptr`。传入sequsedQOptional时，每个元素须位于`[0, 对应Batch存储长度]`范围内。分核按有效长度累加。非Union（`maskType=0/1`）的稀疏槽位按Q存储长度计算，Q的padding仍占用稀疏槽位。
- Union（`maskType=3`）按batch顺序拼接各batch的组。TND优先用 `sequsedQOptional` 作为有效Q长度，未传时取 `cuSeqLengthsQOptional` 的相邻差值。`cuSeqLengthsQOptional` 仍用于确定各batch的Q存储起点。有效Q长度为0的batch不产生组。有有效Q但未选中任何KV块的组仍保留，`sparseBlockCount=0`。要求总组数 `G > 0`，即至少一个batch有有效Q。稀疏张量第二维可为容量：`dim1 >= G`，仅前 `G` 组参与调度。`exactMask` 第二维须与稀疏张量第二维（容量）一致。
- layoutKv为PA_BBND/PA_BNBD时须传`sequsedKvOptional`，不传`cuSeqLengthsKvOptional`。layoutKv为TND时，`sequsedKvOptional`可与`cuSeqLengthsKvOptional`并存，双长度语义同Q侧。
- `numQHeads >= numKvHeads`且`numQHeads % numKvHeads == 0`，`groupSize = numQHeads / numKvHeads`不超过128。
- 输出`metadataOptional`固定为INT32、shape为`(1024,)`，不得解析、修改或跨不同输入和属性复用。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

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

### A8C4 Metadata（quantType=8）

<!-- npu="950" id21 -->
Ascend 950PR&950DT系列产品上要求headDim=128、blockShape=[1,128]、GQA分组大小为1～32、softmaxPrecision=0、residualBlockMode=0。支持maskType=0（非因果）和1（causal）。Metadata和主算子的量化类型、掩码、布局、稀疏输入及序列长度须一致。九种布局组合见[主算子接口](../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md)。
<!-- end id21 -->

A8C4的`maxQSeqLen`不超过16，TND下每个batch的实际Q序列长度也不超过16。`numQHeads`不超过INT32_MAX。KV布局为PA_BBND、BSND或TND时，`numKvHeads` 不超过5。BNSD和PA_BNBD不受此5个KV head的限制。

稀疏索引容量上限为INT32_MAX，有效索引、计数和调度溢出约束保持不变。

<a name="a4c4metadataquanttype4"></a>

### A4C4 Metadata（quantType=4）

<!-- npu="950" id22 -->
<term>Ascend 950PR&950DT系列产品</term>的A4C4要求 `headDim=192/256`、`blockShape=[1,Y]`（Y∈{4,8,16,32,64,128}）、`numQHeads/numKvHeads∈[1,16]`、`softmaxPrecision=0`。
<!-- end id22 -->
支持 `maskType=0/1` 和 `residualBlockMode=0/1`。九种布局组合及scale说明见[主算子A4C4接口](../../generic_block_sparse_attention/docs/aclnnGenericBlockSparseAttention.md#a4c4quanttype4)。

`headDim` 使用逻辑D，不传打包后的D/2。Metadata不接收Q/K/V或scale；主算子负责验证对应张量的类型、形状及存储。
Metadata和Attention的量化类型、掩码、布局、稀疏输入、残差模式及序列长度必须一致，并使用配套版本。

Metadata根据实际query/KV-head任务数及有效稀疏块工作量选择普通或Flash Decoding调度；每个query使用自己的有效稀疏计数。
FD分片保留P量化所需的组边界，由主算子合并FLOAT32部分结果。核数由运行平台查询，不是固定值；无需额外接口参数。
