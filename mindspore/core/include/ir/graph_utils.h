/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_CORE_IR_GRAPH_UTILS_H_
#define MINDSPORE_CORE_IR_GRAPH_UTILS_H_

#include <functional>
#include <string>
#include <vector>

#include "ir/anf.h"
#include "ir/scalar.h"
#include "ir/tensor.h"
#include "mindapi/base/macros.h"

namespace mindspore {
enum IncludeType { FOLLOW, NOFOLLOW, EXCLUDE };

using IncludeFunc = std::function<IncludeType(const AnfNodePtr &)>;
using FilterFunc = std::function<bool(const AnfNodePtr &)>;
using GraphFilterFunc = std::function<bool(const FuncGraphPtr &)>;
using SuccFunc = std::function<AnfNodeWeakPtrList(AnfNodePtr)>;
using DeprecatedSuccFunc = std::function<AnfNodePtrList(AnfNodePtr)>;
using MatchFunc = std::function<bool(const CNodePtr &)>;
using NodeVisitFunc = std::function<void(const AnfNodePtr &)>;

MS_CORE_API AnfNodeWeakPtrList SuccDeeperSimple(const AnfNodePtr &node);
MS_CORE_API AnfNodeWeakPtrList SuccIncoming(const AnfNodePtr &node);
AnfNodeWeakPtrList SuccIncludeFV(const FuncGraphPtr &fg, const AnfNodePtr &node);
MS_CORE_API AnfNodeWeakPtrList SuccWithFilter(const GraphFilterFunc &graph_filter, const AnfNodePtr &node);

MS_CORE_API const AnfNodePtrList GetInputs(const AnfNodePtr &node);
MS_CORE_API const AnfNodeWeakPtrList &GetWeakInputs(const AnfNodePtr &node);

inline IncludeType AlwaysInclude(const AnfNodePtr &) { return FOLLOW; }
MS_CORE_API IncludeType IncludeBelongGraph(const FuncGraphPtr &fg, const AnfNodePtr &node);

MS_CORE_API AnfNodePtrList DeepScopedGraphSearch(const AnfNodePtr &root, const IncludeFunc &include = AlwaysInclude);

MS_CORE_API AnfNodePtrList DeepLinkedGraphSearch(const AnfNodePtr &root, const IncludeFunc &include = AlwaysInclude);

MS_CORE_API AnfNodePtrList DeepScopedGraphSearchWithFilter(const AnfNodePtr &root, const IncludeFunc &include,
                                                           const FilterFunc &filter);

MS_CORE_API AnfNodePtrList TopoSort(const AnfNodePtr &root, const SuccFunc &succ = SuccIncoming,
                                    const IncludeFunc &include = AlwaysInclude, bool exclude_circle_node = false);

// @deprecated
// To use 'AnfNodePtrList TopoSort(const AnfNodePtr &, const SuccFunc &, const IncludeFunc &)' instead.
MS_CORE_API AnfNodePtrList TopoSort(const AnfNodePtr &root, const DeprecatedSuccFunc &deprecated_succ,
                                    const IncludeFunc &include = AlwaysInclude, bool exclude_circle_node = false);

MS_CORE_API std::vector<CNodePtr> BroadFirstSearchGraphCNodes(const CNodePtr &root);
std::vector<FuncGraphPtr> BroadFirstSearchGraphUsed(const FuncGraphPtr &root,
                                                    const GraphFilterFunc &filter = GraphFilterFunc());

MS_CORE_API CNodePtr BroadFirstSearchFirstOf(const std::vector<CNodePtr> &roots, const MatchFunc &match_predicate);

namespace ud_chain {
constexpr auto kNodeUserKey = "__NODE_USER__";

struct UserData {
  // Reverse edges must not keep users or their nested function graphs alive.
  AnfNodeWeakPtrList nodes;

  static inline std::string key;
  static inline void set_key(const std::string &new_key) { key = new_key; }
};

MS_CORE_API void Preprocess(const FuncGraphPtr &func_graph);
MS_CORE_API AnfNodePtrList GetUsers(const AnfNodePtr &node);
MS_CORE_API void Replace(const AnfNodePtr &old_node, const AnfNodePtr &new_node);
}  // namespace ud_chain

using DumpIRPrividerFunction = void (*)(std::ostringstream &, const FuncGraphPtr &, bool, int, bool);
MS_CORE_API void SetDumpIRPrivider(const DumpIRPrividerFunction &func);
using DumpIRStorageFunction = void (*)(const std::string &, const std::string &, const std::string &);
MS_CORE_API void SetDumpIRStorage(const DumpIRStorageFunction &func);

constexpr auto kTopoSortCircle = "TopoSortCircle";
constexpr auto kAttrTopoSortRhsFirst = "topo_sort_rhs_first";
}  // namespace mindspore

#endif  // MINDSPORE_CORE_IR_GRAPH_UTILS_H_
