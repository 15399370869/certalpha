# 公式规范化与语义去重 v1

## 目标与边界

本模块解决“同一因子换括号、换常数写法、套一层 `rank/scale`，或以不同语法产生几乎相同行为后被重复计数”的问题。它只控制候选预算、相似簇和优化器更新，不把相似性解释成收益有效性。

历史 `canonical_expression/ast_hash` 不改写。已有证据仍可按旧哈希回读；更强的规范化以新增字段写入候选账本。

## 三层判定

1. **AST 精确等价 `ast_exact`**：处理加法和乘法的交换律、结合律，以及双重负号。这一层是历史身份。
2. **代数与排序语义**：
   - `algebraic`：有限常数折叠、零/一恒等式、`x-x`、嵌套 `delay` 合并、`ts_sum(x,w)/w` 与 `ts_mean(x,w)`；
   - `rank_order`：正向单调仿射变换、嵌套 `rank`、`scale/rank` 包装共享顺序键；反向变换共享键但记录 `orientation=-1`。
3. **行为相似 `behavior_similarity`**：在固定 mine 小样本比较原始输出相关、日内横截面排名相关、Top-K 重叠、缺失模式和方向。日期、证券列表及上游数据版本共同生成 64 位样本 SHA256；样本不一致直接拒绝比较。

行为层注册阈值来自 `profiles/pku_certalpha/unified_candidate_search_protocol_v1.json`：共同有效点不少于 500，输出及排名绝对相关不低于 0.995，Top-K 重叠不低于 0.90，观测掩码 Jaccard 不低于 0.99。阈值变更会改变协议文件哈希，不能静默覆盖旧实验。

## 搜索链行为

- 符号重复在昂贵经济评估前拒绝；
- 行为指纹只取 mine 区间内等距最多 64 日，并按这些日期的 `close` 有效覆盖数降序、证券代码升序固定最多 60 只证券，不读取 select、outer 或 holdout；
- 行为矩阵仅在内存比较，账本只保存样本指纹、阈值与相似度摘要；
- 重复提案仍计入总候选预算、多重检验分母和失败率；
- `duplicate_rejected` 的奖励为 `null`，`reward_update_eligible=false`，不得进入 TPE、Thompson Sampling 或遗传规划更新；
- 行为高相关只能表述为“在该冻结样本下冗余”，不能表述为数学等价、独立样本外有效或未来收益相同。

## 主要代码与证据

- 历史与增强规范化：`certalpha/factor_search/canonicalize.py`
- 行为指纹与三层登记器：`certalpha/factor_search/semantic_dedup.py`
- 统一候选新增审计字段：`certalpha/factor_search/candidate.py`
- 搜索链拦截与奖励隔离：`certalpha/factor_search/v2_runner.py`
- 固定真实 mine 样本：`scripts/v2_search_compare.py`
- 回归测试：`tests/test_semantic_dedup.py`、`tests/test_unified_candidate_search.py`

## 仍不代表什么

这些测试证明的是规范化、样本绑定和更新隔离机制按代码设计运行。合成自检不能证明智能搜索优于随机搜索，也不能证明某个因子在 A 股、其他区间、其他股票池或其他交易成本下有效。任何经济效果结论仍须绑定区间、股票池、评价协议、代码/数据版本，并经过独立的 select/outer/holdout 验证。
