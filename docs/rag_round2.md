# RAG 引文、时点回执与文档权限

## 引文与回答

每条引文使用卡片版本 SHA-256 和解码文本的字符半开区间 `[start,end)`。界面分开显示块范围和引文范围。页码按完整片段匹配；保留符号、大小写、单位及小数点。多页匹配显示“页码不唯一”。分页文件匹配得到的页码始终标注未核验。它不能替代从原 PDF 对引文和研究结论的独立核查。

公开的历史聊天事件只保留排除计数，不返回被排除的文件名和章节。历史会话读取也经过同一过滤。详细样例可在本地检索诊断中查看。只有题名命中时仅返回文献身份和本库可得时间。逐字引文可用于定位原话；对缺乏市场和成本依据的跨市场确认问题返回证据不足。其他模型回答中的实证句子仍需核验，当前逐句检查采用保守的文本规则，不是金融蕴含模型。

## 使用权限

在现有 `kb_corpus.json` 中新增可选的 `usage` 字段，保留原有 `dirs` 和 `files`。下例为字段结构示例，文档名不对应实际授权。

```json
{
  "schema": "rag-usage/v1",
  "documents": {
    "gf_kb/catalogue-only.md": "metadata_only",
    "ht_kb/local-study.md": "local_index",
    "papermine_excerpt-approved.md": "model_excerpt",
    "papermine_full-reader-approved.md": "model_fulltext"
  }
}
```

| 等级 | 行为 |
|---|---|
| `metadata_only` | 盘点可登记路径和大小；不读取正文或计算内容哈希。 |
| `local_index` | 可用于本地索引与阅读。模型索引不收录，渲染模型上下文时也会过滤。 |
| `model_excerpt` | 可发送有长度预算的检索摘录；不能启动整页或全文模型阅读。 |
| `model_fulltext` | 还可使用模型阅读器。原件完整性校验继续生效。 |

启用后，未登记文件默认为 `metadata_only`。同一已登记原件的卡片、PDF 和附属文件有冲突时取最严格的显式等级。只对有授权依据的材料登记相应等级。没有 `usage` 的旧库保留旧行为，不代表已核实版权。配置损坏报错。启用前应先在副本上验证代表性查询和阅读任务；移除整个 `usage` 字段将恢复旧库兼容模式，并非撤销单篇授权的方式。

`get_index(notes_dir)` 默认生成模型摘录索引。仅本地分析使用 `get_index(notes_dir, purpose="local_index")`。这些检查覆盖项目 RAG 的受控入口，不是文件系统访问控制，不能追溯撤回既有聊天或已发送的数据。

## 复核

在 CertAlpha 仓库根目录运行。两条检查脚本默认仅向终端输出；使用 `--out` 时必须指定新文件。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag_round2.py
.\.venv\Scripts\python.exe scripts/check_rag_round2.py
.\.venv\Scripts\python.exe scripts/check_rag_round1.py
```

配对题使用已知引文作为检索锚点，并要求两个回答对应同一卡片哈希和字符范围。未命中记为 `not_covered`。这是应用链路验收，不是独立语义召回基准。
