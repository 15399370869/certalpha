# tests/ 运行纪律

## 选择测试入口

在 CertAlpha 仓库根目录使用项目的 Python 3.12 环境。例如在 Windows PowerShell 运行：

| 用途 | 命令 | 数据和写入 |
|---|---|---|
| 离线短测 | `.venv/Scripts/python.exe tests/run_all.py --suite offline` | 精选的成本归因、日期对齐、排名、暴露和运行器校验。只需源码、随库夹具和已安装的依赖，可在没有历史运行目录的环境执行。 |
| 历史工件集成 | `.venv/Scripts/python.exe tests/run_all.py --suite history` | 核验多因子成本账本与注册表、tsfresh 候选集与冻结合同，以及前视审计清单。缺任一输入会报缺失路径并退出失败。可用 `CERTALPHA_COST_HISTORY_DIR` 指向另存的同一版归档。 |
| 验证已有封存 | `.venv/Scripts/python.exe tests/run_all.py --suite full` | 默认入口。先校验锁定环境和封存清单，再对所有顶层 `test_*.py` 逐文件执行；需要项目数据和历史工件。 |
| 重新封存候选版本 | `.venv/Scripts/python.exe tests/run_all.py --suite full --refresh-inventory --fail-fast` | 文件增删后运行。首个失败即退出，清单保留；去掉 `--fail-fast` 可收集整轮失败。只有覆盖全部文件、用例通过、无跳过且测试输入和执行代码无漂移，才允许更新清单。 |

前两个套件都是诊断用子集，不生成发布用例总数、不更新封存件。未列入短测的旧式脚本和慢测仍由 full 运行。不要用直接执行 pytest 的结果代替封存；项目既有 pytest 用例也有自己输出摘要的独立脚本。

在仓库根运行 `.venv/Scripts/python.exe tests/check_source_only.py` 可复现源码交付场景。它将 Python 源码、短测清单中的文件、配置和合成夹具复制到临时目录，复用同一解释器运行 offline 套件，结束后清理副本。

运行 `.venv/Scripts/python.exe tests/check_inventory.py` 可单独核对当前发现的文件与封存基线。它输出文件增删、哈希变化和配置差异。完全一致时返回 0，出现差异时返回 1。

### 成本归因夹具

`fixtures/cost_ledger_synthetic_v1.json` 使用人工行情生成，包含 3 只虚拟股票、8 个行情日、7 个结算日和 5 笔模拟成交。生成时使用 `test_portfolio_execution_layer._panel(8, 3)`，从第 4 行起反转分数，持股数 1、调仓间隔 1、初始资金 100,000 元、公司行动为空。账本按分计价。买卖参考成交额分别为 297,775 元和 199,287 元，五类成本合计 817.38 元。测试独立断言明细、收益和换手，并要求总成本被篡改一分钱时对账失败。它只用于验证计算逻辑；历史集成仍单独验证原账本 5,156,760.79 元的成本锚点。

## Windows symlink 替代覆盖（R23-C）

`test_replay_publication.py::test_collector_rejects_symlinked_fold_member`
优先真造 `os.symlink`；无 Developer Mode 特权（WinError 1314）时回退
`mklink /J` 目录 junction —— junction 同为 NTFS reparse point（实测
`st_file_attributes` 带 0x400 位），走 collector `_unsafe_link` 的同一拒绝
路径，非语义降级。两者都造不出（非 Windows）才允许 skip，此时本文件在
run_all 判 fail——symlink 面**必须**有真执行覆盖才算绿。

`test_replay_package_security.py::test_symlink_member_is_rejected` 与
`test_unsafe_paths_are_rejected`（`../escape`、绝对路径、盘符、UNC、反斜杠、
`.` 段）不依赖任何主机特权，zip 内嵌 symlink 位由 `external_attr` 伪造，
始终真测。
