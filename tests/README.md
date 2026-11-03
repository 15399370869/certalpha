# tests/ 运行纪律

## 统一入口

`python tests/run_all.py`（inventory 门严格）；新增/修改测试后仅在完整回归
GREEN 时 `python tests/run_all.py --refresh-inventory` 重封存，普通运行绝不
自动学习变少/变多的测试集。子件以 `python <file>` 直跑执行（cwd=tests/，
PYTHONPATH=仓库根），因此每个 pytest 风格件必须带 `__main__` 摘要尾，输出
`{"passed":N,"total":N,"skipped":0,"status":"pass"}`；任何 skip>0 在 release
回归判不可接受。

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
