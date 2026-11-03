# s4u_apply.ps1 [0] 完整性自检失效 —— 更正注记 (not a rewrite of the run record)

## 现象
attempt2 记录里 `elevated=False` / `integrity=Medium/other`，而同一份代码路径在非提权 attempt1 被 `Access is denied.` 拒绝、attempt2 却成功。

## 判定
这是**检测器写法失效**，不是提权失败：[Security.Principal.WindowsIdentity]::GetCurrent().Groups 不返回完整性级别 SID (S-1-16-*)，
所以三个 S-1-16 分支全部落空，落到默认字符串 Medium/other。

## 提权确已发生的证据 (推断链，如实标注)
1. attempt1：同一脚本、同一操作 `Set-ScheduledTask -Principal S4U`，非提权 => Access is denied.
2. attempt2：唯一变化 = 经 `Start-Process -Verb RunAs` 发起并由用户接受 UAC 提示 (launcher 报告 elevated exit code=0)；
   同一操作成功 applied=True，且三条 XML 验收比较全部通过。
3. 因此更严格的表述是：现有证据支持 attempt2 获得了完成 `Set-ScheduledTask` 所需的提升权限；
   由于运行时完整性检测器失效，当前没有保存 attempt2 的直接 High Mandatory Level 读数，
   因此完整性等级保持 SUPPORTED，不提升为 CONFIRMED。

## 证据分级（严格口径）
| 命题 | 证据等级 |
| --- | --- |
| 原检测器输出 elevated=False / Medium-other | CONFIRMED（原始记录直接证明） |
| 检测器实现存在缺陷（WindowsIdentity.Groups 不含 S-1-16-*） | CONFIRMED（代码路径 + 复测可证） |
| attempt2 实际获得了完成注册所需的足够权限 | SUPPORTED |
| attempt2 运行于 High Mandatory Level | SUPPORTED（无当时 whoami /groups 或系统事件直证） |
| 任务定义成功变为 S4U | CONFIRMED（前后 XML + 任务回读） |
**不动原记录**：scheduled_task_s4u_delta_attempt2.json / attempts.jsonl 保持字节不变，本注记单独存档。

## 修法 (已应用到脚本，供将来再次使用)
[0] 段改为解析 `whoami /groups` 里的 `S-1-16-12288` (High) / `S-1-16-16384` (System) 行，不再依赖 WindowsIdentity.Groups。
