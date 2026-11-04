# 开发工作副本

日常开发使用 development 分支，并在此工作副本修改、测试和提交。上传前审查数据来源和敏感信息。Git 不包含全部大型数据；备份 Release 上传及核验状态见 main 分支的 UPLOAD_STATUS.json。

BACKUP_MANIFEST.json 绑定 main 的历史备份代码。恢复该备份时请先检出 main 对应快照再执行 RESTORE_BACKUP.py；development 分支可能已修改清单中的代码文件。

数据尚未恢复时，依赖实际行情、实验工件或凭据的验证应明确报告缺口，不得用虚构数据通过。
