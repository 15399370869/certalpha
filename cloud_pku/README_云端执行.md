# CertAlpha 北京复赛云执行包

本包只用于北京复赛 CertAlpha 的 CSMAR-only 冻结四外折 y5 机器学习工作线。它不包含、也不允许生成已退役数据链的 replay、outer apply/score、holdout/final 或历史封存工件。

## 包含内容

- `Dockerfile`：Python 3.12 Linux 容器，依赖以 `requirements.lock` 为准；
- `scripts/build_cloud_bundle.py`：从本仓库生成最小源码与训练输入包；
- `scripts/run_pku_pipeline.py`：云端依序运行折内 Alpha 选择、十模型矩阵与 manifest；
- `scripts/verify_return_bundle.py`：下载回传件后的本地核验；
- `config/cloud_jobs.json`：CPU 与 GPU 任务资源模板。

## 本地生成待上传包

在 CertAlpha 仓库根执行：

```powershell
.\.venv\Scripts\python.exe cloud_pku\scripts\build_cloud_bundle.py `
  --repo . `
  --out D:\certalpha_cloud_staging\pku_run_001
```

输出目录：

```text
pku_run_001/
├─ source/                 # Docker build context
├─ input/pku_csmar/       # 仅白名单训练输入
├─ source_manifest.json
└─ input/pku_csmar/cloud_input_manifest.json
```

构建器拒绝原始 `y_ret_1d.parquet`、任意含 `holdout`/`final`/`replay`/`batch` 的数据路径、凭证目录与已退役数据链工件。

## 云端执行

容器需要两个挂载点：

```text
/workspace/input/pku_csmar  ← 上传后的 input/pku_csmar
/workspace/output            ← 空的、可写的云端输出目录
```

构建镜像：

```bash
docker build -t certalpha-pku-cloud:latest -f cloud_pku/Dockerfile source
```

运行：

```bash
docker run --rm \
  -v /cloud/input/pku_csmar:/workspace/input/pku_csmar:ro \
  -v /cloud/output:/workspace/output \
  certalpha-pku-cloud:latest \
  --job ml --exp pku_oof_v1 --folds 1,2,3,4
```

云端任务先逐件验证输入 SHA，再运行：

1. `pku_alpha_select.py`：每个外折训练期内重选 Top20 公式因子；
2. `pku_ml.py`：Ridge、LightGBM、LambdaRank、CatBoost RMSE、CatBoost YetiRank 的 R/RA 矩阵；
3. `pku_manifests.py`：协议、特征、折和模型 manifest。

## 本地验证回传结果

```powershell
.\.venv\Scripts\python.exe cloud_pku\scripts\verify_return_bundle.py `
  --return-dir D:\certalpha_cloud_return\pku_run_001 `
  --expected-input-manifest D:\certalpha_cloud_staging\pku_run_001\input\pku_csmar\cloud_input_manifest.json
```

通过前，不得将云端输出写入网页“已验证”状态或用于正式材料。

## 云端资源

- CPU 主任务：16 核、64GB 内存、至少 120GB 临时 SSD；
- 深度模型：在冻结协议与真实非 Mock 后端就绪后，增加一张显存至少 16GB 的 GPU；
- 使用私有存储或安全文件传输；
- 不把密钥写入镜像、脚本、日志或训练包。

## 当前边界

- 本包没有上传数据；
- 本包没有创建或启动云实例；
- 本包没有读取 holdout/final 标签；
- GPU 深度模型和真实 Kronos 只有资源契约，待其协议和后端冻结后才可启动。


