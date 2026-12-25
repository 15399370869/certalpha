# 代码、数据与协议真实指纹 v1

## 结论

正式运行身份由四个 64 位 SHA-256 组成：

1. `code.root_sha256`：覆盖包代码、入口脚本、网页前端源码、验证测试、协议 profile、PIT 字段合同与依赖锁文件，逐文件读取真实字节；
2. `data.root_sha256`：覆盖指定数据根目录下的真实 Parquet/CSV/Excel/JSON 等文件，不采信数据目录中预写的摘要；
3. `protocol.root_sha256`：覆盖完整研究配置与执行语义的规范化 JSON；
4. `run_root_sha256`：用域分离哈希把上述三项绑定为一次运行的唯一身份。

证书同时保存每个文件的相对路径、字节数和 SHA-256。验证时会重新遍历同一 scope，以下任一情况均失败：文件缺失、文件新增、内容变化、协议变化、证书字段被改、运行根被改。验证命令不会自动刷新期望值。

## 正式生成与复核

先将完整协议写入 JSON（不得只写协议名称），再执行：

```bat
.venv\Scripts\python.exe scripts\fingerprint_run.py build ^
  --data-root data_wind ^
  --follow-data-junctions ^
  --protocol-json certalpha_runs\protocol.json ^
  --out certalpha_runs\fingerprints\run_certificate.json
```

复核：

```bat
.venv\Scripts\python.exe scripts\fingerprint_run.py verify ^
  --data-root data_wind ^
  --protocol-json certalpha_runs\protocol.json ^
  --certificate certalpha_runs\fingerprints\run_certificate.json
```

返回码 `0` 才表示通过；返回码 `2` 表示至少一项不一致。证书应保存在被验证 scope 之外，避免自引用。

## 边界

- 这是完整性与复现身份，不是电子签名。若攻击者能同时替换文件和证书，须把 `certificate_sha256` 另存到只读介质、Git tag、对象锁定存储或第三方时间戳服务。
- 指纹证明“输入字节与协议相同”，不自动证明数据经济含义正确，也不代替从原始行情独立复算指标。
- `created_at_utc` 仅是证书元数据，不参与代码、数据、协议或运行根；因此同一输入重复构建的四个根一致。
- 正式证书必须使用完整数据 scope。只对查询子集建证书时，必须在证书之外显著标注其适用范围，不能冒充全库指纹。
- 本仓库 `data_wind` 的表目录是 Windows Junction。`--follow-data-junctions` 只放宽数据目录的父级 Junction：证书仍按逻辑相对路径记录并读取目标真实字节，文件级符号链接仍拒绝；代码 scope 永远禁止链接。
