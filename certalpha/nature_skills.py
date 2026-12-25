"""Pinned Nature Skills reading guidance for the CertAlpha chat runtime."""
from pathlib import Path
import hashlib
import json

REVISION = "4a04b953c13c57adc51e202ce296597f00d29d67"
ROOT = Path(__file__).resolve().parents[1] / "external/nature-skills"
READING_FILES = (
    "skills/nature-paper-xray/SKILL.md",
    "skills/nature-paper-xray/references/deep-reading-protocol.md",
    "skills/nature-paper-xray/references/evidence-boundary.md",
    "skills/nature-reader/references/grounding-rules.md",
)


def reader_guidance(root=None):
    """Small pinned core for the dedicated bilingual-reader workflow."""
    root = Path(root or ROOT)
    manifest = json.loads((root / "source_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("revision") != REVISION:
        raise ValueError("Nature Skills 版本与已登记版本不一致")
    files = ("skills/nature-reader/static/core/principles.md",
             "skills/nature-reader/references/grounding-rules.md",
             "skills/nature-paper-xray/references/evidence-boundary.md")
    result = []
    for name in files:
        content = (root / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest["files"].get(name):
            raise ValueError("Nature Skills 文件校验失败: " + name)
        result.append(content.decode("utf-8"))
    return "\n".join(result)


def reading_guidance(root=None):
    root = Path(root or ROOT)
    manifest = json.loads((root / "source_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("revision") != REVISION:
        raise ValueError("Nature Skills 版本与已登记版本不一致")
    sections = ["[Nature Skills · 论文深读支持 · " + REVISION[:12] + "]"]
    for name in READING_FILES:
        path = root / name
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest["files"].get(name):
            raise ValueError("Nature Skills 文件校验失败: " + name)
        sections.append("\n[技能参考 " + name + "]\n" + content.decode("utf-8"))
    sections.append("""
[CertAlpha 项目适配]
以上技能用于精读方法与证据定位。经济假设任务继续遵守本项目七段合同，不自动转成全文翻译。
下载原文后使用 read_paper_section 和 locate_paper_quotes 读取并定位证据；未读部分须披露。
用小规模数值示例核对关键公式，例子明确标为教学示例，不得用作真实因子结果。
检查论文的数据/样本/频率/信息时点/预测期限，并逐节点解释公式对应关系。
需要结构化论文卡时先 read_skill nature-paper-card，并遵守其完整资源与准备/审计流程；
没有执行配套脚本和审计，不能声称完成该技能的正式论文卡。
数据共享声明用 nature-data；统计报告审查用 nature-statistics，均按需读取。
技能提供研究指导，不能解锁数据门、冻结协议、一次性授权、交易规则或 E4/E5 等级。
缺论文对应真实数据时必须停止预筛，不能自动替换成合成面板、日线代理或其他股票池。
论文评分不是因子有效性证据；论文理解、回测收益和独立验证须分别报告。
""")
    return "\n".join(sections)
