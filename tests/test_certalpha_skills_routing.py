# -*- coding: utf-8 -*-
"""三个 CertAlpha 专用 Skill 的发现、路由与可读性合同。"""
import re

from certalpha.hermes_bridge import HermesBridge

EXPECTED = ("certalpha-experiment-review", "certalpha-factor-research", "certalpha-project-qa")


def _bridge() -> HermesBridge:
    return HermesBridge().load()


def test_certalpha_skills_are_discoverable():
    bridge = _bridge()
    for name in EXPECTED:
        assert name in bridge.skills, f"未索引到 {name}"
        skill = bridge.get_skill(name)
        assert skill.body.strip(), "SKILL.md 正文为空"


def test_skills_are_in_prompt_head_and_not_truncated():
    bridge = _bridge()
    lines = bridge.skills_prompt().splitlines()
    head = "\n".join(lines[:3])
    for name in EXPECTED:
        assert name in head, f"{name} 未进入技能清单前 3 条"
    # read_skill 截断 6000 字符：正文必须完整可读
    for name in EXPECTED:
        assert len(bridge.get_skill(name).body) < 6000, f"{name} 正文超过 6000 字符"


def test_declared_reference_paths_exist():
    """SKILL.md 正文点名的 references/ 文件必须真实存在，否则 read_skill_resource 会失败。"""
    bridge = _bridge()
    for name in EXPECTED:
        skill = bridge.get_skill(name)
        declared = set(re.findall(r"references/[A-Za-z0-9_.-]+\.md", skill.body))
        assert declared, f"{name} 未声明任何 references 文件"
        for rel in declared:
            assert (skill.path.parent / rel).is_file(), f"{name} 声明的 {rel} 不存在"
    bridge = _bridge()
    for name in EXPECTED:
        skill = bridge.get_skill(name)
        refs = sorted(p for p in (skill.path.parent / "references").glob("*.md"))
        assert refs, f"{name} 缺少 references 检查表"
        out = bridge.read_resource(name, f"references/{refs[0].name}")
        assert '"text"' in out and len(out) > 200
