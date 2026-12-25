"""Hermes 技能桥 — 索引/读取/白名单执行 SKILL.md 技能包.

Hermes 技能是 markdown 指令包(SKILL.md frontmatter: name/description
+ 可选 scripts/*.py)。本桥做三件事:
    1. load()    扫描全部 SKILL.md 建索引(名称/描述/正文/脚本清单)
    2. get_skill 读取技能指令正文 → 供对话端注入提示词(技能增强生成)
    3. run_script 白名单执行技能自带脚本(如 research/arxiv 的检索脚本)

安全纪律: run_script 只允许执行"技能目录内、索引时登记过的 .py"、
无 shell、30s 超时、输出截断 —— 不执行任何模型编造的命令行。

技能目录解析优先级(参赛包离线可用):
    环境变量 CERTALPHA_HERMES_SKILLS > 包内 skills/(论文爬取技能随包分发)
    > 开发机 D:\\Hermes\\skills。
"""
from __future__ import annotations
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail


import os
import json
import hashlib
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

_PKG_SKILLS = Path(__file__).resolve().parent.parent / "skills"   # 参赛包内目录
_DEV_SKILLS = _ca_path('CERTALPHA_HERMES_ROOT', r"\skills")


def _default_skills_dir() -> str:
    if _PKG_SKILLS.is_dir():
        return str(_PKG_SKILLS)
    return _DEV_SKILLS


DEFAULT_SKILLS_DIR = _default_skills_dir()
_SCRIPT_TIMEOUT_S = 30
_SCRIPT_OUT_CHARS = 6000


def skills_dir() -> str:
    return os.environ.get("CERTALPHA_HERMES_SKILLS", DEFAULT_SKILLS_DIR)


@dataclass
class HermesSkill:
    name: str
    description: str
    path: Path            # SKILL.md 位置
    body: str             # frontmatter 之后的指令正文
    scripts: list[str] = field(default_factory=list)   # 相对 SKILL.md 的脚本路径

    def cite(self) -> str:
        return f"{self.name} ({self.path})"


_FM_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.S)


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """解析 SKILL.md 的 YAML frontmatter(只取 name/description, 不引 YAML 库)。"""
    m = _FM_RE.match(text)
    meta: dict[str, str] = {}
    if m:
        fm = m.group(1)
        cur_key = None
        for line in fm.splitlines():
            kv = re.match(r"^(\w[\w-]*):\s*(.*)$", line)
            if kv:
                cur_key = kv.group(1)
                meta[cur_key] = kv.group(2).strip().strip("\"'")
            elif cur_key and line.startswith("  ") and meta.get(cur_key):
                meta[cur_key] += " " + line.strip()
        body = text[m.end():]
    else:
        body = text
    return meta, body.strip()


class HermesBridge:
    """技能索引 + 白名单脚本执行。skills 目录不存在时 load 为空不报错。"""

    def __init__(self, root: str | None = None):
        self.root = Path(root or skills_dir())
        self.local_config = (None if root is not None else
            Path(__file__).resolve().parents[1] / "certalpha_runs/local_research_skills.json")
        self.resource_roots = {}
        self.load_warnings = []
        self.extra_roots = ([] if root is not None else [
            Path(__file__).resolve().parents[1] / "skills",
            Path(_DEV_SKILLS),
            Path(__file__).resolve().parents[1] / "external/nature-skills/skills"])
        self.skills: dict[str, HermesSkill] = {}
        self.loaded = False

    # ------------------------------------------------------------------
    def load(self) -> "HermesBridge":
        self.skills.clear()
        self.resource_roots.clear()
        self.load_warnings.clear()
        # Add vendored skills without replacing the existing Hermes library.
        for skill_root in [self.root, *self.extra_roots]:
            if not skill_root.is_dir():
                continue
            for skill_md in sorted(skill_root.rglob("SKILL.md")):
                try:
                    text = skill_md.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                meta, body = _parse_frontmatter(text)
                name = meta.get("name") or skill_md.parent.name
                scripts = [str(p.relative_to(skill_md.parent)).replace("\\", "/")
                           for p in skill_md.parent.glob("scripts/*.py")]
                if name in self.skills:
                    continue
                self.resource_roots[name] = skill_root.resolve()
                self.skills[name] = HermesSkill(
                    name=name,
                    description=meta.get("description", ""),
                    path=skill_md, body=body, scripts=scripts)
        if self.local_config and self.local_config.is_file():
            try:
                config = json.loads(self.local_config.read_text(encoding="utf-8"))
                if config.get("schema") != "certalpha-local-research-skills-v1":
                    raise ValueError("unknown local skill registry")
                for entry in config["skills"]:
                    path = Path(entry["path"]).resolve()
                    boundary = Path(entry["resource_root"]).resolve()
                    if not path.is_relative_to(boundary):
                        raise ValueError("local skill path outside its source tree")
                    raw = path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                        raise ValueError("local skill hash mismatch: " + entry["alias"])
                    meta, body = _parse_frontmatter(raw.decode("utf-8-sig"))
                    name = entry["alias"]
                    if name in self.skills:
                        raise ValueError("duplicate local skill alias: " + name)
                    self.resource_roots[name] = boundary
                    self.skills[name] = HermesSkill(name, meta.get("description", ""), path, body, [])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.load_warnings.append(str(exc))
        self.loaded = True
        return self

    def _ensure(self):
        if not self.loaded:
            self.load()

    # ------------------------------------------------------------------
    def list_skills(self) -> list[tuple[str, str]]:
        self._ensure()
        return [(s.name, s.description[:160]) for s in self.skills.values()]

    def get_skill(self, name: str) -> HermesSkill:
        self._ensure()
        sk = self.skills.get(name)
        if sk is None:                       # 允许按目录名兜底匹配
            for s in self.skills.values():
                if s.path.parent.name == name:
                    return s
            raise KeyError(f"未找到技能 {name!r}; 可用: {sorted(self.skills)[:20]}")
        return sk

    def read_resource(self, name: str, relative_path: str, offset: int = 0) -> str:
        """Read documented skill references; never execute files or leave the source tree."""
        sk = self.get_skill(name)
        path = (sk.path.parent / relative_path).resolve()
        boundary = self.resource_roots.get(sk.name, sk.path.parent.resolve())
        if not path.is_relative_to(boundary) or path.suffix.lower() not in (".md", ".yaml", ".yml", ".json", ".txt"):
            raise ValueError("技能资源路径或文件类型不允许")
        text = path.read_text(encoding="utf-8-sig")
        offset = int(offset)
        if not 0 <= offset <= len(text):
            raise ValueError("技能资源偏移无效")
        end = min(len(text), offset + 12000)
        return json.dumps({"skill": sk.name, "resource": relative_path,
            "offset": offset, "text": text[offset:end],
            "next_offset": end if end < len(text) else None}, ensure_ascii=False)

    def skills_prompt(self, max_skills: int = 30) -> str:
        """技能清单 → 对话端系统提示片段。"""
        items = self.list_skills()
        priority = ['certalpha-experiment-review', 'certalpha-factor-research',
                    'certalpha-project-qa', 'certalpha-multifactor-research', 'market-data-operations',
                    'hithink-finance', 'pdf-reading']
        order = {name: idx for idx, name in enumerate(priority)}
        items = sorted(items, key=lambda item: order.get(item[0], len(priority)))[:max_skills]
        if not items:
            return "(Hermes 技能库不可用或为空)"
        lines = [f"- {n}: {d}" for n, d in items]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def run_script(self, skill_name: str, script: str,
                   args: list[str] | None = None) -> str:
        """白名单执行技能脚本: 必须是索引登记过的 scripts/*.py。"""
        sk = self.get_skill(skill_name)
        norm = script.replace("\\", "/")
        if norm not in sk.scripts:
            raise ValueError(
                f"脚本 {script!r} 不在技能 {skill_name!r} 白名单内; "
                f"可用: {sk.scripts}")
        path = (sk.path.parent / norm).resolve()
        if not path.is_relative_to(sk.path.parent.resolve()):
            raise ValueError("脚本路径逃逸技能目录, 已拒绝")
        proc = subprocess.run(
            [sys.executable, str(path), *(args or [])],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=_SCRIPT_TIMEOUT_S, cwd=str(sk.path.parent))
        # 非零退出 = 脚本失败(如国内直连 arxiv 被重置 WinError 10054)——
        # 必须 raise 让上层走直连兜底/换路, 而不是把 traceback 当结果喂回模型。
        # (2026-09-10 评委环境审计: 旧实现只拼 stdout+stderr 返回, 技能网络
        #  一抖对话 agent 就拿到裸 traceback, 且 _arxiv_direct 兜底永不触发)
        if proc.returncode != 0:
            raise RuntimeError(
                f"技能脚本 {skill_name}/{norm} 退出码 {proc.returncode}: "
                f"{(proc.stderr or proc.stdout or '')[-300:]}")
        out = (proc.stdout or "")
        return out[:_SCRIPT_OUT_CHARS]
