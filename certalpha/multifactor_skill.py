"""Select the bundled multifactor research instructions, never past answers or results."""
import re
from pathlib import Path

NAME = "certalpha-multifactor-research"
_BUNDLED = Path(__file__).resolve().parents[1] / "skills" / NAME / "SKILL.md"
_TOPIC = re.compile(
    r"多因子(?!认证|验证|身份验证|登录|鉴权|安全)|因子(?:合成|组合|加权|配权|增量|权重)"
    r"|(?:滚动|收缩|增量|正交化?)ICIR|(?:rolling|shrunk|shrinkage)ICIR|multi-?factor(?:research|portfolio|weight)"
    r"|(?:财务因子|量价因子|因子|ROE|CFP|现金流|账面市值比|财务版本).{0,32}(?:贡献|增量|正交|共同样本|独立信息|换版)"
    r"|(?:加入|新加|增加|去掉|剔除|叠加|正交化).{0,16}(?:因子|ROE|BP(?![A-Za-z])|CFP|现金流|账面市值比)"
    r"|(?:新增|加入|加入后|检验|复核|验证).{0,16}(?:因子增量|财务增量|财务贡献|权重方案)"
    r"|(?:原组合|量价组合|组合收益).{0,32}(?:换库|财务库|股票池|财务覆盖|共同样本)"
    r"|(?:等权|手动权重|动态权重|ICIR加权).{0,24}(?:等权|手动权重|动态权重|ICIR加权)"
    r"|(?:IC(?:IR)?|排序能力).{0,16}(?:提升|改善|提高|变好).{0,20}(?:扣费|收益|换手|亏损)",
    re.I,
)
_FOLLOW = re.compile(
    r"^(?:那|再|请|帮我|继续|先|只|把|换成|如果|用|按|看|考虑|去掉|剔除|对比|比较|验证|重跑|检验|做|就)*"
    r"(?:优化|分析|验证|重跑|看|比较|算|上面|刚才|这组|共同样本|同条件|同样本|交集|换手|扣费|成本|"
    r"交易成本|权重|等权|前半段|后半段|最后一期|样本外|置信区间|收缩|滚动|手动|ROE|BP|CFP|ICIR|这个提升|这个增量)?"
    r"(?:呢|了吗|怎么样|有用吗|还成立吗|显著吗|结果|一下|是否显著)?[吗呢？?。.！!]*$", re.I,
)
_SKIP = re.compile(r"(?:不要|不用|不使用|别|禁用|跳过)(?:再)?(?:加载|使用|调用)?(?:多因子研究技能|技能|\$?" + NAME + r")", re.I)
_TERM = r"(?:多因子(?:合成|组合)?|(?:滚动|收缩|增量)?ICIR|因子权重)"
_DEFINITION = re.compile(
    rf"(?:请问)?(?:(?:解释一下|解释|什么是|请解释){_TERM}|{_TERM}(?:是什么|的定义|是什么意思|怎么定义))[?？。]*",
    re.I,
)


def requested(text: str, history: list[dict]) -> bool:
    # Follow only consecutive short user continuations; a topic change ends inheritance.
    def messages():
        yield text
        for row in reversed(history):
            if row.get("role") == "user":
                yield row.get("content", "")

    for item in messages():
        q = re.sub(r"\s+", "", str(item))
        if not q or _SKIP.search(q):
            return False
        if NAME in q.lower():
            return True
        if _DEFINITION.fullmatch(q):
            return False
        if _TOPIC.search(q):
            return True
        if len(q) > 40 or not _FOLLOW.fullmatch(q):
            return False
    return False


def guidance(bridge, text: str, history: list[dict]) -> str:
    """Implicit activation is limited to the project copy, even with external registries."""
    if not requested(text, history):
        return ""
    try:
        skill = bridge.get_skill(NAME)
        if skill.path.resolve() != _BUNDLED or not skill.body.strip():
            return ""
    except (AttributeError, KeyError, OSError, RuntimeError):
        return ""
    return f"[本轮已加载项目技能 {NAME}，仅提供方法，不代表实验已运行]\n{skill.body}"
