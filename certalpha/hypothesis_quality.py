"""Prospective hypothesis checks. No lookup of returns or performance-based ordering."""
from . import factor_choices as fc


def intent_note(topic, terms):
    if type(topic) is not int or not 0 <= topic < len(fc.TOPICS):
        raise ValueError("未登记的研究主题")
    if not terms or any(len(t)!=3 or type(t[1]) is not int or type(t[2]) is not int
                        or t[1] not in fc.WINDOWS for t in terms):
        return "窗口或符号未登记"
    target = ("reversal", "low_vol", "volume_contraction", "range_contraction")[topic]
    primary = [(w, sign) for atom, w, sign in terms if atom == target]
    if not primary or any(sign != 1 for _, sign in primary):
        return "反向假设，未直接检验「" + fc.TOPICS[topic][0] + "」"
    if topic == 0 and any(w not in (5, 10) for w, _ in primary):
        return "窗口超出新草稿的短期范围（5 或 10 日）"
    if len({t[1] for t in terms}) != 1:
        return "主项和对照项窗口不一致"
    if tuple((a,d) for a,_,d in terms) not in [atoms for _,atoms in fc.TOPICS[topic][1]]:
        return "联合机制未登记或次要因子方向错误"
    return ""


# A scenario explains why an observation might fail. It never certifies a mechanism.
CHECKS = (
    ("短期抛压消退可能带来价格修复", "买卖价差或低流动性造成表面反转",
     "以同池等权组合为对照，分流动性组核对反转组合的扣费超额收益和换手",
     "若仅在难成交组出现且扣费后消失，不支持可交易的修复假设"),
    ("稳健趋势可能集中在低波动股票", "动量或防御行业暴露已经解释全部信号",
     "以同窗口纯动量为对照，比较行业、市值控制后的配对 RankIC 差",
     "若相对纯动量的平均配对差不为正，不支持低波动带来的增量"),
    ("缩量下跌可能反映卖压衰竭", "停牌、交易不活跃或纯反转造成表面优势",
     "以同窗口纯反转为对照，在可成交且流动性相近的截面比较配对 RankIC",
     "若控制流动性后平均配对差不为正，不支持缩量带来的增量"),
    ("窄幅整理可能伴随趋势延续", "单纯动量或低波动风格足以解释差异",
     "以同窗口纯动量为对照，按波动率分组比较配对 RankIC，固定窗口后再验证",
     "若控制波动率后平均配对差不为正，不支持窄幅整理带来的增量"),
)


def challenge(topic, terms):
    problem = intent_note(topic, terms)
    if problem:
        raise ValueError(problem)
    mechanism, alternative, test, reject = CHECKS[topic]
    if topic == 0 and len(terms) == 2:
        mechanism = "低波动环境下短期抛压消退可能带来修复"
        alternative = "纯反转已经解释全部信号"
        test = "以同窗口纯反转为对照，在相同可成交截面比较配对 RankIC 与扣费收益"
        reject = "若平均配对 RankIC 差不为正，不支持低波动带来的增量"
    return dict(mechanism=mechanism, alternative=alternative, test=test, reject=reject)


def prompt_choices(topic, choices):
    menu = {}
    for key,option in choices.items():
        terms = option["terms"]
        c = challenge(topic, terms)
        menu[key] = dict(窗口=terms[0][1], 方向=fc.describe(terms)["predictions"],
                         变量=[fc.VARIABLES[a][0] for a,_,_ in terms],
                         机制=c["mechanism"], 替代解释=c["alternative"],
                         对照=c["test"], 失效条件=c["reject"], 历史同类数=len(option["similar"]))
    return menu
