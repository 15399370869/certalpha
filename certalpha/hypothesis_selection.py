"""Semantic workbench interface, separate from the frozen diagnostic scoring rules."""
from .hypothesis_quality import prompt_choices as build_menu


def prompt_choices(topic, choices):
    menu = build_menu(topic, choices)
    for key,item in menu.items():
        option = choices[key]
        baseline = ("同池等权", "纯动量", "纯反转", "纯动量")[topic]
        if topic==0 and len(option["terms"])==2:
            baseline="纯反转"
        item.update(名称=option["mechanism"], 对照对象=baseline)
    return menu


def semantic_choices(menu):
    """No positional answer codes. Show each mechanism once, with all its legal windows."""
    groups = {}
    for item in menu.values():
        fields = {k:v for k,v in item.items() if k!="窗口"}
        group = groups.setdefault(item["名称"],dict(**fields,可选窗口=[]))
        if any(group[k]!=v for k,v in fields.items()):
            raise ValueError("同名机制定义不一致")
        group["可选窗口"].append(item["窗口"])
    return list(groups.values())


def select(menu, obj):
    if obj=={"放弃":True} and obj["放弃"] is True:
        return "X0"
    if (not isinstance(obj,dict) or set(obj)!={"名称","窗口","对照对象"}
            or type(obj["窗口"]) is not int):
        raise ValueError("必须指明机制、窗口与对照对象")
    keys = [key for key,item in menu.items() if all(item[k]==v for k,v in obj.items())]
    if len(keys)!=1:
        raise ValueError("无法唯一确定预登记方案")
    return keys[0]+"0"
