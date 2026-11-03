"""Bounded static expansion of Qlib loader templates; upstream code is not run."""
from __future__ import annotations

import ast
import hashlib
import json
import operator
from pathlib import Path


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class TemplateReader:
    """Allow only strings/containers, finite loops and the loader's local use predicate."""
    def __init__(self):
        self.steps = 0

    def value(self, node, env):
        self.steps += 1
        if self.steps > 100_000:
            raise ValueError('template expansion budget exceeded')
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.value(item, env) for item in node.elts]
        if isinstance(node, ast.Dict):
            return {self.value(k, env): self.value(v, env) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Subscript):
            return self.value(node.value, env)[self.value(node.slice, env)]
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod, ast.Sub)):
            left, right = self.value(node.left, env), self.value(node.right, env)
            if isinstance(node.op, ast.Mod) and isinstance(right, list):
                right = tuple(right)
            return {ast.Add: operator.add, ast.Mod: operator.mod, ast.Sub: operator.sub}[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not self.value(node.operand, env)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = self.value(node.operand, env)
            if type(value) in {int, float}:
                return -value
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(self.value(v, env) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(self.value(v, env) for v in node.values)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = self.value(node.left, env), self.value(node.comparators[0], env)
            ops = {ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
                   ast.Is: operator.is_, ast.NotEq: operator.ne, ast.Eq: operator.eq}
            if type(node.ops[0]) in ops:
                return ops[type(node.ops[0])](left, right)
        if isinstance(node, ast.IfExp):
            return self.value(node.body if self.value(node.test, env) else node.orelse, env)
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            gen = node.generators[0]
            if not isinstance(gen.target, ast.Name) or gen.ifs or gen.is_async:
                raise ValueError('unsupported comprehension')
            values = self.value(gen.iter, env)
            if len(values) > 1000:
                raise ValueError('oversized comprehension')
            return [self.value(node.elt, {**env, gen.target.id: item}) for item in values]
        if isinstance(node, ast.Call) and not node.keywords:
            args = [self.value(v, env) for v in node.args]
            if isinstance(node.func, ast.Name) and node.func.id == 'range':
                if not all(type(v) is int and abs(v) <= 1000 for v in args):
                    raise ValueError('invalid range')
                return list(range(*args))
            if isinstance(node.func, ast.Name) and node.func.id == 'str' and len(args) == 1 and type(args[0]) in {int, float, str}:
                return str(args[0])
            if isinstance(node.func, ast.Name) and node.func.id == 'use':
                return args[0] not in env['exclude'] and (env['include'] is None or args[0] in env['include'])
            if isinstance(node.func, ast.Attribute):
                obj = self.value(node.func.value, env)
                if node.func.attr == 'get' and type(obj) is dict:
                    return obj.get(*args)
                if node.func.attr in {'lower', 'upper'} and type(obj) is str and not args:
                    return obj.lower() if node.func.attr == 'lower' else obj.upper()
        raise ValueError(f'unsupported template syntax: {type(node).__name__}')

    def statements(self, nodes, env):
        for node in nodes:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue  # docstring
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                env[node.targets[0].id] = self.value(node.value, env)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and isinstance(node.op, ast.Add):
                env[node.target.id] += self.value(node.value, env)
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and not node.orelse:
                values = self.value(node.iter, env)
                if len(values) > 1000:
                    raise ValueError('oversized loop')
                for value in values:
                    env[node.target.id] = value
                    self.statements(node.body, env)
            elif isinstance(node, ast.If):
                self.statements(node.body if self.value(node.test, env) else node.orelse, env)
            elif isinstance(node, ast.FunctionDef) and node.name == 'use':
                expected = 'return x not in exclude and (include is None or x in include)'
                if len(node.body) != 1 or ast.unparse(node.body[0]) != expected:
                    raise ValueError('unexpected use predicate')
            elif isinstance(node, ast.Return):
                raise _Return(self.value(node.value, env))
            else:
                raise ValueError(f'unsupported template statement: {type(node).__name__}')


def extract_qlib_catalogs(path):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    result = {}
    for name in ('Alpha158DL', 'Alpha360DL'):
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_feature_config')
        env = {'config': ast.literal_eval(fn.args.defaults[0])} if fn.args.defaults else {}
        try:
            TemplateReader().statements(fn.body, env)
        except _Return as returned:
            fields, names = returned.value
        else:
            raise ValueError('loader did not return a catalog')
        if len(fields) != len(names) or len(set(names)) != len(names):
            raise ValueError('invalid feature names')
        if not all(type(v) is str for v in fields + names):
            raise ValueError('non-string catalog')
        result[name.removesuffix('DL')] = dict(zip(names, fields))
    if len(result['Alpha158']) != 158 or len(result['Alpha360']) != 360:
        raise ValueError('upstream default catalog size changed')
    return result


def canonical_expression(expression):
    import re
    converted = re.sub(r'\$([a-zA-Z_][a-zA-Z_0-9]*)', r'field_\1', expression)
    return ast.dump(ast.parse(converted, mode='eval'), include_attributes=False)
