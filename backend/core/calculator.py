"""Bounded arithmetic AST interpreter; never evaluates Python source."""
import ast
import math
import operator
import re

FUNCTIONS = {name: getattr(math, name) for name in ('sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'log', 'log10', 'exp', 'floor', 'ceil', 'hypot')}
FUNCTIONS.update(abs=abs, round=round, percent=lambda value, total=1: value * total / 100, mod=math.fmod, pow=math.pow)


def calculate(expression):
    if not isinstance(expression, str) or not 0 < len(expression) <= 2048:
        raise ValueError('Expression must contain 1–2048 characters.')
    source = re.sub(r'(\d+(?:\.\d+)?)\s*%', r'(\1/100)', expression).replace('^', '**')
    source = re.sub(r'\bof\b', '*', source, flags=re.I)
    tree = ast.parse(source.strip(), mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError('Expression is too complex.')
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
        elif isinstance(node, ast.Name) and node.id in ('pi', 'e', 'tau'):
            value = getattr(math, node.id)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10000:
                raise ValueError('Exponent exceeds calculator limit.')
            function = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Pow: math.pow}[type(node.op)]
            value = function(left, right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords and len(node.args) <= 3:
            args = [visit(arg) for arg in node.args]
            if node.func.id == 'round' and len(args) == 2:
                if not args[1].is_integer() or abs(args[1]) > 100:
                    raise ValueError('Invalid rounding precision.')
                args[1] = int(args[1])
            value = FUNCTIONS[node.func.id](*args)
        else:
            raise ValueError('Only arithmetic, numeric constants and registered mathematical functions are allowed.')
        if not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError('Result exceeds calculator range.')
        return float(value)
    value = visit(tree.body)
    return {'expression': expression, 'value': int(value) if value.is_integer() and abs(value) <= 2**53 else value}
