"""Two in-process tools and their contracts."""
import ast
import json
import operator
import re
import unicodedata
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def failure(code, message, next_step):
    return {"ok": False, "code": code, "message": message, "next_step": next_step}


def calculate(expression):
    """Support signed decimals, + - * /, and parentheses."""
    expression = unicodedata.normalize("NFKC", expression).translate(
        str.maketrans({"×": "*", "÷": "/", "−": "-"})).strip()
    if not expression or len(expression) > 160 or not re.fullmatch(r"[0-9.+*/() \t-]+", expression):
        return failure("invalid_expression", "表达式包含不支持的字符或长度超限。",
                       "仅传数字、括号和 + - * /，不要附带单位、等号或说明。")

    def visit(node):
        if isinstance(node, ast.Constant):
            literal = ast.get_source_segment(expression, node)
            if literal and NUMBER.fullmatch(literal):
                return Decimal(literal)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError
            return OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            return UNARY[type(node.op)](visit(node.operand))
        raise ValueError("unsupported expression")

    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 75:
            raise ValueError("expression is too complex")
        with localcontext() as ctx:
            ctx.prec = 34
            ctx.Emax = 50
            ctx.Emin = -50
            value = visit(tree.body)
            text = format(value, "f")
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            if value == 0:
                text = "0"
    except ZeroDivisionError:
        return failure("division_by_zero", "分母为零，结果未定义。", "说明除零原因，或请用户修改分母。")
    except (DecimalException, SyntaxError, ValueError):
        return failure("invalid_expression", "表达式无法求值。", "检查括号和四则运算符后再提交。")
    return {"ok": True, "expression": expression, "value": text, "source": "Decimal 四则运算"}


def tool_spec(name, description, field, detail):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {
            field: {"type": "string", "description": detail},
        }, "required": [field], "additionalProperties": False},
    }}


class Toolbox:
    def __init__(self, catalog_path=ROOT / "catalog.json"):
        catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        self.source = catalog["source"]
        self.currency = catalog["currency"]
        self.index = {}
        for name, item in catalog["items"].items():
            for alias in [name, *item["aliases"]]:
                self.index[alias] = {"item": name, "price": item["price"], "unit": item["unit"]}
        self.tools = {
            "lookup_price": ("item", self.lookup, tool_spec(
                "lookup_price", "按商品名查询本地文具目录的单价。查目录价格时必须使用。",
                "item", "单个商品名称，例如笔记本，不包含数量。")),
            "calculator": ("expression", calculate, tool_spec(
                "calculator", "精确计算四则运算或价格合计。合计金额用已查到的单价代入。",
                "expression", "仅数字、括号和 + - * /，例如 8.60*3+3.75*2。")),
        }

    @property
    def specs(self):
        return [spec for _, _, spec in self.tools.values()]

    def lookup(self, item):
        key = unicodedata.normalize("NFKC", item).strip()
        if key not in self.index:
            return failure("empty", f"演示目录没有商品「{key}」的单价。",
                           "说明未收录，询问商品名称或单价。")
        return {"ok": True, **self.index[key], "currency": self.currency, "source": self.source,
                "next_step": "若问题要求合计或找零，将本单价与题目数量代入 calculator。若只问单价，直接回答。"}

    def call(self, name, arguments):
        if name not in self.tools:
            return failure("unknown_tool", "工具未注册。", "从提供的工具清单中重新选择。")
        field, function, _ = self.tools[name]
        if set(arguments) != {field} or not isinstance(arguments[field], str) or not arguments[field].strip():
            return failure("invalid_arguments", f"参数必须且仅包含非空字符串 {field}。",
                           "按工具 schema 修正参数。")
        if len(arguments[field]) > (40 if field == "item" else 160):
            return failure("invalid_arguments", f"{field} 长度超限。", "缩短参数后重试。")
        return function(arguments[field])
