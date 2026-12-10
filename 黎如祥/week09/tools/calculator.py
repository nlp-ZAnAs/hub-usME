# -*- coding: utf-8 -*-
"""
工具 1：安全数学计算器（基于 Python AST 白名单解析，不使用 eval）。

支持：
  - 基本运算：+  -  *  /  //  %  **  与括号
  - 常用函数：sqrt, abs, round, pow, sin, cos, tan, log, log10, log2,
              exp, floor, ceil, factorial, min, max
  - 数学常数：pi, e
"""

import ast
import math
import operator
import time
from typing import Any

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "pow": pow,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
    "min": min,
    "max": max,
}

_SAFE_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}

MAX_EXPONENT = 1000
MAX_FACTORIAL = 1000


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"不支持的常量类型：{type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(
            f"未知符号 '{node.id}'。仅支持常数 pi、e 以及白名单数学函数。"
        )

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"指数 {right} 超出安全上限 {MAX_EXPONENT}")
        return _BIN_OPS[type(node.op)](left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("不支持属性调用或动态函数调用，请直接写函数名，如 sqrt(144)")
        fname = node.func.id
        if fname not in _SAFE_FUNCS:
            supported = ", ".join(sorted(_SAFE_FUNCS))
            raise ValueError(f"不支持函数 '{fname}'。可用函数：{supported}")
        if node.keywords:
            raise ValueError("数学函数请使用位置参数，不支持关键字参数，如 round(3.14159, 2)")
        args = [_eval_node(arg) for arg in node.args]
        if fname == "factorial":
            if len(args) != 1 or not isinstance(args[0], int) or args[0] < 0 or args[0] > MAX_FACTORIAL:
                raise ValueError(f"factorial 仅支持 0 到 {MAX_FACTORIAL} 的非负整数")
        return _SAFE_FUNCS[fname](*args)

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        raise ValueError("'^' 是按位异或而非乘方；表示乘方请改用 '**'，例如 2**10")

    raise ValueError(f"不允许的语法节点：{type(node).__name__}")


def _format_number(val: int | float) -> str:
    if isinstance(val, int):
        return str(val)
    if math.isnan(val) or math.isinf(val):
        return str(val)
    if val.is_integer() and abs(val) < 1e15:
        return str(int(val))
    return f"{val:.10g}"


def calculate(expression: str) -> dict[str, Any]:
    """安全求值数学表达式，返回统一工具结构。"""
    t0 = time.perf_counter()
    expr = (expression or "").strip()
    if not expr:
        return {
            "ok": False,
            "content": (
                "计算失败：expression 为空。"
                "请传入合法的数学表达式，例如 '(2026**2 - 1998*1735) / sqrt(144)'。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_node(tree)
    except SyntaxError as e:
        return {
            "ok": False,
            "content": (
                f"计算失败：表达式 '{expr}' 存在语法错误（{e.msg}）。"
                "请使用标准 Python 数学表达式（乘方用 **，乘号用 *，不要带等号或中文符号），"
                "例如 'round((125.5 * 3 + 48) / 7, 4)'。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }
    except ZeroDivisionError:
        return {
            "ok": False,
            "content": (
                f"计算失败：表达式 '{expr}' 出现除以 0（ZeroDivisionError）。"
                "请检查分母并修正表达式，或向用户说明该算式在实数范围内无定义。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }
    except (ValueError, TypeError, OverflowError) as e:
        return {
            "ok": False,
            "content": (
                f"计算失败：表达式 '{expr}' 无法求值（{e}）。"
                "请按提示修改表达式后重试，例如使用 sqrt(x)、log10(x)、2**10。"
            ),
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "data": None,
        }

    latency_ms = int((time.perf_counter() - t0) * 1000)
    formatted = _format_number(result)
    return {
        "ok": True,
        "content": (
            f"计算完成（工具：AST 安全计算器）\n"
            f"表达式：{expr}\n"
            f"精确结果：{formatted}"
        ),
        "error_type": None,
        "latency_ms": latency_ms,
        "data": {"expression": expr, "result": result, "formatted": formatted},
    }
