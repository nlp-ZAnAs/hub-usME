"""天气工具（测试用假数据）：不联网，按城市名哈希生成确定性结果。

同一城市永远返回同样的天气，不同城市结果不同——
可以断言结果稳定，也可以据此验证模型确实把正确的 location 传了进来。
"""

import hashlib
import json
import time

try:
    from .base import ToolResult
except ImportError:  # 允许 `python tools/weather.py` 直接运行
    from base import ToolResult


CONDITIONS = ["晴", "多云", "阴", "小雨", "雷阵雨", "雪"]

TOOL_SPEC = {
    "type": "function",
    "name": "get_weather",
    "description": (
        "查询指定城市当前的天气，返回天气状况和摄氏温度。"
        "location 必填，传城市名（如 北京、Tokyo）。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "城市名，如 北京、Shanghai、Tokyo",
            },
        },
        "required": ["location"],
        "additionalProperties": False,
    },
}


def get_weather(location: str) -> ToolResult:
    start = time.perf_counter()

    if not location or not location.strip():
        elapsed = int((time.perf_counter() - start) * 1000)
        return ToolResult.failure("get_weather", "location 不能为空", elapsed_ms=elapsed)

    location = location.strip()
    digest = hashlib.md5(location.lower().encode("utf-8")).digest()
    payload = {
        "location": location,
        "condition": CONDITIONS[digest[1] % len(CONDITIONS)],
        "temperature_c": 5 + digest[0] % 26,  # 5~30
    }

    elapsed = int((time.perf_counter() - start) * 1000)
    return ToolResult.success(
        "get_weather", json.dumps(payload, ensure_ascii=False), elapsed_ms=elapsed
    )


if __name__ == "__main__":
    print(get_weather("北京"))
    print(get_weather("Tokyo"))
    print(get_weather("北京"))  # 同一城市结果稳定
    print(get_weather(""))
