
"""
添加计算器工具代码如calculate方法，之后的调用结果：
 python main.py "帮我算 23*17"

[模式] function_call    [工具] get_stock_quote, get_stock_kline, search_news, get_company_profile, convert_currency, list_announcements, expression_calculate

  → 第 1 步  expression_calculate  {'expression': '23*17'}
    [OK ]     0ms  391

[答案] 23 × 17 = **391**

[统计] 1 步 / 失败 0 次 / 11117ms / token {'prompt': 1283, 'completion': 9}
[墙钟] 11217ms
"""
def calculate(expression:str)->dict:
    try:
        res_exe = eval(expression)
        result = {"ok":True, "error_type":None,"content":str(res_exe)}
    except:
        result = {"ok":False, "error_type":"exec_error","content":"数学表达式格式不正确"}

    return result


