# Tavily 免费额度和注册（拿搜索 API key）

> 查证日期 2026-12-17，来源 tavily.com/pricing 等官网。免费档 **1000 API credits / 月、无需信用卡**，每月 1 号重置。
> 我们评测用快照池冻结搜索，20 题大概几十次搜索，1000 credits/月完全够用。

## 一、注册步骤（约 2 分钟）

1. 打开 **https://tavily.com** → 点右上角 **Sign up**（免费）。
2. 用邮箱注册（或 Google 账号一键登录），验证邮箱。
3. 登录后进 **Dashboard**（一般在右上角头像菜单里，或 `https://app.tavily.com`）。
4. 找到 **API Keys** 区，点 **Create key / 复制默认 key**。
   - key 格式一般是 `tvly-` 开头的一串字符。
5. **把这个 key 填进 `agent/.env` 的 `NETAGENT_SEARCH_API_KEY=` 后面**（自己填，不要发给助手）。

## 二、免费额度说明

| 项 | 值 |
|---|---|
| 免费 credits | 1,000 / 月 |
| 信用卡 | 不需要 |
| 重置 | 每月 1 号 |
| 用完后 | 请求停止，直到下月重置或升级付费 |
| 学生 | 官网有免费计划（FAQ 提及） |
| 创业公司 | 可申请 100k credits 项目（tavily.com/startups） |

> 一次 search 通常消耗 1 credit；advanced 搜索或 extract/crawl 消耗更多。我们 MVP 只用基础 search，够用。

## 三、填到 .env 之后自检

在 `联网Agent` 目录跑：

```powershell
python agent/config.py
```

输出"配置齐全"就成（不显示 key 值）。

## 四、安全

- key 只填本地 `agent/.env`，该文件已被 `.gitignore` 排除，不会进版本库。
- **不要**把 key 贴进对话、代码、笔记、截图。
- 万一泄露，去 Dashboard 吊销重建一个。

## 五、如果注册遇到问题

把报错信息告诉我（**不要贴 key**），我帮你看。或者先只填 LLM key，搜索层等我带你用别的方式先跑通检索链，Tavily key 到位再接。
