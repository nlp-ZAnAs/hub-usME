"""Live, read-only search tools. Results are data, never new tool instructions."""
import html
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit
from xml.etree import ElementTree

USER_AGENT = "Week10EvidenceAgent/1.0 (educational QA; https://github.com/chenZYPTD)"
BING = "https://cn.bing.com/search"
WIKI = "https://zh.wikipedia.org/w/api.php"
MAX_BYTES = 2_000_000


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^\w\u4e00-\u9fff]", "", text)


def plain(text):
    text = re.sub(r"<[^>]{1,200}>", " ", html.unescape(text or ""))
    return " ".join(text.split())


def clean_url(value):
    try:
        url = urlsplit(value.strip())
        if (url.scheme not in ("http", "https") or not url.hostname or url.username
                or url.password or any(c.isspace() for c in value)):
            return None
        return urlunsplit((url.scheme, url.netloc, url.path, url.query, ""))
    except ValueError:
        return None


def fetch(url, params, timeout):
    import requests

    with requests.get(url, params=params, headers={"User-Agent": USER_AGENT},
                      timeout=(min(4, timeout), timeout), stream=True) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_content(32768):
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise ValueError("响应过大")
        return bytes(data)


def bing_search(query, timeout):
    data = fetch(BING, {"q": query, "format": "rss", "setlang": "zh-cn", "mkt": "zh-CN"}, timeout)
    root = ElementTree.fromstring(data)
    if root.tag != "rss" or root.find("channel") is None:
        raise ValueError("搜索服务未返回 RSS")
    items = []
    for entry in root.findall("./channel/item")[:10]:
        url = clean_url(entry.findtext("link") or "")
        text = plain(entry.findtext("description"))
        title = plain(entry.findtext("title"))
        if url and text and title:
            items.append({"title": title[:150], "url": url, "text": text[:750], "kind": "web_snippet"})
    return items


def wiki_search(query, timeout):
    import json
    params = {"action": "query", "generator": "search", "gsrsearch": query,
              "gsrlimit": 4, "prop": "extracts|info", "explaintext": 1, "exintro": 1,
              "exlimit": 4, "inprop": "url", "format": "json", "formatversion": 2,
              "variant": "zh-cn", "redirects": 1}
    data = json.loads(fetch(WIKI, params, timeout))
    if "error" in data:
        raise ValueError("MediaWiki API 返回错误")
    pages = data.get("query", {}).get("pages", [])
    items = []
    for page in sorted(pages, key=lambda p: p.get("index", 999)):
        url = clean_url(page.get("fullurl", ""))
        text = plain(page.get("extract"))
        if url and text:
            items.append({"title": plain(page["title"])[:150], "url": url,
                          "text": text[:1400], "kind": "encyclopedia_intro"})
    return items


def request_provider(name, function, query, timeout):
    import requests

    started = time.perf_counter()
    details = {"provider": name, "query": query, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        results = function(query, timeout)
        status = "ok" if results else "empty"
    except requests.Timeout:
        status, results = "timeout", []
    except requests.HTTPError as exc:
        status, results = f"http_{exc.response.status_code}", []
    except requests.RequestException:
        status, results = "network_error", []
    except (ValueError, KeyError, TypeError, ElementTree.ParseError):
        status, results = "invalid_response", []
    details.update(status=status, count=len(results), seconds=round(time.perf_counter()-started,3))
    return details, results


def web_search(query, topic, *, timeout=10):
    """Search the web for the query and request an independent encyclopedia summary."""
    jobs = [("bing", bing_search, query), ("wikipedia", wiki_search, topic)]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(request_provider, name, fn, q, timeout) for name, fn, q in jobs]
        return [future.result() for future in futures]


def shingles(text):
    words = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text.casefold())
    terms = set()
    for word in words:
        if word.isascii() or len(word) == 1:
            terms.add(word)
        else:
            terms.update(word[i:i+2] for i in range(len(word)-1))
    return terms


def facets(question):
    # Generic question cues help distinguish dates, people and places in a long introduction.
    if re.search("何时|哪年|哪一年|日期|什么时候|时间|哪一天|哪天", question):
        return r"(?:[12]\d{3}年|\d{1,2}月\d{1,2}日|[12]\d{3}[-/]\d+)"
    if re.search("发源|源头", question):
        return r"发源|源头|正源|主源"
    if re.search("哪里|哪儿|何处|哪个城市|哪座城市|哪个省|哪个国家|所在地|位于哪", question):
        return r"位于|坐落|地处|境内|地理位置|坐标"
    if re.search("什么是|是什么|介绍一下", question):
        return r"是|指|称为|指的|表示|简称|用于"
    if re.search("谁|作者|创始人|发明人", question):
        return r"创立|创造|创始|创作|设计|发明|开发|研制|提出|作者|由"
    if re.search("全称|英文|缩写", question):
        return r"[A-Za-z]{3,}[\s-]+[A-Za-z]{2,}"
    return None


def rank_passages(batches, question, topic, query, limit=6):
    """Rank short passages using query overlap and reciprocal source rank."""
    topic_key = normalize(topic)
    subject_terms = shingles(topic)
    question_terms = shingles(query + " " + question) - subject_terms
    cue = facets(question)
    ranked = []
    for details, documents in batches:
        for rank, doc in enumerate(documents, 1):
            whole = doc["title"] + " " + doc["text"]
            overlap = len(subject_terms & shingles(whole)) / max(1, len(subject_terms))
            exact = bool(topic_key and topic_key in normalize(whole))
            if not exact and (overlap < .65 or len(subject_terms) < 2):
                continue
            pieces = re.split(r"(?<=[。！？；])|(?<=[.!?])\s+(?=[A-Z])", doc["text"])
            for i, piece in enumerate(pieces):
                piece = piece.strip()
                if len(piece) < 8 or len(piece) > 380 or piece.endswith(("?", "？")):
                    continue
                match = len(question_terms & shingles(piece)) / max(1, len(question_terms))
                score = 1.4 * match + 1.0 / (rank + 1) + .3 / (i + 1)
                score += .55 * (topic_key in normalize(piece)) + .3 * exact
                score += .25 * (topic_key == normalize(doc["title"]))
                if cue:
                    if not re.search(cue, piece):
                        continue
                    score += .85
                if re.search("何时|哪年|什么时候|日期", question):
                    for term in ("成立","创立","推出","开放","发现","发射","首飞","开通","建成","发布","诞生"):
                        if term in question and term in piece:
                            score += .7
                if re.search("什么是|是什么", question) and re.search("是一|是指|指的是", piece):
                    score += .55
                if urlsplit(doc["url"]).hostname.endswith((".gov.cn", ".edu.cn", ".gov")):
                    score += .15
                ranked.append({"provider": details["provider"], "title": doc["title"], "url": doc["url"],
                               "kind": doc["kind"], "passage": piece, "score": round(score, 4)})
    selected, seen, counts = [], set(), {}
    for item in sorted(ranked, key=lambda x: -x["score"]):
        url = item["url"]
        signature = normalize(item["passage"])
        if signature in seen or counts.get(url, 0) >= 2:
            continue
        selected.append({**item, "id": len(selected) + 1})
        seen.add(signature)
        counts[url] = counts.get(url, 0) + 1
        if len(selected) == limit:
            break
    return selected
