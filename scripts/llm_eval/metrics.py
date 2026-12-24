#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文本类小模型离线评测：指标计算与多维度报告生成。

纯标准库实现，无第三方依赖。

用法:
    python metrics.py score --bench bench.jsonl --pred preds.jsonl --out report.md
    python metrics.py kappa --a annot_a.jsonl --b annot_b.jsonl

preds.jsonl 每行一个 {"id": "...", "pred": {...}}：
    分类   {"id":"cls-001","pred":{"label":"positive"}}
    抽取   {"id":"ext-001","pred":{"entities":[{"text":"周杰伦","type":"ARTIST"}]}}
           {"id":"ext-002","pred":{"fields":{"order_no":"A20240312001"}}}
    生成   {"id":"gen-001","pred":{"text":"...","judge_score":4.2}}   # judge_score 可选
    对话   {"id":"dlg-001","pred":{"turns":["最终回复"]}}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PUNCT = set(
    "，。！？；：、“”‘’（）《》【】〈〉…—·,.!?;:'\"()[]{}<>/\\|-_=+*&^%$#@~`\t"
)


# ---------------------------------------------------------------- 工具函数
def load_jsonl(path: str) -> list[dict]:
    items: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit(f"[错误] {path}:{lineno} JSON 解析失败: {exc}")
    return items


def tokenize(text: str) -> list[str]:
    """中文按字符切分，剔除空白与标点。"""
    return [ch for ch in str(text) if not ch.isspace() and ch not in PUNCT]


def ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_n(hyp: str, ref: str, n: int) -> float:
    h, r = ngrams(tokenize(hyp), n), ngrams(tokenize(ref), n)
    overlap = sum(min(h[k], r[k]) for k in h)
    if overlap == 0:
        return 0.0
    hp, hr = sum(h.values()), sum(r.values())
    precision = overlap / hp if hp else 0.0
    recall = overlap / hr if hr else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(cur[-1], prev[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyp: str, ref: str) -> float:
    ht, rt = tokenize(hyp), tokenize(ref)
    if not ht or not rt:
        return 0.0
    common = lcs_len(ht, rt)
    precision, recall = common / len(ht), common / len(rt)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def normalized(text) -> str:
    return re.sub(r"\s+", "", str(text if text is not None else ""))


def rate(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


# ---------------------------------------------------------------- 各任务评测
def eval_classification(item: dict, pred) -> dict:
    gold = item["gold"].get("label")
    if isinstance(pred, dict):
        guess = pred.get("label")
    elif isinstance(pred, str):
        guess = pred
    else:
        guess = None
    return {
        "metrics": {"accuracy": 1.0 if gold == guess else 0.0},
        "_gold": gold,
        "_pred": guess,
    }


def eval_extraction(item: dict, pred) -> dict:
    metrics: dict[str, float] = {}
    gold = item["gold"]
    pred = pred if isinstance(pred, dict) else {}

    if "entities" in gold:
        gold_set = {(e.get("type"), normalized(e.get("text"))) for e in gold.get("entities") or []}
        raw = pred.get("entities")
        valid = 1.0 if isinstance(raw, list) else 0.0
        pred_set = {
            (e.get("type"), normalized(e.get("text")))
            for e in (raw or [])
            if isinstance(e, dict)
        }
        tp = len(gold_set & pred_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metrics["span_f1"] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        metrics["span_precision"] = precision
        metrics["span_recall"] = recall
        metrics["json_valid"] = valid

    if "fields" in gold:
        gold_fields = gold.get("fields") or {}
        pred_fields = pred.get("fields")
        if not isinstance(pred_fields, dict):
            pred_fields = {}
        hits = [
            1.0 if normalized(pred_fields.get(k)) == normalized(v) else 0.0
            for k, v in gold_fields.items()
        ]
        metrics["field_exact"] = rate(hits) or 0.0

    return {"metrics": metrics}


SYMBOL_ALIASES = {
    "感叹号": ("！", "!"),
    "叹号": ("！", "!"),
    "问号": ("？", "?"),
    "逗号": ("，", ","),
    "顿号": ("、",),
}


def check_constraint(text: str, constraint: str) -> bool | None:
    """尽力自动校验硬约束；无法解析返回 None（记为需人工/评委确认）。"""
    m = re.search(r"不超过\s*(\d+)\s*字", constraint)
    if m:
        return len(re.sub(r"\s+", "", text)) <= int(m.group(1))

    m = re.search(r"每句\s*(?:不超过|最多)?\s*(\d+)\s*字", constraint)
    if m:
        limit = int(m.group(1))
        clauses = [c for c in re.split(r"[，。！？、；\n]", text) if c.strip()]
        return all(len(c) <= limit for c in clauses) if clauses else None

    m = re.search(r"(?:不要|禁止|不得|不使用|不出现)(.+)", constraint)
    if m:
        token = m.group(1).strip("。 ，,")
        if token in SYMBOL_ALIASES:
            return not any(sym in text for sym in SYMBOL_ALIASES[token])
        return token not in text

    return None


def eval_generation(item: dict, pred) -> dict:
    text = pred.get("text", "") if isinstance(pred, dict) else ""
    text = str(text or "")
    gold = item["gold"]
    metrics: dict[str, float] = {}

    reference = gold.get("reference") or ""
    if reference:
        metrics["rouge_1"] = rouge_n(text, reference, 1)
        metrics["rouge_2"] = rouge_n(text, reference, 2)
        metrics["rouge_l"] = rouge_l(text, reference)

    key_points = gold.get("key_points") or []
    if key_points:
        metrics["key_point_coverage"] = rate(
            [1.0 if kp in text else 0.0 for kp in key_points]
        ) or 0.0

    constraints = gold.get("constraints") or []
    if constraints:
        checked = []
        for c in constraints:
            result = check_constraint(text, c)
            if result is not None:
                checked.append(1.0 if result else 0.0)
        if checked:
            metrics["constraint_rate"] = rate(checked) or 0.0

    if isinstance(pred, dict) and pred.get("judge_score") is not None:
        metrics["judge_score"] = float(pred["judge_score"])

    metrics["avg_length"] = float(len(re.sub(r"\s+", "", text)))
    return {"metrics": metrics}


def eval_dialog(item: dict, pred) -> dict:
    replies = pred.get("turns") if isinstance(pred, dict) else None
    last = str(replies[-1]) if isinstance(replies, list) and replies else ""
    gold = item["gold"]
    metrics: dict[str, float] = {}

    must_include = gold.get("must_include") or []
    if must_include:
        metrics["include_rate"] = rate(
            [1.0 if k in last else 0.0 for k in must_include]
        ) or 0.0

    must_not = gold.get("must_not") or []
    if must_not:
        metrics["avoid_rate"] = 0.0 if any(k in last for k in must_not) else 1.0

    return {"metrics": metrics}


EVALUATORS = {
    "classification": eval_classification,
    "extraction": eval_extraction,
    "generation": eval_generation,
    "dialog": eval_dialog,
}

CORE_METRICS = {
    "classification": ["accuracy"],
    "extraction": ["span_f1", "field_exact"],
    "generation": ["constraint_rate", "key_point_coverage", "judge_score"],
    "dialog": ["include_rate", "avoid_rate"],
}


# ---------------------------------------------------------------- 聚合
def mean_metric(results: list[dict], name: str) -> float | None:
    values = [r["metrics"][name] for r in results if name in r["metrics"]]
    return rate(values)


def pick_core(results: list[dict], task: str) -> tuple[float | None, str | None]:
    """按优先级取该任务第一个有效的核心指标，兼容字段抽取等子形态。"""
    for name in CORE_METRICS.get(task, []):
        value = mean_metric(results, name)
        if value is not None:
            return value, name
    return None, None


def summarize(results: list[dict], task: str) -> str:
    value, _ = pick_core(results, task)
    return fmt(value)


def macro_f1(pairs: list[tuple]) -> float:
    labels = {g for g, _ in pairs} | {p for _, p in pairs}
    labels.discard(None)
    scores = []
    for label in labels:
        tp = sum(1 for g, p in pairs if g == label and p == label)
        fp = sum(1 for g, p in pairs if g != label and p == label)
        fn = sum(1 for g, p in pairs if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return rate(scores) or 0.0


def build_report(bench_path: str, pred_path: str, results: list[dict], missing: list[str]) -> str:
    tasks = ["classification", "extraction", "generation", "dialog"]
    lines: list[str] = []
    lines.append("# 评测报告\n")
    lines.append(f"- 生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}")
    lines.append(f"- Bench：`{Path(bench_path).as_posix()}`")
    lines.append(f"- 预测：`{Path(pred_path).as_posix()}`")
    lines.append(f"- 样本总数：{len(results)}")
    lines.append(f"- 缺失预测：{len(missing)}" + (f"（{', '.join(missing[:5])}…）" if missing else ""))
    lines.append("")

    # 1. 总体
    lines.append("## 1. 总体指标\n")
    lines.append("| 任务 | 样本数 | 核心指标 | 指标名 |")
    lines.append("|---|---|---|---|")
    for task in tasks:
        subset = [r for r in results if r["task"] == task]
        if not subset:
            continue
        value, name = pick_core(subset, task)
        lines.append(f"| {task} | {len(subset)} | {fmt(value)} | {name or '—'} |")
    lines.append("")

    # 2. 分类
    cls = [r for r in results if r["task"] == "classification"]
    if cls:
        pairs = [(r["_gold"], r["_pred"]) for r in cls]
        lines.append("## 2. 分类 / 质检\n")
        lines.append(
            f"- Accuracy：{fmt(mean_metric(cls, 'accuracy'))}　Macro-F1：{fmt(macro_f1(pairs))}"
        )
        lines.append("")
        labels = sorted({g for g, _ in pairs}, key=str)
        lines.append("| 标签 | 支持数 | 判对数 | 判错数 |")
        lines.append("|---|---|---|---|")
        for label in labels:
            support = sum(1 for g, _ in pairs if g == label)
            hit = sum(1 for g, p in pairs if g == label and p == label)
            lines.append(f"| {label} | {support} | {hit} | {support - hit} |")
        lines.append("")
        pred_labels = sorted({p for _, p in pairs}, key=str)
        lines.append("混淆矩阵（行=标准，列=预测）：\n")
        header = "| 标准 \\ 预测 | " + " | ".join(str(p) for p in pred_labels) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(pred_labels) + 1))
        for g in labels:
            cells = [sum(1 for gg, pp in pairs if gg == g and pp == p) for p in pred_labels]
            lines.append(f"| {g} | " + " | ".join(str(c) for c in cells) + " |")
        lines.append("")

    # 3. 抽取
    ext = [r for r in results if r["task"] == "extraction"]
    if ext:
        lines.append("## 3. 信息抽取\n")
        for name, label in [
            ("span_f1", "Span F1"),
            ("span_precision", "Span Precision"),
            ("span_recall", "Span Recall"),
            ("json_valid", "输出结构合法率"),
            ("field_exact", "字段完全匹配率"),
        ]:
            value = mean_metric(ext, name)
            if value is not None:
                lines.append(f"- {label}：{fmt(value)}")
        lines.append("")

    # 4. 生成
    gen = [r for r in results if r["task"] == "generation"]
    if gen:
        lines.append("## 4. 生成 / 改写\n")
        for name, label in [
            ("constraint_rate", "硬约束遵循率"),
            ("key_point_coverage", "关键点覆盖率"),
            ("judge_score", "Judge 均分"),
            ("rouge_1", "ROUGE-1"),
            ("rouge_2", "ROUGE-2"),
            ("rouge_l", "ROUGE-L"),
            ("avg_length", "平均字数"),
        ]:
            value = mean_metric(gen, name)
            if value is not None:
                lines.append(f"- {label}：{fmt(value)}")
        lines.append("")

    # 5. 对话
    dlg = [r for r in results if r["task"] == "dialog"]
    if dlg:
        lines.append("## 5. 多轮对话\n")
        for name, label in [("include_rate", "约束继承命中率"), ("avoid_rate", "禁忌规避率")]:
            value = mean_metric(dlg, name)
            if value is not None:
                lines.append(f"- {label}：{fmt(value)}")
        lines.append("")

    # 6. 分维度
    lines.append("## 6. 分维度分析\n")
    for field, title in [("difficulty", "按难度"), ("subset", "按场景")]:
        lines.append(f"### 6.{1 if field == 'difficulty' else 2} {title}\n")
        buckets: dict[str, list[dict]] = defaultdict(list)
        for r in results:
            buckets[r[field]].append(r)
        lines.append(f"| {field} | 任务 | 样本数 | 核心指标 |")
        lines.append("|---|---|---|---|")
        for group in sorted(buckets):
            for task in tasks:
                subset = [r for r in buckets[group] if r["task"] == task]
                if subset:
                    lines.append(
                        f"| {group} | {task} | {len(subset)} | {summarize(subset, task)} |"
                    )
        lines.append("")

    # 7. 短板
    lines.append("## 7. 短板定位\n")
    cells = []
    for task in tasks:
        for difficulty in ("easy", "medium", "hard"):
            subset = [r for r in results if r["task"] == task and r["difficulty"] == difficulty]
            if len(subset) < 3:
                continue
            value, _ = pick_core(subset, task)
            if value is not None:
                cells.append((value, task, difficulty, len(subset)))
    cells.sort()
    if cells:
        lines.append("核心指标最低的 5 个格子（样本数 < 3 的不参与）：\n")
        lines.append("| 任务 | 难度 | 样本数 | 核心指标 |")
        lines.append("|---|---|---|---|")
        for value, task, difficulty, count in cells[:5]:
            lines.append(f"| {task} | {difficulty} | {count} | {fmt(value)} |")
    else:
        lines.append("样本不足，无法定位短板（每个格子建议 ≥ 3 条）。")
    lines.append("")

    lines.append("> 说明：约束遵循率为规则启发式校验，最终口径以人工抽检或 LLM-as-Judge 为准；")
    lines.append("> 样本数较少的格子结论不稳，报告中需同时给出置信区间。")
    return "\n".join(lines)


# ---------------------------------------------------------------- 一致性
def cohen_kappa(a: list[dict], b: list[dict]) -> tuple[float, int]:
    amap = {x["id"]: x.get("label") for x in a if "id" in x}
    bmap = {x["id"]: x.get("label") for x in b if "id" in x}
    common = sorted(set(amap) & set(bmap))
    if not common:
        sys.exit("[错误] 两份标注没有交集 id")
    pairs = [(amap[i], bmap[i]) for i in common]
    n = len(pairs)
    observed = sum(1 for x, y in pairs if x == y) / n
    labels = {x for x, _ in pairs} | {y for _, y in pairs}
    expected = sum(
        (sum(1 for x, _ in pairs if x == label) / n)
        * (sum(1 for _, y in pairs if y == label) / n)
        for label in labels
    )
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return kappa, n


# ---------------------------------------------------------------- 入口
def cmd_score(args) -> None:
    bench = load_jsonl(args.bench)
    preds = load_jsonl(args.pred)
    pmap = {p["id"]: p.get("pred") for p in preds if "id" in p}

    results, missing = [], []
    for item in bench:
        task = item.get("task")
        if task not in EVALUATORS:
            sys.exit(f"[错误] 未知 task: {task}（id={item.get('id')}）")
        if item["id"] not in pmap:
            missing.append(item["id"])
        record = EVALUATORS[task](item, pmap.get(item["id"]))
        record.update(
            {
                "id": item["id"],
                "task": task,
                "difficulty": item.get("difficulty", "unknown"),
                "subset": item.get("subset", "unknown"),
            }
        )
        results.append(record)

    report = build_report(args.bench, args.pred, results, missing)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    else:
        print(report)


def cmd_kappa(args) -> None:
    kappa, n = cohen_kappa(load_jsonl(args.a), load_jsonl(args.b))
    verdict = "通过" if kappa >= 0.70 else ("需修规范重标" if kappa >= 0.60 else "未通过，重新培训")
    print(f"共同样本：{n}")
    print(f"Cohen's Kappa：{kappa:.4f}")
    print(f"结论：{verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description="文本类小模型离线评测工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="计算指标并生成报告")
    p_score.add_argument("--bench", required=True, help="bench JSONL")
    p_score.add_argument("--pred", required=True, help="预测 JSONL")
    p_score.add_argument("--out", help="报告输出路径（.md），缺省打印到标准输出")
    p_score.set_defaults(func=cmd_score)

    p_kappa = sub.add_parser("kappa", help="计算双人标注一致性")
    p_kappa.add_argument("--a", required=True, help="标注员 A 的 JSONL")
    p_kappa.add_argument("--b", required=True, help="标注员 B 的 JSONL")
    p_kappa.set_defaults(func=cmd_kappa)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
