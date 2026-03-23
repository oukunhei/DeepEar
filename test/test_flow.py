import sys
import os
import json
import re
import hashlib
from pathlib import Path
from dotenv import load_dotenv
import argparse
import importlib.util

# 把 src 加入路径，复用框架模块（必须在所有 src 模块 import 之前）
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.llm.factory import get_model

load_dotenv(Path(__file__).parent.parent / ".env")

from utils.database_manager import DatabaseManager

# ── 路径配置 ──────────────────────────────────────────────────────────────
JSONL_PATH = Path(__file__).parent / "test_data_yx.jsonl"
DB_PATH    = Path(__file__).parent.parent / "data" / "test_eval.db"


# ── 解析单条记录 ──────────────────────────────────────────────────────────

def parse_record(record: dict) -> dict:
    """
    从一条 JSONL 记录中提取：
      - signal_title : 信号标题（来自 user prompt 的「标题:」行）
      - stock_name   : 股票名称
      - news_items   : list[dict]，每条新闻含 url / snippet / rank
      - analysis     : DeepEar 给出的分析报告（assistant content）
    """
    messages = record["messages"]
    user_content = next(m["content"] for m in messages if m["role"] == "user")
    analysis     = next(m["content"] for m in messages if m["role"] == "assistant")

    # 1. 提取信号标题
    title_match = re.search(r"标题[:：]\s*(.+)", user_content)
    signal_title = title_match.group(1).strip() if title_match else "未知标题"

    # 2. 提取股票名称
    stock_match = re.search(r"请分析股票\[(.+?)\]", user_content)
    stock_name = stock_match.group(1).strip() if stock_match else ""

    # 3. 提取各来源的 URL + 短摘要
    #    格式：[来源N] URL\n短摘要文本\n（到下一个 ======= 或 [来源M] 为止）
    source_pattern = re.compile(
        r"\[来源\d+\]\s*(https?://\S+)\n(.*?)(?=\n={5,}|\n\[来源\d+\]|\Z)",
        re.DOTALL
    )
    news_items = []
    for rank, m in enumerate(source_pattern.finditer(user_content), start=1):
        url     = m.group(1).strip()
        snippet = m.group(2).strip()
        domain  = url.split("/")[2] if url.count("/") >= 2 else url
        news_items.append({
            "rank"    : rank,
            "url"     : url,
            "content" : snippet,
            "source"  : domain,
            "title"   : signal_title,   # 每条子新闻共享信号标题
        })

    return {
        "signal_title" : signal_title,
        "stock_name"   : stock_name,
        "news_items"   : news_items,
        "analysis"     : analysis,
    }


def make_query_hash(signal_title: str) -> str:
    return hashlib.md5(signal_title.encode("utf-8")).hexdigest()

def ingest():
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"[DATA] {JSONL_PATH}")
    print(f"[DB]   {DB_PATH}\n")

    db = DatabaseManager(str(DB_PATH))

    with open(JSONL_PATH, encoding="utf-8") as f:
        lines = f.readlines()

    total_records = len(lines)
    saved_cache   = 0
    skipped       = 0

    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"  [WARN] line {i+1} JSON parse error: {e}")
            skipped += 1
            continue

        parsed = parse_record(record)

        query_hash = make_query_hash(parsed["signal_title"])

        # 调用框架现有函数写入 search_detail 表
        db.save_search_cache(
            query_hash = query_hash,
            query      = parsed["signal_title"],
            engine     = "test_data_yx",
            results    = parsed["news_items"],   # list[dict] → 写 search_detail
        )
        saved_cache += 1

        print(
            f"  [{i+1:>3}/{total_records}] OK  {parsed['signal_title']}"
        )

    print(f"\n{'-'*50}")
    print(f"Done: saved {saved_cache}, skipped {skipped}")
    db.close()


def test_claim_splitter():
    """
    批量处理 JSONL 中所有样本：ClaimSplitterAgent 拆解 + EvidenceRetrievalAgent 检索。
    结果写入 evidence_results.json（列表，每条对应一个样本）。
    """
    sys.stdout.reconfigure(encoding="utf-8")

    # ── 直接加载文件，绕过 agents/__init__.py 的重依赖 ────────────────────────
    def _load_agent(name):
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).parent.parent / "src" / "agents" / f"{name}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    ClaimSplitterAgent     = _load_agent("claim_splitter_agent").ClaimSplitterAgent
    EvidenceRetrievalAgent = _load_agent("evidence_retrieval_agent").EvidenceRetrievalAgent

    db = DatabaseManager(str(DB_PATH))

    # ── 读取全部样本 ──────────────────────────────────────────────────────────
    records = []
    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(parse_record(json.loads(line)))
    total = len(records)
    print(f"[SETUP] 共读取 {total} 条样本\n")

    # ── 将所有测试新闻写入 daily_news，供 LocalNewsSearch 检索 ─────────────────
    print("[SETUP] 同步测试新闻到 daily_news ...")
    for p in records:
        db.save_daily_news(p["news_items"])
    print("[SETUP] done\n")

    # ── 初始化 Agent（模型和向量索引只加载一次）────────────────────────────────
    provider = os.getenv("REASONING_MODEL_PROVIDER", "dashscope")
    model_id = os.getenv("REASONING_MODEL_ID", "qwen3-max-2026-01-23")
    model    = get_model(provider, model_id)

    splitter  = ClaimSplitterAgent(model=model)
    ev_agent  = EvidenceRetrievalAgent(db)

    type_emoji = {"fact": "📌", "inference": "🔗", "prediction": "🔮", "recommendation": "💡"}
    all_evidence_results = []
    failed = 0

    # ── 逐条处理 ──────────────────────────────────────────────────────────────
    for i, parsed in enumerate(records, start=1):
        print(f"\n{'='*60}")
        print(f"[{i}/{total}] {parsed['signal_title']}")
        print("=" * 60)

        # 观点切割
        split_result = splitter.split(
            signal_title=parsed["signal_title"],
            analysis=parsed["analysis"],
        )
        if split_result is None:
            print(f"  [SKIP] ClaimSplitterAgent 返回 None，跳过此条")
            failed += 1
            continue

        print(f"  切割出 {split_result.total_claims} 条观点：")
        for c in split_result.claims:
            icon = type_emoji.get(c.claim_type, "•")
            print(f"    [{c.claim_id:>2}] {icon} [{c.claim_type:<14}] {c.claim_text}")

        # 证据检索
        evidence_result = ev_agent.retrieve(split_result, top_k=3)
        fact_count = sum(1 for ev in evidence_result.claim_evidences if ev.claim_type == "fact")
        print(f"\n  证据检索完成：{len(evidence_result.claim_evidences)} 条观点，其中 fact={fact_count} 条")

        all_evidence_results.append(evidence_result.model_dump())

    # ── 写入汇总 JSON ─────────────────────────────────────────────────────────
    out_path = Path(__file__).parent / "evidence_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_evidence_results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"[完成] 成功 {total - failed} / {total} 条，失败 {failed} 条")
    print(f"[OK] 证据检索结果已保存 → {out_path}")
    db.close()


def test_hallucination_detection(threshold: float = 0.5):
    """
    批量幻觉检测：读取 evidence_results.json（列表），对每条样本中
    claim_type=fact 且有证据的观点用 vectara 模型打分。
    inference / prediction / recommendation 类观点不参与评测。

    输出文件：
      hallucination_input.json    — 所有样本的 (evidence, claim) 对，供人工核查
      hallucination_results.json  — 所有样本的幻觉评测结果（列表）

    分数解读：
      score ~ 1.0  → 观点与证据高度一致，无幻觉
      score ~ 0.0  → 观点与证据严重不符，疑似幻觉
    """
    import torch
    from transformers import AutoModelForSequenceClassification
    from schema.models import ClaimHallucinationScore, HallucinationResult

    sys.stdout.reconfigure(encoding="utf-8")

    evidence_path = Path(__file__).parent / "evidence_results.json"
    if not evidence_path.exists():
        print(f"[ERROR] 找不到 {evidence_path}，请先运行 --evidence 步骤")
        return

    with open(evidence_path, encoding="utf-8") as f:
        all_evidence = json.load(f)   # list[ClaimEvidenceResult]

    print(f"[LOAD] 读取到 {len(all_evidence)} 条样本\n")

    # ── 加载 vectara 幻觉检测模型（只加载一次）────────────────────────────────
    print("[MODEL] 加载 vectara/hallucination_evaluation_model ...")
    hm = AutoModelForSequenceClassification.from_pretrained(
        "vectara/hallucination_evaluation_model", trust_remote_code=True
    )
    hm.eval()
    print("[MODEL] 加载完成\n")

    all_hallucination_results = []
    all_eval_inputs           = []   # 跨样本汇总，写入 hallucination_input.json
    total_evaluated = 0
    total_hallucinated = 0

    for sample_idx, data in enumerate(all_evidence, start=1):
        signal_title    = data["signal_title"]
        claim_evidences = data["claim_evidences"]

        # ── 构造当前样本的 (evidence, claim) 对 ──────────────────────────────
        scored_claims: list[ClaimHallucinationScore] = []
        eval_indices:  list[int]  = []
        pairs:         list[tuple[str, str]] = []

        for ev in claim_evidences:
            base = ClaimHallucinationScore(
                claim_id   = ev["claim_id"],
                claim_text = ev["claim_text"],
                claim_type = ev["claim_type"],
                verifiable = ev["verifiable"],
            )
            if ev["claim_type"] == "fact" and ev["evidence_text"].strip():
                base.evidence_used = ev["evidence_text"][:500]
                eval_indices.append(len(scored_claims))
                pairs.append((ev["evidence_text"], ev["claim_text"]))
                all_eval_inputs.append({
                    "sample_idx":    sample_idx,
                    "signal_title":  signal_title,
                    "claim_id":      ev["claim_id"],
                    "claim_type":    ev["claim_type"],
                    "claim_text":    ev["claim_text"],
                    "evidence_text": ev["evidence_text"],
                })
            scored_claims.append(base)

        # ── 批量推理 ──────────────────────────────────────────────────────────
        if pairs:
            with torch.no_grad():
                scores = hm.predict(pairs)
            score_list = scores.tolist()
            for idx, score in zip(eval_indices, score_list):
                scored_claims[idx].consistency_score = round(score, 4)
                scored_claims[idx].is_hallucinated   = score < threshold

        result = HallucinationResult(
            signal_title     = signal_title,
            total_claims     = data["total_claims"],
            evaluated_claims = len(pairs),
            threshold        = threshold,
            scored_claims    = scored_claims,
        )

        # ── 打印当前样本报告 ──────────────────────────────────────────────────
        hallucinated = [s for s in result.scored_claims if s.is_hallucinated]
        total_evaluated   += len(pairs)
        total_hallucinated += len(hallucinated)

        print(f"\n[{sample_idx}/{len(all_evidence)}] {signal_title}")
        print(f"  评测 {len(pairs)} 条 fact 观点，疑似幻觉 {len(hallucinated)} 条")
        print(f"  {'ID':>3}  {'类型':<14}  {'一致性':>6}  判定")
        for sc in result.scored_claims:
            score_str = f"{sc.consistency_score:.4f}" if sc.consistency_score is not None else "  N/A "
            label = ("🔴 幻觉" if sc.is_hallucinated else "🟢 正常") if sc.is_hallucinated is not None else "⚪ 跳过(非fact)"
            print(f"  {sc.claim_id:>3}  {sc.claim_type:<14}  {score_str:>6}  {label}  {sc.claim_text[:35]}...")

        all_hallucination_results.append(result.model_dump())

    # ── 保存评测输入 ──────────────────────────────────────────────────────────
    input_path = Path(__file__).parent / "hallucination_input.json"
    with open(input_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_samples":  len(all_evidence),
            "total_items":    len(all_eval_inputs),
            "threshold":      threshold,
            "items":          all_eval_inputs,
        }, f, ensure_ascii=False, indent=2)

    # ── 保存评测结果 ──────────────────────────────────────────────────────────
    out_path = Path(__file__).parent / "hallucination_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_hallucination_results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"[汇总] {len(all_evidence)} 条样本，共评测 {total_evaluated} 条 fact 观点，"
          f"发现疑似幻觉 {total_hallucinated} 条（阈值={threshold}）")
    print(f"[OK] 评测输入 → {input_path}")
    print(f"[OK] 评测结果 → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest",        action="store_true", help="步骤1：将新闻数据写入数据库")
    parser.add_argument("--evidence",      action="store_true", help="步骤2：批量拆分观点 + 检索证据 → evidence_results.json")
    parser.add_argument("--hallucination", action="store_true", help="步骤3：批量幻觉检测（需先跑 --evidence）→ hallucination_results.json")
    parser.add_argument("--threshold",     type=float, default=0.5, help="幻觉判定阈值（默认 0.5）")
    args = parser.parse_args()

    if args.ingest:
        ingest()
    elif args.evidence:
        test_claim_splitter() 
    elif args.hallucination:
        test_hallucination_detection(threshold=args.threshold)
    else:
        parser.print_help()
