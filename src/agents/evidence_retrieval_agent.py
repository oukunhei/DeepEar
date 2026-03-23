from typing import Optional
from loguru import logger

from schema.models import (
    ClaimSplitResult,
    ClaimEvidence,
    ClaimEvidenceResult,
    EvidenceDoc,
)
from utils.hybrid_search import LocalNewsSearch


def _format_evidence_text(claim_id: int, claim_text: str, docs: list) -> str:
    """将检索结果渲染为纯文本，供后续 LLM 直接消费。"""
    if not docs:
        return f"[观点 {claim_id}] {claim_text}\n（未检索到相关本地新闻）\n"

    lines = [f"[观点 {claim_id}] {claim_text}"]
    for i, doc in enumerate(docs, 1):
        lines.append(f"  来源 {i}：{doc.title}")
        if doc.publish_time:
            lines.append(f"  时间：{doc.publish_time}  |  平台：{doc.source}")
        if doc.url:
            lines.append(f"  链接：{doc.url}")
        if doc.content_preview:
            lines.append(f"  摘要：{doc.content_preview}")
        lines.append("")
    return "\n".join(lines)


class EvidenceRetrievalAgent:
    """
    证据检索 Agent — 无 LLM，纯检索。

    对 ClaimSplitResult 中的每一条原子观点，从本地 daily_news 库中
    用混合检索（BM25 + 向量语义，RRF 融合）找出最相关的 top_k 篇新闻，
    并将结果以结构化 + 纯文本双格式存储，供后续幻觉检测步骤消费。

    用法：
        agent = EvidenceRetrievalAgent(db_manager)
        result = agent.retrieve(claim_split_result, top_k=3)
    """

    def __init__(self, db_manager, history_limit: int = 1000):
        """
        Args:
            db_manager:     DatabaseManager 实例
            history_limit:  加载进内存索引的最大新闻条数
        """
        self.db = db_manager
        self.history_limit = history_limit
        self._searcher: Optional[LocalNewsSearch] = None

    def _get_searcher(self) -> LocalNewsSearch:
        """首次调用时构建索引，之后复用同一实例（向量模型只加载一次）。"""
        if self._searcher is None:
            logger.info("🔍 EvidenceRetrievalAgent: initializing LocalNewsSearch index...")
            self._searcher = LocalNewsSearch(self.db)
            self._searcher.load_history(limit=self.history_limit)
        return self._searcher

    def reload_index(self):
        """主动重建索引（数据库有新增时调用）。"""
        self._searcher = None
        self._get_searcher()

    def retrieve(
        self,
        split_result: ClaimSplitResult,
        top_k: int = 3,
    ) -> ClaimEvidenceResult:
        """
        为 ClaimSplitResult 中每条原子观点检索本地新闻来源。

        Args:
            split_result:   ClaimSplitterAgent 的输出
            top_k:          每条观点返回的最相关新闻数，默认 3

        Returns:
            ClaimEvidenceResult，包含每条观点的结构化证据列表和纯文本摘要
        """
        searcher = self._get_searcher()

        if not searcher.data:
            logger.warning("⚠️  LocalNewsSearch index is empty — no history loaded.")

        evidences = []
        for claim in split_result.claims:
            docs_raw = searcher.search(claim.claim_text, top_n=top_k, use_vector=True)

            evidence_docs = [
                EvidenceDoc(
                    title=(d.get("title") or ""),
                    content_preview=(d.get("content") or "")[:300].strip(),
                    source=(d.get("source") or ""),
                    publish_time=str(d.get("publish_time") or ""),
                    url=(d.get("url") or ""),
                )
                for d in docs_raw
            ]

            evidence_text = _format_evidence_text(
                claim.claim_id, claim.claim_text, evidence_docs
            )

            evidences.append(
                ClaimEvidence(
                    claim_id=claim.claim_id,
                    claim_text=claim.claim_text,
                    claim_type=claim.claim_type,
                    verifiable=claim.verifiable,
                    evidence_docs=evidence_docs,
                    evidence_text=evidence_text,
                )
            )

            logger.debug(
                f"  claim {claim.claim_id}: {len(evidence_docs)} docs "
                f"(verifiable={claim.verifiable})"
            )

        logger.info(
            f"✅ EvidenceRetrievalAgent done: {len(evidences)} claims × top_k={top_k} "
            f"| signal=「{split_result.signal_title}」"
        )

        return ClaimEvidenceResult(
            signal_title=split_result.signal_title,
            total_claims=split_result.total_claims,
            top_k=top_k,
            claim_evidences=evidences,
        )
