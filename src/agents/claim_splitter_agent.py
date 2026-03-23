from typing import List, Optional
from agno.agent import Agent
from agno.models.base import Model
from loguru import logger

from schema.models import ClaimSplitResult, AnalysisClaim
from utils.json_utils import extract_json
from prompts.claim_splitter_agent import (
    get_claim_splitter_instructions,
    get_claim_splitter_task,
)


class ClaimSplitterAgent:
    """
    观点切割 Agent - 将 AI 生成的金融分析报告拆解为原子化、可核查的观点列表。

    输入：
      - signal_title : 信号标题
      - analysis     : assistant 输出的分析报告全文

    输出：
      - ClaimSplitResult（Pydantic）或 None（解析失败时）
    """

    def __init__(self, model: Model):
        self.model = model
        self.agent = Agent(
            model=model,
            instructions=[get_claim_splitter_instructions()],
            markdown=False,
            output_schema=ClaimSplitResult if hasattr(model, "response_format") else None,
        )
        logger.info(f"✂️  ClaimSplitterAgent initialized (model={model.id})")

    def split(
        self,
        signal_title: str,
        analysis: str,
        max_retries: int = 3,
    ) -> Optional[ClaimSplitResult]:
        """
        拆解分析报告，返回结构化的观点列表。

        Args:
            signal_title: 信号标题
            analysis:     待拆解的分析报告文本
            max_retries:  LLM 调用失败时的最大重试次数

        Returns:
            ClaimSplitResult 实例，失败返回 None
        """
        logger.info(f"✂️  Splitting claims for: 「{signal_title}」")

        task = get_claim_splitter_task(signal_title, analysis)

        for attempt in range(max_retries):
            try:
                response = self.agent.run(task)
                content = response.content if hasattr(response, "content") else str(response)

                data = extract_json(content)
                if not data:
                    raise ValueError("No valid JSON in response")

                # 手动构造，允许 LLM 输出字段名有轻微偏差
                claims = [
                    AnalysisClaim(
                        claim_id=c.get("claim_id", i + 1),
                        claim_text=c.get("claim_text", ""),
                        claim_type=c.get("claim_type", "inference"),
                        source_refs=c.get("source_refs", []),
                        verifiable=c.get("verifiable", False),
                    )
                    for i, c in enumerate(data.get("claims", []))
                ]

                result = ClaimSplitResult(
                    signal_title=data.get("signal_title", signal_title),
                    total_claims=len(claims),
                    claims=claims,
                )

                logger.info(
                    f"✅ Split complete: {result.total_claims} claims "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                return result

            except Exception as e:
                logger.warning(f"⚠️  ClaimSplitterAgent attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt == max_retries - 1:
                    logger.error("❌ ClaimSplitterAgent failed after all retries")
                    return None

        return None
