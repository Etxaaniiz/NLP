"""ContextSynthesizer: convierte hits del retriever en una respuesta final.

Politica de abstencion centralizada en :mod:`nba_chatbot.router.abstention`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..indexing.retrieval import RetrievalHit
from .abstention import AbstentionPolicy, AbstentionReason
from .llm import LocalLLM
from .prompts import SYSTEM_PROMPT, build_user_prompt, format_evidence_block
from .retriever import HybridRetrievalResult


@dataclass
class SynthesisResult:
    """Resultado de :meth:`ContextSynthesizer.synthesize`."""

    answer: str
    used_llm: bool
    abstained: bool
    abstention_reason: AbstentionReason = AbstentionReason.NONE
    top_score: float = 0.0
    n_evidence: int = 0
    evidence_chunk_ids: List[str] = field(default_factory=list)
    fallback_to_unfiltered: bool = False


class ContextSynthesizer:
    """Construye la respuesta final a partir de un :class:`HybridRetrievalResult`.

    Parameters
    ----------
    llm : LocalLLM, optional
        Si es ``None``, el sintetizador funciona en modo "evidence listing"
        (no genera prosa, solo lista los pasajes con su score). Asi el
        proyecto sigue siendo usable sin descargar un LLM.
    policy : AbstentionPolicy, optional
        Politica de abstencion. Si es ``None`` se usa
        ``AbstentionPolicy()`` con valores por defecto.
    max_evidence : int
        Numero maximo de bloques de evidencia que se pasan al prompt del LLM.
    max_chars_per_block : int
        Trunca cada bloque de evidencia para que el prompt no se desborde.
    """

    def __init__(
        self,
        llm: Optional[LocalLLM] = None,
        *,
        policy: Optional[AbstentionPolicy] = None,
        max_evidence: int = 6,
        max_chars_per_block: int = 500,
    ):
        self.llm = llm
        self.policy = policy or AbstentionPolicy()
        self.max_evidence = max_evidence
        self.max_chars_per_block = max_chars_per_block

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _format_listing(self, hits: List[RetrievalHit]) -> str:
        if not hits:
            return self.policy.message(AbstentionReason.NO_RETRIEVAL)
        lines = ["He encontrado estos fragmentos relevantes:"]
        for h in hits[: self.max_evidence]:
            lines.append(
                f"- [{h.chunk_id} | score={h.score:.4f} | "
                f"source={h.source_collection}]"
            )
            snippet = h.text.strip().replace("\n", " ")
            if len(snippet) > self.max_chars_per_block:
                snippet = snippet[: self.max_chars_per_block - 3] + "..."
            lines.append(f"  {snippet}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # API publica
    # ------------------------------------------------------------------
    def synthesize(
        self,
        question: str,
        retrieval: HybridRetrievalResult,
    ) -> SynthesisResult:
        hits = retrieval.hits
        top_score = retrieval.top_score()

        # 1) Politica de abstencion -> ataja antes de pagar el coste de LLM
        reason = self.policy.evaluate_retrieval(
            n_hits=len(hits),
            top_score=top_score,
            fallback_to_unfiltered=retrieval.fallback_to_unfiltered,
        )
        if reason is not None:
            return SynthesisResult(
                answer=self.policy.message(reason),
                used_llm=False,
                abstained=True,
                abstention_reason=reason,
                top_score=top_score,
                n_evidence=len(hits),
                evidence_chunk_ids=[h.chunk_id for h in hits],
                fallback_to_unfiltered=retrieval.fallback_to_unfiltered,
            )

        # 2) Modo offline (sin LLM): listing
        if self.llm is None:
            return SynthesisResult(
                answer=self._format_listing(hits),
                used_llm=False,
                abstained=False,  # no es abstencion dura, es modo degradado
                abstention_reason=AbstentionReason.DEGRADED_NO_LLM,
                top_score=top_score,
                n_evidence=len(hits),
                evidence_chunk_ids=[h.chunk_id for h in hits[: self.max_evidence]],
                fallback_to_unfiltered=retrieval.fallback_to_unfiltered,
            )

        # 3) Modo LLM
        evidence_blocks = [
            format_evidence_block(
                h.chunk_id,
                h.score,
                h.source_collection,
                h.text,
                max_chars=self.max_chars_per_block,
            )
            for h in hits[: self.max_evidence]
        ]
        user_prompt = build_user_prompt(question, evidence_blocks)
        text = self.llm.generate(SYSTEM_PROMPT, user_prompt)

        return SynthesisResult(
            answer=text,
            used_llm=True,
            abstained=False,
            abstention_reason=AbstentionReason.NONE,
            top_score=top_score,
            n_evidence=len(hits),
            evidence_chunk_ids=[h.chunk_id for h in hits[: self.max_evidence]],
            fallback_to_unfiltered=retrieval.fallback_to_unfiltered,
        )
