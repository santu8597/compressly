"""
Stage 12b — Default Compressor.

``DefaultCompressor`` implements the ``BaseCompressor`` protocol and provides
a thin façade over ``TextPipeline``.  It is the concrete compressor wired up
by the public ``compress()`` entry point.
"""

from __future__ import annotations

from compressly.core.models import CompressionConfig, CompressionResult


class DefaultCompressor:
    """
    Concrete compressor backed by ``TextPipeline``.

    Parameters
    ----------
    config:
        Default configuration for all compression calls made through this
        instance.  Individual calls may override ``token_budget`` inline.
    """

    def __init__(self, config: CompressionConfig) -> None:
        self._config = config
        self._pipeline: "TextPipeline | None" = None  # lazy init  # noqa: F821

    def _get_pipeline(self) -> "TextPipeline":  # noqa: F821
        if self._pipeline is None:
            from compressly.pipeline.text_pipeline import TextPipeline
            self._pipeline = TextPipeline()
        return self._pipeline

    def compress(
        self,
        text: str,
        query: str | None = None,
        token_budget: int | None = None,
    ) -> CompressionResult:
        """
        Compress *text* to at most *token_budget* tokens.

        Parameters
        ----------
        text:
            Raw input text.
        query:
            Optional query to guide relevance scoring.
        token_budget:
            When provided, overrides ``config.token_budget`` for this call.

        Returns
        -------
        CompressionResult
            Fully populated result.
        """
        config = self._config
        if token_budget is not None:
            from dataclasses import replace
            config = replace(config, token_budget=token_budget)

        return self._get_pipeline().run(text=text, query=query, config=config)
