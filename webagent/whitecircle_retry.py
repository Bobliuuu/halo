"""Pace White Circle scoring and retry rate-limited event verdicts."""

import asyncio
import logging

from halo.rewards.scorers.whitecircle import WhiteCircleScorer

logger = logging.getLogger(__name__)


class PacedWhiteCircleScorer(WhiteCircleScorer):
    """Retry failed verdicts with a fresh session and leave exhausted scores invalid."""

    def __init__(self, term):
        super().__init__(term)
        self._score_lock = asyncio.Lock()
        self._next_attempt_at = 0.0

    async def score_one(self, sample):
        loop = asyncio.get_running_loop()
        async with self._score_lock:
            for backoff in (15, 30, 60, None):
                await asyncio.sleep(max(0.0, self._next_attempt_at - loop.time()))
                self._next_attempt_at = loop.time() + 15
                result = await super().score_one(sample)
                error = (result.error or "").lower()
                rate_limited = "rate limit exceeded" in error or "answered 429:" in error
                if not rate_limited:
                    return result
                if backoff is None:
                    logger.warning("White Circle rate limit persisted after four attempts")
                    return result
                logger.warning("White Circle rate limit, retrying in %s seconds", backoff)
                self._next_attempt_at = max(self._next_attempt_at, loop.time() + backoff)
