"""A floor under the similarity threshold a caller may ask for.

The threshold travels with every verification request: one deployment answers for several
workspaces whose cameras are nothing alike, and the caller knows which workspace it is calling for.
That is the right place for the number and the wrong place for its lower bound. A threshold that
was tuned for a different model, or set leniently for a camera that no longer exists, would lower
the bar silently - and each model's cosine scale is its own.

`Settings.min_match_threshold` is that bound. A request below it is judged *at* it, never refused
(an attendance clock-in that fails on a stale setting is an outage, not a safeguard), and the
threshold the verdict was made against is reported in the response's `thresholds`, so the caller can
see what it actually got. Nothing in `verification.py` changes: this is a subclass that narrows what
`with_thresholds` is handed.
"""

from __future__ import annotations

import dataclasses
import logging

from app.services.verification import ThresholdOverrides, VerificationService

logger = logging.getLogger(__name__)


class FlooredVerificationService(VerificationService):
    def with_thresholds(self, overrides: ThresholdOverrides | None) -> VerificationService:
        floor = self._settings.min_match_threshold
        if (
            floor is not None
            and overrides is not None
            and overrides.match_threshold is not None
            and overrides.match_threshold < floor
        ):
            logger.warning(
                "A request asked for match_threshold %.3f, below this provider's floor %.3f; "
                "judged at the floor.",
                overrides.match_threshold,
                floor,
            )
            overrides = dataclasses.replace(overrides, match_threshold=floor)

        return super().with_thresholds(overrides)
