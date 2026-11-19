"""A clip the decoder did not read to the end says so, instead of being scored as if it had.

`max_decoded_frames` bounds the work a clip can cost, so a clip longer than it is read
only as far as it. That was silent: a person who did the second gesture of a challenge
at second 35 of a 40-second 60 fps recording was marked as not having done it, with
nothing in the response to say that second 35 was never looked at.
"""

from __future__ import annotations

import pytest

from app.services.challenge import ChallengeService
from tests.conftest import FakeFrameSampler, build_files, clip_states, video_payload

VERIFY = "/api/v1/face/verify"
LIVENESS = "/api/v1/liveness/verify"


class CutShortSampler(FakeFrameSampler):
    """A sampler whose clip had more frames than the decode cap allowed it to read."""

    def sample(self, path, max_frames=None):
        sampled = super().sample(path, max_frames)
        sampled.truncated = True
        return sampled


@pytest.fixture
def sampler() -> CutShortSampler:
    return CutShortSampler()


def says_it_was_cut_short(warnings: list[str]) -> bool:
    return any("FSA_MAX_DECODED_FRAMES" in warning for warning in warnings)


def test_a_similarity_clip_cut_short_says_so_and_is_still_scored(client):
    response = client.post(VERIFY, files=build_files())

    assert response.status_code == 200, response.text
    body = response.json()
    assert says_it_was_cut_short(body["warnings"])
    assert body["decision"] == "match"  # the part that was read is still judged


def test_a_liveness_clip_cut_short_says_so(client, challenges: ChallengeService):
    challenge, token = challenges.issue(action_count=2)
    payload = video_payload(1, states=clip_states(*challenge.actions))

    response = client.post(
        LIVENESS, data={"token": token}, files={"video": ("clip.webm", payload, "video/webm")}
    )

    assert response.status_code == 200, response.text
    assert says_it_was_cut_short(response.json()["warnings"])


def test_a_combined_check_cut_short_says_so_once(client, challenges: ChallengeService):
    challenge, token = challenges.issue(action_count=2)
    files = build_files(video_states=clip_states(*challenge.actions))

    response = client.post(VERIFY, data={"challenge_token": token}, files=files)

    assert response.status_code == 200, response.text
    cut_short = [w for w in response.json()["warnings"] if "FSA_MAX_DECODED_FRAMES" in w]
    assert len(cut_short) == 1
