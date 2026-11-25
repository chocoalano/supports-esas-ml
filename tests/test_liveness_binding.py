"""The challenge has to be performed by the face that matched, in the frames where it matched.

Within one frame that was already true: the face closest to the references is the one whose
pose is measured, so a bystander cannot nod for somebody else. Across frames it was not. A
frame's face was measured whether or not it matched anybody, while the verdict asks only that
60% of the frames match - so a still photograph of the victim held up for two thirds of a clip
carried the match, and the attacker's own face, shown for the rest, carried the liveness:

    13 frames of a photograph + 7 frames of somebody else turning and nodding
    -> decision=match, live=true, passed=true, and not one warning.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.services.challenge import ChallengeService
from app.services.video import SampledFrame, SampledVideo
from tests.conftest import build_files, clip_states, solid_image

VERIFY = "/api/v1/face/verify"

VICTIM, ATTACKER = 1, 2


class CastSampler:
    """A clip whose every frame names who is in it: `1:neutral|2:turn_left|...`."""

    def sample(self, path, max_frames=None):
        frames = []
        for position, shot in enumerate(path.read_text().strip().split("|")):
            person, state = shot.split(":")
            frames.append(
                SampledFrame(
                    index=position * 5,
                    timestamp_seconds=round(position * 5 / 30.0, 3),
                    image=solid_image(int(person), variant=100 + position, state=state),
                )
            )

        return SampledVideo(
            frames=frames, fps=30.0, total_frames=len(frames) * 5, duration_seconds=len(frames) / 6
        )


@pytest.fixture
def sampler() -> CastSampler:
    return CastSampler()


def clip(shots: list[tuple[int, str]]) -> list:
    files = build_files()[:-1]  # the five reference photos of the victim
    payload = "|".join(f"{person}:{state}" for person, state in shots).encode()
    files.append(("video", ("clip.webm", payload, "video/webm")))

    return files


def performing(person: int, actions: list[str]) -> list[tuple[int, str]]:
    return [(person, state) for state in clip_states(*actions)]


def still(person: int, frames: int) -> list[tuple[int, str]]:
    return [(person, "neutral")] * frames


def a_photograph_then_somebody_else(actions: list[str]) -> list[tuple[int, str]]:
    """Two thirds of the clip is a picture of the victim; the rest is the attacker, alive."""
    return still(VICTIM, 26) + performing(ATTACKER, actions)


def check(client, challenges: ChallengeService, shots_for, **form) -> dict:
    """Issue a challenge, record the clip `shots_for` builds for the actions drawn, verify it."""
    challenge, token = challenges.issue(action_count=2)

    response = client.post(
        VERIFY,
        files=clip(shots_for(challenge.actions)),
        data={"challenge_token": token, **form},
    )
    assert response.status_code == 200, response.text

    return response.json()


def test_a_photograph_for_the_match_and_another_face_for_the_actions_does_not_pass(
    client, challenges: ChallengeService
):
    body = check(client, challenges, a_photograph_then_somebody_else)

    assert body["decision"] == "match"  # the photograph is of the right person...
    assert body["video"]["match_ratio"] >= 0.6
    assert body["liveness"]["live"] is False  # ...and a photograph performed nothing
    assert body["passed"] is False


def test_the_response_says_that_frames_of_another_face_were_left_out(
    client, challenges: ChallengeService
):
    body = check(client, challenges, a_photograph_then_somebody_else)

    unmatched = body["video"]["frames_with_face"] - body["video"]["frames_matched"]
    assert unmatched > 0
    assert any(
        f"{unmatched} frame(s)" in warning and "not match the reference photos" in warning
        for warning in body["warnings"]
    ), body["warnings"]


def test_only_the_frames_that_matched_are_counted_as_having_a_face_to_measure(
    client, challenges: ChallengeService
):
    body = check(client, challenges, a_photograph_then_somebody_else)

    assert body["liveness"]["frames_with_face"] == body["video"]["frames_matched"]


def test_somebody_else_alone_neither_matches_nor_is_measured(
    client, challenges: ChallengeService
):
    body = check(client, challenges, lambda actions: performing(ATTACKER, actions))

    assert body["decision"] == "no_match"
    assert body["passed"] is False
    assert body["liveness"]["live"] is False
    assert {item["reason"] for item in body["liveness"]["actions"]} == {"not_enough_frames"}


def test_the_person_who_matches_and_performs_the_actions_still_passes(
    client, challenges: ChallengeService
):
    body = check(client, challenges, lambda actions: performing(VICTIM, actions))

    assert body["passed"] is True
    assert body["liveness"]["live"] is True
    assert not any("not match the reference photos" in warning for warning in body["warnings"])


def test_a_stranger_walking_through_a_genuine_clip_does_not_fail_it(
    client, challenges: ChallengeService
):
    """Frames of somebody else are left out, not held against the person who did the actions."""
    body = check(
        client,
        challenges,
        lambda actions: still(VICTIM, 2) + still(ATTACKER, 2) + performing(VICTIM, actions),
    )

    assert body["liveness"]["live"] is True
    assert body["passed"] is True


def test_the_threshold_a_request_asks_for_is_the_one_that_decides_which_frames_count(
    client, challenges: ChallengeService
):
    """A caller that lowers the bar until the other face "matches" has said that face counts."""
    body = check(client, challenges, a_photograph_then_somebody_else, match_threshold="-1")

    assert body["video"]["frames_matched"] == body["video"]["frames_with_face"]
    assert body["liveness"]["live"] is True


def test_the_binding_can_be_turned_off_and_then_any_face_is_measured(
    client, challenges: ChallengeService, settings: Settings
):
    """The behaviour before, for a deployment whose cameras lose the match on a turned head."""
    settings.liveness_require_matching_frames = False

    body = check(client, challenges, a_photograph_then_somebody_else)

    assert body["liveness"]["live"] is True
    assert body["passed"] is True


def test_the_binding_is_on_unless_somebody_turns_it_off():
    assert Settings(_env_file=None).liveness_require_matching_frames is True
