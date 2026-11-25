"""Challenge token issuing, signing and expiry."""

from __future__ import annotations

import time

import pytest

from app.core.config import Settings
from app.services.challenge import (
    ACTION_AXES,
    ACTION_CATALOGUE,
    ChallengeExpiredError,
    ChallengeService,
    ChallengeTokenError,
    _b64encode,
)


def test_issued_actions_come_from_the_configured_pool(challenges: ChallengeService):
    challenge, token = challenges.issue()

    assert len(challenge.actions) == 2
    assert len(set(challenge.actions)) == 2  # never asks for the same thing twice
    assert set(challenge.actions) <= set(challenges.available_actions)
    assert token.count(".") == 1


def test_a_token_round_trips(challenges: ChallengeService):
    challenge, token = challenges.issue(action_count=3)

    decoded = challenges.verify_token(token)

    assert decoded.challenge_id == challenge.challenge_id
    assert decoded.actions == challenge.actions
    assert decoded.expires_at == challenge.expires_at


def test_every_action_has_an_instruction(challenges: ChallengeService):
    _, token = challenges.issue(action_count=5)
    decoded = challenges.verify_token(token)

    instructions = challenges.instructions_for(decoded.actions)

    assert len(instructions) == len(decoded.actions)
    assert all(text for _, text in instructions)
    assert set(challenges.available_actions) <= set(ACTION_CATALOGUE)


def test_a_tampered_payload_is_rejected(challenges: ChallengeService):
    _, token = challenges.issue()
    payload, signature = token.split(".")
    forged = _b64encode(b'{"cid":"x","act":["turn_left"],"iat":0,"exp":99999999999}')

    with pytest.raises(ChallengeTokenError, match="signature"):
        challenges.verify_token(f"{forged}.{signature}")


def test_a_token_signed_with_another_key_is_rejected(settings: Settings):
    _, token = ChallengeService(settings.model_copy(update={"challenge_secret": "other"})).issue()

    with pytest.raises(ChallengeTokenError, match="signature"):
        ChallengeService(settings).verify_token(token)


def test_a_malformed_token_is_rejected(challenges: ChallengeService):
    with pytest.raises(ChallengeTokenError, match="malformed"):
        challenges.verify_token("not-a-token")


def test_an_expired_token_is_rejected(settings: Settings):
    settings.challenge_ttl_seconds = -1
    service = ChallengeService(settings)
    _, token = service.issue()

    with pytest.raises(ChallengeExpiredError):
        service.verify_token(token)


def test_action_count_is_clamped_to_the_number_of_axes(challenges: ChallengeService):
    """Not to the pool size: one action per axis is the real ceiling.

    The default pool holds five actions across three axes, so ninety-nine can
    only ever be answered with three.
    """
    challenge, _ = challenges.issue(action_count=99)

    axes = {ACTION_AXES[action] for action in challenges.available_actions}

    assert len(challenge.actions) == len(axes)
    assert len(challenge.actions) < len(challenges.available_actions)


def test_a_challenge_never_draws_two_actions_from_one_axis(challenges: ChallengeService):
    """`look_up` with `look_down` is a recording that cannot pass.

    The analyser takes the person's resting pose to be the median of the whole
    clip. Asked for both ends of one axis, the person spends the clip at those
    ends and the median lands between them, so each action is measured against
    the other rather than against rest. Both fall short of the threshold, and
    the attendance is refused naming actions that were performed correctly.

    Drawn a hundred times because the failure is a *sometimes*: a pool of five
    across three axes returns a same-axis pair often enough to be reported from
    the field, and rarely enough to survive a single-draw test.
    """
    for _ in range(100):
        challenge, _ = challenges.issue(action_count=2)

        axes = [ACTION_AXES[action] for action in challenge.actions]

        assert len(axes) == len(set(axes)), challenge.actions


def test_every_catalogued_action_declares_an_axis():
    """An action without an axis would crash the draw, not merely skip the rule."""
    assert set(ACTION_CATALOGUE) == set(ACTION_AXES)


def test_unknown_actions_are_dropped_from_the_pool(settings: Settings):
    settings.challenge_actions = ["turn_left", "do_a_backflip"]

    assert ChallengeService(settings).available_actions == ["turn_left"]


def test_ttl_counts_down_from_now(challenges: ChallengeService):
    challenge, _ = challenges.issue()

    assert 0 < challenge.ttl_seconds <= 120
    assert challenge.expires_at > int(time.time())


# --- HTTP layer -------------------------------------------------------------


def test_challenge_endpoint_returns_instructions(client):
    response = client.post("/api/v1/liveness/challenge", json={"action_count": 3})

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["actions"]) == 3
    assert all(item["instruction"] for item in body["actions"])
    assert body["ttl_seconds"] > 0
    assert body["challenge_id"]
    assert body["token"]


def test_challenge_endpoint_works_without_a_body(client):
    response = client.post("/api/v1/liveness/challenge")

    assert response.status_code == 200, response.text
    assert len(response.json()["actions"]) == 2


# -- one challenge, one token -------------------------------------------------
#
# Replay protection is the caller's: it claims the challenge once. A caller that
# keys that claim on the token it was sent - rather than on the `cid` inside it -
# is only safe if a challenge has exactly one spelling. It had many: the decoder
# skipped characters outside the alphabet, stopped at padding and ignored what
# followed, and took either base64 alphabet.


def _leniently(part: str) -> bytes:
    """What a forgiving decoder - the one this service used to have - makes of `part`."""
    import base64

    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def _same_bytes_other_spelling(part: str) -> str:
    """`part` with its last character changed to another that decodes to the same bytes.

    The last character of an unpadded base64 string carries bits nothing reads.
    """
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    for candidate in alphabet:
        other = part[:-1] + candidate
        if candidate != part[-1] and _leniently(other) == _leniently(part):
            return other
    raise AssertionError("every bit of the last character is read; pick another part")


def _respellings(token: str) -> dict[str, str]:
    payload, signature = token.split(".")
    padded_payload = payload + "=" * (-len(payload) % 4)

    return {
        "junk-inside-the-payload": f"{payload[:5]}!*$\n{payload[5:]}.{signature}",
        "junk-after-the-signature": f"{token}!!!!",
        "padding-on-the-signature": f"{token}=",
        "padding-then-more-after-the-signature": f"{token}=AAAA",
        "padding-on-the-payload": f"{padded_payload}.{signature}",
        "padding-then-more-after-the-payload": f"{padded_payload}QUJD.{signature}",
        "the-other-base64-alphabet": token.replace("-", "+").replace("_", "/"),
        "unread-bits-in-the-signature": f"{payload}.{_same_bytes_other_spelling(signature)}",
        "a-space-in-front": f" {token}",
        "a-newline-behind": f"{token}\n",
        "a-third-part": f"{token}.{signature}",
    }


def _a_token_with_every_kind_of_character(challenges: ChallengeService) -> str:
    """Issued tokens are random; draw until one has `-` or `_` in it and padding to drop."""
    for _ in range(200):
        _, token = challenges.issue()
        payload, _signature = token.split(".")
        if ("-" in token or "_" in token) and len(payload) % 4:
            return token
    raise AssertionError("no token with a url-safe character in 200 draws")


@pytest.mark.parametrize("spelling", list(_respellings("abcdefg.hijklmnopqr")))
def test_a_challenge_has_exactly_one_token(challenges: ChallengeService, spelling: str):
    token = _a_token_with_every_kind_of_character(challenges)
    respelt = _respellings(token)[spelling]
    assert respelt != token

    assert challenges.verify_token(token).actions  # the token as issued is accepted...

    with pytest.raises(ChallengeTokenError, match="malformed"):
        challenges.verify_token(respelt)  # ...and no other spelling of it is


def test_unread_bits_in_the_payload_are_not_another_token(challenges: ChallengeService):
    for _ in range(200):
        _, token = challenges.issue()
        payload, signature = token.split(".")
        if len(payload) % 4:  # only then does the last character carry spare bits
            break

    with pytest.raises(ChallengeTokenError, match="malformed"):
        challenges.verify_token(f"{_same_bytes_other_spelling(payload)}.{signature}")


@pytest.mark.parametrize("token", ["", ".", "a.", ".b", "a.b.c", "a b.c", "é.b", "a.=="])
def test_what_is_not_two_base64url_parts_is_malformed(challenges: ChallengeService, token: str):
    with pytest.raises(ChallengeTokenError, match="malformed"):
        challenges.verify_token(token)


def test_a_signed_payload_with_a_number_no_integer_can_hold_is_invalid_not_a_crash(
    settings: Settings,
):
    """`int(1e999)` raises OverflowError, which is not a ValueError. Only the holder of the
    key can get this far, and it should still be a refusal rather than a 500."""
    import hashlib
    import hmac

    payload = b'{"act":["turn_left"],"cid":"x","exp":1e999,"iat":1}'
    signature = hmac.new(settings.challenge_secret.encode(), payload, hashlib.sha256).digest()

    with pytest.raises(ChallengeTokenError, match="payload"):
        ChallengeService(settings).verify_token(f"{_b64encode(payload)}.{_b64encode(signature)}")
