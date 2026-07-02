"""Enums describing gatekeeper state."""

from enum import Enum


class GatekeeperMode(Enum):
    CLASSIFIER = "classifier"
    CONVERSATION = "conversation"
    IVR = "ivr"
    SCREEN_CALL = "screen_call"
    # Post-bot state: a screening bot or IVR has indicated a transfer
    # ("connecting you to the human", "please hold"), but no human has
    # actually spoken yet. The classifier prompt is re-installed and
    # the agent stays silent until the next utterance is heard, at
    # which point it gets re-classified.
    WAITING_FOR_HUMAN = "waiting_for_human"


class IVRStatus(Enum):
    DETECTED = "detected"
    COMPLETED = "completed"
    STUCK = "stuck"
    WAIT = "wait"


class ScreenCallStatus(Enum):
    DETECTED = "detected"
    # The screening bot announced a transfer ("connecting you", "please
    # hold") but no human has spoken yet. Agent must stay silent until
    # the next utterance is heard.
    TRANSFERRING = "transferring"
    # A human has just picked up and spoken (e.g. "Hello?", "Yes, who
    # is this?"). Hand off to conversation immediately and deliver the
    # greeting.
    COMPLETED = "completed"
    # The screening bot reported the recipient is not available
    # ("I'm sorry, this person is not available, please leave a
    # message after the tone"). Agent should say a brief goodbye and
    # hang up — there is no human to talk to.
    UNAVAILABLE = "unavailable"
    WAIT = "wait"
