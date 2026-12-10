"""The decision for one request: per config named, the version served, the parameter overrides
and, per study, the unit hashed, the arm and why; and the session ticket the session holds next.

The layer rules `ConfigDocument.parse` enforces make the order in which assigned arms are laid
over the defaults irrelevant: no parameter is overridden from two layers, and a layer holds at
most one assigned arm.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from triplecloud.evaluator.bucketing import compute_slot
from triplecloud.evaluator.snapshot import InvalidConfig, NotInBundle, ResolvedConfig
from triplecloud.evaluator.ticket import (
    SessionTicket,
    TicketEntry,
    TicketError,
    TicketInput,
    TicketKey,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from triplecloud.evaluator.context import RequestContext
    from triplecloud.evaluator.document import Study, StudyArm, StudyUnit
    from triplecloud.evaluator.snapshot import Resolution, Snapshot


class AssignmentReason(enum.Enum):
    """Why a request is, or is not, in an arm of a study; the value is its name in a decision
    and in the test vectors.
    """

    ASSIGNED = "assigned"
    """The unit's slot lies in an arm, and the request is in it."""
    NO_ARM = "no_arm"
    """The unit's slot lies in no arm. The layer stays free for a later study."""
    UNIT_MISSING = "unit_missing"
    """The request has no unit the study can use, so nothing was hashed. The layer stays free."""
    LAYER_TAKEN = "layer_taken"
    """The study's layer is taken, so the study is not evaluated. A layer is taken in two ways:

    - a study earlier in the same config answer took it, being `ASSIGNED`, `FROM_TICKET` with an
      arm, or `ARM_GONE`;
    - for a study the session ticket does not hold, the ticket holds an arm in another study of
      the layer in this document, before or after it, whether the document still has that arm or
      not.

    Nothing is hashed, whatever the slot would have been, and a ticket entry the study has stays
    as it was. A frozen study first evaluated so is recorded in the ticket with no unit and no
    arm.
    """
    FROM_TICKET = "from_ticket"
    """The session ticket holds the study: the request keeps the unit and the arm it recorded,
    with the arm's parameters as the document now states them, or no arm when it recorded none.
    An arm kept so takes the layer as an assigned arm does."""
    ARM_GONE = "arm_gone"
    """The session ticket holds an arm the study no longer has: the study gives the request
    nothing, and the ticket keeps the entry as it was. The study still takes its layer."""


@dataclass(frozen=True)
class StudyDecision:
    """How one study of a config treated the request."""

    study: Study
    unit: StudyUnit | None
    """The unit hashed: the study's own, or a later unit of its fallback chain; for a study the
    session ticket holds, the unit it recorded. `None` when nothing was hashed."""
    arm: StudyArm | None
    """The arm the request is in, whose parameters are in the overrides; `None` for every reason
    but `ASSIGNED` and `FROM_TICKET`."""
    reason: AssignmentReason

    @property
    def study_name(self) -> str:
        """The study's name."""
        return self.study.name

    @property
    def layer(self) -> str:
        """The layer the study belongs to."""
        return self.study.layer

    @property
    def arm_name(self) -> str | None:
        """The name of the arm the request is in, if any."""
        return self.arm.name if self.arm is not None else None

    @property
    def takes_layer(self) -> bool:
        """Whether the study takes its layer for the later studies of its config answer: it holds
        an arm, or the session ticket holds an arm for it that the study no longer has.
        """
        if self.reason in (AssignmentReason.ASSIGNED, AssignmentReason.FROM_TICKET):
            return self.arm is not None
        return self.reason is AssignmentReason.ARM_GONE

    def is_study_parameter(self, parameter: str) -> bool:
        """Whether some arm of the study overrides `parameter`, whatever arm the request is in:
        what reading tells a request in the study from one outside it.
        """
        return any(parameter in arm.parameters for arm in self.study.arms)


@dataclass(frozen=True)
class EvaluatedConfig:
    """A config document evaluated for one request."""

    version_id: str
    """The id of the version served: the live version, or the pinned one."""
    is_pinned: bool
    """Whether the version was served because the request's end user org is pinned to it."""
    overrides: Mapping[str, str]
    """The parameters the request is served: the document's `parameters` with the parameters of
    every assigned arm laid over them, each value as the JSON text it was written with, in name
    order."""
    studies: tuple[StudyDecision, ...]
    """One decision per study of the document, in document order."""


ConfigOutcome = NotInBundle | InvalidConfig | EvaluatedConfig
"""What a request is served for one config."""


@dataclass(frozen=True)
class ConfigDecision:
    """The decision for one config name of a request."""

    name: str
    """The config name as the request gave it."""
    outcome: ConfigOutcome


@dataclass(frozen=True)
class Decision:
    """What one request is served from the configs it named, in the order it named them."""

    configs: tuple[ConfigDecision, ...]
    """One decision per name requested, in request order; a name requested twice is answered
    twice."""
    ticket: str | None
    """The session ticket for the session to hold from now on: every entry of the ticket it held,
    plus the frozen studies first evaluated in this call. `None` without a ticket input, for a
    context without a session id, and when the session has met no frozen study."""
    is_ticket_rejected: bool
    """Whether the ticket given was ignored: it does not verify with the key, it is bound to
    another workspace, environment or session, or the context has no session id. Every study was
    then evaluated as for a session that holds no ticket."""


@dataclass(frozen=True)
class _TakenLayers:
    held_by_ticket: frozenset[str]
    """Layers where the session ticket holds an arm in a study of the document."""
    taken: set[str]
    """Layers an earlier study of this answer took: see `StudyDecision.takes_layer`."""


def _find_ticket_entry(
    ticket: SessionTicket | None, config_name: str, study: Study
) -> TicketEntry | None:
    """What `ticket` holds for `study` of `config_name`; only a frozen study is read from it."""
    if ticket is None or not study.unit.is_frozen_for_session:
        return None
    return ticket.entry(config_name, study.name)


def _decide_from_ticket_entry(study: Study, entry: TicketEntry) -> StudyDecision:
    if entry.arm is None:
        return StudyDecision(study, entry.unit, None, AssignmentReason.FROM_TICKET)
    arm = next((arm for arm in study.arms if arm.name == entry.arm), None)
    reason = AssignmentReason.FROM_TICKET if arm is not None else AssignmentReason.ARM_GONE
    return StudyDecision(study, entry.unit, arm, reason)


def _decide_study(
    study: Study,
    workspace_id: str,
    context: RequestContext,
    layers: _TakenLayers,
    ticket_entry: TicketEntry | None,
) -> StudyDecision:
    if study.layer in layers.taken:
        return StudyDecision(study, None, None, AssignmentReason.LAYER_TAKEN)
    if ticket_entry is not None:
        return _decide_from_ticket_entry(study, ticket_entry)
    if study.layer in layers.held_by_ticket:
        return StudyDecision(study, None, None, AssignmentReason.LAYER_TAKEN)
    selected = context.select_unit(study)
    if selected is None:
        return StudyDecision(study, None, None, AssignmentReason.UNIT_MISSING)
    slot = compute_slot(study.salt, workspace_id, selected.unit, selected.id)
    arm = next((arm for arm in study.arms if arm.slots.contains(slot)), None)
    reason = AssignmentReason.ASSIGNED if arm is not None else AssignmentReason.NO_ARM
    return StudyDecision(study, selected.unit, arm, reason)


def _evaluate_resolved(
    resolved: ResolvedConfig,
    config_name: str,
    workspace_id: str,
    context: RequestContext,
    ticket: SessionTicket | None,
) -> EvaluatedConfig:
    document = resolved.document
    overrides = dict(document.parameters)
    # A pass of its own: the study whose arm the ticket holds may come after a study of its layer
    # that it keeps out.
    held_by_ticket = frozenset(
        study.layer
        for study in document.studies
        if (entry := _find_ticket_entry(ticket, config_name, study)) is not None
        and entry.arm is not None
    )
    layers = _TakenLayers(held_by_ticket, set())
    studies: list[StudyDecision] = []
    for study in document.studies:
        entry = _find_ticket_entry(ticket, config_name, study)
        decision = _decide_study(study, workspace_id, context, layers, entry)
        if decision.takes_layer:
            layers.taken.add(study.layer)
        if decision.arm is not None:
            overrides.update(decision.arm.parameters)
        studies.append(decision)
    return EvaluatedConfig(
        resolved.version_id,
        resolved.is_pinned,
        MappingProxyType(dict(sorted(overrides.items()))),
        tuple(studies),
    )


def _decide_config(
    name: str,
    resolution: Resolution,
    workspace_id: str,
    context: RequestContext,
    ticket: SessionTicket | None,
) -> ConfigDecision:
    if isinstance(resolution, ResolvedConfig):
        return ConfigDecision(
            name, _evaluate_resolved(resolution, name, workspace_id, context, ticket)
        )
    return ConfigDecision(name, resolution)


class _TicketIssuer:
    """Issues the ticket of a call that has a key and a session id."""

    def __init__(
        self, key: TicketKey, accepted: SessionTicket | None, added: SessionTicket
    ) -> None:
        self.key = key
        self.accepted = accepted
        # Kept apart from `accepted` so that a config answered twice reads the same ticket both
        # times.
        self.added = added

    def record(self, decision: ConfigDecision) -> None:
        """Records what `decision` gave the frozen studies the accepted ticket does not hold."""
        if not isinstance(decision.outcome, EvaluatedConfig):
            return
        for study in decision.outcome.studies:
            is_held = (
                self.accepted is not None
                and self.accepted.entry(decision.name, study.study.name) is not None
            )
            # `record` keeps an entry already added, so a config answered twice is recorded once.
            if study.study.unit.is_frozen_for_session and not is_held:
                self.added.record(
                    decision.name, study.study.name, TicketEntry(study.unit, study.arm_name)
                )

    def issue(self) -> str | None:
        ticket = self.added
        if self.accepted is not None:
            ticket = self.accepted
            ticket.record_all(self.added)
        return None if ticket.is_empty else ticket.encode(self.key)


def _open_ticket_issuer(
    ticket_input: TicketInput, snapshot: Snapshot, session_id: str
) -> tuple[_TicketIssuer, bool]:
    """The issuer of a call with a session id, and whether the ticket given was rejected."""
    accepted: SessionTicket | None = None
    is_rejected = False
    if ticket_input.ticket is not None:
        try:
            accepted = SessionTicket.decode(ticket_input.ticket, ticket_input.key)
        except TicketError:
            accepted = None
        if accepted is not None and not accepted.is_bound_to(
            snapshot.workspace_id, snapshot.environment, session_id
        ):
            accepted = None
        is_rejected = accepted is None
    # The serial is the one of a session's first ticket; an accepted ticket keeps its own.
    added = SessionTicket(snapshot.workspace_id, snapshot.environment, session_id, snapshot.serial)
    return _TicketIssuer(ticket_input.key, accepted, added), is_rejected


def evaluate_snapshot(
    snapshot: Snapshot,
    config_names: Sequence[str],
    context: RequestContext,
    ticket: TicketInput | None,
) -> Decision:
    """The decision of `Snapshot.evaluate`, whose docstring states the contract."""
    issuer: _TicketIssuer | None = None
    is_rejected = False
    if ticket is not None:
        if context.session_id is None:
            # A ticket cannot be bound to a request without a session: none is read or issued.
            is_rejected = ticket.ticket is not None
        else:
            issuer, is_rejected = _open_ticket_issuer(ticket, snapshot, context.session_id)
    accepted = issuer.accepted if issuer is not None else None
    configs: list[ConfigDecision] = []
    for name in config_names:
        resolution = snapshot.resolve(name, context.end_user_org_id)
        decision = _decide_config(name, resolution, snapshot.workspace_id, context, accepted)
        if issuer is not None:
            issuer.record(decision)
        configs.append(decision)
    issued = issuer.issue() if issuer is not None else None
    return Decision(tuple(configs), issued, is_rejected)
