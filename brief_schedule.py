"""Run one request with parallel route and evidence jobs and absolute deadlines."""

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal, Mapping, Protocol


class Clock(Protocol):
    def now(self) -> float: ...

    async def sleep_until(self, deadline: float) -> None: ...


class _LoopClock:
    def now(self) -> float:
        return asyncio.get_running_loop().time()

    async def sleep_until(self, deadline: float) -> None:
        await asyncio.sleep(max(0.0, deadline - self.now()))


@dataclass(frozen=True)
class Deadlines:
    route: float = 6
    initial: float = 8
    evidence: float = 36
    final: float = 40

    def __post_init__(self) -> None:
        if not 0 <= self.route <= self.initial <= self.evidence <= self.final:
            raise ValueError("Request deadlines must be non-negative and ordered")


@dataclass(frozen=True)
class Outcome:
    status: Literal["ok", "failed", "timeout", "pending"]
    value: object = None


@dataclass(frozen=True)
class _Finished:
    at: float
    outcome: Outcome


Job = Callable[[], Awaitable[object]]
Renderer = Callable[[Mapping[str, Outcome], Mapping[str, Outcome]], str]


async def _run_job(job: Job, deadline: float, clock: Clock) -> _Finished:
    started = clock.now()
    if started > deadline:
        return _Finished(started, Outcome("timeout"))
    try:
        outcome = Outcome("ok", await job())
    except Exception:
        outcome = Outcome("failed")
    return _Finished(clock.now(), outcome)


def _outcome(task: asyncio.Task[_Finished], deadline: float, *, waiting: bool) -> Outcome:
    if not task.done():
        return Outcome("pending" if waiting else "timeout")
    if task.cancelled():
        return Outcome("failed")
    finished = task.result()
    return finished.outcome if finished.at <= deadline else Outcome("timeout")


def _cancel_pending(tasks: Mapping[str, asyncio.Task[_Finished]]) -> None:
    for task in tasks.values():
        if not task.done():
            task.cancel()


async def _collect(
    tasks: Mapping[str, asyncio.Task[_Finished]], deadline: float, clock: Clock
) -> dict[str, Outcome]:
    pending = {task for task in tasks.values() if not task.done()}
    if pending and clock.now() <= deadline:
        alarm = asyncio.create_task(clock.sleep_until(deadline))
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending | {alarm}, return_when=asyncio.FIRST_COMPLETED
                )
                pending.discard(alarm)
                if alarm in done:
                    break
        finally:
            alarm.cancel()

    outcomes = {name: _outcome(task, deadline, waiting=False) for name, task in tasks.items()}
    _cancel_pending(tasks)
    return outcomes


async def _deliver(job: Job, deadline: float, clock: Clock) -> Outcome:
    if clock.now() > deadline:
        return Outcome("timeout")
    tasks = {"message": asyncio.create_task(_run_job(job, deadline, clock))}
    try:
        return (await _collect(tasks, deadline, clock))["message"]
    finally:
        _cancel_pending(tasks)
        # Retire the transport before accepting another request: cancellation
        # can involve killing and reaping a child with an in-flight HTTP send.
        await asyncio.gather(*tasks.values(), return_exceptions=True)


async def run_brief(
    *,
    route_jobs: Mapping[str, Job],
    plan_evidence: Callable[[Mapping[str, Outcome]], Mapping[str, Job]],
    render_initial: Renderer,
    render_final: Renderer,
    send: Callable[[str], Awaitable[str]],
    finalize: Callable[[str, str], Awaitable[None]],
    clock: Clock | None = None,
    deadlines: Deadlines = Deadlines(),
) -> str | None:
    """Send the initial result and pass its ID to the final delivery once.

    Cancel the request task when another request supersedes it. A completed send
    returns the message ID even if the final delivery fails. Job failures are exposed
    as statuses so provider errors cannot leak through a rendered message.
    """
    if clock is None:
        clock = _LoopClock()
    started = clock.now()
    route_deadline = started + deadlines.route
    evidence_deadline = started + deadlines.evidence
    routes = {
        name: asyncio.create_task(_run_job(job, route_deadline, clock))
        for name, job in route_jobs.items()
    }
    evidence: dict[str, asyncio.Task[_Finished]] = {}
    try:
        route_outcomes = await _collect(routes, route_deadline, clock)
        evidence = {
            name: asyncio.create_task(_run_job(job, evidence_deadline, clock))
            for name, job in plan_evidence(route_outcomes).items()
        }
        await asyncio.sleep(0)
        evidence_snapshot = {
            name: _outcome(task, evidence_deadline, waiting=True)
            for name, task in evidence.items()
        }
        initial_text = render_initial(route_outcomes, evidence_snapshot)
        initial = await _deliver(lambda: send(initial_text), started + deadlines.initial, clock)
        if initial.status != "ok" or not isinstance(initial.value, str):
            return None
        message_id = initial.value
        if evidence:
            evidence_outcomes = await _collect(evidence, evidence_deadline, clock)
            final_text = render_final(route_outcomes, evidence_outcomes)
            await _deliver(lambda: finalize(message_id, final_text), started + deadlines.final, clock)
        return message_id
    finally:
        _cancel_pending(evidence)
        _cancel_pending(routes)
