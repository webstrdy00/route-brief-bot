import asyncio
import unittest

from brief_schedule import Outcome, run_brief


class ManualClock:
    def __init__(self):
        self.current = 100.0
        self.waiters = []

    def now(self):
        return self.current

    async def sleep_until(self, deadline):
        if deadline <= self.current:
            return
        waiter = (deadline, asyncio.Event())
        self.waiters.append(waiter)
        try:
            await waiter[1].wait()
        finally:
            self.waiters.remove(waiter)

    def advance_to(self, current):
        self.current = current
        for deadline, event in self.waiters:
            if deadline <= current:
                event.set()

    def waiting_at(self, deadline):
        return any(target == deadline for target, _ in self.waiters)


async def settle_until(predicate):
    for _ in range(100):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("Expected work did not reach the requested state")


class Messages:
    def __init__(self, clock):
        self.clock = clock
        self.sent = []
        self.edited = []

    async def send(self, text):
        self.sent.append((self.clock.now(), text))
        return "request-message"

    async def edit(self, message_id, text):
        self.edited.append((self.clock.now(), message_id, text))


def render(routes, evidence):
    return str({name: result.status for name, result in {**routes, **evidence}.items()})


class BriefScheduleTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_and_evidence_jobs_run_in_parallel(self):
        clock = ManualClock()
        messages = Messages(clock)
        launched = set()
        route_release = asyncio.Event()
        evidence_release = asyncio.Event()

        async def route(name):
            launched.add(name)
            await route_release.wait()
            if name == "naver":
                raise RuntimeError("private provider error")
            return name

        async def evidence(name):
            launched.add(name)
            await evidence_release.wait()
            return name

        request = asyncio.create_task(run_brief(
            route_jobs={
                "kakao": lambda: route("kakao"),
                "naver": lambda: route("naver"),
                "tmap": lambda: route("tmap"),
            },
            plan_evidence=lambda _: {
                "camera-A": lambda: evidence("camera-A"),
                "camera-B": lambda: evidence("camera-B"),
                "incidents": lambda: evidence("incidents"),
            },
            render_initial=render,
            render_final=render,
            send=messages.send,
            finalize=messages.edit,
            clock=clock,
        ))
        await settle_until(lambda: len(launched) == 3)
        self.assertEqual(launched, {"kakao", "naver", "tmap"})
        route_release.set()
        await settle_until(lambda: len(launched) == 6 and messages.sent)
        self.assertIn("'naver': 'failed'", messages.sent[0][1])
        self.assertIn("'camera-B': 'pending'", messages.sent[0][1])
        self.assertNotIn("private provider error", messages.sent[0][1])
        self.assertEqual(messages.edited, [])
        evidence_release.set()
        self.assertEqual(await request, "request-message")
        self.assertEqual(len(messages.edited), 1)
        self.assertEqual(messages.edited[0][1], "request-message")
        self.assertIn("'incidents': 'ok'", messages.edited[0][2])

    async def test_route_and_evidence_cutoff_use_same_request_clock(self):
        clock = ManualClock()
        messages = Messages(clock)
        late_evidence = []
        final_outcomes = {}

        async def route(at):
            await clock.sleep_until(at)
            return "route"

        async def video():
            await clock.sleep_until(137)
            late_evidence.append("camera frame")
            return late_evidence[0]

        def final(routes, evidence):
            final_outcomes.update(evidence)
            return render(routes, evidence)

        request = asyncio.create_task(run_brief(
            route_jobs={"kakao": lambda: route(104), "tmap": lambda: route(107)},
            plan_evidence=lambda _: {"camera": video},
            render_initial=render,
            render_final=final,
            send=messages.send,
            finalize=messages.edit,
            clock=clock,
        ))
        await settle_until(lambda: clock.waiting_at(106))
        clock.advance_to(104)
        clock.advance_to(106)
        await settle_until(lambda: clock.waiting_at(136))
        self.assertEqual(messages.sent, [(106, "{'kakao': 'ok', 'tmap': 'timeout', 'camera': 'pending'}")])
        clock.advance_to(137)
        self.assertEqual(await request, "request-message")
        self.assertEqual(late_evidence, ["camera frame"])
        self.assertEqual(final_outcomes, {"camera": Outcome("timeout")})
        self.assertEqual(len(messages.edited), 1)

    async def test_first_message_timeout_prevents_final_edit(self):
        clock = ManualClock()
        messages = Messages(clock)
        stopped = asyncio.Event()

        async def slow_send(text):
            await clock.sleep_until(109)
            return await messages.send(text)

        async def video():
            try:
                await clock.sleep_until(130)
            finally:
                stopped.set()

        request = asyncio.create_task(run_brief(
            route_jobs={},
            plan_evidence=lambda _: {"camera": video},
            render_initial=render,
            render_final=render,
            send=slow_send,
            finalize=messages.edit,
            clock=clock,
        ))
        await settle_until(lambda: clock.waiting_at(108))
        clock.advance_to(108)
        self.assertIsNone(await request)
        await settle_until(stopped.is_set)
        self.assertEqual(messages.sent, [])
        self.assertEqual(messages.edited, [])

    async def test_final_edit_is_bounded_by_request_deadline(self):
        clock = ManualClock()
        messages = Messages(clock)

        async def evidence():
            await clock.sleep_until(136)
            return "frame"

        async def slow_edit(message_id, text):
            await clock.sleep_until(141)
            await messages.edit(message_id, text)

        request = asyncio.create_task(run_brief(
            route_jobs={},
            plan_evidence=lambda _: {"camera": evidence},
            render_initial=render,
            render_final=render,
            send=messages.send,
            finalize=slow_edit,
            clock=clock,
        ))
        await settle_until(lambda: messages.sent and clock.waiting_at(136))
        clock.advance_to(136)
        await settle_until(lambda: clock.waiting_at(140))
        clock.advance_to(140)
        self.assertEqual(await request, "request-message")
        self.assertEqual(messages.edited, [])

    async def test_cancelled_request_cannot_apply_late_evidence(self):
        clock = ManualClock()
        messages = Messages(clock)
        stopped = asyncio.Event()

        async def video():
            try:
                await clock.sleep_until(120)
            except asyncio.CancelledError:
                stopped.set()
                return "late frame"

        request = asyncio.create_task(run_brief(
            route_jobs={},
            plan_evidence=lambda _: {"camera": video},
            render_initial=render,
            render_final=render,
            send=messages.send,
            finalize=messages.edit,
            clock=clock,
        ))
        await settle_until(lambda: messages.sent and clock.waiting_at(136))
        request.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await request
        await settle_until(stopped.is_set)
        self.assertEqual(messages.edited, [])
