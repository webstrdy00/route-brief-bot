import unittest
from dataclasses import replace

from route_candidates import ProviderResult, RouteMember, group_candidates
from route_decision import decide
from traffic_routes import Route, Segment, TrafficState


START = (127.0, 37.0)
END = (127.5, 37.5)
OPTIONS = {"kakao": ("RECOMMEND", "alternative"), "naver": ("traoptimal", "trafast"), "tmap": ("0", "2")}


def member(provider, branch, seconds, *, alt=False, received=100.0, state=TrafficState.UNKNOWN,
           start=START, end=END, option=None):
    path = (start, (127.0 + branch / 10, 37.2), end)
    segment = Segment(f"분기 {branch}", 3000, state, None, path)
    return RouteMember(provider, option or OPTIONS[provider][alt], "alternative" if alt else "recommended",
                       Route(seconds, 3000, None, (segment,)), received)


def groups(*members):
    return group_candidates(ProviderResult(m.provider, "ok", (m,), (), m.received_at) for m in members)


BLOCK = ((127.15, 37.15), (127.17, 37.16), (127.19, 37.16))


def link_member(branch, *, points=BLOCK, name="간선 Road", provider="kakao", received=100.0, flagged=False):
    original = member(provider, branch, 1200 + 60 * branch, alt=branch != 0, received=received)
    state = TrafficState.IMPASSABLE if flagged else TrafficState.FREE
    segments = (
        Segment("진입로", 1000, TrafficState.FREE, None, (START, (127.02 + branch / 100, 37.1), points[0])),
        Segment(name, 1000, state, None, points),
        Segment("출구", 1000, TrafficState.FREE, None, (points[-1], END)),
    )
    return replace(original, route=replace(original.route, segments=segments))


def bypass_member():
    original = member("kakao", 3, 2000, alt=True)
    segment = replace(original.route.segments[0], vertices=(START, (START[0], END[1]), END))
    return replace(original, route=replace(original.route, segments=(segment,)))


class DecisionTests(unittest.TestCase):
    def test_map_eta_can_prioritize_fourth_check_then_closure_vetoes_it_without_renumbering(self):
        candidates = groups(member("kakao", 0, 1800), member("naver", 1, 900), member("tmap", 2, 600),
                            member("kakao", 3, 1440, alt=True))
        initial = decide(candidates)
        self.assertIs(initial.selected, candidates[3])
        self.assertEqual(initial.visible, (candidates[0], candidates[1], candidates[3]))

        updated = decide(candidates, closed_ids=frozenset({"D"}))
        self.assertIs(updated.selected, candidates[0])
        self.assertEqual(tuple(c.id for c in updated.visible), ("A", "B", "C"))
        self.assertEqual(updated.blocked_ids, {"D"})

    def test_union_of_all_member_vetoes_and_official_vetoes_can_leave_only_fourth(self):
        candidates = groups(member("kakao", 0, 1200), member("naver", 1, 1100, state=TrafficState.IMPASSABLE),
                            member("tmap", 2, 1000), member("naver", 0, 600, alt=True, state=TrafficState.IMPASSABLE),
                            member("kakao", 3, 1300, alt=True))
        decision = decide(candidates, closed_ids=frozenset({"C", "old-id"}))
        self.assertFalse(candidates[0].members[0].route.impassable)
        self.assertEqual(decision.map_blocked_ids, {"A", "B"})
        self.assertEqual(decision.blocked_ids, {"A", "B", "C"})
        self.assertEqual(decision.selected.id, "D")
        self.assertIn(decision.selected, decision.visible)

    def test_blocked_default_prefers_distinct_complete_geometry_to_an_unmapped_option(self):
        base = member("kakao", 0, 1200, state=TrafficState.IMPASSABLE)
        unmapped = member("naver", 1, 600)
        unmapped = replace(unmapped, route=replace(unmapped.route, segments=()))
        third = member("tmap", 2, 1600)
        for options, expected in (((base, unmapped, third), "C"), ((base, unmapped), "B")):
            with self.subTest(expected=expected):
                decision = decide(groups(*options))
                self.assertEqual(decision.selected.id, expected)

    def test_no_routes_or_all_vetoed_have_no_check_priority(self):
        empty = decide(())
        self.assertIsNone(empty.selected)
        self.assertEqual(empty.visible, ())

        candidates = groups(member("kakao", 0, 1200, state=TrafficState.IMPASSABLE),
                            member("kakao", 1, 600, alt=True))
        blocked = decide(candidates, closed_ids=frozenset({"B"}))
        self.assertIsNone(blocked.selected)
        self.assertEqual(blocked.blocked_ids, {"A", "B"})
        self.assertEqual(blocked.visible, candidates)

    def test_one_report_also_vetoes_shared_links_leaving_fourth_wholly_outside_mapped_segment(self):
        a = link_member(0, flagged=True)
        b = link_member(1, name="간선ROAD", received=70.0)
        c = link_member(2, name=" 간 선 road ", received=130.0)
        candidates = groups(a, b, c, bypass_member())
        decision = decide(candidates, closed_ids=frozenset({"B"}))
        self.assertEqual(decision.map_blocked_ids, {"A", "B", "C"})
        self.assertEqual(decision.blocked_ids, {"A", "B", "C"})
        self.assertFalse(b.route.impassable)
        self.assertFalse(c.route.impassable)
        self.assertEqual(decision.selected.id, "D")
        self.assertIn(decision.selected, decision.visible)
        official = decide(candidates, closed_ids=frozenset({"A", "D"}))
        self.assertEqual(official.map_blocked_ids, {"A", "B", "C"})
        self.assertEqual(official.blocked_ids, {"A", "B", "C", "D"})
        self.assertIsNone(official.selected)

    def test_nonmatches_do_not_transfer_the_flag(self):
        a = link_member(0, flagged=True)
        for overrides in (
            {"points": BLOCK[::-1]}, {"points": (BLOCK[0], BLOCK[-1])}, {"points": BLOCK[1:]},
            {"points": (BLOCK[0], (127.170001, 37.16), BLOCK[-1])}, {"name": "고가도로"},
            {"name": ""}, {"provider": "tmap"}, {"received": 69.999}, {"received": 130.001},
            {"received": float("nan")},
        ):
            with self.subTest(overrides=overrides):
                decision = decide(groups(a, link_member(1, **overrides)))
                self.assertEqual(decision.map_blocked_ids, {"A"})
                self.assertEqual(decision.selected.id, "B")

    def test_proven_map_detour_outranks_distinct_but_unverified_eligible_geometry(self):
        a = link_member(0, flagged=True)
        b = link_member(1, name="다른 도로명")
        c = link_member(2)
        d = bypass_member()
        candidates = groups(a, b, c, d)
        decision = decide(candidates)
        self.assertEqual(decision.map_blocked_ids, {"A", "C"})
        self.assertEqual(decision.selected.id, "D")
        self.assertIn(decision.selected, decision.visible)
        # Disjoint fresh geometry raises the bypass's priority only against
        # mapped blocks. Stale geometry or a separate official closure cannot.
        for received, expected in ((70.0, "D"), (130.0, "D"), (69.999, "B"), (130.001, "B")):
            with self.subTest(received=received):
                updated = decide(groups(a, b, c, replace(d, received_at=received)))
                self.assertEqual(updated.selected.id, expected)
        official = decide(candidates, closed_ids=frozenset({"A"}))
        self.assertEqual(official.selected.id, "B")
        other_map = decide(groups(a, b, c, replace(d, provider="tmap", option="2")))
        self.assertEqual(other_map.selected.id, "B")

    def test_detour_past_one_mapped_block_gets_no_priority_when_another_block_is_unmapped(self):
        base = link_member(0, flagged=True)
        entry, block, exit_road = base.route.segments
        unknown_block = replace(exit_road, name="", state=TrafficState.IMPASSABLE)
        base = replace(base, route=replace(base.route, segments=(entry, block, unknown_block)))
        candidates = groups(base, link_member(1, name="다른 도로명"), bypass_member())
        decision = decide(candidates)
        self.assertEqual(decision.map_blocked_ids, {"A"})
        self.assertEqual(decision.selected.id, "B")

    def test_unlocatable_or_undated_explicit_block_still_vetoes_its_own_group_only(self):
        for overrides in ({"points": (BLOCK[0],)}, {"points": (BLOCK[0], BLOCK[0])},
                          {"points": (BLOCK[0], BLOCK[1], BLOCK[0])},
                          {"name": " \t "}, {"received": float("nan")}):
            with self.subTest(overrides=overrides):
                a = link_member(0, flagged=True, **overrides)
                b = link_member(1, **{**overrides, "received": 100.0})
                decision = decide(groups(a, b))
                self.assertEqual(decision.map_blocked_ids, {"A"})
                self.assertEqual(decision.selected.id, "B")

    def test_transferred_veto_does_not_extend_original_receipt_window(self):
        candidates = groups(link_member(0, flagged=True), link_member(1, received=129),
                            link_member(2, received=155), link_member(3, received=200, flagged=True),
                            link_member(4, received=220))
        decision = decide(candidates)
        self.assertEqual(decision.map_blocked_ids, {"A", "B", "D", "E"})
        self.assertEqual(decision.selected.id, "C")

    def test_time_thresholds_use_raw_seconds_and_receipt_difference_in_both_directions(self):
        for baseline, alternative, time_delta, expected in (
            (3000, 2700, -30.0, "B"), (3000, 2700, 30.0, "B"),
            (3001, 2701, 0.0, "A"), (2000, 1701, 0.0, "A"),
            (3000, 2600, -30.01, "A"), (3000, 2600, 30.01, "A"), (3000, 2600, float("nan"), "A"),
        ):
            with self.subTest(baseline=baseline, alternative=alternative, time_delta=time_delta):
                a = member("tmap", 0, baseline)
                b = member("tmap", 1, alternative, alt=True, received=100.0 + time_delta)
                decision = decide(groups(a, b))
                self.assertEqual(decision.selected.id, expected)

    def test_different_inputs_unknown_geometry_same_road_or_different_policy_are_not_savings(self):
        base = member("naver", 0, 2400)
        other = member("naver", 1, 600, alt=True)
        for bad in (
            member("naver", 1, 600, alt=True, start=(127.1, 37.0)),
            member("naver", 1, 600, alt=True, end=(127.49, 37.5)),
            member("naver", 0, 600, alt=True, start=END, end=START),
            replace(other, route=replace(other.route, segments=())),
            replace(other, route=replace(other.route, segments=base.route.segments)),
            replace(other, option="traavoidtoll"),
        ):
            with self.subTest(other=bad):
                decision = decide(groups(base, bad), congested_ids=frozenset({"A"}))
                self.assertEqual(decision.selected.id, "A")

    def test_unrelated_recommendations_and_partial_options_are_not_a_faster_pair(self):
        # Actual Kakao pair saves only 1 min. The TMAP alternative in C is not a
        # comparison with A. Naver's recommendation elsewhere is not A either.
        candidates = groups(member("kakao", 0, 1800), member("naver", 2, 2000), member("tmap", 1, 300, alt=True),
                            member("kakao", 1, 1740, alt=True), member("naver", 1, 600, alt=True))
        decision = decide(candidates)
        self.assertEqual(decision.selected.id, "A")

    def test_comparable_pair_not_shortest_time_in_each_group_determines_priority(self):
        candidates = groups(member("kakao", 0, 3000), member("naver", 0, 1800),
                            member("kakao", 2, 2520, alt=True),
                            member("kakao", 1, 2640, alt=True), member("tmap", 1, 60, alt=True))
        decision = decide(candidates)
        # Kakao's 480-second saving in B outranks its 360-second saving in C.
        # Taking each group's shortest ETA would compare 1800 to 60 and pick C.
        self.assertEqual(candidates[2].members[-1].route.duration_s, 60)
        self.assertEqual(decision.selected.id, "B")

    def test_only_alternatives_keep_their_role_even_when_another_provider_is_missing(self):
        candidates = groups(member("naver", 1, 1000, alt=True), member("tmap", 2, 600, alt=True))
        decision = decide(candidates)
        self.assertIs(decision.selected, candidates[0])
        self.assertEqual(decision.selected.members[0].provider, "naver")
        self.assertEqual(decision.selected.members[0].role, "alternative")

    def test_equal_savings_preserve_the_providers_order_and_local_congestion_is_not_a_veto(self):
        a = member("kakao", 0, 2400)
        b, c = (member("kakao", branch, 1800, alt=True) for branch in (1, 2))
        candidates = groups(a, b, c)
        self.assertIs(decide(candidates).selected, candidates[1])
        second_choice = decide(candidates, congested_ids=frozenset({"B"}))
        self.assertIs(second_choice.selected, candidates[2])
        self.assertEqual(second_choice.blocked_ids, frozenset())
        fallback = decide(candidates, closed_ids=frozenset({"A", "C"}), congested_ids=frozenset({"B"}))
        self.assertIs(fallback.selected, candidates[1])
        self.assertEqual(fallback.blocked_ids, {"A", "C"})


if __name__ == "__main__":
    unittest.main()
