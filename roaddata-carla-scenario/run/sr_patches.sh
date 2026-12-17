# Three one-line fixes to ScenarioRunner v0.9.16 that these scenarios need (applied in place, idempotent; each prints the patched line).
SR=${SCENARIO_RUNNER_ROOT:-/opt/scenario_runner}
# 1. ScenarioRunner builds OpenDRIVE worlds with 1 m walls along road edges; road users just off the mapped lanes then "collide at spawn".
sed -i 's/wall_height = 1.0 /wall_height = 0.0 /' $SR/srunner/scenarioconfigs/openscenario_configuration.py
grep -n "wall_height = " $SR/srunner/scenarioconfigs/openscenario_configuration.py | sed 's/^/SR_PATCH /'
# 2. npc_vehicle_control (drives the Ego) reads _times past the end once its local planner has used up the plan.
F=$SR/srunner/scenariomanager/actorcontrols/npc_vehicle_control.py
sed -i 's/            target_time = self._times\[current_index\]/            target_time = self._times[min(max(current_index, 0), len(self._times) - 1)]   # patched: guard index past end of plan/' $F
# 3. ... and indexes an empty plan at the very end.
sed -i 's/            target_location = self._local_planner.get_plan()\[0\]\[0\].transform.location/            target_location = self._local_planner.get_plan()[0][0].transform.location if self._local_planner.get_plan() else self._actor.get_location()/' $F
grep -n "patched: guard\|get_plan() else" $F | cut -c1-120 | sed 's/^/SR_PATCH /'
