"""Make a ScenarioRunner v0.9.16-loadable copy of a RoadData scenario (OpenSCENARIO 1.2 -> the 1.0 spelling ScenarioRunner accepts).
Geometry and trajectories are untouched. usage: python3 tools/sr_convert.py <scenario.xosc> <out.xosc>
  - Ego is marked as ScenarioRunner's ego_vehicle; every entity gets a CARLA 0.9.16 blueprint (see carla_assets/assets.yaml)
  - the map path (RoadNetwork/LogicFile) is made absolute, because ScenarioRunner needs that; SR_RELATIVE=1 keeps it as written
    (that is the shipped scenario_sr.xosc; run/run_scenario.sh makes the absolute copy)
  - every recorded road user (all entities except Ego) is assigned the RoadData replay controller (roaddata_replay_control.py,
    next to the .xosc); set SR_REPLAY_CTL=0 to leave them on ScenarioRunner's default controllers
  - the Ego (car under test): EGO_MODE=replay (default) gives it the same replay controller on our car's recorded path, so the run
    reproduces what happened; EGO_MODE=sr leaves it on ScenarioRunner's own vehicle controller (closed-loop test mode: put your agent here)"""
import sys, os, copy, math, xml.etree.ElementTree as ET
BP = dict(car="vehicle.lincoln.mkz_2020", truck="vehicle.carlamotors.carlacola", bus="vehicle.mitsubishi.fusorosa",
          bicycle="vehicle.diamondback.century", motorbike="vehicle.yamaha.yzf")
WALKER = "walker.pedestrian.0002"
src, out = sys.argv[1], sys.argv[2]; tree = ET.parse(src); r = tree.getroot()
EGO_MODE = os.environ.get("EGO_MODE", "replay").lower()
assert EGO_MODE in ("replay", "sr"), "EGO_MODE must be replay or sr"
lf = r.find("RoadNetwork/LogicFile")
if os.environ.get("SR_RELATIVE") != "1":
    lf.set("filepath", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(src)), lf.get("filepath"))))
for so in r.iter("ScenarioObject"):
    v = so.find("Vehicle")
    if v is not None:
        v.set("name", BP.get(v.get("vehicleCategory"), BP["car"]))
        if so.get("name") == "Ego": ET.SubElement(v.find("Properties"), "Property", name="type", value="ego_vehicle")
    p = so.find("Pedestrian")
    if p is not None: p.set("model", WALKER)
# OpenSCENARIO 1.0 spells the 1.2 event priority "override" as "overwrite" (same meaning)
for ev in r.iter("Event"):
    if ev.get("priority") == "override": ev.set("priority", "overwrite")
# 1.0 has <Trajectory> directly under FollowTrajectoryAction; 1.2 wraps it in <TrajectoryRef> -> unwrap (same trajectory)
for fta in r.iter("FollowTrajectoryAction"):
    tr = fta.find("TrajectoryRef")
    if tr is not None:
        idx = list(fta).index(tr); fta.remove(tr)
        for k_, ch in enumerate(list(tr)): fta.insert(idx + k_, ch)
# ScenarioRunner accepts only revMinor 0; the converted file validates against its 1.0 schema (check_scenario.py), so declare 1.0
fh = r.find("FileHeader"); fh.set("revMajor", "1"); fh.set("revMinor", "0")
# CARLA refuses to spawn into an overlap, and road users side by side overlap at their Init position ("Not all actors were spawned").
# Lift overlapping ones 2.5 m per level in Init only; the replay controller puts every road user on the road surface from the first step.
init = {}
for pr in r.iter("Private"):
    w = pr.find(".//TeleportAction/Position/WorldPosition")
    if w is not None: init[pr.get("entityRef")] = w
size = {}
for so in r.iter("ScenarioObject"):
    d = so.find(".//BoundingBox/Dimensions")
    size[so.get("name")] = 0.5 * max(float(d.get("length")), float(d.get("width"))) if d is not None else 1.0
level = {}
for n in sorted(init, key=lambda k: (k != "Ego", k)):
    x, y = float(init[n].get("x")), float(init[n].get("y")); k = 0
    while any(level[m] == k and math.hypot(x - float(init[m].get("x")), y - float(init[m].get("y"))) < size[n] + size[m] + 0.3 for m in level): k += 1
    level[n] = k
    if k: init[n].set("z", f"{2.5 * k:.1f}")
print("SR_LIFTED", {n: k for n, k in level.items() if k})
# ScenarioRunner 0.9.16 reads Storyboard-level StopTrigger conditions only as pass/fail criteria (names starting criteria_) and gives
# OpenSCENARIO runs a 100000 s timeout, so the scenario would never end. It does honour an Act StopTrigger -> copy it onto each Act.
sb_stop = r.find("Storyboard").find("StopTrigger")
if sb_stop is not None:
    for act in r.iter("Act"):
        if act.find("StopTrigger") is None:
            act.append(copy.deepcopy(sb_stop))
            print("SR_ACT_STOP", act.get("name"), "<-", [c.find(".//SimulationTimeCondition").get("value") for c in sb_stop.iter("Condition") if c.find(".//SimulationTimeCondition") is not None])
# ScenarioRunner also ends an Act as soon as every ManeuverGroup has finished, which happens before the stop trigger when the Ego
# reaches the end of its path early. A hold ManeuverGroup whose only event never starts (simulation time > 1,000,000 s; its action is
# never run) keeps the Act running until the stop trigger, so every run lasts the recorded duration.
if sb_stop is not None:
    for act in r.iter("Act"):
        mg = ET.Element("ManeuverGroup", name="mg_hold_until_stop_trigger", maximumExecutionCount="1")
        ET.SubElement(ET.SubElement(mg, "Actors", selectTriggeringEntities="false"), "EntityRef", entityRef="Ego")
        ev = ET.SubElement(ET.SubElement(mg, "Maneuver", name="m_hold_until_stop_trigger"), "Event", name="e_hold_until_stop_trigger", priority="parallel")
        sa = ET.SubElement(ET.SubElement(ET.SubElement(ET.SubElement(ev, "Action", name="a_never_run"), "PrivateAction"), "LongitudinalAction"), "SpeedAction")
        ET.SubElement(sa, "SpeedActionDynamics", dynamicsShape="step", value="0", dynamicsDimension="time")
        ET.SubElement(ET.SubElement(sa, "SpeedActionTarget"), "AbsoluteTargetSpeed", value="0")
        c = ET.SubElement(ET.SubElement(ET.SubElement(ev, "StartTrigger"), "ConditionGroup"), "Condition", name="never_before_stop_trigger", delay="0", conditionEdge="none")
        ET.SubElement(ET.SubElement(c, "ByValueCondition"), "SimulationTimeCondition", value="1000000", rule="greaterThan")
        act.insert([ch.tag for ch in act].index("StartTrigger"), mg); print("SR_HOLD", act.get("name"))
# Recorded road users: ScenarioRunner's default controllers do not replay a timed trajectory (PedestrianControl ignores the vertex
# times; NpcVehicleControl steers with physics and drifts). Assign the RoadData replay controller to every entity except the Ego.
# Its properties: ref_offset_x = the entity's BoundingBox Center x (OpenSCENARIO places a vehicle by its reference point, the rear
# axle, with the body centre that far ahead; CARLA places a vehicle by its body centre), time_domain = the trajectory's Timing domain.
if os.environ.get("SR_REPLAY_CTL", "1") == "1":
    cx = {so.get("name"): float(so.find(".//BoundingBox/Center").get("x")) for so in r.find("Entities").iter("ScenarioObject")}
    dom = {}
    for mg in r.iter("ManeuverGroup"):
        tm = mg.find(".//FollowTrajectoryAction/TimeReference/Timing"); ent = mg.find(".//EntityRef").get("entityRef")
        if tm is not None: dom[ent] = tm.get("domainAbsoluteRelative")      # the trajectory's own timing (not the hold ManeuverGroup's)
        else: dom.setdefault(ent, "relative")
    init_actions = r.find("Storyboard").find("Init").find("Actions"); n_ctl = 0
    for so in r.find("Entities").iter("ScenarioObject"):
        name = so.get("name")
        if name == "Ego" and EGO_MODE != "replay": continue
        priv = next((p for p in init_actions.iter("Private") if p.get("entityRef") == name), None)
        if priv is None: priv = ET.SubElement(init_actions, "Private", entityRef=name)
        pa = ET.SubElement(priv, "PrivateAction"); ca = ET.SubElement(pa, "ControllerAction")
        ctl = ET.SubElement(ET.SubElement(ca, "AssignControllerAction"), "Controller", name="RoadDataReplay")
        props = ET.SubElement(ctl, "Properties")
        ET.SubElement(props, "Property", name="module", value="roaddata_replay_control.py")
        ET.SubElement(props, "Property", name="ref_offset_x", value=f"{cx.get(name, 0.0):.3f}")
        ET.SubElement(props, "Property", name="time_domain", value=dom.get(name, "relative"))
        ov = ET.SubElement(ca, "OverrideControllerValueAction")
        for tag in ("Throttle", "Brake", "Clutch", "ParkingBrake", "SteeringWheel"): ET.SubElement(ov, tag, value="0", active="false")
        ET.SubElement(ov, "Gear", number="0", active="false"); n_ctl += 1
    print("SR_REPLAY_CTL", n_ctl, "entities", "(Ego replayed)" if EGO_MODE == "replay" else "(Ego on ScenarioRunner's controller)")
tree.write(out, xml_declaration=True, encoding="UTF-8"); print("SR_XOSC", out)
