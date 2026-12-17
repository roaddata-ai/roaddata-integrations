"""Check the CARLA scenario package without a GPU. usage: python check_scenario.py   (needs: pip install xmlschema==4.3.2)
1 map.xodr is well-formed OpenDRIVE 1.5 with roads, lanes and junctions
2 scenario.xosc (OpenSCENARIO 1.2, the original) references the map; 13 entities; every road user has a timed trajectory;
  vertex times never go backwards; the storyboard stops at 14.5 s
3 scenario/sr.xosc is exactly what tools/sr_convert.py makes from scenario.xosc (SR_RELATIVE=1)
4 sr.xosc validates against ScenarioRunner v0.9.16's own OpenSCENARIO 1.0 schema (schema/)
5 sr.xosc (Ego replay mode, the default) carries the Act stop trigger and the hold ManeuverGroup (the run lasts until the stop
  trigger), assigns the RoadData replay controller to all 13 entities - the Ego on our car's recorded path and the 12 recorded road
  users - with each one's body-centre offset (ref_offset_x = its BoundingBox Center x) and the absolute time domain; the controller parses
5b closed-loop mode (EGO_MODE=sr): the same conversion with the Ego left on ScenarioRunner's controller also validates against the
  schema, and the 12 road users are still replayed
Prints CHECK PASS/FAIL per item and ALL CHECKS PASS at the end."""
import os, sys, ast, math, subprocess, xml.etree.ElementTree as ET
H = os.path.dirname(os.path.abspath(__file__)); SC = f"{H}/scenario"; fails = []
def check(name, ok, info=""):
    print(f"CHECK {'PASS' if ok else 'FAIL'} {name} {info}".rstrip()); (None if ok else fails.append(name))

x = ET.parse(f"{SC}/map.xodr").getroot(); hd = x.find("header"); roads = x.findall("road"); lanes = sum(len(r.findall(".//lane")) for r in roads)
check("1 map.xodr is OpenDRIVE 1.5 with roads, lanes, junctions", x.tag == "OpenDRIVE" and hd.get("revMajor") == "1" and hd.get("revMinor") == "5" and len(roads) > 10 and lanes > 0 and len(x.findall("junction")) > 0,
      f"({len(roads)} roads, {lanes} lanes, {len(x.findall('junction'))} junctions)")

o = ET.parse(f"{SC}/scenario.xosc").getroot(); fh = o.find("FileHeader"); ents = [s.get("name") for s in o.find("Entities").iter("ScenarioObject")]
traj = {}
for mg in o.iter("ManeuverGroup"):
    e = mg.find(".//EntityRef").get("entityRef"); traj[e] = [(float(v.get("time")), float(v.find(".//WorldPosition").get("x")), float(v.find(".//WorldPosition").get("y"))) for v in mg.iter("Vertex")]
mono = all(all(b[0] >= a[0] for a, b in zip(T, T[1:])) for T in traj.values()); finite = all(math.isfinite(c) for T in traj.values() for p in T for c in p)
stop = o.find("Storyboard/StopTrigger//SimulationTimeCondition")
check("2 scenario.xosc: OpenSCENARIO 1.2, map linked, 13 entities, timed trajectories, stop at 14.5 s",
      fh.get("revMajor") == "1" and fh.get("revMinor") == "2" and o.find("RoadNetwork/LogicFile").get("filepath") == "map.xodr" and len(ents) == 13
      and set(ents) == set(traj) and all(len(T) >= 2 for T in traj.values()) and mono and finite and stop is not None and float(stop.get("value")) == 14.5,
      f"({len(ents)} entities, {sum(len(T) for T in traj.values())} trajectory vertices)")

tmp = f"{H}/.sr_check.xosc"
subprocess.run([sys.executable, f"{H}/tools/sr_convert.py", f"{SC}/scenario.xosc", tmp], env=dict(os.environ, SR_RELATIVE="1"), check=True, capture_output=True)
same = open(tmp, "rb").read() == open(f"{SC}/sr.xosc", "rb").read(); os.remove(tmp)
check("3 scenario/sr.xosc = tools/sr_convert.py output", same)

import xmlschema
errs = list(xmlschema.XMLSchema(f"{H}/schema/OpenSCENARIO_scenario_runner_v0.9.16.xsd").iter_errors(f"{SC}/sr.xosc"))
check("4 sr.xosc validates against ScenarioRunner v0.9.16's OpenSCENARIO 1.0 schema", not errs, f"({len(errs)} errors)" + (f": {str(errs[0])[:200]}" if errs else ""))

s = ET.parse(f"{SC}/sr.xosc").getroot()
act_stop = all(a.find("StopTrigger//SimulationTimeCondition") is not None for a in s.iter("Act"))
ctl = {p.get("entityRef") for p in s.iter("Private") for pr in p.iter("Property") if pr.get("name") == "module" and pr.get("value") == "roaddata_replay_control.py"}
hold = all(any(mg.get("name") == "mg_hold_until_stop_trigger" for mg in a.iter("ManeuverGroup")) for a in s.iter("Act"))
cx = {so.get("name"): float(so.find(".//BoundingBox/Center").get("x")) for so in o.find("Entities").iter("ScenarioObject")}
props = {p.get("entityRef"): {pr.get("name"): pr.get("value") for pr in p.iter("Property")} for p in s.iter("Private") if p.find(".//ControllerAction") is not None}
offs = all(abs(float(props.get(e, {}).get("ref_offset_x", "nan")) - cx[e]) < 1e-3 and props[e].get("time_domain") == "absolute" for e in ctl) if ctl else False
try: ast.parse(open(f"{SC}/roaddata_replay_control.py").read()); parses = True
except SyntaxError: parses = False
check("5 sr.xosc (Ego replay mode): Act stop trigger + hold ManeuverGroup, replay controller on the Ego and the 12 recorded road users with body-centre offsets, controller parses",
      act_stop and hold and ctl == set(ents) and offs and parses, f"({len(ctl)} entities on the replay controller)")

# 5b closed-loop mode (EGO_MODE=sr): same conversion with the Ego left on ScenarioRunner's controller, also schema-valid
subprocess.run([sys.executable, f"{H}/tools/sr_convert.py", f"{SC}/scenario.xosc", tmp], env=dict(os.environ, SR_RELATIVE="1", EGO_MODE="sr"), check=True, capture_output=True)
cl = ET.parse(tmp).getroot(); cl_errs = list(xmlschema.XMLSchema(f"{H}/schema/OpenSCENARIO_scenario_runner_v0.9.16.xsd").iter_errors(tmp)); os.remove(tmp)
cl_ctl = {p.get("entityRef") for p in cl.iter("Private") for pr in p.iter("Property") if pr.get("name") == "module" and pr.get("value") == "roaddata_replay_control.py"}
check("5b closed-loop mode (EGO_MODE=sr): validates against the schema, Ego left on ScenarioRunner's controller, road users still replayed",
      not cl_errs and cl_ctl == set(ents) - {"Ego"}, f"({len(cl_errs)} errors, {len(cl_ctl)} entities on the replay controller)")
print("ALL CHECKS PASS" if not fails else "CHECKS FAILED: " + ", ".join(fails))
sys.exit(1 if fails else 0)
