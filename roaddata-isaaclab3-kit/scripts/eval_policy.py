"""Stage P: exact-replay evaluation of a trained crossing policy on Isaac Lab 3.0.0 (pass bar in ../README.md; rules unchanged from 2.3.2).
Routes 335, 506, 10 and the held-out 105, one env each, deterministic policy, crowd replayed from the route's real start time.
Street Crossing Challenge rules: finish the route, stay on its feet, never within 0.5 m of anyone (people and the car).
The env's 0.25 m collision termination is switched off here so the closest approach is measured over the whole walk.
usage: isaaclab.sh -p eval_policy.py <exported TorchScript policy> [routes comma list]      (env CROSSING_PHYSICS=physx|newton)"""
import argparse, json, time
from isaaclab.app import add_launcher_args, launch_simulation
ap = argparse.ArgumentParser(); ap.add_argument("policy"); ap.add_argument("routes", nargs="?", default="335,506,10,105"); add_launcher_args(ap)
ARGS = ap.parse_args(); POL = ARGS.policy; ROUTES = [int(x) for x in ARGS.routes.split(",")]
import gymnasium as gym, torch
import crossing_nav  # noqa: F401
from crossing_nav import terms as T
from crossing_nav.env_cfg import CrossingH1EnvCfg, PHYSICS, LL_POLICY

T.RouteCommand._pick = lambda self, env_ids: env_ids % len(self.pool)      # route k -> env k (no random pick); otherwise unchanged

cfg = CrossingH1EnvCfg(); cfg.scene.num_envs = len(ROUTES); cfg.commands.route.routes = ROUTES
cfg.terminations.collision = None; cfg.rewards.failure.params = {"term_keys": ["fall", "wall", "lost"]}
with launch_simulation(cfg, ARGS):
    env = gym.make("RoadData-Crossing-H1-v0", cfg=cfg).unwrapped; obs, _ = env.reset()
    pol = torch.jit.load(POL, map_location=env.device).eval()
    D = T.data(env); n = env.num_envs; rc = T.state(env)
    got = [D.hid[int(r)] for r in rc.route]; assert got == ROUTES, (got, ROUTES)
    done = [None] * n; mind = [99.0] * n; why = [None] * n; t0 = time.time()
    with torch.inference_mode():
        for i in range(int(90 / env.step_dt)):
            a = pol(obs["policy"]); obs, rew, term, trunc, _ = env.step(a)
            rc = T.state(env)
            for k in range(n):
                if done[k] is not None: continue
                if bool(term[k] | trunc[k]):
                    done[k] = round(i * env.step_dt, 1); why[k] = [m for m in env.termination_manager.active_terms if bool(env.termination_manager.get_term(m)[k])]
                else: mind[k] = min(mind[k], float(rc.d_person[k]))
            if all(d is not None for d in done): break
    res = []
    for k, h in enumerate(ROUTES):
        w = why[k] or ["not ended"]; ok = ("finished" in w) and ("fall" not in w) and mind[k] >= 0.5
        res.append(dict(route=h, held_out=(h == D.held_out), passed=ok, ended_by=w, ended_s=done[k], min_dist_m=round(mind[k], 2)))
        print("ROUTE", json.dumps(res[-1]), flush=True)
    npass = sum(r["passed"] for r in res); held = [r for r in res if r["held_out"]]
    bar = npass >= 3 and all(r["passed"] for r in held)
    print("EVAL", json.dumps(dict(policy=POL, walker=LL_POLICY, physics=PHYSICS, passed=npass, of=len(res), held_out_passed=all(r["passed"] for r in held),
                                  bar_P_pass=bar, wall_s=round(time.time() - t0))), flush=True)
    env.close()
