"""Stage S checks for the RoadData crossing env on Isaac Lab 3.0.0 (pass bar in ../README.md; checks unchanged from 2.3.2).
Prints CHECK PASS/FAIL lines and SMOKE PASS/FAIL.
 S2  64 envs x 2,000 steps of random commands, with resets: no NaN/inf in observations or rewards
 S3  the env's crowd replay equals people_plan (crossing_nav_data.npz) within 0.01 m at sampled times; env crowd clock advances 0.1 s/step
 S4  our scripted route follower (pure pursuit, no RL, crowd collisions ignored) walks route 335 to the end without falling
usage: SMOKE_PART=s23 isaaclab.sh -p smoke_test.py; SMOKE_PART=s4 isaaclab.sh -p smoke_test.py   (one env per process, as in 2.3.2)"""
import argparse, os, json, time
PART = os.environ.get("SMOKE_PART", "s23"); assert PART in ("s23", "s4"), PART
T0 = time.time()
from isaaclab.app import add_launcher_args, launch_simulation
ap = argparse.ArgumentParser(); add_launcher_args(ap); ARGS = ap.parse_args()
import gymnasium as gym, torch, numpy as np
import crossing_nav  # noqa: F401  (registers RoadData-Crossing-H1-v0)
from crossing_nav import terms as T
from crossing_nav.env_cfg import CrossingH1EnvCfg, PHYSICS
fails = []
def check(name, ok, info=""):
    print(f"CHECK {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)
    if not ok: fails.append(name)

if PART == "s23":
    cfg = CrossingH1EnvCfg(); cfg.scene.num_envs = 64
else:
    # S4: scripted follower on route 335 (crowd collisions off: this checks walking on the twin, not avoidance)
    cfg = CrossingH1EnvCfg(); cfg.scene.num_envs = 4; cfg.commands.route.routes = [335]; cfg.terminations.collision = None
    cfg.rewards.failure.params = {"term_keys": ["fall", "wall", "lost"]}   # the failure reward must not name the removed collision term

with launch_simulation(cfg, ARGS):
    env = gym.make("RoadData-Crossing-H1-v0", cfg=cfg).unwrapped
    robot = env.scene["robot"]
    print(f"[crossing] physics {PHYSICS} | sim {type(cfg.sim.physics).__name__} | joints ({len(robot.joint_names)}) {robot.joint_names}", flush=True)
    if PART == "s23":
        # ---- S2 + S3 ----
        print(f"S2 env ready {time.time() - T0:.0f} s", flush=True); obs, _ = env.reset(); D = T.data(env); n_reset = 0; bad = 0; rsum = 0.0
        print("OBS dim", tuple(obs["policy"].shape), flush=True)
        for i in range(2000):
            a = torch.randn(env.num_envs, 2, device=env.device)
            obs, rew, term, trunc, _ = env.step(a)
            if not (torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()): bad += 1
            n_reset += int((term | trunc).sum()); rsum += float(rew.mean())
            if i % 200 == 0: print(f"PROGRESS S2 step {i} elapsed {time.time() - T0:.0f} s resets {n_reset}", flush=True)
            if i == 50:
                rc = T.state(env); t_exp = rc.t_start + env.episode_length_buf.float() * env.step_dt
                check("S3 crowd clock", bool(torch.allclose(rc.t_now, t_exp)) and abs(env.step_dt - 0.1) < 1e-9, f"step_dt {env.step_dt:.3f} s")
        check("S2 finite obs/rewards over 2000 steps", bad == 0, f"bad steps {bad}, resets {n_reset}, mean reward {rsum / 2000:.3f}")
        check("S2 resets happened", n_reset > 0, f"{n_reset}")
        z = np.load(os.environ.get("CROSSING_DATA"), allow_pickle=False); worst = 0.0
        for j in np.linspace(5, D.T - 6, 12).astype(int):
            t = torch.full((1,), float(z["t"][j]), device=env.device); p, _, vis = D.people_at(t)
            m = z["vis"][:, j]; err = float(np.abs(p[0].cpu().numpy()[m] - z["pos"][m, j]).max()) if m.any() else 0.0; worst = max(worst, err)
        check("S3 crowd replay = people_plan", worst < 0.01, f"max error {worst:.4f} m")
    if PART == "s4":
        obs, _ = env.reset()
        done_at = [None] * env.num_envs; fell = [False] * env.num_envs; best = [0.0] * env.num_envs; why = [None] * env.num_envs; L = None
        for i in range(int(32 / env.step_dt)):
            rc = T.state(env); L = float(T.data(env).rL[rc.route[0]])
            wp = rc.command[:, 2:4]                                                     # waypoint 2 m ahead, robot frame
            wz = torch.clamp(1.5 * torch.atan2(wp[:, 1], wp[:, 0]), -0.95, 0.95); vx = torch.full_like(wz, 1.0) * torch.clamp(torch.cos(torch.atan2(wp[:, 1], wp[:, 0])), 0.3, 1.0)
            a = torch.stack([torch.atanh(torch.clamp(2 * vx / 1.6 - 1, -0.999, 0.999)), torch.atanh(torch.clamp(wz / 1.0, -0.999, 0.999))], 1)
            obs, rew, term, trunc, _ = env.step(a)
            if i % 40 == 0: print(f"PROGRESS S4 step {i} elapsed {time.time() - T0:.0f} s best_s {[round(b, 1) for b in best]}", flush=True)
            for k in range(env.num_envs):
                if done_at[k] is None:
                    best[k] = max(best[k], float(rc.s[k]))
                    if bool(term[k] | trunc[k]):
                        done_at[k] = round(i * env.step_dt, 1); fell[k] = bool(env.termination_manager.get_term("fall")[k])
                        why[k] = [n for n in env.termination_manager.active_terms if bool(env.termination_manager.get_term(n)[k])]
        print("S4", json.dumps(dict(route_m=L, best_s=[round(b, 2) for b in best], ended_s=done_at, fell=fell, ended_by=why)), flush=True)
        # "to the end" = the env's own finished term (s >= L - 0.6 after the step); best_s is read before each step, so it trails by one step
        check("S4 scripted follower walks route 335 to the end without falling", all(w is not None and "finished" in w for w in why) and not any(fell), f"best s {[round(b, 1) for b in best]} of {L:.1f} m")
    print("SMOKE", "PASS" if not fails else "FAIL " + ",".join(fails), flush=True)
    env.close()
