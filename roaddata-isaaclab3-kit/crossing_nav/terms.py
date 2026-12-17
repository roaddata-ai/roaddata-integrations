"""MDP terms for the RoadData crossing environment, ported to NVIDIA Isaac Lab 3.0.0 (from the live 2.3.2 P1 code).
Everything about people and walls is analytic (from crossing_nav_data.npz), so thousands of envs share one twin terrain.
Per-env state lives on the RouteCommand term (route, start time, progress); all terms read it through `state(env)`, which is
recomputed once per env step from the robot pose and episode time.

Port notes (2.3.2 -> 3.0.0), behaviour unchanged:
- asset data are ProxyArray: read `.torch` explicitly (root_pos_w, heading_w);
- root writes are `write_root_pose_to_sim_index(root_pose=..., env_ids=...)` / `write_root_velocity_to_sim_index`;
- quaternions are (x, y, z, w) in 3.0: the spawn yaw goes through Isaac Lab's own quat_from_euler_xyz into Isaac Lab's own
  writer, so the order is consistent end to end; no quaternion is built or read by hand here;
- env reset passes a slice (all envs) or an int32 index tensor; both are normalised to a long index tensor;
- the frozen-walker action term subclasses PreTrainedPolicyAction, whose module loads simulation modules, so it lives in
  nav_action.py and is named by string (resolved after the simulator starts), as Isaac Lab 3.0's own configs do."""
from __future__ import annotations
import math, os
import numpy as np
import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab_tasks.contrib.navigation.mdp.pre_trained_policy_action_cfg import PreTrainedPolicyActionCfg

STEP = 0.25                                   # route resampling (m), see prep_nav_data.py
K_PEOPLE, N_WP, WP_STEP = 8, 8, 1.0           # nearest people observed; route waypoints ahead and their spacing (m)
RAYS, RAY_R = 16, np.arange(0.25, 3.01, 0.25)
CAR_R = 1.6                                   # the replayed car as a disc for clearance (m)
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # package root (data/, twin/, policy/); env vars override


class CrowdData:
    """crossing_nav_data.npz on the env device."""
    def __init__(self, path: str, device):
        z = np.load(path, allow_pickle=False); d = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
        self.t = np.asarray(z["t"], float); self.t0 = float(self.t[0]); self.dt = float(np.median(np.diff(self.t))); self.T = len(self.t)
        self.pos = d(z["pos"]); self.vis = d(z["vis"], torch.bool); self.ids = d(z["ids"].astype(np.int64), torch.long)
        v = np.gradient(np.asarray(z["pos"], float), self.dt, axis=1); self.vel = d(np.clip(v, -4, 4))
        self.car = d(z["car_xy"][0]); self.car_vis = d(z["car_vis"][0], torch.bool)
        self.sd = d(z["sd"]); self.sd_o = d(z["sd_origin"]); self.sd_res = float(z["sd_res"])
        sp = lambda k: np.split(z[k + "_flat"], np.cumsum(z[k + "_n"])[:-1])          # routes stored flat (no object arrays)
        P = sp("route_P"); TM = sp("route_timing"); R = len(P); Nm = max(len(p) for p in P); Mm = max(len(m) for m in TM)
        self.rP = torch.zeros(R, Nm, 2, device=device); self.rN = torch.zeros(R, dtype=torch.long, device=device)
        self.rT = torch.zeros(R, Mm, 2, device=device); self.rM = torch.zeros(R, dtype=torch.long, device=device)
        for i, (p, m) in enumerate(zip(P, TM)):
            p = np.asarray(p, np.float32); m = np.asarray(m, np.float32)
            self.rP[i, :len(p)] = d(p); self.rP[i, len(p):] = d(p[-1]); self.rN[i] = len(p)
            self.rT[i, :len(m)] = d(m); self.rT[i, len(m):] = d(m[-1]); self.rM[i] = len(m)
        self.rL = d(z["route_len"]); self.hid = [int(h) for h in z["route_hid"]]; self.held_out = int(z["held_out"])
        # start time = when the real person is at s = 0 (first timing row with s >= 0); end = last timing row
        self.r_t0 = torch.zeros(R, device=device); self.r_t1 = torch.zeros(R, device=device)
        for i, m in enumerate(TM):
            m = np.asarray(m, float); k = int(np.argmax(m[:, 1] >= 0)) if (m[:, 1] >= 0).any() else 0
            self.r_t0[i] = float(m[k, 0]); self.r_t1[i] = float(m[-1, 0])

    def frame(self, t):                          # t (N,) seconds -> nearest frame index (N,) on the crowd grid
        return torch.clamp(torch.round((t - self.t0) / self.dt).long(), 0, self.T - 1)

    def people_at(self, t):                      # -> pos (N,P,2), vel (N,P,2), vis (N,P), linear interpolation in time
        f = torch.clamp((t - self.t0) / self.dt, 0, self.T - 1.0001); i0 = f.floor().long(); w = (f - i0).unsqueeze(-1).unsqueeze(-1)
        p = self.pos[:, i0].transpose(0, 1) * (1 - w) + self.pos[:, i0 + 1].transpose(0, 1) * w
        v = self.vel[:, i0].transpose(0, 1); vis = self.vis[:, i0].transpose(0, 1) & self.vis[:, i0 + 1].transpose(0, 1)
        return p, v, vis

    def sd_at(self, xy):                         # signed wall distance (m) at points (..., 2)
        ij = torch.round((xy - self.sd_o) / self.sd_res).long(); H, W = self.sd.shape
        i = ij[..., 1].clamp(0, H - 1); j = ij[..., 0].clamp(0, W - 1); return self.sd[i, j]


_DATA: dict = {}
def data(env) -> CrowdData:
    k = str(env.device)
    if k not in _DATA: _DATA[k] = CrowdData(os.environ.get("CROSSING_DATA", os.path.join(_PKG, "data", "crossing_nav_data.npz")), env.device)
    return _DATA[k]


def env_index(env_ids, n: int, device) -> torch.Tensor:
    """Isaac Lab 3.0 passes a slice (e.g. slice(None) on reset) or an int32 tensor; return a long index tensor."""
    if env_ids is None: return torch.arange(n, device=device)
    if isinstance(env_ids, slice): return torch.arange(n, device=device)[env_ids]
    return torch.as_tensor(env_ids, device=device).long()


class RouteCommand(CommandTerm):
    """Picks a route per env at reset, places the robot at the route start at the real pedestrian's start time, and tracks
    progress s (m along the route), lateral offset and the env's crowd time. `command` = the next N_WP waypoints in the robot frame."""
    cfg: "RouteCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env); D = data(env); n, dev = self.num_envs, self.device
        self.robot = env.scene[cfg.asset_name]
        train = [i for i, h in enumerate(D.hid) if h != D.held_out and h not in cfg.exclude] if cfg.routes is None else [D.hid.index(h) for h in cfg.routes]
        self.pool = torch.tensor(train, device=dev, dtype=torch.long); self.route = torch.zeros(n, dtype=torch.long, device=dev)
        self.k = torch.zeros(n, dtype=torch.long, device=dev); self.s = torch.zeros(n, device=dev); self.lat = torch.zeros(n, device=dev)
        self.s_rew = torch.zeros(n, device=dev); self.t_start = torch.zeros(n, device=dev); self._stamp = -1
        self._cmd = torch.zeros(n, 2 * N_WP + 1, device=dev); self.finished_once = torch.zeros(n, dtype=torch.bool, device=dev)
        print(f"[crossing] routes for this env: {[D.hid[i] for i in train]} (held-out {D.held_out})", flush=True)

    @property
    def command(self): return self._cmd

    def _update_metrics(self): self.metrics["progress_m"] = self.s; self.metrics["off_route_m"] = self.lat

    def _pick(self, env_ids):                    # random route from the pool (eval_policy.py pins route k -> env k instead)
        return torch.randint(0, len(self.pool), (len(env_ids),), device=self.device)

    def _resample_command(self, env_ids):
        env_ids = env_index(env_ids, self.num_envs, self.device)
        if len(env_ids) == 0: return
        D = data(self._env); r = self.pool[self._pick(env_ids)]
        self.route[env_ids] = r; self.k[env_ids] = 0; self.s[env_ids] = 0; self.s_rew[env_ids] = 0; self.lat[env_ids] = 0
        self.finished_once[env_ids] = False; self.t_start[env_ids] = D.r_t0[r]
        p0 = D.rP[r, 0]; p1 = D.rP[r, 4]; yaw = torch.atan2(p1[:, 1] - p0[:, 1], p1[:, 0] - p0[:, 0])
        pose = torch.zeros(len(env_ids), 7, device=self.device); pose[:, :2] = p0 + self._env.scene.env_origins[env_ids, :2]
        pose[:, 2] = self.cfg.spawn_z; z0 = torch.zeros_like(yaw); pose[:, 3:7] = quat_from_euler_xyz(z0, z0, yaw)   # (x, y, z, w) in 3.0
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids)

    def _update_command(self): state(self._env)


@configclass
class RouteCommandCfg(CommandTermCfg):
    class_type: type = RouteCommand
    asset_name: str = "robot"
    routes: list | None = None                 # None = every route except the held-out one and `exclude`
    exclude: tuple = ()
    spawn_z: float = 1.10
    resampling_time_range: tuple = (1.0e9, 1.0e9)


def state(env):
    """Once per env step: crowd time, progress along the route (windowed nearest point), lateral offset, waypoints ahead."""
    rc: RouteCommand = env.command_manager.get_term("route")
    if rc._stamp == env.common_step_counter: return rc
    D = data(env); n = rc.num_envs; xy = rc.robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    win = torch.arange(-4, 13, device=env.device); idx = (rc.k.unsqueeze(1) + win).clamp(min=0); idx = torch.minimum(idx, (D.rN[rc.route] - 1).unsqueeze(1))
    pts = D.rP[rc.route.unsqueeze(1), idx]; dist = torch.linalg.norm(pts - xy.unsqueeze(1), dim=-1); j = dist.argmin(1)
    rc.k = idx[torch.arange(n, device=env.device), j]; rc.s = rc.k.float() * STEP; rc.lat = dist.min(1).values
    yaw = rc.robot.data.heading_w.torch; c, s_ = torch.cos(yaw), torch.sin(yaw)
    wk = torch.minimum(rc.k.unsqueeze(1) + torch.arange(1, N_WP + 1, device=env.device) * int(WP_STEP / STEP), (D.rN[rc.route] - 1).unsqueeze(1))
    wp = D.rP[rc.route.unsqueeze(1), wk] - xy.unsqueeze(1)
    rel = torch.stack([c.unsqueeze(1) * wp[..., 0] + s_.unsqueeze(1) * wp[..., 1], -s_.unsqueeze(1) * wp[..., 0] + c.unsqueeze(1) * wp[..., 1]], -1)
    rc._cmd = torch.cat([rel.reshape(n, -1), (D.rL[rc.route] - rc.s).unsqueeze(1)], 1)
    rc.t_now = rc.t_start + env.episode_length_buf.float() * env.step_dt
    p, v, vis = D.people_at(rc.t_now)
    me = torch.tensor(D.hid, device=env.device)[rc.route]                                   # the pedestrian the robot stands in for is not in the crowd
    vis = vis & (D.ids.unsqueeze(0) != me.unsqueeze(1))
    d = torch.linalg.norm(p - xy.unsqueeze(1), dim=-1); d = torch.where(vis, d, torch.full_like(d, 50.0))
    fc = D.frame(rc.t_now); car = D.car[fc]; dcar = torch.where(D.car_vis[fc], torch.linalg.norm(car - xy, dim=-1) - CAR_R, torch.full((n,), 50.0, device=env.device))
    rc.d_person = torch.minimum(d.min(1).values, dcar)
    k = min(K_PEOPLE, d.shape[1]); dk, ik = torch.topk(d, k, dim=1, largest=False)
    rp = torch.gather(p, 1, ik.unsqueeze(-1).expand(-1, -1, 2)) - xy.unsqueeze(1); rv = torch.gather(v, 1, ik.unsqueeze(-1).expand(-1, -1, 2))
    rot = lambda a: torch.stack([c.unsqueeze(1) * a[..., 0] + s_.unsqueeze(1) * a[..., 1], -s_.unsqueeze(1) * a[..., 0] + c.unsqueeze(1) * a[..., 1]], -1)
    far = (dk > 8.0).unsqueeze(-1); rc.people_obs = torch.where(far, torch.zeros(1, device=env.device), torch.cat([rot(rp), rot(rv)], -1)).reshape(n, -1)
    ang = yaw.unsqueeze(1) + torch.linspace(-math.pi, math.pi * (1 - 2 / RAYS), RAYS, device=env.device)
    rr = torch.tensor(RAY_R, device=env.device, dtype=torch.float32)
    q = xy.view(n, 1, 1, 2) + torch.stack([torch.cos(ang), torch.sin(ang)], -1).unsqueeze(2) * rr.view(1, 1, -1, 1)
    hit = D.sd_at(q) < 0.25; first = torch.where(hit.any(-1), rr[hit.float().argmax(-1)], torch.full((n, RAYS), float(RAY_R[-1]), device=env.device))
    rc.rays = first; rc.sd_here = D.sd_at(xy)
    rc.finished = rc.s >= D.rL[rc.route] - 0.6; rc.t_over = rc.t_now > D.r_t1[rc.route] + 8.0
    rc._stamp = env.common_step_counter
    return rc


# ---------------- observations ----------------
def obs_route(env): return state(env).command
def obs_people(env): return state(env).people_obs
def obs_rays(env): return state(env).rays / float(RAY_R[-1])

# ---------------- rewards ----------------
def rew_progress(env):
    rc = state(env); ds = (rc.s - rc.s_rew).clamp(-1.0, 1.0); rc.s_rew = torch.maximum(rc.s_rew, rc.s); return ds
def rew_finish(env):
    rc = state(env); new = rc.finished & ~rc.finished_once; rc.finished_once |= rc.finished; return new.float()
def rew_people_near(env): return (1.0 - state(env).d_person).clamp(min=0.0) ** 2
def rew_people_violation(env): return (state(env).d_person < 0.5).float()
def rew_wall_near(env): return (0.4 - state(env).sd_here).clamp(min=0.0)
def rew_off_route(env): return (state(env).lat - 1.0).clamp(min=0.0)

# ---------------- terminations ----------------
def term_finished(env): return state(env).finished
def term_collision(env): return state(env).d_person < 0.25
def term_wall(env): return state(env).sd_here < 0.0
def term_lost(env): return state(env).lat > 3.0
def term_route_timeout(env): return state(env).t_over


# ---------------- action: 2-D command (forward speed, turn rate) into NVIDIA's frozen H1 walking policy ----------------
@configclass
class CrossingPolicyActionCfg(PreTrainedPolicyActionCfg):
    class_type: type | str = "{DIR}.nav_action:CrossingPolicyAction"      # resolved after the simulator starts (see nav_action.py)
