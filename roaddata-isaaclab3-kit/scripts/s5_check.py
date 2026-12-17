"""S5 judge (same rule as 2.3.2): mean episode return rising = mean 'Mean reward' of the last 20 iterations > the first 20.
usage: python s5_check.py <train.log>"""
import re, sys
txt = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="replace").read())
r = [float(x) for x in re.findall(r"Mean reward:\s+(-?[0-9.]+)", txt)]
l = [float(x) for x in re.findall(r"Mean episode length:\s+(-?[0-9.]+)", txt)]
if len(r) < 40: print(f"S5 FAIL only {len(r)} iterations logged"); sys.exit(0)
f, s = sum(r[:20]) / 20, sum(r[-20:]) / 20
fl, sl = (sum(l[:20]) / 20, sum(l[-20:]) / 20) if len(l) >= 40 else (float("nan"), float("nan"))
print(f"CHECK {'PASS' if s > f else 'FAIL'} S5 mean reward first 20 iterations {f:.2f} -> last 20 {s:.2f} "
      f"(episode length {fl:.0f} -> {sl:.0f}, {len(r)} iterations logged)")
