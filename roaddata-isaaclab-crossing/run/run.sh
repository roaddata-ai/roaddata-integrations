# Run the RoadData crossing environment in NVIDIA Isaac Lab 2.3.2 (image from docker/Dockerfile, this package at /pack, 1 RTX GPU).
# usage: bash /pack/run/run.sh [stages]    stages (default "export eval"):
#   export  fetch NVIDIA's published Isaac-Velocity-Flat-H1-v0 checkpoint and freeze it as policy/h1_flat_walk.pt (the walking policy)
#   smoke   environment checks S2-S4 (64 envs x 2,000 steps; crowd replay; scripted walk of route 335)
#   eval    exact-replay evaluation of policy/crossing_policy.pt on routes 335, 506, 10 and the held-out 105 (Street Crossing Challenge rules)
#   train   train a new crossing policy (1024 envs x 1500 iterations, about 42 min on an RTX PRO 6000), then evaluate it
set -e; PK=${PACK:-/pack}; IL="${ISAACLAB_PATH:-/workspace/isaaclab}/isaaclab.sh -p"
export PYTHONPATH=$PK:$PYTHONPATH CROSSING_DATA=$PK/data/crossing_nav_data.npz CROSSING_TWIN=$PK/twin/crossing_terrain.usdc H1_WALK_POLICY=$PK/policy/h1_flat_walk.pt
F="CHECK|SMOKE|S4 |ROUTE|EVAL|WALKER|TRAIN|\[crossing\]|OBS dim|Learning iteration|Mean reward|Error|Traceback"
cd $PK/scripts
for st in ${@:-export eval}; do
  echo "== STAGE $st"
  case $st in
    export) $IL export_walker.py $PK/policy 2>&1 | grep --line-buffered -E "$F" ;;
    smoke)  SMOKE_PART=s23 $IL smoke_test.py 2>&1 | grep --line-buffered -E "$F"; SMOKE_PART=s4 $IL smoke_test.py 2>&1 | grep --line-buffered -E "$F" ;;   # separate processes: a second env in one process can hang
    eval)   $IL eval_policy.py ${POLICY:-$PK/policy/crossing_policy.pt} 2>&1 | grep --line-buffered -E "$F" ;;
    train)  $IL train.py $PK/train_log ${NENV:-1024} ${ITERS:-1500} 2>&1 | grep --line-buffered -E "Learning iteration|Mean reward|TRAIN|Error|Traceback"
            $IL eval_policy.py $PK/train_log/exported/crossing_policy.pt 2>&1 | grep --line-buffered -E "$F" ;;
  esac
done
