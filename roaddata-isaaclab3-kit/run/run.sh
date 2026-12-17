# Run the RoadData crossing task in NVIDIA Isaac Lab 3.0.0 on NVIDIA Isaac Sim 6.2.0 (Isaac Lab's own base image, package at /pack, 1 RTX GPU).
# The package = the public roaddata-isaaclab-crossing.zip (data, twin, trained policy) with this kit copied over it.
# usage: bash /pack/run/run.sh [stages]    stages (default "export eval"):
#   export  freeze NVIDIA's published Isaac-Velocity-Flat-H1-v0 walking checkpoint (the one our policy was trained with) as policy/h1_flat_walk.pt
#   smoke   environment checks S2-S4 (64 envs x 2,000 steps; crowd replay; scripted walk of route 335), one process each
#   eval    exact-replay evaluation of policy/crossing_policy.pt on routes 335, 506, 10 and the held-out 105 (Street Crossing Challenge rules)
#   train   train a new crossing policy (1024 envs x 1500 iterations, seed 42), then evaluate it
PK=${PACK:-/pack}; IL="${ISAACLAB_PATH:-/workspace/isaaclab}/isaaclab.sh -p"
export PYTHONPATH=$PK:$PYTHONPATH CROSSING_DATA=$PK/data/crossing_nav_data.npz CROSSING_TWIN=$PK/twin/crossing_terrain.usdc H1_WALK_POLICY=$PK/policy/h1_flat_walk.pt
F="CHECK|SMOKE|S4 |ROUTE|EVAL|WALKER|TRAIN|\[crossing\]|OBS dim|Learning iteration|Mean reward|Error|Traceback"
cd $PK/scripts
for st in ${@:-export eval}; do
  echo "== STAGE $st"
  case $st in
    export) $IL export_walker.py legacy $PK/policy/h1_flat_walk.pt 2>&1 | grep --line-buffered -E "$F" ;;
    smoke)  SMOKE_PART=s23 $IL smoke_test.py 2>&1 | grep --line-buffered -E "$F"; SMOKE_PART=s4 $IL smoke_test.py 2>&1 | grep --line-buffered -E "$F" ;;
    eval)   $IL eval_policy.py ${POLICY:-$PK/policy/crossing_policy.pt} 2>&1 | grep --line-buffered -E "$F" ;;
    train)  $IL train_crossing.py $PK/train_log ${NENV:-1024} ${ITERS:-1500} --seed ${SEED:-42} 2>&1 | grep --line-buffered -E "Learning iteration|Mean reward|TRAIN|Error|Traceback"
            $IL eval_policy.py $PK/train_log/exported/crossing_policy.pt 2>&1 | grep --line-buffered -E "$F" ;;
  esac
done
