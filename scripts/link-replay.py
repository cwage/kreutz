"""scripts/threshold-replay.py with the linking rule for strong pairs set
on the command line (evaluate.links, INSTRUMENT.link_strong): candidates
both scoring STRONG or more link within PX px/frame of the prediction and
DV px/frame of each other's motion, other pairs within evaluate.LINK_PX and
LINK_DV. STRONG 99 links every pair by those alone.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint sh kreutz -c 'python scripts/link-replay.py 7 5 2.5 --thresholds=5.5 --detail=5.5 /data/runs-c2/n4/2026*.jsonl'
"""
import runpy
import sys

from kreutz import evaluate as E

E.LINK_STRONG = tuple(map(float, sys.argv[1:4]))
print(f"== pairs scoring {E.LINK_STRONG[0]:g}+ link within {E.LINK_STRONG[1]:g} px and {E.LINK_STRONG[2]:g} px/frame", flush=True)
sys.argv = ["threshold-replay.py"] + sys.argv[4:]
runpy.run_path("/srv/scripts/threshold-replay.py", run_name="__main__")
