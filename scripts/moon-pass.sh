#!/bin/sh
# One pass of the Moon through CCOR-1's field, start to finish: where the
# ephemeris puts it in every frame (scripts/field-visitors.py --track),
# the frames with its disk exposed on its own (scripts/moon-crossing.py
# --disk) over the box that holds its path, and the videos.
#
#   scripts/moon-pass.sh 2026-10-10T06:00 2026-10-11T03:30 [name]
#
# -> data/render/moon-<name>/NNN.png, moon-<name>.mp4, moon-<name>-small.mp4
# and moon-<name>-track.json; <name> is the start's date (20261010) unless
# given. scripts/field-visitors.py lists the passes on disk.
set -e
cd "$(dirname "$0")/.."
from=$1 to=$2 name=${3:-$(echo "$1" | cut -c1-10 | tr -d -)}
# a render of that name this script didn't make (no track beside it) is somebody's: the first run of
# 2026-11-08 went over the render of that day made by hand
if [ -e "data/render/moon-$name" ] && [ ! -e "data/render/moon-$name-track.json" ]; then
    echo "data/render/moon-$name is there and isn't this script's; give another name" >&2; exit 1
fi
py() { docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -v "$PWD/scripts:/srv/scripts:ro" --entrypoint python kreutz "$@"; }
box=$(py scripts/field-visitors.py --track moon --from "$from" --to "$to" --json "/data/render/moon-$name-track.json" | sed -n 's/^--box //p')
[ -n "$box" ] || { echo "the Moon is not in the frame between $from and $to" >&2; exit 1; }
set -- $box
zoom=1; [ $(($4 - $3)) -gt 1000 ] || zoom=2
py scripts/moon-crossing.py --from "$from" --to "$to" --box $box --zoom $zoom --fps 8 --headroom 40 --disk "/data/render/moon-$name-track.json" --out "/data/render/moon-$name" | grep -v "ffmpeg"
ffmpeg -y -loglevel error -framerate 8 -i "data/render/moon-$name/%03d.png" -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p" -c:v libx264 -crf 18 -movflags +faststart "data/render/moon-$name.mp4"
ffmpeg -y -loglevel error -framerate 8 -i "data/render/moon-$name/%03d.png" -vf "scale=1280:-2,format=yuv420p" -c:v libx264 -crf 20 -movflags +faststart "data/render/moon-$name-small.mp4"
echo "data/render/moon-$name.mp4"
