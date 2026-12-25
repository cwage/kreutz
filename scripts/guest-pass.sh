#!/bin/sh
# Planets and stars crossing an instrument's field over days, start to
# finish: where the ephemeris puts each body (scripts/field-visitors.py
# --track), the frames over the box that holds their paths with each one
# ticked and named (scripts/moon-crossing.py --mark --rolling), and the
# video. The Moon has its own, scripts/moon-pass.sh.
#
#   scripts/guest-pass.sh c3 scorpius 2026-11-22T00:00 2026-12-06T00:00 4 acrab dschubba antares
#
# arguments: instrument, a name, from, to, every Nth frame, the bodies.
# FILL=N in the environment fills gaps of up to N px (a planet's bleed line).
# -> data/render[-<instrument>]/<name>-<date>/NNN.png, <name>-<date>.mp4
# and <name>-<date>-<body>.json; scripts/field-visitors.py lists what
# crossed which field when.
set -e
cd "$(dirname "$0")/.."
key=$1 name=$2 from=$3 to=$4 every=$5
shift 5
dir=render; [ "$key" = ccor1 ] || dir=render-$key
out=$name-$(echo "$from" | cut -c1-10 | tr -d -)
if [ -e "data/$dir/$out" ] && [ ! -e "data/$dir/$out.made" ]; then
    echo "data/$dir/$out is there and isn't this script's; give another name" >&2; exit 1
fi
py() { docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -e KREUTZ_INSTRUMENT="$key" -v "$PWD/scripts:/srv/scripts:ro" --entrypoint python kreutz "$@"; }
r0=99999 r1=0 c0=99999 c1=0 marks=
for body in "$@"; do
    box=$(py scripts/field-visitors.py --track "$body" --from "$from" --to "$to" --every "$every" --margin 120 --json "/data/$dir/$out-$body.json" | sed -n 's/^--box //p')
    [ -n "$box" ] || { echo "$body is not in the frame between $from and $to" >&2; continue; }
    set -- "$@"; old=$IFS; IFS=' '; set -f; b=$box
    a=$(echo $b | cut -d' ' -f1); [ "$a" -lt "$r0" ] && r0=$a
    a=$(echo $b | cut -d' ' -f2); [ "$a" -gt "$r1" ] && r1=$a
    a=$(echo $b | cut -d' ' -f3); [ "$a" -lt "$c0" ] && c0=$a
    a=$(echo $b | cut -d' ' -f4); [ "$a" -gt "$c1" ] && c1=$a
    set +f; IFS=$old
    marks="$marks /data/$dir/$out-$body.json"
done
[ -n "$marks" ] || exit 1
zoom=1; [ $((c1 - c0)) -gt 1100 ] || zoom=2
py scripts/moon-crossing.py --from "$from" --to "$to" --box "$r0" "$r1" "$c0" "$c1" --zoom $zoom --fps 24 --headroom 40 --every "$every" --rolling ${FILL:+--fill $FILL} --mark $marks --out "/data/$dir/$out" | grep -v ffmpeg
touch "data/$dir/$out.made"
ffmpeg -y -loglevel error -framerate 24 -i "data/$dir/$out/%03d.png" -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p" -c:v libx264 -crf 18 -movflags +faststart "data/$dir/$out.mp4"
echo "data/$dir/$out.mp4"
