#!/bin/bash
# Keep an eye on the running watchers (kreutz.live, one per instrument):
# one line per thing worth a look, nothing for quiet windows.
#   - from their logs: alerts, confirmations, rejections, report matches,
#     vetoes (a chain decided as a star, off-lane, ...: once each, where
#     the chain itself goes on for hours), errors, a container that stops
#   - every 5 min: a status.json more than 45 min old (a stalled watcher,
#     or a feed that stays down; single feed errors are left out)
#   - every 30 min: kreutz.audit for each instrument (missed, vetoed and
#     lost reported comets; alerts that came to nothing), and every 5 min
#     the new lines of data/audit.log (the audit container's verdicts)
# Runs until killed; meant for a terminal or a monitor that reads its lines.
cd "$(dirname "$0")/.."
# Polls each container's log every 30 s from the last timestamp seen,
# rather than holding `docker logs -f` open: a followed stream went quiet
# without exiting three times on 2026-10-24/25 and three alerts never
# reached this script.
follow() {  # $1 label, $2 container
  local since out
  since=$(date -u -d '1 minute ago' +%Y-%m-%dT%H:%M:%S.%NZ)
  while docker inspect -f '{{.State.Running}}' "$2" 2>/dev/null | grep -q true; do
    # docker trims the fraction's trailing zeros; pad it before comparing
    out=$(docker logs -t --since "$since" "$2" 2>&1 | awk -v s="$since" '
      function n(t, a, f) { sub(/Z$/, "", t); if (split(t, a, ".") < 2) a[2] = ""; f = a[2]
                            while (length(f) < 9) f = f "0"; return a[1] "." f }
      n($1) > n(s)')
    if [ -n "$out" ]; then
      since=$(tail -n 1 <<< "$out" | cut -d' ' -f1)
      cut -d' ' -f2- <<< "$out" | grep -v -E 'Warning|warnings.warn|feed error' \
        | grep -E 'ALERT|CONFIRMED|REJECTED|SHORTLIST|REVIEW|REPORT |by position|by orbit|track at .* is |Traceback|Error|error|failed|skipped' \
        | sed "s/^/[$1] /"
    fi
    sleep 30
  done
  echo "[$1] log stream ended: container $2 stopped?"
}
declare -A box  # instrument key -> watcher container
for n in $(docker ps --format '{{.Names}}'); do
  docker inspect -f '{{join .Args " "}}' "$n" | grep -q 'kreutz.live' || continue
  k=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$n" | sed -n 's/^KREUTZ_INSTRUMENT=//p')
  box[${k:-ccor1}]=$n
done
# one key:label:live per line; labels have spaces ("LASCO C2")
mapfile -t labels < <(python3 -c 'import json
for i in json.load(open("data/instruments.json")): print(i["key"] + ":" + i["label"] + ":" + i["live"])')
for e in "${labels[@]}"; do
  IFS=: read -r key label dir <<< "$e"
  if [ -n "${box[$key]}" ]; then follow "$label" "${box[$key]}" &
  elif [ -d "data/$dir" ]; then echo "[$label] no watcher container running"; fi
done
# The audit container (kreutz.audit --loop) and this script's own audit
# runs share one record of what has been said, so a verdict the container
# reaches first is never printed here: it goes only to data/audit.log
# (2026-12-15: a CCOR-2 MISS at 14:41 never reached this script). Relay
# that log's new lines too; it holds only what the container said, so
# nothing comes twice. From a minute back, as follow() starts.
audit_n=$(awk -v s="$(date -u -d '1 minute ago' +%Y-%m-%dT%H:%M)" '$1 < s' data/audit.log 2>/dev/null | wc -l)
i=0
while true; do
  n=$({ wc -l < data/audit.log; } 2>/dev/null || echo 0)
  [ "$n" -lt "$audit_n" ] && audit_n=0  # a new log
  if [ "$n" -gt "$audit_n" ]; then
    tail -n +"$((audit_n + 1))" data/audit.log | head -n "$((n - audit_n))" | cut -d' ' -f2-
    audit_n=$n
  fi
  for e in "${labels[@]}"; do
    IFS=: read -r key label dir <<< "$e"
    [ -n "${box[$key]}" ] || continue
    age=$(python3 -c "import json,datetime as D;s=json.load(open('data/$dir/status.json'));print(int((D.datetime.utcnow()-D.datetime.fromisoformat(s['updated_utc'])).total_seconds()//60))" 2>/dev/null || echo unreadable)
    if [ "$age" = unreadable ] || [ "$age" -gt 45 ]; then echo "[$label] status.json not updated for $age min"; fi
    if [ $((i % 6)) -eq 0 ]; then
      docker compose run --rm -T -e KREUTZ_INSTRUMENT="$key" kreutz kreutz.audit 2>&1 \
        | grep -v -E 'Warning|warnings.warn|Container .* (Creat|Start)'
    fi
  done
  i=$((i + 1))
  sleep 300
done
