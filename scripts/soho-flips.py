"""When was SOHO upside down? CROTA1 from one C2 level 0.5 header a week
out of NASA's archive (the first 5760 bytes of the file), then day by day
across each week where it jumped by 180 degrees; prints the days and the
table evaluate.SOHO_FLIPS holds.

    docker compose run --rm -T -e KREUTZ_INSTRUMENT=c2 -w /srv -e PYTHONPATH=/srv --entrypoint python kreutz scripts/soho-flips.py 2024-01-01 [2026-12-10]
"""
import sys, time, urllib.error, urllib.request
from datetime import date, timedelta
from kreutz.instrument import INSTRUMENTS
from kreutz.lasco import parse_index

ROOTS = (INSTRUMENTS["c2"].archive_prefix, INSTRUMENTS["c2"].feed)


def get(url, head=None):
    req = urllib.request.Request(url, headers={"User-Agent": "kreutz"} | ({"Range": f"bytes=0-{head - 1}"} if head else {}))
    for wait in (0, 5, 20):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read(head) if head else r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except OSError:
            pass
    return None


def crota(d):
    """CROTA1 of the day's first standard C2 frame, or None."""
    for root in ROOTS:
        base = f"{root}{d:%y%m%d}/c2/"
        text = get(base + "img_hdr.txt")
        frames = parse_index(text.decode(errors="replace"), "C2") if text else []
        if not frames:
            continue
        h = get(base + frames[0][1], 5760)
        if not h:
            continue
        cards = {h[i:i + 8].decode(errors="replace").strip(): h[i + 10:i + 80].decode(errors="replace").split("/")[0].strip()
                 for i in range(0, len(h) - 79, 80)}
        try:
            c = float(cards["CROTA1"])
        except (KeyError, ValueError):
            continue
        # 0.000 to the digit is a header with no attitude in it: 2025-08-22..31 read so, between
        # -176.9 on 08-18 and -178.6 on 09-01, where SOHO upright would have read about +2
        return c if c != 0.0 else None
    return None


def flipped(c):
    return abs(c) > 90


start = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2024, 1, 1)
end = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today()
seen, d = [], start
while d <= end:
    c = crota(d)
    if c is not None:
        seen.append((d, c))
        print(f"{d} CROTA1 {c:+8.3f} {'flipped' if flipped(c) else ''}", flush=True)
    d += timedelta(days=7)
flips = []
for (d0, c0), (d1, c1) in zip(seen, seen[1:]):
    if flipped(c0) == flipped(c1):
        continue
    last, first = d0, d1  # the last day seen in the old state, the first in the new
    for k in range(1, (d1 - d0).days):
        c = crota(d0 + timedelta(days=k))
        if c is None:
            continue
        if flipped(c) == flipped(c0):
            last = d0 + timedelta(days=k)
        else:
            first = min(first, d0 + timedelta(days=k))
    flips.append(first)
    print(f"flip: {'upright' if flipped(c0) else 'upside down'} from {first} (last seen the other way {last})", flush=True)
if seen:
    print(f"{'upside down' if flipped(seen[0][1]) else 'upright'} on {seen[0][0]}; flips on", ", ".join(f'"{f}"' for f in flips))
