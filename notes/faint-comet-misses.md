# Faint comets other hunters report before our maps show anything

Written 2026-10-27 for an agent picking this up. The live watchers are
running; read "Ground rules" before touching anything.

See also the [December CCOR-2 replay](#ccor-2-review-experiments-2026-12-20)
for the updated review rules, timing and remaining misses.

## The question

Several Sungrazer reports, mostly Jiangao Ruan's and Eryk Banach's, are of
comets that show **nothing** in our significance maps at the reported
positions and times. That holds even with 12 frames stacked along the
report's own motion. At least one of them was real: we picked it up hours
later, once it had brightened. So other hunters see some faint comets hours
before our pipeline can.

Is the light there in the frames and our processing throws it away, or are
they seeing something we don't have? If it's our processing, what change
recovers these comets, and what does it cost in false alarms?

## Cases

Positions are report coordinates: x right, y down from the upper left of the
displayed image, which is 2048x1920 for both CCOR instruments.

| Report | Instrument | Points (UTC) | Our stack at the points | Outcome |
|---|---|---|---|---|
| report_jr_20261024182048 (Ruan) | CCOR-2 | 10-24 20:15-21:15, (1788,1741)->(1763,1721) | 2.4 (noise) | **Real**: the CCOR-2 watcher detected it at 10-25 05:45 at (1565,1579) and matched it to this report by position, about 8 h after his first point |
| report_jr_20261026185017 (Ruan) | CCOR-1 | 10-26 21:30-22:30, (1413,1245)->(1374,1229) | 2.4; best in +-40 px 3.8 | unknown yet; if it brightens, CCOR-1 should pick it up on 10-27 |
| report_mk_20261025150502 (Kaszczyk) | CCOR-2 | 10-25 17:45-18:30, (1354,1400)->(1346,1390) | 3.5; best 3.7 right at the points | marginal: faint signal at his position, below the live threshold of 6 |
| report_gc_20261024114734 (Cerati, fragment) | CCOR-1 | 10-24 13:45-... | about 1 sigma per frame, 4.1 in a 12-frame stack | **Real**: the live search found it at 10-24 18:00 once it had brightened |
| Banach's CCOR-2 reports, 2026-10-01..24 (six of them) | CCOR-2 | see below | nothing above noise, at any DoG scale tried, and in 12-frame stacks within +-40 px | unknown |

To list the Banach cases, run the CCOR-2 audit/replay over 2026-10-01..24
(`scripts/threshold-replay.py --detail=6.0` on the CCOR-2 runs prints
"missed" per report), or filter `data/reports/*.jsonl` for reporter "Eryk
Banach" and telescope CCOR2.

Controls, comets we did catch:
- report_cw_20261026142456 (Wage, CCOR-1, 10-26 17:00-18:00 at (1926,1407)->(1894,1396)). The live search found it at 8-frame stacks of 6.5-7.9 while it was about 1-3 sigma per frame.
- report_gc_20261025045450 (Cerati, CCOR-2) and its CCOR-1 counterpart, the CCOR-1 orbit-only alert 20261025T0830_1703_1299.

## How the significance maps are made (kreutz/frames.py)

Each frame goes through these steps:
1. Background: the median of the previous BG_FRAMES = 16 frames, skipping BG_SKIP = 1, is subtracted.
2. Stars are modelled from STAR_FRAMES = 8 frames and removed.
3. A difference-of-Gaussians filter (PSF_SIGMA 1.2 px core minus SURROUND_SIGMA 4.0 px) keeps only compact point sources.
4. The result is divided by a local noise estimate.

The search then clips each frame at CLIP_SIGMA = 5 (kreutz/search.py) and shift-and-stacks n = 8 frames.

CCOR-2 is level 1A. Particle hits are removed and dark detector spots are filled in each raw frame (instrument.py comments explain why).

Things that could lose a faint, slightly extended or low-contrast comet:
- The 1.2 px DoG core is tuned for a point; a diffuse coma would be suppressed.
- The surround at 4 px removes anything broader.
- Local noise normalization may be inflated near the comet or in the bright inner field.
- Star removal could eat a comet passing near a star.
- 2x2 or 4x4 binning, or a larger matched filter, might show what the 1.2 px filter hides.

## Suggested approach

1. **Look first, by eye.** For each case, make plain difference images at the report's points: the raw frame minus the median of the previous ~16 frames, with no star removal and no DoG. Use crops of about 200x200 px around each point, mildly smoothed (Gaussian sigma 1-2 px), and also binned 2x2. Then make the same crops of our significance map. Is the comet visible in the plain difference but not in the significance map? The project's renderer (`kreutz.render`, `scripts/render-report.py`) already cuts CROP_RAW and CROP_SUB cubes along a report's path; `scripts/render-report.py <report_id>` renders along the report's own points into `data/render*/`.
2. **Measure.** `scripts/report-stack.py <report_id>` stacks the significance maps along the report's motion. Variants worth trying: larger DoG scales, binned frames, a plain smoothed difference, no star removal. Do this with a stack along the motion (the same idea as report-stack.py) to see which processing, if any, lifts these cases clearly above noise. `scripts/orbit-miss.py` does the same along a fitted orbit, for orbit-shaped tracks.
3. **Cost.** A processing change that recovers these comets also changes the noise. Before proposing it, check what it does to false alarms. `scripts/threshold-replay.py` replays archived runs through the live alert rules, and `kreutz.run` produces the runs; see README and the script docstrings.
4. **Write up** what you find in this file, under a "Findings" heading, with the crops saved in a scratch directory and their paths listed. If a change helps, describe it and its replay numbers as a proposal. Don't deploy it.

## Ground rules

- **Don't touch the running containers**: kreutz-live-ccor1, kreutz-live-ccor2, kreutz-live-c2, kreutz-live-c3, kreutz-sync-ccor2, kreutz-web-1. No restarts, no `docker compose down`, no `--remove-orphans`. Use one-off containers: `docker compose run --rm -T ... --entrypoint python kreutz ...`. Code in `./kreutz` is bind-mounted read-only into containers. Mount `./scripts` with `-v $PWD/scripts:/srv/scripts:ro` to run scripts from it.
- **Don't edit `kreutz/*.py` in place** for experiments. The live watchers bind-mount that directory and pick changes up on restart, and notify/render subprocesses pick them up immediately. Put experiment code in new files under `scripts/`, and import from kreutz.
- **Keep CPU modest** (OMP_NUM_THREADS=3 or so); the watchers share the machine.
- **Never read `.env`.** It holds the ntfy topic.
- **Check image dimensions before reading any image** (`identify file.png`). Anything over 8000 px on a side must not be opened. Keep crops small.
- **No commits, pushes or PRs.** Leave the work uncommitted for the user to review.
- CCOR-2 frames come only from the feed and the sync mirror (about 30 days kept), so the Oct 24 frames are on disk now but won't be forever.
- Refresh the report cache with `docker compose run --rm -T kreutz kreutz.reports 2026-10-24 2026-10-27` if a report id isn't found.

## Findings

Investigated 2026-10-27 (UTC). Nothing deployed, nothing in `kreutz/` changed, no containers touched.

### What was tested

`scripts/faint-probe.py` (docstring has usage) cuts a region around a track from the raw frames, subtracts the 16-frame median background, removes particle hits (CCOR-2), and builds eight per-frame maps: the cached live map (`pipe`), a replica of the pipeline without its star mask or flatten (`dog12`), the same with no star removal (`dog12ns`), DoG 2/6, 3/10 and 4/14, a 2x2-binned DoG (~2.4/8 px), and a "plain" map (Gaussian 1.5 px minus a 41 px running median, no star removal). Each is noise-normalized like the pipeline, clipped at 5 and shift-and-stacked along the track in sliding 8-frame windows (16 and 24 for some cases). Noise is measured at the same motion: the std and max of the stack over +-100 px of offsets, and a +-1 px/frame velocity scan compared with the same scan over 7x7 cells in that box (equal trials). Tracks are Kreutz orbits through the report's points (`--orbit`), plus our later alert points where a case has them. `scripts/faint-orbit-tie.py` checks whether one family orbit fits a report together with a later track.

Crops are 81x81 px at 3x (2x2-binned: 6x), ticks at the track: plain difference per frame and stacked, star-subtracted, the live map, and stacks of every variant. They are under `/tmp/claude-1000/faint-misses/<case>/` (`frames-plain.png`, `frames-plain-bin2.png`, `frames-starsub.png`, `frames-pipe.png`, `stack-variants.png`, `probe.json`; text output in `<case>.txt` where saved).

### Per case (8-frame stack at the track; "box max" = largest noise stack within +-100 px at the same motion)

| Case | Visible in plain difference? | pipe | best alternative | box max | Verdict |
|---|---|---|---|---|---|
| Control gc_20261025045450 (CCOR-2), `gc-ccor2-control-orbit` | Barely per frame; a clear dot in the 8-frame stack | 6.2 | dog12 6.0, plain 5.6, dog2 5.3; dog3 3.8, dog4 2.3 | 4.7 | The live map is best |
| Control cw_20261026142456 (CCOR-1), `cw-ccor1-orbit` | Faint per frame, obvious in the stack | 7.6 | dog12 7.5, plain 7.5, dog2 6.9; dog4 5.4 | 5.7 | The live map is best |
| Fragment gc_20261024114734 (CCOR-1, real), `gc-ccor1-fragment-orbit*` | No, not by eye at 13:45-15:00 | 3.0-3.8 in every window 12:45-17:00 | none better; dog3/dog4/bin2 worse (0.7-2.6 at 14:30-15:15); no star removal worse early (2.0 vs 3.7) | ~4.5-5 | Light is there, but it's at the noise floor. 16 frames: 4.5 (box 4.6); 24 frames: 4.8-5.0 (box 4.7) |
| **Ruan CCOR-2 jr_20261024182048**, `jr-ccor2-fulltrack`, `jr-ccor2-orbit`, `jr-ccor2-alert0545` | **No.** Nothing at the points 20:15-21:15 in single frames, 2x2 bins or stacks. The first point is 6 px from the field's NaN corner, the last 37 px | <=3.1 along a quadratic through his points and the 05:45 alert; <=2.4 along an orbit through them; ~0-2.5 for 22:30-05:00 | All variants are within +-0.5 of pipe; none is above 3.7 | 4.2-4.7 | No processing step loses it. There is no signal to recover |
| **Ruan CCOR-1 jr_20261026185017**, `jr-ccor1-orbit` | **No**, in single frames or the stack (busy inner corona, ~500 px from the Sun) | 2.0-2.8 (21:30-23:15), then <=1.5 to 01:15 | dog2 3.5 at 21:45, still under noise | ~4.5-5.2 | No processing step loses it, and it hasn't brightened along its orbit through 01:15 on 10-27 |
| Kaszczyk mk_20261025150502 (CCOR-2), `mk-ccor2-orbit*` | No, not by eye | 3.2 | **dog12 (same filter, no star mask) 4.6** | 4.6 | The CCOR-2 star mask (10 px disk) covers the track at 17:45 and 18:00, so 2 of 8 frames are 0. Still marginal without the mask |
| Banach eb_20261006 (CCOR-2), `eb-1006-corr` | **Yes, plainly**: an elongated blob in single frames, using the *Correction* report_eb_20261006090222 | 7.1 at 12:30 (9.9 with a scan) | dog3/bin2 6.0 vs pipe 4.0 at 11:45, 9.4 vs 7.1 at 12:30 | ~4 | **We did detect it.** `runs-ccor2/n8` has it at 11:30 (6.3), before his first point, rising to 12.5. It counts as "missed" only because the original report's points are ~15 px off. report-stack finds 6.7 at offset (-12,-10) on the original and 8.8 on the correction |
| Banach eb_20261008 (with additional observations), `eb-1008` | No | <=3.3 | all <=3.5 | 4.0-5.4 | Nothing in any variant |
| Banach eb_20261013095017, `eb-1013` | No | 2.4 | all <=2.6 | 4.0-5.2 | Nothing in any variant. The other two Oct Banach reports were retracted by him |

### Which processing step

- **DoG 1.2/4.0:** it is not the problem. It is best or tied for both controls and the real faint fragment. Larger scales (3/10, 4/14) or binning lose 30-60% of the stack on point-like comets. The only case they lift is the bright, extended Banach Oct 6 comet, by ~1.3-1.5x, about 15-30 min earlier, and we already caught that one.
- **Star removal:** neutral or helpful (fragment 3.7 vs 2.0 without it). The **star mask** is a real loss on CCOR-2. A 10 px disk covers ~3% of the search area in each frame (0.4-0.5% on CCOR-1 at 4 px), so ~20% of 8-frame CCOR-2 windows lose at least one frame. The masked frame still counts in the sqrt(n) normalization. The Kaszczyk track lost 2 frames this way. In the star-subtracted frames there is a dark over-subtraction hole at that spot.
- **Noise normalization:** not responsible. `dog12` matches `pipe` within ~0.2 wherever no mask is hit, and the plain map with the same normalization sees nothing more.
- **Clipping:** not responsible. No missed case has a per-frame value near 5.

### Is jr_20261024182048 really "real"?

The evidence is weak:
- The 05:45 alert was matched by **position**, the loose test. The same test also gave this report the 08:45 alert, which live.py's own comments say was Cerati's comet.
- One family orbit through Ruan's points and the 05:15-05:45 track has rms 312". That passes SAME_RMS = 400, but it is well outside the 10-170" that orbitsearch.py quotes for one comet. Ruan's own orbit predicts (1602,1587) at 05:30, 30 px from the alert.
- The alert faded after 3 frames. Its 8-frame stack along its own motion is 4.4-5.5 here, under a 6.9 noise cell in its own box with a velocity scan.
- The alert sits on a straight linear feature that stacks through the point (`jr-ccor2-alert0545/stack-variants.png`).
- No variant shows anything continuous along the connecting path from 22:30 to 05:00.

Treat it as unconfirmed, not as a known pipeline miss.

### Conclusion

None of the open misses (Ruan x2, Banach Oct 8/13, Kaszczyk) is in plain difference images at the reported positions. None is lifted clearly above the local noise by any filter, binning, star handling or longer window tried. The one real early-faint comet (the Cerati fragment) is at ~3.5 per 8-frame stack. That is at the noise floor, and no spatial filter helps it. Either these hunters see things at or below our noise (by eye in movies), or these reports are not comets. The data here cannot tell which. Only the star mask, and the Banach bookkeeping, are fixable losses.

### Proposals (not deployed, not replayed)

1. **Audit bookkeeping:** where a reporter has posted a Correction (and Additional Observations), use those points instead of the superseded ones when listing "missed" reports. Banach Oct 6 is a detection, not a miss. Cheap, and no false-alarm cost.
2. **CCOR-2 star-masked frames:** either normalize each stack by sqrt(number of unmasked frames), or shrink STAR_MASK_R for CCOR-2 from 10 toward 6. For Kaszczyk the first gives 9.1/sqrt(6) = 3.7 instead of 3.2. That is small, and it doesn't make that case a detection. Both change what reaches the alert rules near stars: the 10 px mask was set because star rings caused 14 of 22 false tracks on 10-16. So this needs a `threshold-replay.py` comparison over the CCOR-2 n8 runs, which requires re-running the search with the change. That was not done.
3. **Not recommended on this evidence:** larger DoG scales or binning as a replacement, and a second (extended) scale. The second scale would add trials, and it only helped a comet we already had. Longer orbit-shaped windows (16-24 frames) raise the fragment to ~4.5-5. That only matches the noise peaks of a +-100 px box, so it is not worth pursuing without a proper false-alarm replay of orbit16/orbit24 runs.

## CCOR-2 review experiments, 2026-12-20

The October question has two answers in this sample. Several reports
still sit inside the local noise. In other cases there was a moving spot
well before the post, but the watcher was waiting for more windows or
had no orbit template close enough to follow it. In the recorded
Dec 1–19 CCOR-2 log the matches to the Dec 5, 14 and 17 first posts all
came late. In the Nov 22 log one track was detected at 01:45 UTC before
the 02:25 post and held back. An earlier prompt to *look* would have
been useful even without a confirmed track.

[Early visual review on CCOR-2](../README.md#early-visual-review-on-ccor-2)
describes the switches and how to inspect an animation. These experiments
used local files with network access disabled. No live messages or reports
were sent. For local examples, open
`data/replay/review-20261220/index.html` in this checkout.
The November 19 comparison has its own entry point at
`data/replay/review-20261220/nov19/index.html`.
The files under `data/` are local results and are excluded from git.

### What the orbit grid covers

`scripts/orbit-coverage.py` uses one template and one perihelion time for a
whole arc. The table counts arcs within four pixels RMS, binned by first
exposure. The first column of counts uses the original 45 templates. The
second uses 171, including those 45.

| CCOR-2 sample | Original | Expanded |
|---|---:|---:|
| October reports | 14/14 | 14/14 |
| November reports | 8/17 | 17/17 |
| December reports through the 20th | 5/12 | 11/12 |
| First eight measured positions of each rendered track, all three months | 7/11 | 10/11 |

The report sample uses non-retracted Potential Comet reports explicitly
labelled Kreutz, with at least two points, posted within 24 hours of the
first point. Several people can report one object. Those 42 of 43 arcs
are a measure of geometry only. The grid was chosen after looking at
these months. Brightness, gaps, stars and competition from other peaks
can still prevent detection. All 11 measured arcs were within 5.26 pixels
on the expanded grid. The original sector and the fit that assigns a
reported identity keep their previous calibration.

A check of the path through the stack matters. Two adjacent endpoints
can look good while a line through them misses the start of the stack.
The review check samples the first, middle and last contributing times.
In early trials, three unmatched prompts on Nov 20, Dec 14 and Dec 19
were 8.35, 32.27 and 13.38 pixels RMS away from the nearest trial across
that span. The eight archived examples ranged from 0.45 to 3.27 pixels.
This motivated a six-pixel ceiling for a review and four for a single
window supported by earlier exposures.

### Timing the replay

Use [the offline replay and score commands](../README.md#how-much-time-was-there-to-inspect-a-candidate)
with the eight-frame search, threshold 6, one missed link allowed,
shortlist 5.0:4, orbit threshold 6, long orbit stack 16:7.0 and
`--review-pages`. The replay exposes frames by their original file times.
`--as-of` restricts the daily lane to earlier dates and checks reports
available by each simulated lookup. The private output includes its own
log and any newly computed maps. `--raw-from` controls where to stop using
cached maps. Those older maps must come from a comparable archive.

For 1,805 Dec 1–19 exposures arriving within an hour, the median time
to a local file was 16 minutes 13 seconds. Among 41 recorded decisions
made within ten minutes of the last file landing, the median additional
wait was 37 seconds. The five-second local check can save part of that
time when the independent sync has finished first. The feed still gets
polled on its usual two-minute interval.

On the Dec 18 05:45 exposure a full rebuild of the significance map
without reuse took 24.2 seconds. With a previous overlapping window
already processed, the same map took 3.7 seconds. All 3,252,574 finite
pixels and the masked pixels agreed exactly. That comparison times
`Sequence.significance` alone. Star drift was already measured in the
warm run. The full decision timings include that work.

### How often the watcher would ask for a look

The 60-day CCOR-2 replay produced 15 REVIEW prompts, about one every
four days. Thirteen matched reports. Ten preceded a matched Potential
Comet post, two matched Known Comet Now Entering and one matched
Additional Observations. Of the two without a direct match, the Oct 31
spot failed to persist in 20 more frames. The [Nov 19 track](#november-19-across-three-cameras)
has some independent support.

| UTC dates in 2026 | Reviews | Unmatched reviews | Decisions before first post / matched Potential Comet posts | Early only via REVIEW |
|---|---:|---:|---:|---:|
| Oct 21–31 | 4 | 1 | 3/5 | 3 |
| Nov 1–15 | 4 | 0 | 1/6 | 1 |
| Nov 16–30 | 3 | 1 | 2/6 | 1 |
| Dec 1–19 | 4 | 0 | 4/5 | 4 |
| Total | 15 | 2 | 10/22 | 9 |

In the original logs 3 of 20 matched Potential Comet posts had an
actionable decision before the post. Comparing report IDs, two of the
three also appear in the ten above. On Nov 2 the earlier decision in
the logs matched a CCOR-1 report. The replay flagged the object earlier
still, but matched the CCOR-2 known entry. The table below times the
eight additional opportunities. There are no delivery receipts for
either run.

Each row used a fresh output directory, `--as-of --mirrored` and the
settings above. The replay checked local arrivals every five seconds
between feed polls. Its clock excluded processing time. The original
logs span several watcher versions. The scorer also listed 17 unmatched
Kreutz reports in the replay and 21 in the original logs, including one
late post in each. Reports can overlap, and the replay skipped 43
windows that spanned data gaps and one that lacked stars for alignment.
These totals describe this archive. They cannot give a discovery rate.

As a regression check, all 48 CCOR-1 candidate files from July 17–24,
2025 matched the original run byte for byte. At threshold 6 the
eight-frame search recovered all eight confirmed comets and the
four-frame search recovered seven.

### Time to inspect eight examples

These short replays use `--mirrored --elapsed` and rebuild the most
recent maps from the raw exposures. Times are UTC in 2026. File time
is the last exposure's local arrival. Review time includes the search
and making the inspection pictures. The last column is the time between
the review decision and the first matched Potential Comet post.

| Date and first reporter | Last exposure | File time | Review time | First post | Time to inspect |
|---|---:|---:|---:|---:|---:|
| Oct 24 Cerati | 09:15 | 09:31:12 | 09:31:31 | 09:46:21 | 14m 50s |
| Oct 25 Cerati | 08:00 | 08:17:25 | 08:17:43 | 08:54:50 | 37m 07s |
| Nov 7 Yang | 11:30 | 11:45:05 | 11:45:18 | 12:55:38 | 1h 10m 20s |
| Nov 22 NEW USER | 01:15 | 01:30:30 | 01:30:43 | 02:25:02 | 54m 19s |
| Dec 5 Stark | 00:00 | 00:21:09 | 00:21:19 | 00:30:18 | 8m 59s |
| Dec 14 Barraclough | 15:15 | 15:30:41 | 15:30:54 | 15:37:05 | 6m 11s |
| Dec 17 Yang | 10:30 | 10:46:09 | 10:46:25 | 14:19:25 | 3h 33m |
| Dec 18 Banach | 05:45 | 06:01:07 | 06:01:18 | 06:05:49 | 4m 31s |

Six of these cases helped set the rules. Oct 25 and Nov 7 were
timed after the longer replays turned them up. These examples
show how much time there could be for a look. They cannot estimate
the fraction of comets caught.
The file times include the original feed delay. A live report lookup,
notification delivery and opening the viewer would take additional
time. Even on this machine the processing time varies with load.

The Dec 18 case is particularly useful for practice. The early window
and four preceding exposures supported a line which passed within 1.4
pixels of all five reported positions, including three follow-up points.
The review includes predicted positions for orientation. Use the fixed
field to check for a moving spot independently.

### November 19 across three cameras

The score lists the November 19 CCOR-2 review as unmatched. The last
exposure, 23:15, landed at 23:27:34. With recent maps rebuilt and
processing time included the prompt was ready at 23:27:49. The eight
search frames scored 5.1. The peak-removed stack including four
earlier exposures gave z 3.6. The original search needed 6.

A compact spot also appears in a stack of the next 22 frames through
04:45, just two pixels from the trial orbit fitted to the initial
search path. A [Kreutz candidate reported on C2](https://sungrazer.nrl.navy.mil/report/reportnu20261217025309)
on December 17 has 11 points from November 20, 07:12–09:48.
One shared template fits the CCOR-2 path and C2 measurements within
2.4 and 3.6 pixels RMS respectively. The CCOR-2 path consists of
predictions from one line, so its samples share one fitted velocity.
On CCOR-1, which had no part in that fit, stacks over the initial 12
frames and the following 21 both peak two pixels right and two down
within a five-pixel search box. The second peak is weak. The match
is plausible but remains unconfirmed.

On C2 the data had a 4h 24m gap before 03:24. The object ranked
second, second and first in the archived 08:00, 08:12 and 08:24
windows. Only 17 to 19 exposures preceded them after the gap.
The live search requires 21 for a fresh background and four-frame
window. The first eligible window ended at 09:12, after the brightest
part. The frames in the report reached disk at 17:03–17:15.

### Checks against earlier reports

A second sighting of a real object can look like a discovery. For
example, a strong Nov 3 02:15 orbit track would have paged at 04:02.
The earlier position match runs out after 12 hours and the original
orbit family fits that track poorly. One expanded trial fits both the
track and Yang's Nov 2 first post to 6.37 pixels, compared with more
than 60 pixels for the other nearby comet. A quadratic fitted through
the two search detections around noon and 02:15 also held up on 46
intervening exposures, z 9.4 after dropping the peak, above 200 offsets.

The watcher now points out a possible repeat in this situation. The
hint uses one shared trial across the two arcs, up to three positions
per arc. It cannot mark the object as known, silence the page or earn
credit for a match in the score. A person still has to check the earlier
report.

For a loose sky match, the CCOR-2 score and dashboard require the
other camera's last observation to fall within 12 hours of the track.
Without this limit the Nov 3 example also matched an unrelated C2
report with a last point at 19:00, nearly 17 hours later.
The best shared trial missed its two C2
positions by about 278 pixels RMS. The C2 sighting at 05:36–05:48
fits to about 7 pixels and was posted as Known Comet Now Entering.
It earns no discovery credit. Direct position and orbit matches
continue to take precedence.

A similar caveat applies to miss counts. The Dec 15 01:45 post appears
to continue Barraclough's Dec 14 15:37 object. Their two arcs fit a
shared trial to 3.56 pixels. A path through the endpoints stacked to
z 6.5 on 31 intervening exposures. The score leaves this possible
duplicate visible when there are no shared measurements or firm match.
Another report posted on Dec 8 referred to Dec 1 exposures.

### Were the frames for the remaining misses available in time?

Yes for all 16 unmatched CCOR-2 posts filed within a day of the last
reported exposure. By the original file timestamps, all their reported
frames and all eight exposures ending at the last reported point were
on disk before the post. The median margin from the last file in that
window was 20m 11s. The shortest was 5m 29s. This excludes the Dec 8
late post. Faster polling alone would leave these misses unexplained.

In those 16 windows the two strongest spots look like later sightings
of earlier objects. For each pair below, one trial orbit was fitted to
the two reports. Only exposures strictly between their arcs went into
the check for continued motion. Both stacks beat all 200 nearby paths
after each dropped its brightest exposure.

| Earlier CCOR-2 points | Later CCOR-2 points | Shared orbit RMS | Frames in between | Stack z |
|---|---|---:|---:|---:|
| Oct 26 Wage 21:45–22:45 | Oct 27 Banach 02:45–03:15 | 1.19 px | 15 | 11.0 |
| Nov 7 Yang 09:45–11:15 | Nov 7 Kaszczyk 20:15–20:45 | 1.27 px | 35 | 10.3 |

The October track was already associated with Wage's earlier CCOR-1
report. On Nov 7 the watcher selected the earlier track for review at
11:45 UTC. These are likely repeats. The score leaves both posts
unmatched because the original detections did not overlap their arcs.

With the reported positions supplied, the best eight-frame scores in
the remaining 14 windows were all at most 5.14 using the velocity scan
described below. Only three beat every local control. On Nov 26 at
12:45 the best score was 4.92. On Nov 28 at 13:45 and Dec 11 at 10:30
it reached 5.01 and 5.11. Other peaks had pushed the main search
cutoffs in those two windows to 6.1 and 6.4.

### Checking five later exposures on C2

On Dec 12 the C2 search saw three peaks at 09:12, 09:24 and 09:36 UTC.
They ranked 17th, second and eighth. The first scored 5.82 against a
window cutoff of 5.98. The search kept only two of the three detections.
The new [C2 visual check](../README.md#early-visual-review-on-lasco-c2)
fits a line through all three and tests the next five exposures along
that line. The original five usable frames gave z 4.4 after removing the
brightest. The five new frames through 11:36 gave z 3.8 after separately
removing their brightest. Each stack beat all 200 nearby paths.

In a replay with the original arrival times the prompt was ready at
12:32 UTC. Recomputing recent maps from 08:36 with processing time
included put it at 12:33:23, about 2h 15m before the 14:48:01 Potential
Comet post. Restarting the watcher after the prompt produced no repeat.
The post had no group assigned. The object remains unconfirmed in
this archive. The fixed field with SOHO click
coordinates is in
`data/replay/review-20261220/c2-1212-final/shortlist/20261212T0936_217_932.html`.

Across 5,140 archived four-frame windows from Oct 24 through Dec 19,
52 triples met the rank and link criteria. Eight passed the motion,
lane and first stack checks. Two also passed on the five later exposures.
Only those two required following up with arrival-time replays. On
Nov 21 the main search was already following the object, later posted
as Known Comet Now Entering. On Dec 12 the replay selected the one
additional REVIEW. A separate Nov 6 control stayed quiet on a track
already reported by Banach. This screen uses archived search peaks
and helped set the thresholds. We need an independent sample to
estimate the future alert rate.

### What still hides in the noise

For twelve December reports, `scripts/faint-probe.py` compared the live
map with alternative filters and star handling. The table shows seven
unmatched cases. Here the eight-frame window ends on the **last frame
available before the post**, sometimes later than the reported points.
The scan takes the best score within three pixels of the fitted line,
allowing up to one pixel per frame of velocity adjustment on each axis
in half-pixel steps. Each of 771 off-track cells gets the same velocity
search. These scores differ from the peak-removed z used for review.
The report supplied a location for this diagnostic only.

| Last reported exposure UTC | Window end UTC | Best live-map stack | Best control | Fraction of controls at least as high |
|---|---|---:|---:|---:|
| Dec 3 10:30 | 10:30 | 2.8 | 4.2 | 25.6% |
| Dec 6 19:00 | 19:00 | 2.5 | 4.3 | 53.8% |
| Dec 7 06:15 | 06:30 | 3.0 | 4.8 | 28.0% |
| Dec 11 10:30 | 10:45 | 4.5 | 5.3 | 0.8% |
| Dec 15 12:15 | 13:00 | 1.5 | 4.2 | 89.4% |
| Dec 15 18:15 | 18:30 | 3.9 | 4.3 | 0.6% |
| Dec 15 23:30 | 23:30 | 3.5 | 4.4 | 5.7% |

The Dec 11 and late Dec 15 Ruan positions are also close to the inner
corona. The Dec 15 18:15 case is interesting, but even in its small box
there are stronger unrelated peaks. These examples give little reason
to lower the main threshold globally. The data do not establish how
anyone else found a candidate, or which reports will be confirmed.
