# kreutz

Finds faint moving objects, mostly Kreutz-group sungrazing comets, in images
from CCOR-1, the coronagraph on NOAA's GOES-19 weather satellite. It searches
the NOAA archive, watches the real-time feed, and checks what it finds against
the reports on NASA/NRL's [Sungrazer Project](https://sungrazer.nrl.navy.mil/).

It is a candidate finder, not a reporter. Everything it flags is meant to be
looked at by a person before anyone tells Sungrazer about it.

## How it works

CCOR-1 publishes a 2048x1920 calibrated frame every 15 minutes. For each
window of the last N frames:

1. **Background.** Subtract the median of the previous 16 frames (past only,
   as a real-time system would have), skipping the most recent so a slow
   object doesn't subtract itself out.
2. **Stars.** Stars drift about 2 px/frame, non-uniformly (plate scale and the
   satellite's orbit). Each pair of frames is aligned by matching a few hundred
   stars, a star model is built from 8 aligned past frames and subtracted, and
   confirmed stars are masked.
3. **Point filter.** A difference-of-Gaussians filter keeps point sources and
   cancels diffuse coronal structure; the result is divided by a local noise
   estimate to give a significance map per frame.
4. **Shift-and-stack.** For each of ~1,900 trial velocities, shift the N maps
   back along that motion and sum. An object moving at that velocity adds up
   (signal x N, noise x sqrt N). Each frame is clipped first so one hot pixel
   can't make a track. Position and velocity priors come from reported Kreutz
   tracks.
5. **Linking and vetting.** A detection has to recur in consecutive windows
   where its velocity predicts, show up in most frames of each window, and
   move. It is then followed through the raw frames to make sure it isn't a
   star, and in the archive checked for persistence: does it keep going in the
   frames after, compared with parallel control paths in the same frames?

`kreutz/lane.py` is a faster, deeper variant: Kreutz comets all enter the
field along one lane, so a flow field built from observed tracks gives the
expected velocity at each pixel, and the stack can follow the comet's
acceleration over 16 frames.

`kreutz/orbitsearch.py` goes a step further on the CCOR instruments. Every
Kreutz comet is on nearly the same orbit, so the trials are orbits: a small
family of node values, and every perihelion time that puts the comet in
the frame, each projected through the frame's WCS. That is a few hundred
thousand trials against the full search's 760 million, and the predicted
path curves and speeds up with the comet, so long windows don't smear.
`kreutz.run --orbit` runs it over the archive; the watcher adds it to
every window with `--orbit-threshold`.
CCOR-2 stacks 171 templates, including the original 45. The additional
trials vary the node, inclination and perihelion distance to cover the
November and December 2026 tracks. The orbit stacks and the optional
review check use the wider grid. The search sector and report matcher
keep their own calibration.

Coordinates throughout are Sungrazer report coordinates (x right, y down from
the top of the displayed image, pixels per 15-minute frame) so results compare
directly with reports. The Sun's center comes from each frame's WCS, at
(1006, 957) in these coordinates; the WCS reference pixel is 40 px from it
and is not the Sun.

## Running it

Everything runs in Docker. `data/` is bind-mounted into the container as
`/data` and holds frames, reports, run output and vetting images; it is not
checked in. Frames are about 880 MB per day. The optional settings (an
ntfy topic for pages, the CPU cap, the web port) go in `.env`; copy
`.env.example` and fill in what you use.

```
docker compose build
docker compose run --rm kreutz kreutz.fetch 2025-07-16 2025-07-24     # frames from NOAA NCEI
docker compose run --rm kreutz kreutz.reports 2025-07-01 2025-08-31   # Sungrazer reports
docker compose run --rm kreutz kreutz.run 2025-07-17 --n 8            # search one day
docker compose run --rm kreutz kreutz.evaluate /data/runs/n8/20250717*.jsonl
```

### CCOR-2

`KREUTZ_INSTRUMENT=ccor2` points every command at CCOR-2, the coronagraph
on SWFO-L1 at the Sun-Earth L1 point, instead of CCOR-1 (the default; see
`kreutz/instrument.py`). Its frames are the same size, cadence and units,
so the detector runs on them, and they go to `data/ccor2/l1a/`
while its runs, cache and live state get a `-ccor2` suffix, so both
instruments share one checkout and one `data/`. What doesn't carry over
is everything measured on CCOR-1. The search sector (`instrument.py`) is
CCOR-2's own: the lower right of the Sun rather than the right. The lane
swings right round the Sun over a year (CCOR-1's reports: -11 degrees in
September, -50 in November, -124 in December, -168 in March), so on both
CCORs, as on LASCO, the search sector and the lane field come from the
season's samples (`season_days` in `instrument.py`, `lane.season_sector`):
the samples file's archive-search tracks (`kreutz.lanesamples` over archive
runs, saved as `kreutz/lane-samples-ccor2.json`; `kreutz.live` and `--lane`
refuse to run without one), topped up with the points of every Kreutz
report newer than the file's last sample (`lanesamples.from_reports`, from
`data/reports`, which the audit loop refreshes from the site once a day).
A fixed sector went stale: CCOR-2's, from the Jul-Oct 2026 reports at
-37 degrees, never searched where Banach's comet of 2026-11-09 came in at
-65. The sector is the samples' spread plus 15 degrees either side, so
below the lane the stray-light striping near the bottom edge, which stacks
into tracks, is partly inside it; the line gate holds those. The SWPC feed carries CCOR-2 at level 1A only and NOAA's
archive has none yet, so the feed's rolling ~30 days are the only frames;
`kreutz.sync --loop` keeps them from aging out. Level 1A isn't cleaned of
particle hits, and at L1 there are many (five times CCOR-1's count of
blobs above 5 sigma in a frame), so `frames.cosmic_rays` takes out pixels
far above the local noise and sharper than the PSF before the point
filter; that brought one window's candidates from 284 to 18. Two more
1A quirks each made a class of slow false tracks on the Oct 16, 2026
test day: bright stars leave a ring of residue at 4-8 px after the star
model (the star mask is 10 px there, not 4), and the detector's dark
defects wander a few pixels from frame to frame on the 1A grid, so they
don't cancel against the background; `frames.fill_dark` replaces them
with the local median in every raw frame, and `frames.dark_blotches`
masks the wide ones (15 px and more) that a median fill can't reach.

```
KREUTZ_INSTRUMENT=ccor2 docker compose run --rm -d kreutz kreutz.sync --loop
```

### LASCO C2 and C3 (in progress, issue #53)

`KREUTZ_INSTRUMENT=c2` (or `c3`) works on SOHO's LASCO coronagraphs.
Their level 0.5 frames come from NASA (`kreutz/lasco.py`): the last ~10
days a few minutes behind, the archive from 2000 on about three weeks
behind, so `kreutz.fetch` and `kreutz.sync` both work. Only the ~12-minute
synoptic sequence is taken, stored as `data/c2/l05/.../C2_05_<time>_<seq>.fts`,
and every frame is loaded bias-subtracted, per second of exposure, and
rotated to solar north up: SOHO's roll flips by 180 degrees every few
months and wanders up to 7 degrees in between. Sungrazer's LASCO
positions are not on that frame: they're measured on the picture as SOHO
shows it, with the flip taken out and the rest of the roll left in, and
`evaluate.lasco_rolled_to_report` turns them into ours (everyone's but
our own; `scripts/roll-check.py` is the evidence).

What differs from CCOR, all from `instrument.py`:

- Cadence 12 minutes, and frames are stacked at their true time offsets
  (LASCO runs at 10.6 minutes for hours at a time); windows may miss two
  frames, since SOHO skips two in a row several times a day.
- The search stays 14 px from the frame edge, not 30 (LASCO's edges are
  as quiet as the middle, and C2's comets enter across the right edge at
  up to 20 px/frame), and C2 searches up to 24 px/frame.
- Where Kreutz comets come in swings through the year (C3: lower right at
  -40 degrees in Aug-Oct, lower left at -141 in Feb-Apr), so the lane and
  the search sector are the season's: `lane.season_samples` takes the
  samples within 15 days of the date in any year (more where they're
  thin). The lanes, `kreutz/lane-samples-c2.json` and `-c3.json`, are
  built from the 2024-2026 reports with `kreutz.lanesamples --from-reports`.
- Stars are used and masked down to 200 px (C2) and 100 px (C3) from the
  Sun, with an 8 px mask. C2's small field rarely has 20 stars bright
  enough to align on among its particle hits, so its star drift is the
  Sun's motion along the ecliptic (`lasco.star_drift`; on C3, where the
  stars can be measured, the two agree to 2%).

On the test days (C2 2026-09-16, C3 2026-09-15) the 4-frame lane search
found every reported Kreutz comet bright enough to see, with no
unexplained tracks at 5.5 sigma; C3's caught a Potential Comet 2.3 hours
before it was posted.

```
KREUTZ_INSTRUMENT=c3 docker compose run --rm kreutz kreutz.fetch 2026-09-14 2026-09-15
KREUTZ_INSTRUMENT=c3 docker compose run --rm kreutz kreutz.run 2026-09-14T18:00 2026-09-15T18:00 --n 4 --lane
```

Modules, each with usage in its docstring:

| module | what it does |
|---|---|
| `kreutz.fetch` | download archived frames from NCEI |
| `kreutz.reports` | scrape Sungrazer reports into `data/reports/` |
| `kreutz.run` | search every window in a span; `--lane` for the lane search, `--orbit` for the orbit search |
| `kreutz.evaluate` | score a run against reports: what would have been found, and how early |
| `kreutz.shortlist` | archive run to a persistence-ranked list of unexplained tracks |
| `kreutz.look` | strip of crops along a hypothesized track, for vetting by eye |
| `kreutz.sheet` | contact sheets of those strips for a candidate list |
| `kreutz.weekly` | collate a span's runs into shortlist, sheets and summary |
| `kreutz.render` | follow one detection through the frames; write the aligned cutouts as FITS cubes, the track, and a quick-look preview |
| `kreutz.style` | pictures from a render's FITS cubes in a named preset (reference styles, copy and change) |
| `kreutz.live` | watch the SWPC real-time feed; alert on unreported candidates and keep going |
| `kreutz.score` | table of the live alerts against the reports that appeared: our lead or lag |
| `kreutz.audit` | the other way round: reports the watcher missed, vetoed, or alerted on and then dropped, when we had each against its reporter, and alerts that came to nothing; `--loop --digest HH:MM` runs it for every watcher and writes a daily digest to `data/audit-digest.txt` |
| `kreutz.report` | measure an object frame by frame and print the block Sungrazer's report form takes |
| `kreutz.notify` | post an alert or confirmation to an ntfy topic (the watcher's `--notify`) |
| `kreutz.page` | write the one status page over every instrument's watcher, `data/index.html`, and `data/mark.html`, a frame player for circling things in a render (`mark.html?dir=render-ccor2/<name>/style-soft/field`) |
| `kreutz.comets` | write the watcher's archive of past comets, `comets.json` in its live directory, for the status page's Comets tab (the audit loop does it every half hour) |
| `kreutz.verdict` | a person's verdict on one alert: `NAME not-comet "why"` takes a false comet off the Comets tab, `NAME restore` puts it back (both kept in `log.jsonl`) |
| `kreutz.sync` | pull everything on the instrument's real-time feed to disk, beyond the hours the watcher needs (`--loop` to keep up) |
| `kreutz.lanesamples` | lane samples for `lane.py` from archive runs: the windows of tracks matching the instrument's Kreutz reports |

The rest of the package is what those import:

| module | what it does |
|---|---|
| `kreutz.instrument` | everything that depends on which coronagraph: directories, feeds, sector, lane file, masks |
| `kreutz.frames` | frames as background-subtracted, star-subtracted significance maps; the coordinate conventions |
| `kreutz.search` | the full shift-and-stack search over every velocity |
| `kreutz.lane` | the Kreutz flow field and the lane-constrained search |
| `kreutz.orbit`, `kreutz.orbitsearch` | where a Kreutz orbit puts a comet in a frame, fitting one to a track, and the orbit-constrained search |
| `kreutz.vet` | second look at a fired track in the raw frames: star, stationary, ghost, line |
| `kreutz.persist` | archive only: does a track keep going in the frames after it fired? |
| `kreutz.lasco` | LASCO frame listing, download and loading |
| `kreutz/status.html`, `kreutz/mark.html` | the status page and the frame player that `kreutz.page` installs into `data/` |

### Pictures

```
docker compose run --rm kreutz kreutz.render 2026-09-16T01:45 1953 1126 -9 -1.5 --name sep16
docker compose run --rm kreutz kreutz.style /data/render/sep16 --preset tintype
```

`kreutz.render` follows the object forward and back through the frames until
it is lost, across data gaps, and writes `data/render/<name>/`: `track.json`,
`cutouts.fits` (raw and background-subtracted crops aligned on the object, the
field region it crosses, a shift-and-stack along its motion, and the track as
a table) and a plain `preview.gif`. The FITS data is unfiltered and
unstretched; it is the product.

`kreutz.style` turns those cubes into a crop animation (object held still,
stars sliding past), a field animation, PNG frames and a still, in one of a
few reference presets. Styling is a matter of taste, so the presets are
starting points to copy, not the project's opinion.

### Live

```
docker compose run --rm -d kreutz kreutz.live --n 8 --threshold 6.0 --orbit-threshold 6.0 --notify "python -m kreutz.notify" --render
```

polls NOAA's real-time feed, searches each new window, and when a track
fires that isn't a star and isn't already reported, writes
`data/live/alerts/<time>_<x>_<y>.json` and `.gif`, appends to
`data/live/log.jsonl`, and keeps watching. It then measures the object in
each new frame; once it has held for five frames, a second "confirmed" file
is written with the report block ready for Sungrazer's form.

**Pages.** With `--notify "python -m kreutz.notify"` and `NTFY_TOPIC` set in
`.env`, the watcher pages an ntfy topic, and the title says what to do:

- `REPORT` (urgent): an unreported candidate the tool is sure of. The page
  carries the evidence (the stack, the gates, frames held, whether anyone
  has reported anything nearby) and the positions in Sungrazer's form
  layout, so it can be filed from a phone. It comes when the candidate's
  stack reads real (below), when the follow-up has measured it in five
  frames on a straight line (`confirmed`), or when the search or the
  follow-up has held it `HELD_WINDOWS` (6) windows after the alert with a
  positive stack. A candidate the orbit or line gate held at the alert
  still pages REPORT once the search has held it that long with a stack
  that reads real: those gates are for three-window coincidences, which
  don't persist (the comet of 2026-11-09 01:45 fit no family orbit and
  stacked to z 31 over the morning). One REPORT per object; a confirmation
  after it is a quiet page with the measured block.
- A candidate with a weak stack stays silent by default. On CCOR-2,
  `--review-pages` selects some of these for a visual check. Follow-up
  can still produce a REPORT.
- Nothing for a comet matched to somebody's report in the same instrument,
  at any stage; the status page shows it with the report. On LASCO that
  includes a comet one of our other watchers saw at the same place on the
  sky at about the same time, matched to a report there ("by sky"): Ruan's
  CCOR-2 comet entering C2 on 2026-11-15 had paged "confirmed, unlikely
  Kreutz".
- Nothing for a candidate held by a gate (below) until it's confirmed, and
  then a quiet page saying why it was held, unless the orbit search found it.

The stack (`kreutz/stackcheck.py`) is what settled every live candidate by
hand before this: the significance maps added along the object's path and
compared with the same sum along 200 offset copies of the path, as a
z-score. It starts at the alert over the alert's own frames and grows
with each frame the follow-up looks at, at the measured position, else
the search chain's, else the predicted one. `scripts/stack-calibrate.py`
ran it over every alert of 2026-10-23..11-08 (`data/calib/`): along the
alert's own line, no false CCOR alert that passed the gates stacked past
6.3 while real ones ran 3 to 50, so `REAL_Z` is 8 on CCOR; C2's and C3's
false alerts stacked to 13.8 (stars and movers their gates let through),
so 15 there. The faint real comets stacked 3 to 6, no better than the false
alerts, which is why persistence is the other way to REPORT: every false
alert that passed the gates in that span was never seen again after its
alert frame, while the faint real ones were held by the search for hours.
The status page shows each followed object's stack. `KREUTZ_URL` in `.env`
(where `data/` is served) makes a page open the watcher's status page when
tapped.

#### Early visual review on CCOR-2

For a GPU watcher with the full search, two orbit windows, a faint
shortlist and visual review enabled, use this launch command.

```sh
KREUTZ_INSTRUMENT=ccor2 docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -d kreutz kreutz.live --n 8 --threshold 6.0 --link-miss 1 --orbit-threshold 6.0 --orbit-long 16:7.0 --shortlist 5.0:4 --review-pages --notify "python -m kreutz.notify" --render
```

**REVIEW** asks for a visual check at normal priority. The first two GIF
panels show raw and filtered frames in UTC. Look for a compact spot
between the ticks as the background moves. The ticks are predictions in
report coordinates. The fixed panel aligns those same exposures, requires
at least 75% coverage at each pixel and drops each pixel's brightest
sample. A bright spot there needs checking in the individual frames.

On the dashboard, **Inspect frames** opens a fixed patch of sky without
ticks. Play it or step with the arrow keys. Switch between filtered
images, differences from the median of these frames, and raw frames.
Pause and click where you see the object. Each click gives the full
image coordinates for that exposure. Marks stay in the tab until a
reload. The viewer lives beside the GIF as a standalone HTML file and
works offline. Check current reports and verify the motion before filing.

The built-in notifier
[uploads the GIF to the configured ntfy server](https://docs.ntfy.sh/publish/#attach-local-file).
It falls back to text if the file is missing or the server rejects the
attachment. Omit `--review-pages` for the ordinary quiet shortlist.
Omit `--notify` to record the selections locally without sending.

- `--link-miss 1` lets a track survive one weak window. `--shortlist 5.0:4`
  lists tracks that reach four linked windows at the lower threshold,
  with their own GIFs in `data/live-ccor2/shortlist/`.
- A review needs motion within 130 pixels and normally 12 degrees of the
  lane, a compatible speed, a stack z of at least 3 after dropping the
  brightest frame, and no known match or outstanding report from another
  camera. The watcher checks for stars, stationary sources, ghosts and
  streaks. One trial orbit must fit the predicted path at the first,
  middle and last contributing exposures within 6 pixels RMS.
- For an eight-frame shortlist, two consecutive windows can qualify
  early if both score at least 5 with the same velocity and all nine
  exposures contribute. The stack uses a common velocity with a fitted
  intercept so rounding the endpoints does not change the slope.
- With the shortlist and `--orbit-threshold` enabled, review also tests
  two consecutive six-frame orbit stacks. Each must reach 5.5, one must
  reach 6, and all seven exposures must show signal. An orbit pair
  can use the usual 20-degree flow limit.
- Both pair checks require at least 1 in every frame of each window,
  a prediction error of at most 1.5 pixels between windows and a combined
  stack that beats all 200 offset paths. The overlapping windows share
  most of their frames. A pair can only request inspection. It never
  confirms a comet or supplies a report block.
- In a quiet window, an eight-frame peak scoring at least 5 but below
  the main threshold of 6 can qualify with **four earlier exposures**.
  At least seven of the eight samples must reach 1, and all must be
  positive. The same velocity must work over twelve consecutive frames
  with a peak of at least 1 within two pixels in each. The four earlier
  frames, the eight search frames and all twelve together must reach z
  of 1.5, 3 and 3.5 respectively. Each path loses its brightest sample
  separately in each test. Both the eight and twelve must beat all 200
  offset paths. The orbit tolerance tightens to 4 pixels RMS and the flow
  limit is 20 degrees. The log retains one detection and no report block.

The z scores compare a stack to nearby paths. Selection across many
positions and velocities makes them unsuitable as discovery probabilities.
The [60-day replay](notes/faint-comet-misses.md#how-often-the-watcher-would-ask-for-a-look)
selected 15 reviews. The notes also give processing times and examples
of faint objects the watcher missed.

Reviews are recorded on the alert or in `shortlist.jsonl`. A restart
resumes pending shortlist tracks with compatible settings. Catch-up
windows more than an hour behind the newest available image are searched
silently for REVIEW. An alert for a reviewed track can still trigger an
urgent REPORT.

On a main-search alert the watcher also looks for a possible second
sighting. A report from the same camera more than 12 and up to 36 hours
earlier may fit the same orbit template within 8 pixels RMS. The dashboard
links the earlier report for comparison. If this would have been an urgent
REPORT, the notifier sends the evidence and positions at normal priority
with **check earlier report**. This hint alone never assigns an identity
or silences a notification.

In this mode the watcher also checks the local frame directory every five
seconds between its usual two-minute feed polls. If a separate
`kreutz.sync` finishes downloading a frame first, the watcher can use it
immediately. This adds no feed requests. With no separate sync the watcher
still fetches its own frames. Neither path can help before a file arrives.

Review mode reuses up to 19 cleaned frames and 16 significance maps across
windows (525 MiB of image data on CCOR-2). It also reuses bright source
positions, checking the distance from the Sun again for each window.
Replacing a file invalidates its entry. The lower shortlist and main
threshold share a single velocity search while keeping their own candidate
lists.

#### Early visual review on LASCO C2

The four-frame C2 watcher has its own opt-in check. It can run without
the lower-threshold shortlist.

```sh
KREUTZ_INSTRUMENT=c2 docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -d kreutz kreutz.live --n 4 --threshold 5.5 --review-pages --notify "python -m kreutz.notify" --render
```

In a busy window the main search usually keeps only the ten strongest
peaks. If a peak in the next ten scores at least 5.5 and links to two
consecutive retained peaks, the watcher checks that path on **five more
exposures**. The path stays fixed. Each part needs signal on at least
five exposures and a stack z of at least 3 after dropping its brightest
sample. Each must also beat all 200 nearby paths. The track must be
within 40 pixels of the lane and 30 degrees of its flow.

A REVIEW shows when the added exposures end. The listed track position
is for the last search window, with solar north up. The GIF captions
and **Inspect frames** clicks use the pixels on SOHO's displayed image.
The five later frames can support visual inspection. They do not count
as a confirmation or supply a report block. See the
[C2 replay](notes/faint-comet-misses.md#checking-five-later-exposures-on-c2).

#### Page gates

A candidate that doesn't move like a sungrazer, pointed more than
20 degrees off straight at the Sun or slower than the instrument's floor (4
px/frame on CCOR-1, 2.5 on CCOR-2), is not paged until it's confirmed:
it's still written, followed, pictured and shown on the status page as
"not paged". Every real alert so far was within 14 degrees of sunward at
4 px/frame or more; the stray-light ghosts, lines and corner noise that
page scatter out to 90 degrees, and the satellite glint of 2026-10-21 was
24 off. (A gate on distance to the archived Kreutz tracks came first, and
the stream outgrew it: Ruan's comet of 2026-10-21 ran 273 px from the
nearest track and its first page was held back.) Two more holds are per
instrument: on CCOR-1 a page is held when the track fits no Kreutz family
orbit, and on CCOR-2 when a straight line runs through the track in its
own stack, which is how its recurring stray-light streak looks (it lies
along the lane and slides along itself, so it moves like a sungrazer).
A held track is followed like any other, and its confirmation pages in
full. C2 pages on distance from the Kreutz lane (40 px) instead of the
heading: its comets curve in toward the Sun, and four of its nine real
alerts of 2026-10-24..11-15 pointed 22-42 degrees off sunward, while all
nine ran within 30 px of the lane. CCOR-2 and C3 page on how far the
motion is off the Kreutz lane's flow at that spot (20 degrees) where a
lane sample is within 200 px, and on the heading farther out: their
comets' heading at the Sun drifts with the season (CCOR-2's went from
4-9 degrees in October to 25 on 2026-11-22, a new user's comet that was
held), while the lane, built from the last month's reports, follows it.
`scripts/flow-gate-check.py` replays an instrument's past alerts against
both tests.
With `--orbit-threshold T` the orbit-constrained search runs on every
window too, at threshold T; its candidates join the full search's and
are linked, vetted and followed with them. A track made only of orbit
candidates is marked `"found_by": "orbit"` in its files and, unless
`--orbit-pages` is given, isn't paged until it's confirmed.
A frame where only the
search's stacked chain holds an object, and nothing is measured, keeps
the follow-up alive but counts toward neither confirmation nor the report
block; an object is confirmed on a frame it was measured in. Its measured
frames have to lie on a straight line (`report.RESIDUAL_PER_FRAME`); one
frame off the line, where the measurement landed on a star or a noise peak
beside a faint comet, is left out of the line and of the report block, and
when that leaves fewer than five the decision waits a frame. Two frames
off the line, or a line no single frame bends, is rejected. With
`--render`, a confirmed object's cutouts and pictures are made in the
background under `data/render/`, and remade while it stays in view, so the
pictures grow with the passage: every 4 frames early on, then whenever the
passage has grown by a quarter (each render redoes the whole passage, so a
comet followed for 100 frames is remade about every 6 hours). Renders run
at the lowest CPU priority.
A comet somebody has already reported gets the same files, follow-up and
pictures. The watcher logs it as `reported` and keeps the notifier quiet.
Before anything is raised the track is vetted in the raw frames: dropped as
a star if it moves with the star drift, as stationary if it doesn't move,
as off-lane if its motion runs more than 45 degrees from the Kreutz
flow there, as a ghost if the same pixels rose and fell the same way at
this time yesterday (the eclipse-season stray light comes back daily),
and as a line if its brightest frame shows a streak rather than a point.
Over the 53 alerts of 2026-10-05..18 those two caught 14 false ones and
none of the real comets. A follow-up whose measured frames don't lie on a line, don't
move, or run against the lane is rejected instead of confirmed, and nothing
is sent or rendered for it.

The watcher saves its working state (`data/live/state.json`) after every
window and resumes from it on restart, so it doesn't re-search the span
and an object being followed keeps being measured and rendered.

After every window the watcher rewrites `data/live/status.json`: open chains,
what's being followed and at which stage (candidate at three windows,
confirmed at five frames), whether and by whom it's already reported, and
the last decisions (CCOR-2's watcher writes `data/live-ccor2/`). One static
page, `data/index.html`, shows every instrument's watcher together: it
reads `data/instruments.json` for the instruments and their live
directories, then each one's `status.json`. Every object carries an
instrument badge, and chips at the top narrow the page to one. The
watchers write the page and the list when they start, and `kreutz.page`
does it by hand. The old per-watcher `status.html` pages now redirect to it.

The page sorts what's followed by what the watcher has itself decided,
and leads with one line: whether there is anything to report.

- **Comets in view**: confirmed by the follow-up, paged REPORT, or
  matched to a report by where it is. Only an unreported one of these is
  orange.
- **Watching** and **Shortlist** show faint candidates. REVIEW marks
  those selected for a visual check. The top of the dashboard links to
  the animation and fixed field for an hour after selection, or until
  a matching report is found.
- **Held candidates**, folded away: held by a page gate, so never paged
  unless confirmed. Over 2026-10-24..12-05, 148 of 159 came to nothing
  (`scripts/alert-outcomes.py`), and each used to get the same orange
  UNREPORTED card as a comet.
- **Other decisions**, folded away: the vetoes (star, line, off-lane) and
  the candidates that faded or were rejected.

The **Comets** tab is every comet the watchers have had, since their logs
began: an alert the follow-up confirmed and didn't take back, or one
matched to a report by position, orbit or place on the sky, grouped by
report so a comet three cameras saw is one card. A card's picture opens
its animations, and the address then names the comet
(`index.html#ccor2:<alert name>`), so it can be sent to someone.
`kreutz.comets` writes each instrument's `comets.json` from its whole
`log.jsonl`; `kreutz.audit` calls it on every run, so beside the audit
loop the tab is at most half an hour behind, and a comet decided since
then is taken from `status.json`.
A card no Sungrazer report backs on any camera is marked "only we saw
it": the follow-up's confirmation is all there is, and it can confirm on a
star (CCOR-1, 2026-12-24) or a ghost. Look, and take a false one off:

```sh
KREUTZ_INSTRUMENT=ccor1 docker compose run --rm -T kreutz kreutz.verdict 20261224T2330_236_167 not-comet "a star coming out from behind the field stop"
```

The verdict is a record in `log.jsonl` ("by": "person", with the reason)
and `comets.json` is rewritten at once; `restore` undoes it. It changes
nothing the watcher does.

```
docker compose up -d web     # then http://localhost:8000/
```

The audit runs every half hour for every instrument with a watcher.
The daily digest writes verdicts and counts of accepted messages to
`data/audit-digest.txt`.

```sh
docker compose run --rm -d --name kreutz-audit kreutz kreutz.audit --loop --digest 13:00
```

Its lines go to `data/audit.log`. `scripts/watch.sh` is for a terminal:
it prints a line for each alert, confirmation, rejection, report match,
error or stopped container, flags a watcher whose `status.json` goes 45
minutes without an update, and runs the audit too (harmless alongside
the loop: a verdict is said once wherever it's first seen).

Apart from the early review checks above, chains under three windows appear only as a count.
With `--keep-days N`, frames and significance maps more than N days old are
deleted (about 1.6 GB a day otherwise accumulates); alerts, logs and renders
are kept, and a pruned day comes back with `kreutz.fetch`. Frames share a
directory with the archive fetcher, so use it only where nothing else keeps
frames there.
A CCOR-1 report claims a track that passes through its points, or along
their path extrapolated for up to 12 h either way, so a morning report
still claims the comet's track in the evening; a followed object is
re-matched against the latest reports every window, since the report of
a comet we're following usually arrives hours after our alert. On the
CCOR instruments a report from either of them is also matched by orbit:
one Kreutz orbit that fits the report's points and the track together
(`kreutz.orbitsearch.joint_rms`), which is how a comet first reported
from the other coronagraph is recognised. A track that fits no Kreutz
orbit is tried against the reports filed under the Marsden, Kracht and
Meyer groups the same way. LASCO's reports can't be matched by position
or orbit; a lane track while LASCO has a Kreutz comet in view counts as
that comet, where "in view" allows a day before our first sighting for
C3, which looks much farther out, and six hours for C2. The search stacks frames and
so holds a comet too faint for the follow-up's single-frame measurement;
a frame where the search still chains a followed object counts as seen,
and a chain that sits where a follow-up predicts its object is not
alerted again. `kreutz.score` later compares each alert with the reports
that appeared and prints the lead or lag in minutes. Submitting a report is
always a person's job.

#### How much time was there to inspect a candidate?

Use a local report archive covering the interval and later follow-up
reports. The time range is UTC with an exclusive end.

```sh
KREUTZ_INSTRUMENT=ccor2 docker compose run --rm -T kreutz kreutz.score --leads --since 2026-12-01 --until 2026-12-20
```

Positive minutes mean earlier than the first matched post. The table
shows detection, the first decision at each stage, and the first server
receipt for that stage. “From review alone” counts objects for which the
only actionable decision before the first post was a visual review.
`pages.jsonl` records successful requests from
`kreutz.notify`. A receipt can't tell when a phone displayed the message.
Older logs and replays have no receipts. The old `paged` field records
which gates passed. A silent candidate that fades can now be LOST in the
audit, while a visual check alone is REVIEW.

The decision fraction compares distinct matched first posts. The receipt
fraction only includes objects with receipts. For a CCOR-2 match based
on sky position alone, the other camera's last observation must be
within 12 hours of the track. Direct position and orbit matches take
precedence. Unmatched Kreutz reports can include duplicates and
observations in feed gaps. Late posts
have at least a day between the last reported exposure and the post.
An unmatched review is a cost to inspect and may still turn out to be
real. Use a continuous interval of at least a day for review rates.

To reproduce a decision offline, choose a fresh output directory. With
`--as-of` the replay uses local frame arrival times and only reports
published by each poll. The lane uses dated samples and reports from
before that UTC day. The default clock advances at each two-minute
poll. On CCOR-2 add `--mirrored` with
`--review-pages` to model a separate sync writing frames between
those polls. The watcher checks locally every five seconds. Add
`--elapsed` to either mode to count the processing time on your machine,
including startup. Cached maps can save considerable time. For a timing
test, use `--raw-from 2026-12-17T09:45` to rebuild maps from that exposure
onward. The replay reads older cached maps and writes new maps under its
own output directory. Use original file times. Replays cannot reproduce
report edits, network delays or delivery. They reject notification,
rendering and pruning options.

```sh
KREUTZ_INSTRUMENT=ccor2 docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -T -v "$PWD/scripts:/srv/scripts:ro" kreutz scripts.live-replay --as-of --mirrored --from 2026-12-17T09:00 --to 2026-12-17T14:22 --out /data/replay/dec17 --args "--n 8 --threshold 6.0 --link-miss 1 --orbit-threshold 6.0 --orbit-long 16:7.0 --shortlist 5.0:4 --review-pages"
```

```sh
KREUTZ_INSTRUMENT=ccor2 docker compose run --rm -T kreutz kreutz.score --leads --since 2026-12-17T09:00 --until 2026-12-17T14:22 --live-dir /data/replay/dec17
```

To compare the old and new orbit grids on the reports' positions alone,
run the coverage check. The RMS distance measures geometry. Brightness,
data gaps and vetting still determine whether a track fires.

```sh
KREUTZ_INSTRUMENT=ccor2 docker compose run --rm -T -v "$PWD/scripts:/srv/scripts:ro" kreutz scripts.orbit-coverage --since 2026-10-01 --until 2026-12-20
```

### A week at a time

```
scripts/weekly.sh            # the seven complete UTC days through yesterday
scripts/weekly.sh 2026-10-04 # the week ending before that date
```

fetches the frames and reports, runs the full search day by day and the lane
search over the span, and collates (`kreutz.weekly`) into
`data/weekly/<start>_<end>/`: a shortlist of every fired track, contact sheets
of the unexplained candidates and the brightest reported comets, and a
`summary.txt`. Add `--gpu` to use the GPU for the full search. Days already
searched are skipped, so it can be rerun.

`scripts/` also has the wrappers for longer jobs: `day.sh` (one day in three
parallel chunks), `archive.sh` and `archive-gpu.sh` (a span of days),
`lane.sh`, `benchmark.sh` (the July 2025 week below), `lane-honest.sh`
(the lane search with a lane built only from the reports before each
test day) and `stop.sh`.

The Python scripts in `scripts/` are diagnostics that import the package.
Each has its usage in its docstring; they run in a one-off container with
the scripts directory mounted:

```
docker compose run --rm -T -w /srv -e PYTHONPATH=/srv -v $PWD/scripts:/srv/scripts:ro --entrypoint python kreutz scripts/report-stack.py report_xx_20261024182048
```

- `threshold-replay.py`: replay archive runs through the watcher's alert rules at several thresholds, for how many pages a threshold costs
- `report-stack.py`, `orbit-miss.py`, `faint-probe.py`: is a reported comet in our significance maps at all, and if not, which processing step loses it
- `orbit-stack.py`, `faint-orbit-tie.py`: is a faint track real, and is it the same comet as a report
- `orbit-family.py`: fit orbits to rendered tracks, which is where `orbitsearch.py`'s family comes from
- `render-report.py`: render along a report's own points, for a comet too faint for `kreutz.render` to follow
- `line-probe.py`: score alerts for CCOR-2's stray-light streak
- `escape-check.py`: how fast reports and alerts cross the sky against the escape speed at their distance from the Sun, for `live.ESCAPE_MARGIN`
- `confirm-star-check.py`: how close each past confirmation's motion came to the star drift, for the follow-up's star test (`live.unlikely`, `vet.STAR_MATCH`)
- `orbit-coverage.py`: how closely the orbit search's templates fit each reported track's positions (or each rendered track's first eight measured ones, `--measured`), for the CCOR-2 family (`orbitsearch.search_family`)
- `season_frames.py`, `season_study.py`, `season_view.py`, `season_brief.py`: Kreutz comets through the year in real LASCO exposures, the approach swinging across the Sun with the season (`data/kreutz-seasons/`); see `scripts/seasons.md`
- `field-visitors.py`: the planets, the Moon (CCOR-1) and bright ecliptic stars crossing each field on the days we have frames, from the ephemeris alone (`--track BODY` for one passage)
- `moon-crossing.py`, `guest-pass.sh`, `moon-pass.sh`: close-up animations of a bright crossing, with each body ticked and named (`--mark`), a rolling background, or the Moon's disk exposed on its own
- `jupiter-moons.py`: whether Jupiter's Galilean moons show along the planet's path in a render of it
- `visitor-track.py`, `visitor-fit.py`: follow one bright point through LASCO frames from a seed position, then fit its motion near the camera (coasting past SOHO, or pushed)
- `ccor2-hot-pixels.py`: CCOR-2 detector pixels that stand above their neighbours frame after frame, whatever the sky does
- `cme-scan.py`: when the corona was busiest, day by day over the frames on disk (running-difference brightening merged into events)

Containers are CPU-capped (`KREUTZ_CPUS`, default 1.5) with single-threaded
numeric libraries, so several can run side by side at a predictable load. The
GPU path is opt-in and much faster for the full search:

```
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm kreutz kreutz.run 2025-07-17 --n 8
```

## Results so far

On a benchmark week (July 17-24, 2025, eight confirmed CCOR-1 comets) the
detector found all eight. Six it had before the human report was posted,
by 17 minutes to 4.5 hours; two it found late, 85 and 116 minutes after
the report. Over a two-month archive search it found every bright Kreutz
comet that hunters reported, plus a planet, and no unreported comet.
On the live feed it has flagged a real comet 30 minutes after it entered the
field; a hunter had already reported it from another coronagraph.

Sungrazer's rules are at https://sungrazer.nrl.navy.mil/. Reports there must
be made by the person who found and measured the object.

## Tests

`scripts/test.sh` runs lint and the unit tests in the container; CI runs
the same on every push, plus an import of every module. Those cover the bookkeeping (coordinates, window
and linking rules, report parsing and conversion) on synthetic inputs. The
detector itself is tested by the July 2025 benchmark, `scripts/benchmark.sh`,
run by hand whenever it changes, and that's where the numbers above come
from.

## License

MIT, see `LICENSE`.
