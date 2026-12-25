# Kreutz through the year

For a quick introduction, [watch three comets side by side](http://127.0.0.1:8000/kreutz-seasons/brief.html).
To rebuild this page from the existing viewer, including a preview with the
three example dates, run the following offline command from the repo root.

```sh
python3 -m scripts.season_brief
```

Open [the seasonal viewer](http://127.0.0.1:8000/kreutz-seasons/) with the
project web service running, or open `data/kreutz-seasons/index.html` directly.
The images and controls are self-contained. The original FITS, report and
[CSV](http://127.0.0.1:8000/kreutz-seasons/measurements.csv) links use the
surrounding data directory or public sites.

**Play year** goes from January to December. It shows six exposures from
one date per month and leaves gaps visible. A month change jumps to another
observation. To inspect a different example, select an individual month
and date. The address includes that selection. Choose **Exposure** and turn
off **Track guide** to inspect the underlying intensity images. Use the
thumbnails to stop playback on any of the six frames.

## Reading the pattern

The chart counts distinct UTC observation days for each camera. The muted
bar gives the number of days with a measurable report. The colored portion
counts those with at least one moving source that passed the test. The number
above the bar is that second count. The same comet can span multiple days or
cameras, and multiple comets on the same day count once. Compare the cameras
separately. C3 covers a much larger angle per pixel.

The wide field is the third real exposure of the selected sequence. The
background has a radial contrast stretch, and the circle estimates the Sun’s
size behind the occulter. Lines are short fits at actual observation times,
each ending in a dot for the selected month. Different days have different
detector orientations. The images share a solar-north-up coordinate system
so another date's line may appear outside the selected exposure. The box
shows the fixed field of the six-frame player. The month tiles show the
southern portion of the representative exposure and the measured paths
for that month. There are no interpolated days or simulated comet pixels.

These are **targeted recoveries of reported motion**. This sample depends on
what observers reported, which instruments they used, the availability of
standard exposures, and the recovery threshold. It cannot give the intrinsic
comet arrival rate or the live search's recall. Some real comets are too faint
to pass. A moving source also does not establish an orbit or family.
The historical [SOHO survey, figure 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC5454226/)
and [Knight et al.](https://www2.lowell.edu/users/knight/docs/knightetal2010.pdf)
give context for the seasonal viewing geometry. No orbital or seasonal
template is used here.

## Reproducing the study

Run from the repository root with the project image and a populated
`data/reports/` archive. Nothing below starts or updates the watchers.
All study output goes under `data/kreutz-seasons/`.

1. Freeze the report selection in `sources/sample.json` on the first run.
   Prefer local standard LASCO frames. With `--fetch`, get missing day
   listings and the header and pixel rows needed for each crop from the
   [NASA Level 0.5 archive](https://umbra.nascom.nasa.gov/pub/lasco_level05/).
   Running again resumes completed sets. Check the output for transfer
   errors and retry those before scoring. A gap in the archive can remain.

   ```sh
   docker compose run --rm -T -v "$PWD/scripts:/srv/scripts:ro" kreutz scripts.season_frames --fetch
   ```

2. Measure the sequences and write one result per report to `scores/`.
   Use `--redo` after changing the scoring code.

   ```sh
   docker compose run --rm -T -v "$PWD/scripts:/srv/scripts:ro" kreutz scripts.season_study --redo
   ```

3. Build the viewer and `measurements.csv`. With `--fetch`, this also reads
   missing full locator frames and the NRL confirmation lists. It checks
   the locator against the saved native detector pixels before rendering.
   Once cached, both fetch flags may be omitted.

   ```sh
   docker compose run --rm -T -v "$PWD/scripts:/srv/scripts:ro" kreutz scripts.season_view --fetch
   ```

For an in-progress preview, score with `--ready` and build with `--partial`.
This writes `preview.html` with a warning. A preview may lack wide fields
when built without fetching. The final builder requires one result for
every report and a wide image for each displayed day.

## Selection and processing

- The study covers **2024-01-01 through 2026-12-20 UTC**, inclusive. The
  window allows two days for new posts before the December 2026 snapshot.
  The input is unique published C2 or C3 reports tagged Kreutz with kind
  *Potential Comet* or *Known Comet Now Entering*, two distinct times, no
  withdrawal found by the project's retraction logic, and a post between
  zero and 48 hours after the first observation. It uses the project's
  midnight, backdating and LASCO roll conventions.
- The first standard 1024 by 1024 exposure must be within five minutes
  of the reported start. We take the closest one, then five more separated
  by at least six minutes within 110 minutes of the first. The C2 filter
  is orange and C3 is clear, both without a polarizer. Each manifest in
  `sources/c2/` or `sources/c3/` records exact times and filenames. Each
  compressed array stores an unchanged 248 by 248 detector crop, its origin
  and the FITS header. These are independent of the live image cache.
- The common sky grid uses the project's solar-north-up convention with
  x increasing rightward and y increasing down. Subtract the header offset,
  divide by exposure time and bilinearly resample. In the enhanced view,
  remove the broad background with a difference of Gaussians (1 and 3.7 px),
  subtract a temporal median aligned on star drift, then divide by a local
  residual scale. Each display mode has one stretch across its six frames.
- Fit a line to the first two hours of report positions, extending the fit
  to the second distinct time when necessary. Try starting points within
  four pixels and a 7 by 7 velocity grid spaced by 0.5 px (C2) or 0.25 px
  (C3) per 12 minutes. Require at least four pixels of displacement relative
  to both the Sun and the stars. Use actual elapsed times throughout.
- An eligible trial needs at least five valid pixels across the six frames.
  Clip residuals to the interval from −5 to 8 and treat missing pixels as
  zero. Drop the largest value, sum the remaining five, then divide by
  the square root of five. Use the strongest track, breaking ties by the
  median unclipped signal. This score has no Gaussian probability interpretation.
- Require a score of at least 5.5 and at least four samples at or above 1.5.
  Require the score to exceed every valid comparison score in an 11 by 11
  grid of offsets spaced by 14 pixels around the reported position. The
  central track is excluded from the controls, and at least 24 of the 120
  possible controls must be valid. Each control gets the same search.
  Require a measurable, strictly lower score with the exposures reversed.
  Bright or extended objects can pass in both directions, so the reverse
  count alone cannot estimate the false-positive rate.

## Checking an individual result

The CSV retains all input reports, including incomplete sequences. `time`
is the first reported observation. `posted` and the actual exposure `times`
are UTC. `sources` lists the corresponding original files in order. Relative
paths are relative to the CSV. Recent local frames may precede NASA's
permanent archive. `xy` is the six-point best fit on the north-up grid,
including failed fits where measurable. `angle` is measured counterclockwise
from the right at the track midpoint, in degrees. Down is −90°.

`control_max` is the best translated control and `beaten` counts controls
that equaled or exceeded the central score. `forward` and `reverse` record
the two tests before the direct score comparison. `passed` is the final
decision, and `displayed` selects one passing report per day and camera by
score, median signal, then report ID. Empty measurements indicate insufficient
data. `reason` describes why a report failed.

`soho` is present only for an exact, unambiguous match to a Kreutz entry
by the report ID's site timestamp and camera in the [NRL 2024 list](https://sungrazer.nrl.navy.mil/sites/sungrazer/files/confs/conf_2024.txt)
or [January–August 2025 bulletins](https://sungrazer.nrl.navy.mil/site_updates).
A blank is inconclusive. A later independent report of the same object
usually has a different timestamp. The project does not assign new numbers.

SOHO is a project of international cooperation between ESA and NASA.
