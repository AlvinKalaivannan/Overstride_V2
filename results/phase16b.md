# Phase 16B: how accurate is the tool on iPhone footage?

> **PRE-REGISTRATION, written 2026-12-29.** Committed before the ten test clips
> were downloaded. Results are added under "Results". Nothing above that heading
> is edited afterwards.

## Why this is allowed now, when phase 15 refused it

Phase 15's frozen rule said a phone clip carries an error figure only if its
timing against the motion capture can be verified from the dataset's own
documentation. It cannot, so phase 15 reported none. **That refusal stands, and
its code and tests are unchanged.** This is a separate phase with a different
rule: the timing is estimated, by a method that can be tested and that never
looks at the quantity being scored.

- Each frame is reduced to one number: how much the picture changed since the
  frame before. The phone's series is matched to the synchronized lab camera's.
- **The jogging window is left out of the match.** No joint, angle or motion
  capture value enters it, so it cannot be tuned towards a low error.
- The method was tested where the answer is known. PG2 and PG1 are truly
  synchronized, and it places them 0.32 of a frame apart instead of 0.

## Development clip

**`Subject_1` was used to build the method and its error has been seen.** It is
reported separately and never enters the pooled figure.

## Test clips

`F_CP1` for subjects 10, 11, 12, 13, 15, 16, 17, 18, 19 and 2: every person
already used in phase 15, other than the development subject. The people are
**spent, so this is not a held-out test.** Their phone clips have never been
opened. The dual-system set and Bath BioCV stay closed.

## Fixed rules

1. **Pipeline.** The demo as shipped: `overstride.analyze.analyze_frames`,
   generic COCO detections, whole-frame search, frame resized to a short side
   of 600. No setting changes for phone clips.
2. **Exclusions**, both applied before any error is computed. A subject that
   fails phase 15's checks is excluded. A clip is excluded if its timing is not
   recovered: the best match must beat the next best by 0.20 in correlation,
   and at least 60% of 400-frame pieces must agree with it to 1.5 frames.
3. **Primary:** mean absolute error for knee flexion and thigh inclination,
   near and far limb separately, over every frame with a detection. Average over
   subjects, 95% interval from resampling subjects.
4. **Also primary:** the phone minus the lab camera (PG1), same person, same
   jog, same detector. This separates the phone from the person and the lab.
5. **Secondary:** the same with misread-leg frames removed; the error if the
   timing were one frame early or late; the clips the tool itself accepts.
6. **Near and far are labelled frame by frame:** the near leg is the one closer
   to the camera at that instant. The jogs go out and back, so on the
   development clip each leg is the closer one about half the time, and one
   label for a whole clip (the earlier phases' rule) means little. The
   whole-clip label is still reported, for comparison with earlier figures.
   The phone ships no calibration, so its position is fitted from detected
   knees and ankles against the motion capture. The fit is checked on PG1,
   where the calibrated answer is known.
7. **No pass or fail bar.** The result is reported as it comes out.

## Known limits, stated in advance

- The phone stood at an angle to the runner on the development clip, not
  side-on. "Phone minus lab camera" therefore includes the viewing angle.
- One phone model, one room, indoor light, short jogs with turns. It does not
  cover night footage, outdoor footage or 60 fps.

## Results

**Run 2026-12-29, once, on all ten test clips. None was excluded.** Numbers are
in `results/phase16b_phone.json`, from `scripts/phase16b_phone.py`. The split is
by participant and the average is over participants.

### 1. The error on iPhone footage

Mean absolute error with 95% intervals. The phone found the runner in 2,754 of
2,754 frames, and the lab camera in 2,751 of 2,754.

| quantity | leg | iPhone (n=10) | lab camera, same jogs | phone minus lab |
|---|---|---|---|---|
| knee flexion | near | **8.37°** [7.47, 9.25] | 9.20° [7.70, 10.69] | −0.83° [−1.90, +0.08] |
| knee flexion | far | **8.85°** [7.27, 10.22] | 9.54° [8.07, 10.73] | −0.69° [−1.21, −0.12] |
| thigh inclination | near | **5.28°** [4.82, 5.69] | 5.51° [4.96, 6.05] | −0.23° [−0.75, +0.25] |
| thigh inclination | far | **6.30°** [5.63, 6.95] | 6.84° [5.44, 8.08] | −0.54° [−1.72, +0.58] |

**The iPhone was not worse than the lab camera on any of the four.** Only the
far knee difference excludes zero, and it is one of four comparisons with a size
close to what a small timing error can produce (section 2). **The supported
reading is "no worse", not "better".**

The error is mostly not a fixed offset. Averaged over people, the knee reads
5.7° (near) and 6.5° (far) too bent, and the thigh 2.7° and 3.3° too low. The
frame-to-frame spread within one person is 7.9° to 8.5° for the knee and 5.5° to
6.6° for the thigh. Individual people range from 5.6° to 11.2° on the near knee.
The shape is followed well: r is 0.83 to 0.97 for the knee and 0.68 to 0.91 for
the thigh.

### 2. Can the timing be trusted?

Yes, to about a third of a frame, but the error figures are sensitive to it.

- On the ten clips the best match scored 0.71 to 0.85 and the next best 0.09 to
  0.21. All pieces agreed on nine clips, and 95% agreed on the tenth.
- Where the true answer is known (PG2 against PG1), the method was off by 0.32
  of a frame.
- **Moving the phone one frame earlier or later changes the error unevenly:**

| quantity | leg | one frame early | as measured | one frame late |
|---|---|---|---|---|
| knee | near | 10.47° | 8.37° | 7.98° |
| knee | far | 10.84° | 8.85° | 8.59° |
| thigh | near | 5.88° | 5.28° | 5.15° |
| thigh | far | 6.87° | 6.30° | 6.12° |

One frame later scores slightly better, so the timing was plainly not tuned to
the error. The measured figures are kept, because choosing the best row here is
exactly what the rules forbid.

### 3. Secondary results

- **With misread-leg frames removed**, as the report shows them: knee 8.05° near
  and 8.81° far, thigh 5.28° and 6.19°. The leg check removed 8.5% of phone
  frames and 9.2% of lab frames, averaged over people.
- **The tool accepted all ten clips**, each with a warning about misread legs,
  so the figures for accepted clips are the same as the main table.
- **With the earlier phases' whole-clip near/far label:** knee 7.98° near and
  9.23° far, thigh 5.85° and 5.72°.
- **Development clip (`Subject_1`), not in any average:** knee 7.57° near and
  6.31° far, thigh 6.27° and 6.18°.

### 4. What was expected and did not happen

- **The phone was not less side-on.** The pre-registration warned that it might
  be, from the development clip. Averaged over the test clips, the hips were
  0.68 side-on from the phone and 0.65 from the lab camera (1 is exactly
  side-on). Both figures include the turns, so this test covers a mix of angles
  and is not a pure side-on test.
- **Near and far depend on the labelling rule.** The jogs go out and back, so a
  single label per clip covers both cases. Earlier MoVi near/far figures,
  including the demo's expected error, use that single label. They should be
  read as two similar numbers rather than as a sharp near/far difference.
- The fitted camera position labelled near and far as the calibrated one did in
  88% to 100% of lab-camera frames, so a few phone frames may carry the wrong
  label.

### 5. The project's own iPhone clips

No motion capture exists for these, so **no error figure is possible**. What can
be measured is how many frames the tool can read
(`results/phase16b_own_clips.json`). This part was not pre-registered. It covers
17 running stretches from 9 clips, 1,023 frames, filmed outdoors. Refused clips
are kept in. A downloaded stock clip is left out.

| footage | stretches | frames | unusable frames | range | longest |
|---|---|---|---|---|---|
| about 30 fps | 15 | 500 | **62%** | 29% to 82% | 3.1 s |
| 60 fps | 2 | 523 | **15%** | 10% to 29% | 6.2 s |
| *MoVi iPhone, indoors, 30 fps* | *10* | *2,754* | *8.5%* | *4% to 17%* | |

- **Finding the runner is not the problem.** It was found in 99.7% of frames.
  The view was not the problem either: every stretch passed the side-on check.
- **Telling the legs apart is the problem.** Nearly all unusable frames have a
  joint on the wrong leg (296 frames) or left and right swapped (91 frames).
- **Only one of the 17 stretches passes the tool's checks**: `IMG_8730`, the
  only one over 3.1 seconds, counted whole with
  its standing start. Fifteen are under the 3-second minimum, and
  sixteen fail the leg check.
- **60 fps does not explain the gap on its own.** The clips also differ in
  length, light, clothing and distance, and MoVi reads well at 30 fps. The
  cause was not tested.
- **Left and right calls are fragile on hard footage.** Resizing the same frames
  about one pixel differently moved `IMG_8730` from 9.7% to 12.6% unusable. The
  table uses the tool's own resize.

**The indoor error figures should therefore not be read as the error on these
clips.** They read far fewer frames correctly than the MoVi phone clips do.

### 6. What this does and does not show

**It shows** that a hand-held iPhone at 1080p and 30 fps, indoors, is as good an
input to this tool as a calibrated lab camera. The error is in the method, not
in the phone.

**It does not show:**

- the error outdoors, at night, at 60 fps, on a treadmill, or at faster speeds;
- the error from other phones (MoVi used one model, an iPhone 7);
- the error on the project's own clips, which have no reference;
- anything about new people. All ten had been used in phase 15 already, so this
  is not a held-out test. The dual-system set is still closed and holds
  smartphone recordings, which makes it the natural next test.

Phase 15's refusal to score these clips stands under phase 15's own rules. §7.5
is now **answered for indoor iPhone footage at 30 fps, and open for the rest**.
