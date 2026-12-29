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

*Not run yet.*
