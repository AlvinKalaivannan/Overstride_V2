# Overstride

**Injury screening for runners from monocular video: a measurement, and a
negative result.**

The project asked one question: *how much injury-classification performance is
lost when lower-limb kinematics are recovered from a single camera instead of a
motion capture lab?*

**The answer is about 0.03 AUC. It is small because there was very little to
lose.**

---

## Demo

[![Watch the Overstride demo](figures/overstride-thumbnail.png)](https://www.youtube.com/watch?v=5af0mqYFZwc)

A 4-minute walkthrough of the video tool: running it on a phone clip, how the
pipeline works, and how far off its angles are. The tool measures knee and thigh
angles only.

## The finding

Moving from marker-based motion capture to monocular video costs **0.027 to
0.033 AUC** on the only task in this dataset that carries any kinematic injury
signal. That task is identifying *which limb* is injured in a runner already
known to be injured. On perfect motion capture it reaches **AUC 0.610**. With
real measured video error added, it falls to **0.583**. Chance is 0.517.

**The camera is not the limiting factor. The physiology is.** Six phases of
diagnostics indicate that the ceiling is a property of what a one-sided running
injury does to stance-phase gait symmetry in this cohort. It is not a property
of how the data was modelled.

Two later phases tested that statement directly. A **positive control** (phase
8) showed that the design resolves a consistent asymmetry of **0.25°**. The
test is therefore not underpowered, and the observed 0.610 corresponds to about
**0.17° RMS**. The word *running* in the statement is also now measured rather
than assumed. The same task on the same archive's **walking** trials, restricted
to subjects who did both, reaches only **0.547 [0.465, 0.627]**, with all five
negative controls at chance (phase 9).

![the degradation curve](figures/phase4_degradation.png)

## Two levels, two verdicts

**Screening: does this runner have an injury? It failed.**
None of the 60 pre-registered tests survived Benjamini–Hochberg correction. No
kinematic feature set beat a decontaminated demographics control in any of the
five injury conditions. A **provenance-only** model, which uses questionnaire
missingness and collection year and no physiology at all, scored **0.775 pooled
and 0.863 on patellofemoral pain**. Questionnaire completeness tracks the study
wave, and the waves differ in injury mix. Most of what appears to be a gait
signal in this dataset comes from how the data was collected.

**Within-subject limb identification: which side is injured? The effect is
real, but small.**
Comparing a runner's injured limb with their own healthy limb in the same trial
removes the confound by design. Demographics, provenance, file structure and
limb dominance are all constant within a session. I verified all four at chance
(max |AUC − 0.5| = 0.051). The task clears its pre-registered bar at
**0.610 [0.532, 0.686]**. It then fails every deployment requirement.

## Why the ceiling is the signal, not the model

![every feature family tried](figures/phase6_ceiling.png)

Each line of evidence below was designed to find headroom if any existed.

| test | result |
|---|---|
| **Different measurement modality**: 39 clinical frontal and transverse metrics (pronation, hip adduction, pelvic drop, step width) | **0.610**, identical to the sagittal waveform model. ΔAUC +0.000 [−0.067, +0.071] |
| **Severity dose-response** (pre-registered, direction declared before fitting) | ρ = **+0.044** [−0.038, +0.130], p = 0.228. Flat, and anti-monotone by stratum |
| **Learning curve** | 0.585 → 0.599 → 0.608 → 0.610. The last quarter of the data added **+0.001** |
| **Four more feature families**: velocities, stride distributions, per-condition splits | The best is +0.008, with a CI spanning [−0.110, +0.089]. Velocities score **0.499** |
| **Abstention and repeat scans** | Neither rescues the deployment configuration |
| **Positive control**: inject a known asymmetry and sweep its magnitude | The design resolves **0.25°** at AUC 0.681. It is not underpowered. The 0.610 corresponds to about **0.17° RMS** |
| **A second gait mode**: the same task on walking, paired dual-mode subjects | **0.547** [0.465, 0.627], below the bar. The ceiling does not carry over to gait in general |

If the ceiling were an artifact of the sagittal waveform representation, a
clinical scalar set built from different planes and different physics would not
reproduce it to three decimal places.

## What the video pipeline costs

Sport-fine-tuned monocular pose recovers sagittal joint angles to **3.4° mean
absolute error** (MPJPE 51.7 mm). The published band for generic models on
clinical gait is 14.1 to 25.8°. The generic checkpoint here reproduces that band
at 18.1°, which validates the setup.

> **Which 3.4°?** That figure is the configuration phase 3 ran. It uses
> AthleticsPose's *fine-tuned* 2D detections, which a real video cannot produce.
> Phase 7 measured all six configurations on the same 592 clips. The tool as it
> ships uses generic COCO detections, edge padding and overlapped windows, and
> it scores **3.51°**. That is the baseline phases 13 to 16 are measured
> against. Fine-tuned detections with the same two fixes reach 3.18°, which is
> also *not* deployable, for the same reason. The whole spread is 0.33°, so no
> conclusion here depends on the choice. Naming the configuration does matter,
> because a later gate could otherwise be passed by swapping detectors instead
> of improving the method.

![recovered vs true joint angles](figures/phase6_angle_recovery.png)

> ## On a lab it has never seen, the error is 8.1 to 9.7°, about 2.3 to 2.8 times higher
>
> *The range covers two tests on the same dataset. Two subjects that had been
> inspected repeatedly gave 9.61 to 9.73°. Five sealed subjects that had never
> been opened gave **8.08°**, and that is the figure to read as the claim. Both
> tests are described below.*
>
> **Phase 15 ran the frozen pipeline on BML MoVi, which was held out until that
> phase. This is a loss, and it is reported with the same weight as the result
> above.** On side-on machine-vision video of jogging, the error was **9.61°
> near / 10.60° far**, against the 3.51° / 3.62° the tool scores on
> AthleticsPose. That is about **2.7 times higher**.
>
> **n = 2.** I **excluded** a third subject because it failed a check that was
> pre-registered before the data was downloaded. In 42% of its frames, the
> markers that the measurement's reference frame is built from are missing. The
> frozen protocol prescribes that exclusion, the code enforces it, and it moved
> the figure by 0.12°. The pre-exclusion figure (n = 3) was 9.73° / 10.56°, and
> it is kept in the record. **With two subjects, a bootstrap interval is only the
> range of the two means and carries no further information.** The CIs in that
> report should not be read as uncertainty about a population.
>
> The AthleticsPose baseline is **a different dataset, camera, population and
> movement**, so the ratio cannot be attributed to any one of them. Feeding the
> same lifter a perfect 2D input, which is the reference 3D projected through
> the same camera, gives **6.51°**. Roughly a third of the error is therefore
> the 2D detector, and two thirds is present without it. **That split does not
> generalize.** The detector's share is 4.35° on one subject and 1.85° on the
> other. The hip error is a one-signed offset on both subjects, but it is −7.2°
> on one and −3.3° on the other, so it is **not** a single fixed convention
> offset either.
>
> This test does **not** show two things. **It is not a test on phone
> footage.** MoVi's hand-held iPhone clips ship no calibration, and their
> synchronization cannot be verified from the dataset's own flags. They are
> reported as traces with no error figure. Phase 16B later scored them under a
> different, separately pre-registered rule (see "How accurate it is on iPhone
> footage" below). Also, the
> **viewpoint curve below did not replicate** on the one frontal clip I
> measured. See `results/phase15.md`.
>
> **The sealed test below replaced these two subjects as the headline test.**
> They had been inspected repeatedly by the time this figure was produced. The
> sealed test ran the same frozen pipeline once on **five subjects that had
> never been opened** and scored **8.08° combined near**. Read 9.61° as the
> result from the spent subjects, and the sealed figure as the claim.

> ### Hip and knee are separate measurements, and they disagree about which lab is harder
>
> The combined figure remains the pre-registered headline. Split by joint, and
> each compared with its own AthleticsPose baseline:
>
> | joint | MoVi PG1 (n=2) | AthleticsPose | ratio |
> |---|---|---|---|
> | **knee**, near | **8.16°** | **4.07°** | **2.00×** |
> | **hip**, near | **11.06°** | **2.83°** | **3.90×** |
>
> **The ordering inverts.** On AthleticsPose, the knee is the worse joint. On
> MoVi, the hip is. A combined mean cannot show this.
>
> **The cause is definitional, not optical.** Hip flexion is measured against
> the pelvis→thorax axis. Phase 15C found that **the lifter does not place its
> thorax on the same anatomical point in the two datasets.** On AthleticsPose it
> sits at `CLAV`, to within **0.75°**. On MoVi it sits **87 to 144 mm** from
> `CLAV`, nearer Visual3D's `THORAX`, on 7 of 7 subjects. That is 8 to 16° of
> trunk direction, 2 to 4 times the entire AthleticsPose hip error.
>
> **The knee is unaffected by construction.** It is the difference of two angles
> within one frame, so rotating the frame cannot change it. In phase 15C, 24 of
> 24 knee rows were bit-identical across thorax definitions.
>
> **The knee figure therefore measures the camera path. The hip figure measures
> the camera path plus a convention the model does not hold fixed.** See
> `results/phase15c.md`.

> ### The sealed test: five subjects never opened, and they are not worse
>
> Every MoVi number above comes from **spent** subjects. They had been measured
> and inspected, and two of them had been used to diagnose defects in the
> pipeline itself. **Phase 15's sealed test is the one run on people the method
> had never seen.** It used five subjects, with the pipeline pinned by **content
> hash** in a pre-registration. That pre-registration was committed on its own
> and **pushed before a single sealed byte was downloaded**. The test ran once.
> **All five subjects passed every pre-registered check, so none were
> excluded.** See `results/phase15_sealed.md`.
>
> | quantity | limb | sealed (n=5) | 95% CI | spent subjects (n=4) |
> |---|---|---|---|---|
> | **knee flexion** | near | **8.41°** | [6.27, 10.98] | 9.27° |
> | **knee flexion** | far | **8.68°** | [6.55, 10.68] | 9.73° |
> | **thigh inclination** (gravity) | near | **5.40°** | [4.14, 6.84] | 6.28° |
> | **thigh inclination** (gravity) | far | **7.37°** | [5.46, 9.26] | 6.49° |
> | hip (trunk-referenced) | near | **7.75°** | [6.30, 8.93] | 12.27° |
> | combined hip+knee | near | **8.08°** | [6.42, 9.67] | 10.77° |
>
> **Three of the four primary figures are lower than on the spent subjects**, and
> every CI contains the figure it is compared against. These are different
> people, so no paired test is possible. The supported reading is
> **indistinguishable, not better.** The test does rule out what it was built to
> catch: that the MoVi loss was an artifact of four over-inspected subjects.
>
> **The quantity that failed the tune-set gate is the one that transfers.** Phase
> 15D's G1 rejected gravity-referenced thigh inclination on AthleticsPose, at
> 6.69° against a 4.12° bar. On held-out MoVi it scores **5.40° near, which is
> better than on the tune set**. Over the same comparison the knee error grows
> 2.07 times and the hip error 2.73 times. Gravity is a reference the model does
> not have to infer. The pelvis→thorax axis is one it re-derives for each
> dataset. **A gate set on the tune set was confidently wrong about which
> measurement was good, and only held-out data could show it.**
>
> **Bias explains which subjects score worse, but most of the error is not a
> removable offset.** Across the five subjects, MAE tracks `|bias|` at
> **r = 0.983** (knee) and 0.917 (thigh). One subject is nearly unbiased (+0.56°,
> 5.13° MAE), while another carries +12.1°. The camera cannot explain that
> spread, because the level-camera error is −1.4° to −1.9° on all five. **But r
> describes differences between subjects, not the size of the error.** The
> within-subject SD is **4.5 to 9.7°**, comparable to the bias. **Even perfect
> per-subject offset removal would reduce MAE by only 17% (knee), 11% (thigh)
> and 24% (hip)**, leaving 4.8 to 7.0° against the 3.51° baseline. The waveform
> shape *is* tracked well (knee r **+0.77 to +0.92**), but that is partly a
> matter of signal size. Knee flexion swings about 100°, so r = 0.9 still allows
> a residual SD near 10°. An earlier version of this paragraph said the error was
> "almost entirely a per-subject offset". That overstated it, and the correction
> is recorded in `results/phase15_sealed.md`.
>
> **The hip's error is a posture term, not a convention offset.** Phase 15 found
> −7.2° and −3.3° on two subjects. Five more subjects extend this to a smooth
> **−2.92° to −8.23°** spread. The hip is also the only quantity whose intervals
> **do not overlap** the spent subjects': 7.75° against 12.27°. **The
> quantity phase 15C called least transferable improved most on people the
> method had never seen**, because four subjects were too few to show its
> spread.
>
> **A far-limb penalty was resolved for the first time in this project**, and
> only for quantities referenced to an external axis. Paired per subject, with
> the CI excluding zero and the same sign on all five: **thigh +1.97° [+0.98,
> +3.19]** and **hip +1.51° [+0.61, +2.53]**. The knee shows no penalty (+0.28°,
> CI spans zero). Its structure implies this. It is the difference of two angles
> within one frame, so a depth error on the occluded limb largely cancels. The
> rule against pooling near and far limbs is the only reason this was visible.
>
> **Perfect 2D is still not an upper bound.** Feeding the lifter the reference
> 3D, projected through the camera's own calibration, is **worse on the trunk
> for all five subjects** (−2.5° to −4.6°), and worse on the near hip for four
> of five. The knee's detector share spans **11.4° and changes sign** (−2.46° to
> +8.92°). The thigh is the only exception, positive on all five. **It is the
> only quantity here for which "a better detector would help" is measured rather
> than assumed.**

Two findings make the camera path *better* than expected.

- **The far-limb occlusion penalty is about 0** for the *joint* angles, and it
  does not grow with viewing angle. **The sealed test above qualifies this.** It
  holds for the knee (+0.28°, CI spans zero). Quantities referenced to an
  *external* axis do carry a resolved penalty: thigh +1.97° and hip +1.51°, both
  CIs excluding zero on five held-out subjects. The penalty was originally
  +0.07°, *extrapolated*. **Phase 11 measured it** on an independent lab's four
  calibrated cameras, where sagittal error falls **3.50° → 1.77°**
  monotonically as the view becomes side-on. It shrinks rather than grows.
- **Accuracy improves as the view becomes side-on.** Error falls from 4.66° to
  2.11° across view-angle quartiles on AthleticsPose, and from **3.50° to 1.77°
  on AthletePose3D**, a different lab with different athletes and cameras. An
  effect that survives that change of dataset is a property of monocular
  lifting, not of one rig. Side-on is also exactly the geometry this
  application prescribes.

## What the demo shows, and why

What can the tool report about a runner filmed on a phone, and what evidence
supports each part of that report? The demo is an offline command,
`scripts/overstride_analyze.py`. It takes one side-on clip and writes one
self-contained HTML report. It has no server, so no frame leaves the machine.
Each output below is listed with the measurement behind it and the limit that
measurement carries.

**The demo reports measurements only. It contains no injury output of any
kind.** Phases 4B and 5D settled this. At the realistic operating point
(hip+knee, side-on camera error, 30 fps, pooled out-of-fold AUC 0.569), a
per-runner limb verdict performs as follows:

| | value |
|---|---|
| best PPV | **0.574** against a 0.517 base rate |
| sensitivity at 90% specificity | **0.130** |
| calibration slope | **0.716** (1.0 is perfect) |
| Brier improvement over a constant | **1.5%** |
| **agreement on repeat scans of the same runner** | **0.667** |

**The model changes its verdict on the same runner in a third of repeat
scans**, and agreement is only 0.744 even on perfect motion capture. Averaging a
runner's repeat sessions does *not* help (0.587 → 0.583). The error is
therefore **specific to the subject rather than random**: the model is
consistently wrong about the same people, so scanning a runner twice does not
fix it. Selective classification, which answers only the most confident scans,
does work on motion capture (**0.637 [0.548, 0.722]** at 50% coverage, checked
against a control curve that stays flat). On video-derived data, no coverage
level reliably beats chance.

![what abstention buys](figures/phase5d_selective.png)

**The report shows two angles per leg: knee flexion, and thigh inclination
against gravity.** The left and right legs are never averaged. Beside the
traces, the report states the error measured under two conditions
(`results/phase15e.json`, `results/phase16a_fullframe.json`):

| quantity | limb | best case: AthleticsPose, 100 Hz | expected: MoVi lab footage, 30 fps (n=5) |
|---|---|---|---|
| knee flexion | near | 4.03° [3.74, 4.47] | **8.53°** [6.11, 11.63] |
| knee flexion | far | 4.08° [3.60, 4.74] | **9.33°** [6.99, 11.49] |
| thigh inclination | near | 6.53° [6.29, 6.76] | **5.23°** [4.26, 6.21] |
| thigh inclination | far | 6.82° [5.83, 8.14] | **7.60°** [5.74, 9.59] |

**The demo searches the whole frame for the runner.** The sealed test searched
only a crop that followed the runner, which is faster. The detector enlarges
that crop, and on close phone footage it then lost the legs. Whole-frame search
gave fewer misread frames on 16 of 18 phone and web stretches, tied on one, and
did worse on one. I chose it on those clips, then re-ran the five sealed
subjects. Those subjects had already been used once, so this is not a new
held-out test. Three of the four errors did not measurably change. The far knee
got worse, by **0.65° [0.11, 1.37]**. The table shows the new figures, and the
sealed results above are unchanged.

**Neither column is the error on phone footage.** That was measured separately,
in the next section, and the report states it beside these figures. The note is
dropped only if the user declares that the clip came from a calibrated lab
camera of the measured type. Running in low light is unmeasured.

**The report contains no hip angle.** The hip figure depends on where the lifter
places its thorax, and that point is not the same in the two datasets. Trunk
lean is shown, but it is marked experimental and is to be read as a direction,
not a number.

**Every clip is resized to a 600-pixel short side before detection.** This puts
phone video into the condition the sealed test was measured in. It is also
faster. On real frames, the detector took **426.5 ms** per frame at MoVi's
native 800×600, **1,452.0 ms** at an unresized 1920×1080, and **680.4 ms** after
resizing 1920×1080 to 1067×600 (`results/phase16a_timing.json`).

**A viewpoint check refuses clips that are not side-on.** The demo estimates a
view ratio from the detected 2D alone, using phase 14's camera-angle estimate.
On AthleticsPose that estimate tracked the ground-truth depth metric at
Pearson **0.974**. On 11 spent MoVi subjects it tracked ground truth at Pearson
**0.879**, but it read high by **0.139** on average (SD 0.048). I first set the
limits on the ground-truth scale, at 0.50 to pass and 0.35 to refuse. Applied
to the estimate, those limits would have refused too few clips. I therefore
moved them to the scale of the estimate. The demo refuses a clip below **0.49**
and warns below **0.60**. All 11 MoVi subjects pass, with estimates from 0.633
to 0.887 (`results/phase16a_viewratio.json`). Those subjects also set the
limits, so this is not an independent test of the check.

**The user declares which side of the runner faced the camera.** The pipeline
identified the near limb correctly on **9 of 11** calibrated clips. Every
candidate signal for separating the two failures overlapped with the successes,
so no threshold could flag them (`results/phase16a_nearlimb.json`). A wrong
label swaps the near and far error columns, and the far-limb thigh penalty is a
measured +1.97°. The demo therefore asks instead of guessing. As a cross-check,
it reads the direction of travel across the image. On the 11 MoVi clips, that
rule answered on 6 and was correct on **6 of 6**. It abstained on the other 5,
where there was too little horizontal travel. Forced to answer on all 11, it
would have scored 8 of 11 (`results/phase16a_travelrule.json`). The rule
inverts on mirrored video, which cannot be detected from the image, so the
filming instructions specify the rear camera.

**Strides are not averaged by default.** Stride segmentation uses peak
swing-phase knee flexion, because the 17-keypoint skeleton has no heel or toe
point. On motion capture it counted the same number of strides on the left and
right legs, within one, for 11 of 11 subjects. On the estimated path, the
pre-registered bar was a count within one stride on 3 clips. It was met on
**2 of 3**, with count errors from −2 to 0 (`results/phase16a_strides.json`).
The bar was not met, so the report shows per-frame traces. Stride averaging is
available with `--stride-average`, and it is never part of the error budget.

**The 20 fps bar was not met.** The pre-registered gate for phase 16 was
**20 frames per second** end to end on a laptop CPU, a budget of 50 ms per
frame. Moving detection to native resolution on a tracked person crop reduced
the cost from 1,055 ms to 207 ms per frame on synthetic frames. Synthetic
frames contain no person, so they understate the real cost. On real resized
phone frames the detector takes 680.4 ms per frame, and a 10-second clip at
30 fps takes about **3.7 minutes** to process. Those times were measured with the
crop. In a later side-by-side test on phone frames, whole-frame search took about
8% longer (934 to 939 ms against 862 to 878 ms per frame, on a slower day for the
same laptop). The demo therefore runs offline.
A faster detector would need a lifter retrained on that detector's output, and
I have not done that. The bar stands as
written and is recorded as failed. Streaming (16C) is deferred.

**A leg check excludes frames where the legs were misread.** Two faults appeared
on real clips. A joint can land on the wrong leg, or the left and right labels
can trade places. I set the limits on side-on running clips from AthleticsPose,
where the true joints are known. At 25 fps the check found **146 of 146** label
swaps and **32 of 39** other wrong legs, and it flagged 43 of 7,748 good frames
(`results/phase16a_legs.json`). Those clips also set the limits. On two spent
MoVi subjects, which did not, it found 13 of 17 swapped frames. It does not find
a swap that lasts longer than about half a second. If more than 20% of frames
are unusable, the clip is refused.

**One stride is drawn from the side.** The report shows five real frames of one
stride as a skeleton, with knee flexion and thigh inclination marked on the
joints, above traces of both legs over the same frames. The skeleton is drawn
in the plane the angles are measured in. If strides cannot be segmented, the
report shows five consecutive moments instead and says so
([example report](figures/example-report.html), from a generated clip).

**The first phone clip was refused.** I ran the demo on a 6.2-second clip filmed
at night with a hand-held phone (1920×1080, 60 fps). It passed the frame rate,
resolution, timing and viewpoint checks, with an estimated view ratio of 0.865.
It drew a warning for being shorter than 8 seconds. It was then refused because the detector reported more than one person in 8 of
372 frames. Only one person was in those frames. The detector had counted the
same runner twice, or had read the dark background as part of a second person.
In one of the 8 frames, the background detection scored higher than the runner,
so the pipeline would have measured the wrong region. No angles were produced.
I have since changed the check. Boxes that overlap by at least half of the
smaller box now count as one person, and those frames are excluded with a
warning. I set that cutoff on this clip, and I have not tested it on a clip with
two real people. The full clip was still refused, because of that one frame.
When I analyzed only the part after that frame, the leg check refused it too,
because 48% of the frames were unusable.

**The same clip passes with whole-frame search.** The detector finds one person
in all 372 frames, and 9.7% of the frames are excluded for misread legs. The
report uses the 3.6 seconds in which the runner is running, frames 70 to 285,
and 7.9% of those are excluded. At least one short left/right swap still gets
through and shows as a spike in the thigh trace. Whole-frame search was chosen
partly on this clip, so this shows that the demo runs on phone footage, not how
accurate it is there.

## How accurate it is on iPhone footage

**On indoor iPhone footage, the tool is as accurate as it is on a lab camera.**
MoVi filmed its participants with a hand-held iPhone 7 while motion capture ran.
I scored ten people on the same jogs from both cameras
(`results/phase16b_phone.json`):

| quantity | leg | iPhone (n=10) | lab camera, same jogs | phone minus lab |
|---|---|---|---|---|
| knee flexion | near | **8.37°** [7.47, 9.25] | 9.20° [7.70, 10.69] | −0.83° [−1.90, +0.08] |
| knee flexion | far | **8.85°** [7.27, 10.22] | 9.54° [8.07, 10.73] | −0.69° [−1.21, −0.12] |
| thigh inclination | near | **5.28°** [4.82, 5.69] | 5.51° [4.96, 6.05] | −0.23° [−0.75, +0.25] |
| thigh inclination | far | **6.30°** [5.63, 6.95] | 6.84° [5.44, 8.08] | −0.54° [−1.72, +0.58] |

**The supported reading is "no worse", not "better".** One of the four
differences excludes zero, and it is small enough for a small timing error to
matter. The error comes from the method, not from the phone.

**The phone's clock had to be recovered first.** MoVi does not say how the phone
lines up with the motion capture, and phase 15 refused to score it for that
reason. I matched the phone to the lab camera by how much the picture changes
from frame to frame, with the jogging itself left out, so the timing never uses
the quantity being scored. On two lab cameras that are truly synchronized, the
method was off by 0.32 of a frame. On the ten phone clips, the best match scored
0.71 to 0.85 and the next best 0.09 to 0.21. The rules were committed before the
clips were downloaded.

**This is not a held-out test.** The ten people had already been used in phase
15, and only their phone clips were new. It covers one phone model, indoors, at
30 fps, at jogging speed.

**My own outdoor clips are harder than MoVi's.** They have no motion capture, so
no error can be given, only how many frames the tool can read. Across 17 running
stretches from 9 iPhone clips, it found the runner in 99.7% of frames, but it
misread the legs often. At about 30 fps, 62% of frames were unusable. On the two
60 fps clips it was 15%, against 8.5% on MoVi's phone clips. Only one stretch,
`IMG_8730`, passes every check. The indoor error figures should not be read as
the error on these clips (`results/phase16b_own_clips.json`).

See `results/phase16b.md`.

## Phases and gates

| # | work | gate | outcome |
|---|---|---|---|
| 0 | Inventory, join, verify against Table 1 | inventory exists, Table 1 reproduces | Met |
| 1 | Injury classifier vs demographics control | beat the control | Not met. **Kill criterion fired**, 0/60 tests |
| 2 | Degrade to video constraints | degradation measured | Met. Interaction found, σ labels later corrected |
| 3 | Video → 3D kinematics | MAE within published range | Met. 3.4° fine-tuned, 18.1° generic |
| 3B | Viewpoint geometry | n/a | Met. Overturned a unit error, occlusion penalty about 0 |
| 4 | Measured error through the phase 2 model | real ΔAUC | Met. −0.027 to −0.033 |
| 4B | Operating point, calibration, repeatability | n/a | Not met. Not deployable |
| 5 | Within-subject limb identification | beat the population model | Met. 0.610, all confounds at chance |
| 5B/5C/5D | Ceiling diagnostics, feature attempts, abstention | n/a | Not met. The ceiling is the signal |
| 6 | Methods demo and synthesis | n/a | This document |
| 7 | Harden the inference path, video → kinematics tool | n/a | Met. −0.25° recovered, 3.4° confirmed at 3.43° |
| 8 | Positive control: inject a known asymmetry, sweep it | method detects a known effect | Met. Resolves 0.25°, 0.610 ≈ 0.17° RMS |
| 9 | A1: the same limb task on walking, paired subjects | clears phase 5's bar | Not met. 0.547, does not replicate |
| 10 | C: a second lab's markers (Fukuchi) through the MATLAB pipeline | sane kinematics outside the archive | Met. Speed 1.71%, hip \|r\| 0.993 |
| 11 | B1: AthletePose3D through the lifting path | lifter transfers, viewpoint measured | Mixed. Lifter degrades 1.84×, viewpoint 3.50° → 1.77° |
| 12 | Scan: per-subject body model | length ratios within 3% of mocap, CV ≤ 3% | Mixed. Stable (CV 1.7%) but biased (0/8 ratios at 3%) |
| 13 | Filter each segment's state | beat 3.51° near / 3.62° far | Not met. Filtering was harmful at every setting |
| 14 | Per-segment measurement confidence | ρ ≥ 0.30, slope in [0.8, 1.2] | Mixed. 2 of 4 segments rank their error, 1 of 4 is calibrated |
| 15 | Held-out validation on BML MoVi | no pass/fail gate | Reported. 9.61° near / 10.60° far (n=2), sealed 8.08° near (n=5) |
| 16 | Demo: 16A offline, 16C streaming | ≥ 20 fps end to end | Not met. 16A built offline, 16C deferred |
| 16B | Accuracy on iPhone footage (MoVi CP1) | no pass/fail gate | Reported. Knee 8.37° near / 8.85° far, thigh 5.28° / 6.30° (n=10, spent people), no worse than the lab camera |

**Phase 1's kill criterion fired, and I continued the project deliberately** onto
the within-subject task. That task met an equivalent pre-registered bar against
a stronger control set. The pivot is recorded in `results/phase02.md`.

**Technical report: [Making a Null Trustworthy](https://claude.ai/code/artifact/3f66cc72-bf12-49d2-852b-19ed58e9a404)** ([source](docs/technical-report.html)).
It is written for a reader outside this project. It covers how the null result
was made credible, what the provenance confound was, and the ledger of
corrections. Start there for the method rather than the repository.

Reviewing this work? See [`docs/REVIEW.md`](docs/REVIEW.md). It covers the
current state, every published claim that changed and why, where the work is
weakest, and the decisions still outstanding.

Resuming this work? Start with
[`docs/AGENT_CONTEXT.md`](docs/AGENT_CONTEXT.md). It covers the current state,
the traps that already caused real errors, and a register of what is still
missing.

Full reports are in [`results/`](results/), one `phaseNN.md` per phase. Each
gives cross-fold CIs, the exact split, n per group, and what was excluded and
why. A single-page synthesis with all four figures is at
[`docs/overstride.html`](docs/overstride.html), built by
`scripts/phase6_page.py`.

## Reproduction

```bash
uv sync
cp .env.example .env          # set DATA_ROOT to the Ferber archive

.venv/Scripts/python.exe scripts/phase0_inventory.py
.venv/Scripts/python.exe scripts/phase5_limb.py           # the limb task
.venv/Scripts/python.exe scripts/phase3_infer.py          # ~90 min CPU
.venv/Scripts/python.exe scripts/phase4_real_delta.py     # the degradation curve
.venv/Scripts/python.exe scripts/phase6_numbers.py        # every number above, from source
```

### Running it on your own video

```bash
.venv/Scripts/python.exe scripts/overstride_analyze.py CLIP.mov --near-side right --out report.html --open
.venv/Scripts/python.exe scripts/video_kinematics.py --video CLIP.mp4 --out DIR
.venv/Scripts/python.exe -m pytest tests/ -q
```

`--threads N` limits the CPU threads. On my 16-core laptop, which mixes fast and
slow cores, `--threads 14` ran the detector about 17% faster than the default and
gave the same keypoints. The best value depends on the computer.

A side-on clip of a single runner goes in, and sagittal joint-angle traces come
out. `--near-side` is required, and it names the side of the runner that faced
the camera. The demo runs entirely on the local machine, and `--open` shows the
finished report in the default browser. **The tool extracts kinematics and says nothing about injury.**
Phases 4B and 5D established that a per-runner verdict cannot be supported. It
states its error budget with its output, and it refuses to write output when it
cannot find a single subject or the view is not side-on. See `results/phase07.md`
and `docs/phase16-demo-design.md`.

Waveforms are **derived, not stored.** The archive holds raw marker
trajectories and scalar summaries only. The 101-point stance curves come from
the bundled MATLAB pipeline. See `CLAUDE.md` for the full conventions.

## What a reader should not conclude

- **Not that running gait carries no injury information.** This is one cohort,
  one protocol, treadmill running and stance phase only, with a provenance
  confound that had to be removed by design.
- **Not that monocular pose estimation is inadequate.** It is not the limiting
  factor here. It costs about 0.03 AUC, and its errors are a *lower bound*. Only
  2D→3D lifting was measured, because the source videos are not released, so
  decoding and detection error are excluded.
- **Not that a different model would fix it.** Phases 5B to 5D were built to test
  that specific claim, and it does not hold.
- **Not that the demo's angles are accurate on any phone clip.** The error was
  measured on an iPhone 7, indoors, at 30 fps. Outdoors, at night or at 60 fps
  it has not been measured.
- **Nothing here forecasts future injury.** Every label describes injury status
  at the time of testing. This work covers detection and classification only.

## Data and licensing

- **Ferber / Running Injury Clinic Kinematic Dataset** (n=1,798). Never
  committed. It lives at `$DATA_ROOT`, covered by `.gitignore`.
- **AthleticsPose** (CC BY-NC-SA 4.0) and **AthletePose3D** (non-commercial
  research only) were used for the monocular error measurement. **Commercial use
  is prohibited**, and no commercial framing of this work is permitted.
- **BML MoVi** (non-commercial research, no redistribution). Used as the
  held-out test. No frame of it may be published.
