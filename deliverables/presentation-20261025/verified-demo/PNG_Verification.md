# Verification of Ata's PNG demonstrations

25 October 2026.

## Overall assessment

The seven new exports from 15:53–15:58 match the intended Paderborn demonstration.
The two prediction examples and the completed commissioning session are correct
for the selected settings. No numerical rerun is required for this presentation.

The updated PowerPoint uses the five clearest images: healthy prediction, faulty
prediction, epoch-5 training, completed training and saved experiment comparison.
The epoch-3 and epoch-8 pictures are valid but repeat the same progression.
There is no new student Overview export. The deck omits the generic overview
slide and focuses on the student's own session instead.

## Checked against saved session reports

| Item | Verified result | Interpretation |
| --- | --- | --- |
| Dataset and condition | Paderborn, reduced speed, 900 rpm | Matches the intended target |
| Prediction model | Saved teacher–student, seed 7 | The same checkpoint in both examples |
| Healthy example | K006, healthy, faulty-class score 0.0048526 | Correct known-class example |
| Faulty example | KA22, faulty, faulty-class score 0.8903077 | Correct known-class example |
| Inference | 31 windows per recording, CUDA | Matches the prepared input procedure |
| Commissioning | 10 epochs and 730 updates, completed | A complete run, not a cancelled run |
| Target labels | Completion record states false, matching the declared guarded protocol | No target training supervision |
| Reproducibility | Every teacher model tensor exactly matches the frozen reference | Maximum absolute difference 0.0 |
| Source batch sequence | Hash matches the frozen seed-7 target run | Same source update sequence |
| Final pseudo-label acceptance | 71.0007% | Coverage, not accuracy |
| Final source-validation F1 | 44.4444% | Source validation, not target test accuracy |

Input recording and prediction-checkpoint hashes match the saved reports. The
new teacher container has its own file hash, but its model tensors exactly match
the frozen teacher. Different serialized file hashes do not contradict equal
model weights when containers include different metadata.

The 15:58:14 PNG shows epoch 5, batch 55/73. Source loss 0.1181 is the most recent
batch value. The curves and 54.4% accepted pseudo-label coverage come from the
latest completed epoch, epoch 4. This difference is expected and is explained
in the revised slide notes.

The completed screenshot matches the report: final source loss about 0.0823,
71.0% acceptance and 44.4% source-validation F1.

## Saved experiment comparison

The Experiments PNG shows the original reduced-speed three-seed recording macro
F1 means: initial source 48.19%, extra source 61.19%, source EMA 64.58% and
teacher–student 64.99%. Those values agree with the saved study table.

This screen does not evaluate the new interactive checkpoint automatically.
Across all three target conditions, the existing conclusion remains
teacher–student 66.38% versus source EMA 66.84%. The demonstration should not be
presented as a new independent accuracy study or as evidence that teacher–student
consistently beats the controls.

## Optional visual improvement

The bottom of the window-score plot lies below the visible viewport in the two
prediction PNGs. This is most noticeable in the healthy example, whose low
scores lie below the displayed part of the plot. The recording-level decision,
score, file name and model settings are still clear and verified by the reports.
It is not a wrong prediction or missing model output.

If you want cleaner full-window evidence later, reduce the Activity stream's
height by dragging the divider above it downward, make the full lower plot
visible, and save the prediction views again. This is a visual recapture only.
You do not need to train again. In the current slides, the PNGs use native picture
crops to remove navigation and activity chrome. The original PNG bytes remain
embedded unchanged.

## What still needs doing

For this progress demonstration, no additional training run is necessary. Review
the revised speaker notes and rehearse the distinction between source validation,
pseudo-label coverage and target evaluation. Any final thesis confirmation study,
ablations and supervisor review remain separate work.

The approximately 60% completion statement remains a planning estimate based on
the working prototype, controlled preliminary experiments and draft writing.
Neither the screenshots nor these selected examples measure an exact completion
percentage.

## Evidence locations

- Healthy prediction: `outputs/desktop_sessions/20261025_145352_predict_cfb18301/prediction.json`
- Faulty prediction: `outputs/desktop_sessions/20261025_145553_predict_44d58153/prediction.json`
- Completed run: `outputs/desktop_sessions/20261025_145758_train_8007a4bf/completed.json`
- Run history and new teacher: the same completed-session folder.
- Frozen teacher: `outputs/paderborn_commissioning_v1/seed_7/N09_M07_F10/teacher_student.pt`
- Numeric audit: `PNG_Verification.json` beside this report.
