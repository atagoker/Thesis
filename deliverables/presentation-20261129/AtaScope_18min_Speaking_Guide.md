# AtaScope 18-Minute Speaking Guide

**Target: 17:36**, including the comparison demo on slide 14. For a 15-minute slot, use the screenshots: spend 50 seconds on slide 6, 44 seconds on slide 13, and 25 seconds on slide 14.

| Section | Slides | Time |
|---|---:|---:|
| Opening and data | 1–4 | 3:40 |
| Method and training code | 5–7 | 3:56 |
| Measured results | 8–9 | 2:30 |
| Prediction and desktop code | 10–11 | 2:20 |
| App demo | 12–14 | 4:00 |
| Conclusion | 15–16 | 1:10 |

## 1. AtaScope

**0:35.** My first presentation proposed the study. This time I can show trained models, a working desktop prototype, and a comparison that isolates the value of unlabeled target data.

## 2. Commissioning under changed conditions

**1:00.** Commissioning means making a diagnostic system usable under a new operating condition. Here the new condition is a controlled benchmark shift, not an uninstrumented production machine. Labels still exist on the source side. Target reference labels are reserved for the evaluator. The baseline that matters most uses the same continued source training and exponential weight averaging.

## 3. The same amplitude can produce a different trace

**0:55.** Imagine an ideal sensor dominated by a rotation-related component. The amplitude is the same, but the faster trace repeats more often inside the same time window. This is only a teaching illustration: bearing vibration may have multiple components and transients. It shows why operating conditions can change the input distribution even when health is unchanged.

## 4. How vibration becomes a model input

**1:10.** Start at the split. All windows from one physical bearing stay in one role. That avoids adapting on a bearing we later score. Point out that a 2,048-sample window at 16 kilohertz covers 128 milliseconds. The CNN learns from the normalized waveform rather than a hand-selected spectral feature. Briefly distinguish CWRU as a separate four-class pipeline pilot whose scores are not directly comparable.

## 5. Which pseudo-labels enter the loss?

**1:08.** Ask the audience to pick which windows pass before revealing the last column mentally. For C, a low faulty score means a high healthy score. A confidence gate acts on the maximum over classes, not only the faulty score. Two examples enter the loss and two contribute zero. At this point we do not know whether either accepted pseudo-label is correct.

## 6. One teacher–student training step

**1:40.** Walk through this in three passes, not line by line. First the teacher uses the weaker view and chooses the most confident class without gradients. The cutoff is the same one in the toy example. Next the student sees a stronger version of that same input. The masked target cross-entropy averages over the full batch, so accepting nothing contributes zero. Labeled source examples still produce a supervised loss. The optimizer steps only the student. The final EMA line updates the teacher so a single noisy batch does not immediately replace its weights.

## 7. Four methods distinguish three effects

**1:08.** If I show only the initial and teacher–student results, I could mistakenly credit all gains to target data. Extra source tells me what happens after simply training longer on labeled source data. Source EMA additionally averages weights and matches the key training ingredients. The last comparison tests the whole unlabeled target branch, not the isolated effect of each augmentation or threshold.

## 8. Source EMA slightly leads on Paderborn

**1:15.** Explain macro F1 as the average of healthy-class and faulty-class F1. These are recording-level averages over three target conditions and three seeds. Say the two values aloud: 66.84 for Source EMA, 66.38 for teacher–student. The adaptation model scores more than ten points above the initial checkpoint, but fails to beat the matched control. The comparison does not support an average benefit from this use of target data on the tested split.

## 9. The operating condition changes the outcome

**1:15.** The average hides where things fail. Reduced speed slightly favors teacher–student, reduced torque ties, and reduced force favors Source EMA. The 21.33% fault recall under reduced force is an absolute value, not a drop. Many faults were missed even though the teacher assigned high confidence to some wrong pseudo-labels. We used three seeds on one fixed bearing split with one distinct healthy evaluation bearing, so treat these as exploratory results.

## 10. From window scores to a recording verdict

**1:12.** The prediction worker accumulates the model scores in batches. When it has all windows, it averages down the rows. For Paderborn the faulty class is column one, so the rule is mean fault score at least 0.50. The five numbers are a toy example: two windows fall under 0.50 but the average is 0.64. The next screenshots use the real recording and the real model. This is a score used for a decision, not a probability of future equipment failure.

## 11. How the Qt window receives live progress

**1:08.** When I press Run prediction or Start live training, Qt asks a separate Python process to do the work. The heavy model code stays in the worker. When output arrives, Qt calls the reader, which buffers incomplete lines and dispatches complete structured events. The main window updates its existing plots and status indicators. This separation is why the interface can stay usable and offer cancellation while training executes.

## 12. Faulty recording: KA22

**1:05.** Point at the purple scores and the 0.50 dashed line. In the real KA22 recording, two windows score below the cutoff but the 31-window average is 0.8903, so the app says faulty. The same model gives healthy example K006 a fault score of 0.0049. These are useful examples of the workflow, not a new performance estimate.

## 13. The completed run saves a reusable teacher

**1:20.** This is the completed ten-epoch run. The progress bar counted 730 source updates and the app saved a teacher checkpoint for reuse. The 71.0% belongs to the final epoch and refers to target windows accepted by the gate. The 44.4% is macro F1 on labeled source validation bearings. Neither number is a live target validation result. If showing the app, point to Saved result or reopen the cached session instead of waiting.

## 14. The main experiment comparison in the app

**1:35.** In the app, open Experiments and select reduced speed. The default comparison shows Source EMA and teacher–student. Change the condition to reduced force. Point out the lower fault recall and explain that these are saved evaluation results. If asked why there are four methods, open Show all four methods and point back to slide 7. Keep this optional click sequence under ninety seconds. If the live app is slow, use this saved capture.

## 15. What works and what remains open

**0:58.** Close with the distinction. The engineering workflow is functional. The current method has not shown an overall improvement beyond the source-only EMA control. For the third presentation, identify one testable change that might improve low-force fault recall. Lock down the data split and primary comparison before inspecting fresh test labels. Whatever happens, keep the matched control.

## 16. Methods, data, and implementation

**0:12.** Leave the references on screen for questions. The repository contains the exact configuration, scores and source code.

## Before class

1. Open `Launch_AtaScope.bat` and wait for **LOCAL · READY**.
2. Keep the completed reduced-speed, seed 7 session available. Use the screenshot if live training is slow.
3. Start the live portion on **Experiments** at **900 rpm**. Switch to **400 N** to show why the average needs a condition breakdown. Open **Show all four methods** only if asked about the controls.

## Likely questions

**Why two bars?** Source EMA and teacher–student both continue training on labeled source data and average their weights. The extra target-data branch is the difference you want to test. The starting model and extra-source control explain the rest of the gain.

**Is 71.0% accuracy?** No. It is the share of target window exposures that pass the confidence gate in the final epoch. The live run does not use target reference labels.

**Why can a faulty recording have low-scoring windows?** The binary decision uses the mean across all windows. KA22 averaged 0.8903 even though two windows scored below 0.50.
