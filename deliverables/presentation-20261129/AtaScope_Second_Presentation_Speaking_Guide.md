# AtaScope Second Presentation Speaking Guide

Use this separate guide to rehearse the second thesis presentation. The deck shows what the system does, where its results come from, and what remains for Presentation 03. The audience should leave knowing why Source EMA is the comparison that matters.

Suggested pace: **32:11** including the demo slot on slide 29. Use the five desktop captures instead of repeating the live run if time is tight.

## Timing by section

| Section | Slides | Time |
|---|---:|---:|
| Opening and data | 1–7 | 5:53 |
| Method and simulations | 8–15 | 7:51 |
| Measured results | 16–19 | 4:20 |
| Code and desktop demo | 20–29 | 10:13 |
| Verification and conclusion | 30–35 | 3:54 |

## Slide 1 AtaScope and the thesis objective

**36 seconds.** Today I will show the actual method, its implementation in a Windows app, and the saved results. I will clearly mark three toy examples so they are not mistaken for benchmark data. Our central question is whether unlabeled target vibration adds value beyond the matched source-only control.



## Slide 2 From research plan to working prototype

**48 seconds.** My first presentation defined the problem and proposed a method, but I had not trained models yet. Now I can show a working detector, the supervised baseline and three controlled extensions, a bearing-disjoint Paderborn evaluation, and the desktop prototype. The research story is about what the controls reveal, not about making the prototype look successful at any cost.

Evidence: Initial thesis presentation, slide 6 [10]; current project [8–9].

## Slide 3 Commissioning under changed conditions

**52 seconds.** Commissioning means making a diagnostic system usable under a new operating condition. Here the new condition is a controlled benchmark shift, not an uninstrumented production machine. Labels still exist on the source side. Target reference labels are reserved for the evaluator. The baseline that matters most uses the same continued source training and exponential weight averaging.

Evidence: Domain adaptation motivation [1, 4]; study protocol [8].

## Slide 4 The same amplitude can produce a different trace

**53 seconds.** Imagine an ideal sensor dominated by a rotation-related component. The amplitude is the same, but the faster trace repeats more often inside the same time window. This is only a teaching illustration: bearing vibration may have multiple components and transients. It shows why operating conditions can change the input distribution even when health is unchanged.

Evidence: Illustrative calculation: x(t) = sin(2πft), f = rpm / 60.

## Slide 5 Two separate bearing studies

**58 seconds.** The CWRU pilot checks that the pipeline works in a smaller four-class problem. Its time-blocked splits are not independent-bearing validation. The Paderborn study is separate: a two-class detector with physical bearings assigned to distinct roles. Comparing their numerical scores directly would confuse both the task and the unit of evaluation.

Evidence: Official datasets [5–7]; selected protocol [8].

## Slide 6 Paderborn source and target conditions

**47 seconds.** Read the source row first. Only the speed changes in the first target, only the torque changes in the second, and only the radial force changes in the third. Each target has its own adaptation run. This lets us ask which kind of operating change is difficult, rather than treating domain shift as a single result.

Evidence: Paderborn condition metadata [6–7]; commissioning protocol [8].

## Slide 7 The split is by physical bearing

**59 seconds.** Bearing identity matters more than the apparent count of windows. Thousands of windows from the same bearing are correlated. This split prevents a model from adapting on the very specimen used to evaluate it. A limitation remains: the final set contains only one distinct healthy bearing. A false-positive rate of zero on that specimen does not establish a production false-alarm rate.

Evidence: Paderborn prepared-data manifest and protocol [8].

## Slide 8 From MATLAB recording to model input

**52 seconds.** The app reads the MATLAB vibration channel, not a screenshot or synthetic input. Resampling reduces the nominal sample rate by four and edge trimming removes filter boundary effects. Each normalized window has its own mean and variance. The embedded time axes are not perfectly consistent, so the analysis keeps the published nominal rate and records the metadata limitation.

Evidence: thesislib/paderborn.py; nominal-rate policy and data audit [8].

## Slide 9 The one-dimensional CNN

**54 seconds.** A convolution learns a short reusable filter that slides along the vibration window. The three stages learn progressively more features, then global average pooling converts the time axis into a fixed-size feature vector. Group normalization does not depend on target batch statistics. The final linear layer provides two logits for Paderborn. Softmax turns these into scores for the two classes.

Evidence: thesislib/common.py, BearingCNN [8].

## Slide 10 Teacher–student commissioning loop

**61 seconds.** The teacher is a moving copy of the student, not a person and not a second independently labeled dataset. It sees a weakly perturbed target window and proposes a class. The student sees a stronger perturbation of the same window and learns the proposed class only when it passes the confidence gate. This borrows EMA and weak–strong ideas without claiming to reproduce the full CAT method.

Evidence: Mean Teacher and FixMatch [2–3]; adapted implementation [8].

## Slide 11 Which pseudo-labels enter the loss?

**61 seconds.** Ask the audience to pick which windows pass before revealing the last column mentally. For C, a low faulty score means a high healthy score. A confidence gate acts on the maximum over classes, not only the faulty score. Two examples enter the loss and two contribute zero. At this point we do not know whether either accepted pseudo-label is correct.

Evidence: Illustrative binary scores; project threshold [8].

## Slide 12 The student loss and teacher update

**65 seconds.** Cross-entropy penalizes a student that assigns little score to the chosen class. The target term is divided by the size of the full target batch, so accepting fewer windows naturally lowers its total influence. In the previous example, if the student gives 0.80 to both accepted classes, the masked mean is two times negative log of 0.80 divided by four, or 0.1116. At epoch five, the target term adds about 0.0279 before the source loss.

Evidence: thesislib/common.py and thesislib/commissioning.py [8].

## Slide 13 Implementation settings and experiment budget

**53 seconds.** These are the commissioning settings, not the original supervised baseline settings. The current model uses masked hard pseudo-label cross-entropy; it does not add a separate KL or MSE consistency term. Each target starts from the source checkpoint for its seed, and the training schedule is matched with the source-only controls. Final evaluation labels are never used for checkpoint selection.

Evidence: configs/paderborn_commissioning_v1.json [8].

## Slide 14 Four methods distinguish three effects

**67 seconds.** If I show only the initial and teacher–student results, I could mistakenly credit all gains to target data. Extra source tells me what happens after simply training longer on labeled source data. Source EMA additionally averages weights and matches the key training ingredients. The last comparison tests the whole unlabeled target branch, not the isolated effect of each augmentation or threshold.

Evidence: Paderborn saved exploratory study [7–8].

## Slide 15 Evaluation after the model is frozen

**58 seconds.** A recording can contain windows that disagree. The mean score is the declared aggregation rule. Macro F1 weights the healthy and faulty classes equally, while fault recall directly tells us how many actual faults the system catches. Reported standard deviations are over the three seeds on fixed bearing groups, not a population confidence interval.

Evidence: Paderborn saved exploratory study [7–8].

## Slide 16 CWRU pilot: no gain over the controls

**61 seconds.** Teacher–student scores 86.07 percent, better than the initial source model at 84.65 percent. The extra-source model is higher at 87.20 percent, and source EMA is nearly identical at 86.11 percent. The extra EMA control was added after the initial pilot was inspected. This pilot motivated the stronger bearing-disjoint Paderborn comparison.

Evidence: CWRU pilot results [5, 8]; preliminary temporal-block evaluation.

## Slide 17 Paderborn: the matched control remains ahead

**66 seconds.** The important contrast is the green and purple bars: 66.84 versus 66.38. Teacher–student won three paired comparisons, lost three and tied three. The improvement over the initial model is real on this fixed study, but continued source training and EMA already explain the aggregate gain. This does not prove target data is never useful; it means the present method did not demonstrate an average advantage.

Evidence: Paderborn saved exploratory study [7–8].

## Slide 18 The operating condition changes the outcome

**65 seconds.** At reduced speed the teacher–student mean is just 0.42 percentage points above Source EMA, smaller than the variation across seeds. Both methods score 100 percent on the evaluated reduced-torque cases. The hard case is 400 newtons: the teacher found about one fifth of faults. These are laboratory results on a small held-out set, not guarantees for an industrial installation.

Evidence: Paderborn saved exploratory study [7–8].

## Slide 19 High-confidence pseudo-labels can be wrong

**68 seconds.** A high acceptance rate can be a warning when the model is confidently wrong. Under reduced force most accepted pseudo-labels are healthy, yet only about one fifth to one quarter of accepted labels are correct. These counts refer to repeated exposures in training, not unique bearings. Target labels were joined by a separate retrospective audit. This result motivates a calibration or class-balance experiment on a new protocol.

Evidence: Paderborn saved exploratory study [7–8]; post-training pseudo-label audit.

## Slide 20 Code map: where each operation lives

**64 seconds.** Start at the top: the data module produces prepared inputs and a manifest. The research modules define the model and training objective. A separate script evaluates the frozen result. The front end calls a local Python worker rather than reimplementing training. Selected session evidence can be exported without exporting raw records or model weights.

Evidence: Repository code and desktop guide [8–9].

## Slide 21 Code walk-through: one optimizer update

**73 seconds.** I can trace one batch through this sequence. The confidence threshold selects which teacher guesses become temporary labels. Gradients update the student, not the teacher. The EMA step updates the teacher weights after the optimizer changes the student. The real implementation also keeps source sampling deterministic, records acceptance and confidence, and handles an all-rejected batch safely.

Evidence: thesislib/commissioning.py, train_run; thesislib/common.py [8].

## Slide 22 The desktop window stays responsive

**60 seconds.** The interface would freeze if it ran model training directly in the GUI event loop. Instead, Qt starts a subprocess and reads stage, batch and epoch events. The program sends only the data needed for display. The working badge and progress bar therefore show real activity, and the app remains responsive. A cancelled session never has the status of a completed model.

Evidence: thesisui/jobs.py; scripts/desktop_worker.py; desktop guide [9].

## Slide 23 Five window scores yield one recording decision

**51 seconds.** Let the audience spot the two scores below the decision line. The recording is still faulty because the aggregation is the mean of five scores, not a rule requiring all windows to agree. The same rule applies to the real KA22 example in the next section. A model score is not a calibrated probability of failure.

Evidence: Synthetic model scores. Not a recording or a test result..

## Slide 24 Healthy recording: K006

**49 seconds.** I open the guided healthy example and run the saved reduced-speed teacher. The purple trace is the model score for each window, and the dashed line is the 0.50 recording threshold shown for reference. The 31 scores average about 0.0049. The program correctly labels this known example healthy. Windows are signal segments, not separate bearings.

Evidence: AtaScope 1.0 / native desktop evidence [9]; student-run capture, 26 Nov 2026.

## Slide 25 Faulty recording: KA22

**51 seconds.** I leave the model and speed unchanged and select the faulty example. Two windows dip below 0.50, but the mean stays well above the threshold. That gives a practical example of why aggregation matters. The waveform and spectrum tabs show different views of the signal. These two recordings demonstrate the software, not overall accuracy.

Evidence: AtaScope 1.0 / native desktop evidence [9]; student-run capture, 26 Nov 2026.

## Slide 26 Live commissioning is a real training run

**53 seconds.** The activity line reports the current batch, while the curves update when an epoch finishes. Here the active batch is in epoch seven, but acceptance and source validation are from epoch six. The accepted guesses only tell us how often the gate opened. The source validation statistic uses source labels and cannot tell us accuracy on the target.

Evidence: AtaScope 1.0 / native desktop evidence [9]; student-run capture, 26 Nov 2026.

## Slide 27 The completed run saves a reusable teacher

**52 seconds.** Once training finishes, Saved result opens the run and identifies the teacher checkpoint. On this replay, the teacher tensors and the source-batch sequence matched the frozen reference exactly. Acceptance describes exposures rather than unique recordings. The separate saved study still gives the only target evaluation we show here. The UI run did not use target reference labels.

Evidence: AtaScope 1.0 / native desktop evidence [9]; completed run and report ZIP, 26 Nov 2026.

## Slide 28 The main experiment comparison in the app

**53 seconds.** The default app view exposes the scientific comparison we care about rather than starting with four unfamiliar methods. The selector changes the operating condition. The delta belongs to the selected condition and the note below gives the average across all targets. The full comparison is one click away. Fault recall stays visible because it is easier to connect to missed faults than macro F1 alone.

Evidence: AtaScope 1.0 / native desktop evidence [9]; validated two-method view, 26 Nov 2026.

## Slide 29 Live demonstration and saved evidence

**107 seconds.** Live demo option: launch AtaScope ahead of time to avoid startup delay. Run the healthy and faulty recordings, then start a ten-epoch reduced-speed adaptation. While it runs, point out the update counter and explain acceptance versus accuracy. When it finishes, open Saved result and show the report. Finally switch the saved comparison from speed to force. If time is short, use the preceding verified captures instead of retraining.

Evidence: Launch_AtaScope.bat and desktop guide [9].

## Slide 30 The app checks more than the happy path

**52 seconds.** Unit tests check specific invariants, such as no overlap between bearing groups and the loss being safe when nothing is accepted. Integration tests run the actual worker and verify reports and cancellation. Exact replay checks that watching or exporting training does not change the algorithm. Across devices we expect agreement where appropriate, not necessarily bitwise equality.

Evidence: AtaScope 1.0 verification, local experiment-view tests and report [8–9].

## Slide 31 What the evidence can support

**54 seconds.** This evidence supports the technical feasibility of label-free commissioning with labeled source data still available. It does not establish a general improvement or verify field operation. The Paderborn extension is exploratory because earlier baseline results had already been inspected. The low-force case is the clearest reason not to mistake confidence or clean demo examples for reliability.

Evidence: Exploratory baseline and commissioning reports [8].

## Slide 32 What remains for the third presentation

**56 seconds.** For the third presentation I would prioritize one clean, predeclared follow-up rather than lots of variants on the already inspected test set. We need a defensible development and evaluation boundary. If independent confirmation is feasible, use it. The final thesis should still report a negative result if the improved variant does not beat the matched control.

Evidence: Proposed plan; experiments not yet completed.

## Slide 33 Runtime verified, target-data gain unproven

**42 seconds.** The strongest takeaway is that this is a functioning research application with an honest comparative result. The method beats the initial model, but that alone does not isolate the value of unlabeled data. The matched control and the low-force failure give us a concrete scientific question to investigate next.

Evidence: Frozen study and desktop verification [8–9].

## Slide 34 Method references

**15 seconds.** Point the audience to the originals if asked. CAT motivates domain adaptation and calibration, Mean Teacher motivates EMA, and FixMatch motivates confidence-based weak-to-strong prediction consistency. Yu et al. provides source-free context; our implementation still uses labeled source inputs.



## Slide 35 Data and reproducibility

**15 seconds.** This is the evidence map. The GitHub repository contains code, protocols, and saved result summaries. Raw datasets remain separate. The user demo ZIP and recordings are local evidence, unlike the published project artifacts. The current two-bar view changes presentation only; it keeps the same frozen metrics.



## Demo setup

1. Open `Launch_AtaScope.bat` from the prepared thesis folder. Leave the laptop plugged in and wait for **LOCAL · READY**.
2. Use **Overview → Healthy demo → Run prediction**. Switch to **Faulty example** and keep the same model.
3. In **Live commissioning**, select **Reduced speed**, **Seed 7**, and **10 epochs**. Wait for **730 updates** and open **Saved result**.
4. Open **Experiments** and compare **900 rpm** with **400 N**. Show all four methods when discussing the controls. Use **Save PNG** for the visible view.

## Questions you may be asked

**Why two bars first?** Source EMA uses the same extra source updates and weight averaging without target data. The starting model and extra-source control explain why beating the starting model does not prove a target-data benefit.

**Is 71% the fault-detection accuracy?** No. It is the final-epoch share of target-window exposures accepted as pseudo-labels. The 44.4% number is macro F1 on source validation bearings. The held-out target results come from a separate evaluator.

**Why are two faulty-example windows below 0.50?** The model classifies the recording from its mean score across all windows. KA22 averaged 0.8903 across 31 windows, so the recording was classified faulty.

**Is this a real machine demonstration?** The app operates on genuine recorded benchmark vibrations. It does not connect to a live accelerometer or establish fleet reliability.

**What is the next research step?** Agree a new evaluation boundary and check whether a small change to confidence or class balance helps at low radial force, without using held-out test labels to select it.
