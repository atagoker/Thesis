# AtaScope presentation with verified student demonstrations

25 October 2026.

30 main slides, no backup slides. Suggested timings total 29 minutes 15 seconds. Approximately 3658 words of notes before source sections. Rehearse for about 26–30 minutes. Duration depends on speaking pace. The original 20-minute minimum remains covered.

Five student PNGs now appear on slides 20–24. The generic overview slide is omitted to keep the demonstration focused on the student's own session. The 60% description remains an informal milestone estimate. Source-validation F1, pseudo-label acceptance and target test accuracy are different quantities. Saved Experiments results are separate from the newly completed desktop session.

## 1. AtaScope: thesis progress

Suggested time: 40 seconds.

My thesis studies how to commission a vibration-based bearing diagnosis model on an object whose fault labels are unavailable. Today I will explain the implemented system, the experiments we have actually completed, and the work still needed for the thesis. The application is called AtaScope. It runs locally as a native desktop program. The central result is deliberately cautious. Teacher–student adaptation improves over the initial source model on average, but the matched source EMA control performs slightly better. Understanding this difference is part of the research contribution. The figures in this talk come from saved experiments, rather than from an animation or a simulated dashboard.

Sources
Progress review, 25 October 2026

## 2. Progress since the first presentation

Suggested time: 60 seconds.

The first presentation defined the problem, introduced the teacher–student idea, and proposed a CWRU baseline. It explicitly stated that no models had been trained yet. That gives us a concrete starting point. We now have a working GPU environment, verified data preparation, trained baselines, an adaptation implementation and matched controls. We have also expanded the study to Paderborn with disjoint physical bearings. AtaScope exposes the pipeline through a native desktop interface. A substantial English draft now documents the work. These are completed artifacts, but they do not mean that the scientific question has a positive answer or that the thesis has received final approval. The current stage is a working prototype with an exploratory experimental study.

Sources
First presentation, slide 6. Current evidence [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/docs/presentations/initial_thesis_presentation.pptx
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/THESIS_PROGRESS.md

## 3. The commissioning problem

Suggested time: 55 seconds.

Imagine a model that learns healthy and faulty vibration patterns in a laboratory. A new installation can operate at a different speed, torque or radial force. Those changes alter the signal distribution even when the health classes retain the same meaning. This is domain shift. A commissioning procedure tries to adapt the diagnostic model to that new distribution. In this thesis the source examples carry labels. Target examples do not supply labels to training. The model may therefore learn from target inputs, but it must not use their reference answers to select a checkpoint or tune a threshold. Our experiments represent this situation using public bearing datasets. They do not establish performance on an industrial machine that we have newly instrumented.

Sources
Domain adaptation motivation [1]. Benchmark scope [6,7]

https://doi.org/10.3390/s24237539
https://engineering.case.edu/bearingdatacenter/welcome
https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter

## 4. The implemented diagnostic pipeline

Suggested time: 65 seconds.

This diagram is the whole project in one view. Source recordings first pass through validation and signal preprocessing. A small one-dimensional convolutional network learns from labeled source windows. We then copy that source model into a student and an EMA teacher. Unlabeled target recordings enter the adaptation loop. The teacher creates provisional labels, and the student learns from accepted predictions while retaining source supervision. Once a run finishes, we freeze its checkpoint. A separate evaluator then compares recording-level decisions against held-out reference labels. AtaScope uses the same model code to inspect a recording, launch a new commissioning session and display the saved experiment summaries. The label boundary is essential: the evaluator sits after training, rather than inside the adaptation feedback loop.

Sources
Implemented workflow [10]. Target reference labels remain outside training

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/DESKTOP_UI.md

## 5. Methodological foundations

Suggested time: 65 seconds.

Four ideas guide the implementation. Mean Teacher supplies the idea of averaging student weights to build a more stable teacher. FixMatch motivates consistency between weakly and strongly perturbed versions of the same unlabeled input, with a confidence gate. The Calibrated Adaptive Teacher paper brings this discussion directly into fault diagnosis and highlights unreliable confidence under domain shift. Yu and colleagues study source-free adaptation, which is relevant context but a different data-access setting. Our prototype keeps source data available during adaptation. It uses a fixed confidence threshold and hard pseudo-label cross-entropy. It does not reproduce CAT's full calibration, adversarial alignment or other objectives. We ran a compatibility check of the official CAT CNN, but that is substantially narrower than reproducing the complete published method and reported benchmark results.

Sources
Foundations [1–5]. Implementation scope [10]

https://arxiv.org/abs/1703.01780
https://arxiv.org/abs/2001.07685
https://doi.org/10.3390/s24237539
https://doi.org/10.1016/j.ress.2024.110181
https://github.com/EPFL-IMOS/CAT

## 6. Two datasets, two separate experiments

Suggested time: 60 seconds.

We began with a manageable CWRU pilot to test the entire engineering pipeline. It uses forty original MATLAB files and four classes: healthy, inner race, ball and outer race. The target conditions differ by motor load. This pilot uses separated time regions, but it does not establish independent-bearing generalization. We then added Paderborn to make the specimen split more explicit and to study a harder binary task. The downloaded Paderborn collection contains thirty-two bearings and four operating conditions. Of 2,560 recordings audited, 2,559 passed the numerical read checks. One file could not be read by the installed SciPy loader and falls outside the selected modeling partitions. These are separate experiments with different tasks and splitting rules. We have not trained on CWRU and transferred that network to Paderborn.

Sources
Official data [6,7]. Project data audit [10]

https://engineering.case.edu/bearingdatacenter/welcome
https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PILOT_RESULTS.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_BASELINE_RESULTS.md

## 7. Physical bearing separation

Suggested time: 65 seconds.

Paderborn lets us assign every bearing to one role. Fifteen bearings supply source training data, five supply source validation, six supply unlabeled target adaptation data and six supply held-out evaluation data. No recording from one bearing crosses these groups. This matters because different windows from the same physical bearing can share distinctive characteristics. Randomly splitting those windows can make testing too similar to training. We use 1,240 selected recordings, producing 38,522 windows. The larger import contains other recordings that are not part of this fixed protocol. There is still an important limitation: the six evaluation bearings include only one healthy bearing and five faulty bearings. Repeated recordings and three random seeds increase observations, but they do not create additional independent healthy specimens.

Sources
Paderborn fixed split and prepared data [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_BASELINE_RESULTS.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md

## 8. Operating-condition shifts

Suggested time: 55 seconds.

The source operating condition is fifteen hundred revolutions per minute, point seven newton metres of torque and one thousand newtons of radial force. Each target changes one nominal operating factor. The speed target reduces rotation to nine hundred revolutions per minute. The torque target reduces torque to point one newton metres. The force target reduces radial force to four hundred newtons. We commission a separate model for each target and seed, always restarting from the corresponding frozen source checkpoint. We never adapt successively across the three target conditions. This keeps the transfer tasks interpretable. Condition changes occur together with a shift to the adaptation and evaluation bearing groups, so a performance change cannot be attributed to operating condition alone without considering specimen differences.

Sources
Condition definitions from Paderborn [7]. Task protocol [10]

https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/configs/paderborn_commissioning_v1.json

## 9. Signal preprocessing

Suggested time: 60 seconds.

The model receives short signal windows rather than an entire four-second recording. For Paderborn we use the dataset's nominal sixty-four kilohertz rate and resample to sixteen kilohertz. We trim filter edges, create nonoverlapping windows of 2,048 samples and normalize each window independently to zero mean and unit variance. A typical four-second recording gives thirty-one windows. At sixteen kilohertz, one window spans approximately 128 milliseconds. This keeps the input size consistent and makes computation manageable. The recording prediction averages the window softmax scores. The FFT displayed in AtaScope helps inspect the signal, but this CNN trains on the time series, not on a spectrogram. An audit also found disagreements in some embedded time-axis metadata. Frequency displays therefore retain a nominal-rate caveat until this issue is corroborated.

Sources
Paderborn preparation and metadata audit [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_BASELINE_RESULTS.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md

## 10. The source model

Suggested time: 55 seconds.

The baseline is intentionally small. It contains three one-dimensional convolutional blocks with sixteen, thirty-two and sixty-four channels, followed by global average pooling and a binary output head. The Paderborn model has 15,810 trainable parameters. Group normalization helps avoid dependence on running batch-normalization statistics. We train the source model with labeled source data and a balanced sampler. Source validation chooses the initial checkpoint using recording macro F1. The three selected checkpoints occur early in training, and source-validation performance is variable. This warns us that the source model itself is sensitive to which bearings it sees. For an entire recording, we average the faulty-class window scores and use a fixed point-five decision threshold. That score is a model output and has not been calibrated as a probability of machine failure.

Sources
Frozen Paderborn source baseline v1 [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_BASELINE_RESULTS.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/thesislib/common.py

## 11. Teacher–student adaptation

Suggested time: 70 seconds.

At the start of commissioning, the student and teacher receive identical copies of the frozen source network. The teacher processes a weakly perturbed target window and predicts a provisional class. We keep that pseudo-label only if its maximum softmax confidence reaches point nine. The student processes a stronger perturbation of the same underlying signal and learns to predict the accepted class. It also continues learning from correctly labeled source windows. After each student optimizer step, the teacher weights move slightly towards the updated student weights using an exponential moving average. The teacher itself does not receive gradients. The purpose is to make predictions stable under small perturbations, while retaining the source task. A pseudo-label can still be wrong. Weight averaging and a high confidence threshold cannot guarantee that target examples have the correct health label.

Sources
EMA foundation [2]. Weak/strong pseudo-label idea [3]. Implementation [10]

https://arxiv.org/abs/1703.01780
https://arxiv.org/abs/2001.07685
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md

## 12. One training update

Suggested time: 70 seconds.

The implementation uses a deliberately simple objective. Source cross-entropy compares source predictions with true source labels. The target term compares the student's strongly perturbed prediction with the teacher's hard pseudo-label. Its mask removes rejected examples from the gradient. We divide by the full target batch size, so a low acceptance fraction also reduces the target contribution. If no pseudo-label passes the threshold, the target loss is a finite zero and source learning can still continue. The target weight rises linearly across ten epochs to point five. The teacher update combines ninety-nine percent of the previous teacher weights with one percent of the latest student weights. This implementation enforces consistency through hard-label cross-entropy. It does not add a separate mean-squared-error or KL-divergence consistency term. These details matter when comparing our prototype to the original literature.

Sources
Exact objective and frozen hyperparameters [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/configs/paderborn_commissioning_v1.json

## 13. Controls that isolate the target-data effect

Suggested time: 70 seconds.

An improvement over the initial source checkpoint does not automatically show that unlabeled target data helped. Extra optimizer steps may improve a model even when it sees only more source data. Weight averaging may provide another benefit. We therefore compare four methods. The initial source checkpoint supplies the starting point. Continued source training controls for additional training. Source EMA adds averaging to that same source-only trajectory. Teacher–student adaptation adds unlabeled target pseudo-label learning while keeping source supervision and EMA. For the Paderborn extension we match the source batch sequence and training budget. The most important comparison is teacher–student against source EMA, because it asks whether the target learning term adds value beyond those simpler factors. This control is why the final scientific conclusion is more cautious than the initial-versus-adapted improvement alone would suggest.

Sources
Matched-control design [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md

## 14. The completed Paderborn experiment

Suggested time: 65 seconds.

We ran three seeds, seven, seventeen and twenty-seven, and three separate target conditions. For each seed, a matched source-only training trajectory produces the extra-source model and its EMA control. Each target also receives a separate teacher–student trajectory. This gives twelve new training trajectories: three controls and nine adaptations. Each uses ten epochs and 730 matched source updates. The four methods across three targets and three seeds produce thirty-six primary recording-level results. We freeze the final adaptation checkpoint at the declared epoch and evaluate afterwards. The target truth does not choose the best epoch. We should also disclose that this extension is exploratory: we inspected the earlier baseline test results before designing it. It is a documented and fixed extension, but not an untouched external confirmation study or preregistered experiment.

Sources
Paderborn commissioning protocol v1 and results [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_RESULTS.md

## 15. CWRU pilot results

Suggested time: 60 seconds.

The first numerical pilot uses four health classes and load transfer tasks on CWRU. The chart averages macro F1 across three target loads and three random seeds. The initial source model reaches about eighty-four point six-five percent. Teacher–student reaches about eighty-six point zero-seven percent. However, extra source training reaches about eighty-seven point two-zero percent, while source EMA reaches eighty-six point one-one percent. The teacher and EMA predictions are identical in eight of the nine task-seed pairs. This pilot therefore confirms that the software runs, but it does not show a target-data advantage over the simpler controls. Binary healthy-versus-faulty separation is already saturated within this restricted subset. The source EMA control was added after inspecting the initial pilot results, and the report discloses that chronology. These results motivated the more explicit Paderborn study.

Sources
Own CWRU pilot. Mean window macro F1 across 3 loads × 3 seeds [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/results/pilot_v1/results_summary.csv
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PILOT_RESULTS.md
https://doi.org/10.1016/j.ymssp.2015.04.021

## 16. Paderborn aggregate results

Suggested time: 70 seconds.

The Paderborn experiment is a binary, recording-level problem with disjoint physical bearings. Across the nine target-seed pairs, the initial source mean macro F1 is fifty-six point three-four percent. Continued source training raises it to sixty-five point four-two percent. Source EMA reaches sixty-six point eight-four percent. Teacher–student reaches sixty-six point three-eight percent. Therefore the adapted teacher improves by about ten point zero-four percentage points over the initial source model. Against source EMA, however, its mean difference is minus zero point four-six percentage points. We do not have evidence that target pseudo-label learning improves the average result beyond the averaging control. In the paired comparison it improves three cases, worsens three cases and ties three cases. These are exploratory observations, not a claim of statistical superiority or a deployment-level reliability estimate.

Sources
Own Paderborn study. Mean recording macro F1 across 3 targets × 3 seeds [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/results/paderborn_commissioning_v1/results_summary.csv
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/results/paderborn_commissioning_v1/paired_comparisons.csv

## 17. The aggregate hides condition sensitivity

Suggested time: 65 seconds.

Separating the target conditions makes the problem clearer. On reduced torque, all three further-trained methods achieve one hundred percent recording macro F1 for this particular held-out set. On reduced speed, teacher–student and source EMA are close, around sixty-five percent. Reduced radial force is much harder, with macro F1 near the mid-thirties. Teacher–student is slightly worse than source EMA in that condition. Each bar averages three random seeds, but the held-out bearings remain the same. Seed standard deviations describe optimization variability and should not be interpreted as confidence intervals over a population of machines. The perfect reduced-torque result also does not imply that pseudo-labels were all correct, because adaptation and evaluation involve different bearings. The next question is why the force target remains difficult despite very confident teacher predictions.

Sources
Own Paderborn recording results, 3 seeds per condition [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/results/paderborn_commissioning_v1/results_summary.csv

## 18. Confident pseudo-labels can be wrong

Suggested time: 70 seconds.

We audited the pseudo-labels that the model actually consumed during training. This analysis joins reference labels only after freezing the training outputs, so it cannot feed back into optimization. The reduced-force target provides the clearest failure. In the final epoch, accepted pseudo-labels have average confidence between about ninety-eight point five and ninety-nine point two percent. Yet only about twenty to twenty-eight percent of those accepted labels are correct, depending on the seed. The accepted predictions concentrate heavily on healthy, although the target bearing group contains many faulty recordings. This is a confirmation-bias mechanism: the student can reinforce confident mistakes, and the EMA teacher can follow it. The observation supports investigating calibration, class balance or alignment. It does not by itself prove that a particular extension will solve the problem.

Sources
Actual final-epoch training exposures, reduced force. Retrospective audit [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/results/paderborn_commissioning_v1/analysis.json
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/results/paderborn_commissioning_v1/pseudo_labels_final_epoch.csv
https://doi.org/10.3390/s24237539
https://proceedings.mlr.press/v70/guo17a.html

## 19. A detector must also find the faults

Suggested time: 70 seconds.

Macro F1 balances the two class-specific F1 values, but diagnosis needs additional metrics. Fault recall measures the fraction of faulty recordings the detector actually identifies. Healthy false-positive rate measures the fraction of healthy recordings that it wrongly flags. On reduced force, teacher–student fault recall averages only twenty-one point three-three percent. Healthy false-positive rate is zero in these experiments, but the evaluation group contains only one healthy bearing. A model that predicts healthy too often can therefore look reassuring on false alarms while missing many faults. The teacher also obtains perfect ROC AUC in these target tasks. That means the scores rank the held-out classes well, but the fixed point-five threshold still gives poor decisions in the force condition. We report this distinction rather than using target labels to choose a better threshold retrospectively.

Sources
Fixed recording threshold 0.5. Paderborn target evaluation [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/results/paderborn_commissioning_v1/results_summary.csv
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_RESULTS.md

## 20. AtaScope: healthy recording

Suggested time: 45 seconds.

I performed this prediction myself using Paderborn, the reduced-speed condition at 900 rpm, seed seven and the saved teacher–student model. The Healthy example button selects K006. Run prediction processes thirty-one windows on CUDA and gives a mean faulty-class score of about 0.0049, below the fixed point-five threshold. The recording decision is healthy. The source recording and checkpoint hashes in the saved report match the files on disk. This shows that I can choose a compatible model and recording and inspect the result. It remains a known benchmark example. The low score is a model output, not a measured probability that a real bearing will survive. The original screenshot clips the bottom of the window-score plot, so the decision and waveform are the visible evidence here.

Sources
Student's original PNG export, 25 October 2026:
C:/Users/TUF Gaming/Documents/Thesis/outputs/presentation_exports/AtaScope_signal_prediction_20261025_155358_164330_e94fa3e1.png
A native slide crop removes navigation, header and activity chrome for legibility. The original PNG is embedded unchanged. The prediction exports already clip the lower plot in their original viewport.
Verification: C:/Users/TUF Gaming/Documents/Thesis/deliverables/presentation-20261025/verified-demo/PNG_Verification.json
These examples demonstrate operation and reproducibility, not a new independent accuracy study.

## 21. AtaScope: faulty recording

Suggested time: 55 seconds.

For the faulty example I kept the same dataset, operating condition, seed and saved model. The Faulty example button selected KA22. The application again processed thirty-one windows on CUDA and returned a mean faulty-class score of about 0.8903. At the fixed point-five threshold it classifies the recording as faulty. Comparing these examples is a useful demonstration of the application, but two selected examples cannot establish general diagnostic accuracy. The full experimental matrix supplies that evidence. The original screenshot clips part of the lower plot, while the recording name, model settings, result and waveform remain clear. The score is not calibrated as an 89 percent physical failure risk.

Sources
Student's original PNG export, 25 October 2026:
C:/Users/TUF Gaming/Documents/Thesis/outputs/presentation_exports/AtaScope_signal_prediction_20261025_155559_833917_45cb50ce.png
A native slide crop removes navigation, header and activity chrome for legibility. The original PNG is embedded unchanged. The prediction exports already clip the lower plot in their original viewport.
Verification: C:/Users/TUF Gaming/Documents/Thesis/deliverables/presentation-20261025/verified-demo/PNG_Verification.json
These examples demonstrate operation and reproducibility, not a new independent accuracy study.

## 22. AtaScope: my commissioning run

Suggested time: 65 seconds.

This screenshot comes from my own interactive commissioning session on 25 October. I selected reduced speed, seed seven and ten epochs. The screenshot shows epoch five, batch fifty-five of seventy-three. The source loss of 0.1181 is the latest completed batch value. The curves, accepted pseudo-label coverage of 54.4 percent, and 44.4 percent source-validation F1 come from the latest completed epoch, epoch four. This explains why the active epoch counter runs ahead of the curve endpoint. The worker learns from source labels and unlabeled target windows, while the interface receives real progress events. Pseudo-label acceptance measures coverage, not accuracy. Source-validation F1 is not target test performance. I can save this PNG while training continues, without changing model weights or restarting the job.

Sources
Student's original PNG export, 25 October 2026:
C:/Users/TUF Gaming/Documents/Thesis/outputs/presentation_exports/AtaScope_live_commissioning_20261025_155814_632518_533c044c.png
A native slide crop removes navigation, header and activity chrome for legibility. The original PNG is embedded unchanged. The prediction exports already clip the lower plot in their original viewport.
Verification: C:/Users/TUF Gaming/Documents/Thesis/deliverables/presentation-20261025/verified-demo/PNG_Verification.json
These examples demonstrate operation and reproducibility, not a new independent accuracy study.

## 23. AtaScope: commissioning completed

Suggested time: 50 seconds.

The same session completed all ten epochs and 730 source updates. Its completion record declares target-label use false. Final source loss is about 0.0823, final pseudo-label acceptance is 71.0 percent and source-validation F1 remains 44.4 percent. Neither percentage should be described as target accuracy. We checked the saved teacher against the frozen reduced-speed seed-seven teacher: every tensor is exactly equal, with maximum absolute difference zero. The source-batch sequence hash also matches. This is strong evidence of a reproducible implementation and a successfully operated interface. It is a replay of the existing method, not an additional independent scientific trial. The new teacher and its history remain in a separate desktop-session folder, preserving the frozen research artifacts.

Sources
Student's original PNG export, 25 October 2026:
C:/Users/TUF Gaming/Documents/Thesis/outputs/presentation_exports/AtaScope_live_commissioning_20261025_155825_211812_cc7ed99d.png
A native slide crop removes navigation, header and activity chrome for legibility. The original PNG is embedded unchanged. The prediction exports already clip the lower plot in their original viewport.
Verification: C:/Users/TUF Gaming/Documents/Thesis/deliverables/presentation-20261025/verified-demo/PNG_Verification.json
These examples demonstrate operation and reproducibility, not a new independent accuracy study.

## 24. AtaScope: saved study comparison

Suggested time: 55 seconds.

This screenshot shows the saved reduced-speed study after I completed the interactive run. It still displays the original three-seed comparison, rather than automatically evaluating my new checkpoint. The recording macro F1 means are 48.19 percent for initial source, 61.19 for extra source training, 64.58 for source EMA and 64.99 for teacher–student. These values match the saved result table. The small favorable difference in this condition does not replace the overall result across all targets: teacher–student is 66.38 percent against 66.84 for source EMA. The interface correctly retains that caveat. My new run confirms operational reproducibility, while this screen reports the earlier controlled experiment on fixed held-out bearings.

Sources
Student's original PNG export, 25 October 2026:
C:/Users/TUF Gaming/Documents/Thesis/outputs/presentation_exports/AtaScope_experiments_20261025_155837_340884_63c686f3.png
A native slide crop removes navigation, header and activity chrome for legibility. The original PNG is embedded unchanged. The prediction exports already clip the lower plot in their original viewport.
Verification: C:/Users/TUF Gaming/Documents/Thesis/deliverables/presentation-20261025/verified-demo/PNG_Verification.json
These examples demonstrate operation and reproducibility, not a new independent accuracy study.

## 25. Software verification and reproducibility

Suggested time: 60 seconds.

We have several layers of engineering evidence. The environment check verifies that PyTorch can execute a synthetic training step on the RTX 3060 laptop GPU. The current unit suite contains thirty-two passing tests covering signal handling, split boundaries, target-label exclusion, pseudo-label gradients, EMA behavior and desktop integration. A complete desktop commissioning check ran 730 source updates and reproduced the original teacher state and source batch sequence. An exact replay also reconciled model tensors, histories and pseudo-label traces for the declared reduced-speed seed-seven case. Frozen artifact checks use hashes to detect changed inputs and checkpoints. These checks support correct implementation and reproducibility within the tested environment. They do not prove that the model generalizes to every bearing, that the benchmark metadata is perfect, or that a real installation will be safe to monitor automatically.

Sources
Unit, replay, frozen-artifact and desktop verification records [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/DESKTOP_UI.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_RESULTS.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/tests/test_desktop.py
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/tests/test_pilot.py

Local update, 25 October 2026: six added native PNG export checks bring the suite to 32 passing tests. Exports work during a real run without changing the frozen teacher. The student run independently matches the saved model tensors exactly. Evidence: C:/Users/TUF Gaming/Documents/Thesis/deliverables/presentation-20261025/verified-demo/PNG_Verification.json

## 26. Why “around 60%” is a reasonable milestone

Suggested time: 65 seconds.

The sixty-percent description is an informal planning estimate, not a number computed from lines of code or approved by the supervisor. The strongest argument is milestone coverage. We have a defined question and literature foundation. We have imported and audited datasets, a complete training and adaptation pipeline, controlled exploratory experiments and a usable native prototype. We also have an English thesis draft. The remaining work is substantial: I need to understand and defend every design decision, review the draft with the supervisor, strengthen the final evaluation boundary and complete focused experiments where feasible. Institutional formatting and the defense also remain. For this reason I would describe the project as roughly sixty percent complete overall, with the prototype further along than the final scientific and writing stage. A supervisor may reasonably assess these parts differently.

Sources
Informal planning judgment, not a measured or supervisor-approved percentage

## 27. Remaining research and thesis work

Suggested time: 65 seconds.

The next work should follow the failure evidence rather than simply run a larger network. First, we need to agree a final development and confirmation boundary with the supervisor, because the existing results have already been inspected. On the development side we can test focused ablations that remove pseudo-label learning, change the confidence strategy or vary augmentation strength. The source EMA control must remain in every comparison. Calibration is a justified direction from the literature, but source calibration may not transfer automatically, so it needs its own careful evaluation without tuning on final target labels. We should seek independent bearing or dataset confirmation where the available data allow it, and resolve the sampling metadata questions. In parallel, I need to revise the thesis draft, verify citations, apply the university format and rehearse the explanation of both positive and negative results.

Sources
Proposed next work. Supervisor agreement and an independent confirmation boundary required

https://doi.org/10.3390/s24237539
https://proceedings.mlr.press/v70/guo17a.html
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/THESIS_PROGRESS.md

## 28. Current conclusion

Suggested time: 55 seconds.

The thesis now has a working end-to-end diagnostic prototype and enough saved evidence for a substantive progress presentation. The teacher–student system can train with source labels and unlabeled target vibration signals. The matched controls show that this particular implementation does not add a consistent average benefit beyond source EMA. The reduced-force audit identifies a concrete weakness: highly confident but incorrect pseudo-labels, together with low fault recall. These findings are useful because they show where a commissioning method needs safeguards and stronger evaluation. My next milestone is to refine and confirm that conclusion under an agreed evaluation protocol, rather than promise that adaptation must improve every task. That is the current research outcome and the basis for the remaining thesis work.

Sources
Own exploratory findings [10]

https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PADERBORN_COMMISSIONING_RESULTS.md
https://github.com/atagoker/Thesis/blob/6d920eda1a0640384ddeeec4ab40986796acf3e4/reports/PILOT_RESULTS.md

## 29. References: methods

Suggested time: 25 seconds.

These are the primary method sources. Mean Teacher and FixMatch motivate components of the implemented prototype. CAT is the principal fault-diagnosis reference and motivates further work on confidence calibration. Guo and colleagues provide the general calibration background. Yu and colleagues discuss a different source-free setting. The full citations and clickable source URLs also appear in the speaker guide.

Sources
Primary literature, accessed 22 October 2026

https://doi.org/10.3390/s24237539
https://arxiv.org/abs/1703.01780
https://arxiv.org/abs/2001.07685
https://proceedings.mlr.press/v70/guo17a.html
https://doi.org/10.1016/j.ress.2024.110181

## 30. References: data and project evidence

Suggested time: 25 seconds.

The dataset sources deserve explicit attribution. CWRU supplies the first pilot data. The Paderborn collection comes from Christian Lessmeier and colleagues at the Chair of Design and Drive Technology, Paderborn University. The benchmark publication describes the experimental conditions and data. Smith and Randall provide important context about interpreting CWRU. The public project repository contains our own implementation, frozen protocols and result tables. The separate official CAT repository is an external reference implementation, not a claim that all its methods have been reproduced here. The project evidence for this presentation is pinned to the repository state identified in the speaker guide.

Sources
Data attribution and reproducible local research evidence

https://engineering.case.edu/bearingdatacenter/welcome
https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf
https://doi.org/10.1016/j.ymssp.2015.04.021
https://github.com/atagoker/Thesis/tree/6d920eda1a0640384ddeeec4ab40986796acf3e4
https://github.com/EPFL-IMOS/CAT

The research implementation and result tables retain the cited snapshot. The new student PNGs and desktop export feature are local evidence from 25 October 2026, documented in PNG_Verification.json. They are not claimed to be present in the old GitHub snapshot.
