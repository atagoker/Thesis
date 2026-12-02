# AtaScope thesis progress presentation

Author: Ata Göker
Date: 22 October 2026

## How to use this presentation

The PowerPoint contains 29 main slides and 3 backup slides. The suggested timings total 28 minutes 40 seconds, excluding questions and the optional demonstration. The explanatory script contains approximately 3610 words. Rehearse with a timer. Speaking pace, pauses and questions change the duration. Use PowerPoint Presenter View to see the notes while the audience sees only the slide. Do not read reference URLs aloud.

The deck uses real AtaScope screenshots and saved project results. It describes approximately 60% completion as an informal planning estimate, not a measured or supervisor-approved percentage. Teacher–student has not consistently beaten the source EMA control. Do not claim industrial validation, source-free training, live sensor acquisition, calibrated risk, cross-dataset transfer or a complete CAT reproduction.

## Suggested rehearsal

1. Read the complete script once and check that you can explain each term.
2. Rehearse the main slides with a timer. Aim for about 25–29 minutes, and do not rush below 20 minutes.
3. Spend more time on the pipeline, controls and confidence failure if the audience needs background.
4. Keep the three backup slides for questions. A live demo adds 3–5 minutes and is optional.
5. Verify the supervisor's name and title and the date before delivery.

## Slide-by-slide script

### 1. AtaScope: thesis progress

Suggested time: 40 seconds.

My thesis studies how to commission a vibration-based bearing diagnosis model on an object whose fault labels are unavailable. Today I will explain the implemented system, the experiments we have actually completed, and the work still needed for the thesis. The application is called AtaScope. It runs locally as a native desktop program. The central result is deliberately cautious. Teacher–student adaptation improves over the initial source model on average, but the matched source EMA control performs slightly better. Understanding this difference is part of the research contribution. The figures in this talk come from saved experiments, rather than from an animation or a simulated dashboard.

Source note: Progress review, 22 October 2026

### 2. Progress since the first presentation

Suggested time: 60 seconds.

The first presentation defined the problem, introduced the teacher–student idea, and proposed a CWRU baseline. It explicitly stated that no models had been trained yet. That gives us a concrete starting point. We now have a working GPU environment, verified data preparation, trained baselines, an adaptation implementation and matched controls. We have also expanded the study to Paderborn with disjoint physical bearings. AtaScope exposes the pipeline through a native desktop interface. A substantial English draft now documents the work. These are completed artifacts, but they do not mean that the scientific question has a positive answer or that the thesis has received final approval. The current stage is a working prototype with an exploratory experimental study.

Source note: First presentation, slide 6. Current evidence [10]

### 3. The commissioning problem

Suggested time: 55 seconds.

Imagine a model that learns healthy and faulty vibration patterns in a laboratory. A new installation can operate at a different speed, torque or radial force. Those changes alter the signal distribution even when the health classes retain the same meaning. This is domain shift. A commissioning procedure tries to adapt the diagnostic model to that new distribution. In this thesis the source examples carry labels. Target examples do not supply labels to training. The model may therefore learn from target inputs, but it must not use their reference answers to select a checkpoint or tune a threshold. Our experiments represent this situation using public bearing datasets. They do not establish performance on an industrial machine that we have newly instrumented.

Source note: Domain adaptation motivation [1]. Benchmark scope [6,7]

### 4. The implemented diagnostic pipeline

Suggested time: 65 seconds.

This diagram is the whole project in one view. Source recordings first pass through validation and signal preprocessing. A small one-dimensional convolutional network learns from labeled source windows. We then copy that source model into a student and an EMA teacher. Unlabeled target recordings enter the adaptation loop. The teacher creates provisional labels, and the student learns from accepted predictions while retaining source supervision. Once a run finishes, we freeze its checkpoint. A separate evaluator then compares recording-level decisions against held-out reference labels. AtaScope uses the same model code to inspect a recording, launch a new commissioning session and display the saved experiment summaries. The label boundary is essential: the evaluator sits after training, rather than inside the adaptation feedback loop.

Source note: Implemented workflow [10]. Target reference labels remain outside training

### 5. Methodological foundations

Suggested time: 65 seconds.

Four ideas guide the implementation. Mean Teacher supplies the idea of averaging student weights to build a more stable teacher. FixMatch motivates consistency between weakly and strongly perturbed versions of the same unlabeled input, with a confidence gate. The Calibrated Adaptive Teacher paper brings this discussion directly into fault diagnosis and highlights unreliable confidence under domain shift. Yu and colleagues study source-free adaptation, which is relevant context but a different data-access setting. Our prototype keeps source data available during adaptation. It uses a fixed confidence threshold and hard pseudo-label cross-entropy. It does not reproduce CAT's full calibration, adversarial alignment or other objectives. We ran a compatibility check of the official CAT CNN, but that is substantially narrower than reproducing the complete published method and reported benchmark results.

Source note: Foundations [1–5]. Implementation scope [10]

### 6. Two datasets, two separate experiments

Suggested time: 60 seconds.

We began with a manageable CWRU pilot to test the entire engineering pipeline. It uses forty original MATLAB files and four classes: healthy, inner race, ball and outer race. The target conditions differ by motor load. This pilot uses separated time regions, but it does not establish independent-bearing generalization. We then added Paderborn to make the specimen split more explicit and to study a harder binary task. The downloaded Paderborn collection contains thirty-two bearings and four operating conditions. Of 2,560 recordings audited, 2,559 passed the numerical read checks. One file could not be read by the installed SciPy loader and falls outside the selected modeling partitions. These are separate experiments with different tasks and splitting rules. We have not trained on CWRU and transferred that network to Paderborn.

Source note: Official data [6,7]. Project data audit [10]

### 7. Physical bearing separation

Suggested time: 65 seconds.

Paderborn lets us assign every bearing to one role. Fifteen bearings supply source training data, five supply source validation, six supply unlabeled target adaptation data and six supply held-out evaluation data. No recording from one bearing crosses these groups. This matters because different windows from the same physical bearing can share distinctive characteristics. Randomly splitting those windows can make testing too similar to training. We use 1,240 selected recordings, producing 38,522 windows. The larger import contains other recordings that are not part of this fixed protocol. There is still an important limitation: the six evaluation bearings include only one healthy bearing and five faulty bearings. Repeated recordings and three random seeds increase observations, but they do not create additional independent healthy specimens.

Source note: Paderborn fixed split and prepared data [10]

### 8. Operating-condition shifts

Suggested time: 55 seconds.

The source operating condition is fifteen hundred revolutions per minute, point seven newton metres of torque and one thousand newtons of radial force. Each target changes one nominal operating factor. The speed target reduces rotation to nine hundred revolutions per minute. The torque target reduces torque to point one newton metres. The force target reduces radial force to four hundred newtons. We commission a separate model for each target and seed, always restarting from the corresponding frozen source checkpoint. We never adapt successively across the three target conditions. This keeps the transfer tasks interpretable. Condition changes occur together with a shift to the adaptation and evaluation bearing groups, so a performance change cannot be attributed to operating condition alone without considering specimen differences.

Source note: Condition definitions from Paderborn [7]. Task protocol [10]

### 9. Signal preprocessing

Suggested time: 60 seconds.

The model receives short signal windows rather than an entire four-second recording. For Paderborn we use the dataset's nominal sixty-four kilohertz rate and resample to sixteen kilohertz. We trim filter edges, create nonoverlapping windows of 2,048 samples and normalize each window independently to zero mean and unit variance. A typical four-second recording gives thirty-one windows. At sixteen kilohertz, one window spans approximately 128 milliseconds. This keeps the input size consistent and makes computation manageable. The recording prediction averages the window softmax scores. The FFT displayed in AtaScope helps inspect the signal, but this CNN trains on the time series, not on a spectrogram. An audit also found disagreements in some embedded time-axis metadata. Frequency displays therefore retain a nominal-rate caveat until this issue is corroborated.

Source note: Paderborn preparation and metadata audit [10]

### 10. The source model

Suggested time: 55 seconds.

The baseline is intentionally small. It contains three one-dimensional convolutional blocks with sixteen, thirty-two and sixty-four channels, followed by global average pooling and a binary output head. The Paderborn model has 15,810 trainable parameters. Group normalization helps avoid dependence on running batch-normalization statistics. We train the source model with labeled source data and a balanced sampler. Source validation chooses the initial checkpoint using recording macro F1. The three selected checkpoints occur early in training, and source-validation performance is variable. This warns us that the source model itself is sensitive to which bearings it sees. For an entire recording, we average the faulty-class window scores and use a fixed point-five decision threshold. That score is a model output and has not been calibrated as a probability of machine failure.

Source note: Frozen Paderborn source baseline v1 [10]

### 11. Teacher–student adaptation

Suggested time: 70 seconds.

At the start of commissioning, the student and teacher receive identical copies of the frozen source network. The teacher processes a weakly perturbed target window and predicts a provisional class. We keep that pseudo-label only if its maximum softmax confidence reaches point nine. The student processes a stronger perturbation of the same underlying signal and learns to predict the accepted class. It also continues learning from correctly labeled source windows. After each student optimizer step, the teacher weights move slightly towards the updated student weights using an exponential moving average. The teacher itself does not receive gradients. The purpose is to make predictions stable under small perturbations, while retaining the source task. A pseudo-label can still be wrong. Weight averaging and a high confidence threshold cannot guarantee that target examples have the correct health label.

Source note: EMA foundation [2]. Weak/strong pseudo-label idea [3]. Implementation [10]

### 12. One training update

Suggested time: 70 seconds.

The implementation uses a deliberately simple objective. Source cross-entropy compares source predictions with true source labels. The target term compares the student's strongly perturbed prediction with the teacher's hard pseudo-label. Its mask removes rejected examples from the gradient. We divide by the full target batch size, so a low acceptance fraction also reduces the target contribution. If no pseudo-label passes the threshold, the target loss is a finite zero and source learning can still continue. The target weight rises linearly across ten epochs to point five. The teacher update combines ninety-nine percent of the previous teacher weights with one percent of the latest student weights. This implementation enforces consistency through hard-label cross-entropy. It does not add a separate mean-squared-error or KL-divergence consistency term. These details matter when comparing our prototype to the original literature.

Source note: Exact objective and frozen hyperparameters [10]

### 13. Controls that isolate the target-data effect

Suggested time: 70 seconds.

An improvement over the initial source checkpoint does not automatically show that unlabeled target data helped. Extra optimizer steps may improve a model even when it sees only more source data. Weight averaging may provide another benefit. We therefore compare four methods. The initial source checkpoint supplies the starting point. Continued source training controls for additional training. Source EMA adds averaging to that same source-only trajectory. Teacher–student adaptation adds unlabeled target pseudo-label learning while keeping source supervision and EMA. For the Paderborn extension we match the source batch sequence and training budget. The most important comparison is teacher–student against source EMA, because it asks whether the target learning term adds value beyond those simpler factors. This control is why the final scientific conclusion is more cautious than the initial-versus-adapted improvement alone would suggest.

Source note: Matched-control design [10]

### 14. The completed Paderborn experiment

Suggested time: 65 seconds.

We ran three seeds, seven, seventeen and twenty-seven, and three separate target conditions. For each seed, a matched source-only training trajectory produces the extra-source model and its EMA control. Each target also receives a separate teacher–student trajectory. This gives twelve new training trajectories: three controls and nine adaptations. Each uses ten epochs and 730 matched source updates. The four methods across three targets and three seeds produce thirty-six primary recording-level results. We freeze the final adaptation checkpoint at the declared epoch and evaluate afterwards. The target truth does not choose the best epoch. We should also disclose that this extension is exploratory: we inspected the earlier baseline test results before designing it. It is a documented and fixed extension, but not an untouched external confirmation study or preregistered experiment.

Source note: Paderborn commissioning protocol v1 and results [10]

### 15. CWRU pilot results

Suggested time: 60 seconds.

The first numerical pilot uses four health classes and load transfer tasks on CWRU. The chart averages macro F1 across three target loads and three random seeds. The initial source model reaches about eighty-four point six-five percent. Teacher–student reaches about eighty-six point zero-seven percent. However, extra source training reaches about eighty-seven point two-zero percent, while source EMA reaches eighty-six point one-one percent. The teacher and EMA predictions are identical in eight of the nine task-seed pairs. This pilot therefore confirms that the software runs, but it does not show a target-data advantage over the simpler controls. Binary healthy-versus-faulty separation is already saturated within this restricted subset. The source EMA control was added after inspecting the initial pilot results, and the report discloses that chronology. These results motivated the more explicit Paderborn study.

Source note: Own CWRU pilot. Mean window macro F1 across 3 loads × 3 seeds [10]

### 16. Paderborn aggregate results

Suggested time: 70 seconds.

The Paderborn experiment is a binary, recording-level problem with disjoint physical bearings. Across the nine target-seed pairs, the initial source mean macro F1 is fifty-six point three-four percent. Continued source training raises it to sixty-five point four-two percent. Source EMA reaches sixty-six point eight-four percent. Teacher–student reaches sixty-six point three-eight percent. Therefore the adapted teacher improves by about ten point zero-four percentage points over the initial source model. Against source EMA, however, its mean difference is minus zero point four-six percentage points. We do not have evidence that target pseudo-label learning improves the average result beyond the averaging control. In the paired comparison it improves three cases, worsens three cases and ties three cases. These are exploratory observations, not a claim of statistical superiority or a deployment-level reliability estimate.

Source note: Own Paderborn study. Mean recording macro F1 across 3 targets × 3 seeds [10]

### 17. The aggregate hides condition sensitivity

Suggested time: 65 seconds.

Separating the target conditions makes the problem clearer. On reduced torque, all three further-trained methods achieve one hundred percent recording macro F1 for this particular held-out set. On reduced speed, teacher–student and source EMA are close, around sixty-five percent. Reduced radial force is much harder, with macro F1 near the mid-thirties. Teacher–student is slightly worse than source EMA in that condition. Each bar averages three random seeds, but the held-out bearings remain the same. Seed standard deviations describe optimization variability and should not be interpreted as confidence intervals over a population of machines. The perfect reduced-torque result also does not imply that pseudo-labels were all correct, because adaptation and evaluation involve different bearings. The next question is why the force target remains difficult despite very confident teacher predictions.

Source note: Own Paderborn recording results, 3 seeds per condition [10]

### 18. Confident pseudo-labels can be wrong

Suggested time: 70 seconds.

We audited the pseudo-labels that the model actually consumed during training. This analysis joins reference labels only after freezing the training outputs, so it cannot feed back into optimization. The reduced-force target provides the clearest failure. In the final epoch, accepted pseudo-labels have average confidence between about ninety-eight point five and ninety-nine point two percent. Yet only about twenty to twenty-eight percent of those accepted labels are correct, depending on the seed. The accepted predictions concentrate heavily on healthy, although the target bearing group contains many faulty recordings. This is a confirmation-bias mechanism: the student can reinforce confident mistakes, and the EMA teacher can follow it. The observation supports investigating calibration, class balance or alignment. It does not by itself prove that a particular extension will solve the problem.

Source note: Actual final-epoch training exposures, reduced force. Retrospective audit [10]

### 19. A detector must also find the faults

Suggested time: 70 seconds.

Macro F1 balances the two class-specific F1 values, but diagnosis needs additional metrics. Fault recall measures the fraction of faulty recordings the detector actually identifies. Healthy false-positive rate measures the fraction of healthy recordings that it wrongly flags. On reduced force, teacher–student fault recall averages only twenty-one point three-three percent. Healthy false-positive rate is zero in these experiments, but the evaluation group contains only one healthy bearing. A model that predicts healthy too often can therefore look reassuring on false alarms while missing many faults. The teacher also obtains perfect ROC AUC in these target tasks. That means the scores rank the held-out classes well, but the fixed point-five threshold still gives poor decisions in the force condition. We report this distinction rather than using target labels to choose a better threshold retrospectively.

Source note: Fixed recording threshold 0.5. Paderborn target evaluation [10]

### 20. AtaScope: native diagnostic workspace

Suggested time: 55 seconds.

The engineering part now has an active user interface. AtaScope is a native Windows application built with Qt widgets through PySide6, with embedded Matplotlib plots and PyTorch inference. It does not run as a website. The overview shows the current compute device and the saved Paderborn study. The saved results remain clearly identified, so launching a new session does not silently replace the published experiment. The interface gives access to recording inspection, live commissioning and experiment comparisons. This screenshot comes from the actual application. A desktop application makes the pipeline easier to demonstrate and operate, but it does not increase diagnostic accuracy by itself. Its value is visibility: the user can see which data and model are active, whether the GPU is available, and where the session writes its outputs.

Source note: Actual AtaScope Qt capture. Engineering implementation [10]

### 21. AtaScope: a recording-level prediction

Suggested time: 60 seconds.

The signal page starts with a real MATLAB recording. The user selects the dataset, operating condition and saved model. AtaScope reads the waveform, prepares the same model windows and runs inference on the available device. This example uses a held-out faulty reduced-speed recording, KA22, and the seed-seven adapted teacher. It produces thirty-one window scores and a mean faulty-class score of approximately point eight-nine-zero-three. The application labels the recording faulty at the fixed threshold. The lower plot shows why the aggregate decision differs from individual windows. The score is not a calibrated estimate of failure risk, remaining useful life or maintenance urgency. The playback control moves through a recorded signal for inspection. We have not connected the application to a live accelerometer, and this demonstration is not an additional independent validation dataset.

Source note: Actual AtaScope prediction. KA22, reduced speed, seed 7 [10]

### 22. AtaScope: actual training progress

Suggested time: 65 seconds.

The commissioning page launches a real background training process. The interface remains responsive while a worker performs source and target batches. Here the screenshot captures epoch three of a ten-epoch run. It shows source loss, accepted pseudo-label coverage and source-validation F1, plus curves for confidence and teacher–student disagreement. These quantities arrive from actual training events, rather than from a preset animation. Notice that source validation does not expose target truth. Also, higher acceptance or lower disagreement should not be read as proof of improved target accuracy. The earlier force-target failure shows why. Each desktop session writes into a new output directory, preserving the frozen experiment artifacts. The stop control requests a clean cancellation, with a fallback termination if the worker cannot stop promptly. The full ten-epoch validation run matched the original training trajectory.

Source note: Actual AtaScope training capture. Live batch/epoch events [10]

### 23. AtaScope: saved experiment comparison

Suggested time: 55 seconds.

The experiment screen reads the saved study summaries. A condition selector compares the same four methods on the same held-out bearing group. The chart gives the main macro F1 comparison, while the table also reports balanced accuracy, fault recall and healthy false-positive rate. This screenshot shows the reduced-speed condition. The interface displays the average result across all targets below the condition-specific view, preventing a favorable condition from standing in for the whole study. It also warns about the limited independent healthy-bearing coverage. The distinction between live session data and the frozen saved study is deliberate. A new run may be useful for checking the implementation, but it becomes research evidence only after its protocol, checkpoint and evaluation are recorded consistently. The UI helps inspect evidence and does not change the evidence's scientific limitations.

Source note: Actual AtaScope experiments screen. Saved study, reduced speed [10]

### 24. Software verification and reproducibility

Suggested time: 60 seconds.

We have several layers of engineering evidence. The environment check verifies that PyTorch can execute a synthetic training step on the RTX 3060 laptop GPU. The current unit suite contains twenty-six passing tests covering signal handling, split boundaries, target-label exclusion, pseudo-label gradients, EMA behavior and desktop integration. A complete desktop commissioning check ran 730 source updates and reproduced the original teacher state and source batch sequence. An exact replay also reconciled model tensors, histories and pseudo-label traces for the declared reduced-speed seed-seven case. Frozen artifact checks use hashes to detect changed inputs and checkpoints. These checks support correct implementation and reproducibility within the tested environment. They do not prove that the model generalizes to every bearing, that the benchmark metadata is perfect, or that a real installation will be safe to monitor automatically.

Source note: Unit, replay, frozen-artifact and desktop verification records [10]

### 25. Why “around 60%” is a reasonable milestone

Suggested time: 65 seconds.

The sixty-percent description is an informal planning estimate, not a number computed from lines of code or approved by the supervisor. The strongest argument is milestone coverage. We have a defined question and literature foundation. We have imported and audited datasets, a complete training and adaptation pipeline, controlled exploratory experiments and a usable native prototype. We also have an English thesis draft. The remaining work is substantial: I need to understand and defend every design decision, review the draft with the supervisor, strengthen the final evaluation boundary and complete focused experiments where feasible. Institutional formatting and the defense also remain. For this reason I would describe the project as roughly sixty percent complete overall, with the prototype further along than the final scientific and writing stage. A supervisor may reasonably assess these parts differently.

Source note: Informal planning judgment, not a measured or supervisor-approved percentage

### 26. Remaining research and thesis work

Suggested time: 65 seconds.

The next work should follow the failure evidence rather than simply run a larger network. First, we need to agree a final development and confirmation boundary with the supervisor, because the existing results have already been inspected. On the development side we can test focused ablations that remove pseudo-label learning, change the confidence strategy or vary augmentation strength. The source EMA control must remain in every comparison. Calibration is a justified direction from the literature, but source calibration may not transfer automatically, so it needs its own careful evaluation without tuning on final target labels. We should seek independent bearing or dataset confirmation where the available data allow it, and resolve the sampling metadata questions. In parallel, I need to revise the thesis draft, verify citations, apply the university format and rehearse the explanation of both positive and negative results.

Source note: Proposed next work. Supervisor agreement and an independent confirmation boundary required

### 27. Current conclusion

Suggested time: 55 seconds.

The thesis now has a working end-to-end diagnostic prototype and enough saved evidence for a substantive progress presentation. The teacher–student system can train with source labels and unlabeled target vibration signals. The matched controls show that this particular implementation does not add a consistent average benefit beyond source EMA. The reduced-force audit identifies a concrete weakness: highly confident but incorrect pseudo-labels, together with low fault recall. These findings are useful because they show where a commissioning method needs safeguards and stronger evaluation. My next milestone is to refine and confirm that conclusion under an agreed evaluation protocol, rather than promise that adaptation must improve every task. That is the current research outcome and the basis for the remaining thesis work.

Source note: Own exploratory findings [10]

### 28. References: methods

Suggested time: 25 seconds.

These are the primary method sources. Mean Teacher and FixMatch motivate components of the implemented prototype. CAT is the principal fault-diagnosis reference and motivates further work on confidence calibration. Guo and colleagues provide the general calibration background. Yu and colleagues discuss a different source-free setting. The full citations and clickable source URLs also appear in the speaker guide.

Source note: Primary literature, accessed 22 October 2026

### 29. References: data and project evidence

Suggested time: 25 seconds.

The dataset sources deserve explicit attribution. CWRU supplies the first pilot data. The Paderborn collection comes from Christian Lessmeier and colleagues at the Chair of Design and Drive Technology, Paderborn University. The benchmark publication describes the experimental conditions and data. Smith and Randall provide important context about interpreting CWRU. The public project repository contains our own implementation, frozen protocols and result tables. The separate official CAT repository is an external reference implementation, not a claim that all its methods have been reproduced here. The project evidence for this presentation is pinned to the repository state identified in the speaker guide.

Source note: Data attribution and reproducible local research evidence

### 30. Backup: scope and limitations (backup)

No planned talk time.

Use this slide to answer questions about scientific scope. Label-free applies to target training labels only. Source labels remain available. CWRU and Paderborn are separate studies. The Paderborn extension is exploratory because baseline test results were already known. The target training files exclude labels, and the evaluator loads reference labels after output freezing. There is only one independent healthy bearing in the held-out group. No industrial-machine validation, streaming sensor acquisition, calibrated risk estimate or complete CAT replication has been completed. These boundaries should remain explicit when presenting the prototype.

Source note: Backup. Excluded from planned talk duration

### 31. Backup: control-by-condition results (backup)

No planned talk time.

This table gives mean recording macro F1 plus sample standard deviation over the three seeds. The standard deviations summarize optimization variability on the same fixed physical bearing split. They are not population confidence intervals. All means come directly from the saved Paderborn summary CSV.

Source note: Recording macro F1 %, mean ± sample SD across 3 seeds [10]

### 32. Backup: demonstration sequence (backup)

No planned talk time.

If a live demonstration is requested, open AtaScope before the talk and verify that no other GPU experiment is active. Start with the overview, then load a healthy and faulty example in the reduced-speed condition using the seed-seven teacher. Explain the recorded waveform, window scores and mean score. Launch a short new commissioning session only if there is enough time. Observe real batch progress and stop it cleanly. Finish in Experiments, which displays the saved study separately. If the laptop cannot run the demonstration, the actual application screenshots in the main deck provide a complete static fallback. Do not report a new desktop run as an additional scientific result without documenting and evaluating it.

Source note: Optional demo. Allow 3–5 additional minutes.

## Primary references

- cat: https://doi.org/10.3390/s24237539
- mean: https://arxiv.org/abs/1703.01780
- fix: https://arxiv.org/abs/2001.07685
- cal: https://proceedings.mlr.press/v70/guo17a.html
- yu: https://doi.org/10.1016/j.ress.2024.110181
- cwru: https://engineering.case.edu/bearingdatacenter/welcome
- pu: https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
- puPaper: https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf
- smith: https://doi.org/10.1016/j.ymssp.2015.04.021
- code: https://github.com/EPFL-IMOS/CAT

## Project evidence snapshot

https://github.com/atagoker/Thesis/tree/6d920eda1a0640384ddeeec4ab40986796acf3e4

Main study: reports/PADERBORN_COMMISSIONING_RESULTS.md
Protocol: reports/PADERBORN_COMMISSIONING_PROTOCOL_V1.md
CWRU: reports/PILOT_RESULTS.md
UI: reports/DESKTOP_UI.md
Progress: reports/THESIS_PROGRESS.md

## Likely questions and concise answers

**Why use teacher–student if it did not beat EMA?**
The thesis evaluates whether it helps. Matched controls and the failure audit show that this fixed-threshold implementation has not demonstrated an additional average target-data benefit. A negative result with a controlled protocol is informative.

**What does label-free mean?**
The adaptation loop receives source labels and unlabeled target signals. Target reference labels remain for retrospective evaluation after freezing outputs.

**Why not report only 100% on reduced torque?**
The other conditions are much harder. A condition-specific success cannot substitute for the full experimental matrix.

**Is 0.89 a failure probability?**
No. It is the mean faulty-class model score under the current model and preprocessing. It is not calibrated as risk or remaining useful life.

**What is still missing?**
Supervisor review, stronger confirmation boundaries, focused ablations, metadata corroboration, final writing and formatting, and defense preparation. Full CAT reproduction remains outside the completed study.

**Is the 60% exact?**
No. It is an approximate milestone-based assessment of overall progress, with the prototype more advanced than final research confirmation and thesis approval.
