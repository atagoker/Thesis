# AtaScope: your first hands-on session

Prepared for Ata Göker, 25 October 2026.

## What you are going to do

You do not need to train a model before your first prediction. The project already contains trained models.

Your first session has two different activities:

1. **Prediction:** open a recording and let an existing model classify it.
2. **Commissioning:** run actual teacher–student adaptation on unlabeled target recordings and watch the training events.

Start with Paderborn. Its example buttons select compatible recordings without requiring you to identify a MATLAB channel or sampling rate manually.

## 1. Open the application

Open this folder in Windows File Explorer:

```text
C:\Users\TUF Gaming\Documents\Thesis
```

Double-click `Launch_AtaScope.bat`. Open just one application window. Connect the laptop charger before training.

The launcher uses the existing `.venv`. It checks the Qt desktop dependency and installs it if missing. The application is a local desktop window, not a website.

On **Overview**, wait for the startup activity to finish. Look for **CUDA** and the RTX 3060 device. GPU utilization can be 0% when the application is idle. This is normal.

If the window does not open, run this in your VS Code PowerShell terminal:

```powershell
cd "C:\Users\TUF Gaming\Documents\Thesis"
.\.venv\Scripts\python.exe scripts\desktop_app.py
```

Send the terminal error text if it fails. Do not reinstall PyTorch or recreate the environment without checking the error first.

## 2. Make your first healthy prediction

Click **Signal & prediction** in the left sidebar.

Choose these settings:

| Control | Value |
| --- | --- |
| Dataset / input format | Paderborn · healthy / faulty |
| Model adaptation condition | Reduced speed · 900 rpm |
| Seed | Seed 7 |
| Saved model | Teacher–student · seed 7 |

Then:

1. Click **Healthy example**. This selects a file, but does not run inference.
2. Click **Run prediction**.
3. Wait until the task finishes.
4. Read the class, faulty-class score and window count at the top.

For these settings the example is:

```text
data\raw\paderborn\K006\N09_M07_F10_K006_1.mat
```

The existing seed-7 adapted model previously classified this example as healthy, with approximately 31 windows. Your result is a model decision. It is not independent proof of diagnostic reliability.

Click **Save PNG** at the bottom-right of the app, with the settings, file name,
result and plots visible. Use **Open PNG folder** to find the saved image. You can
rename it `01_healthy_prediction.png` if helpful.

## 3. Make a faulty prediction

Keep the same dataset, condition, seed and saved model.

1. Click **Faulty example**.
2. Click **Run prediction**.
3. Wait for completion.

The selected example is:

```text
data\raw\paderborn\KA22\N09_M07_F10_KA22_1.mat
```

The existing saved teacher previously classified it as faulty with a faulty-class score near 0.8903. Do not type this value into anything or adjust settings to reproduce it. Report the value your application actually produces. If it differs, send the screenshot and session report so we can check which model and recording you used.

Click **Save PNG** again for the faulty result. Each click creates a new file.
You can rename this image `02_faulty_prediction.png`.

### What the plots mean

- **Vibration waveform:** the measured signal in the selected file.
- **Window predictions:** the model's faulty-class scores for short signal segments.
- **Signal spectrum:** a frequency-domain view of the first standardized window, using the nominal sampling rate.
- **Play recording:** a moving cursor through a previously recorded signal. No live sensor is connected.

For Paderborn, the recording decision averages the window scores and uses a fixed threshold of 0.5. A score of 0.89 is not an 89% physical failure risk or a remaining-life estimate.

**Important:** after changing the target condition, click Healthy example or Faulty example again. Changing the condition selector alone does not automatically replace the file path.

## 4. Compare models on the same file

This step is optional for your first session.

Keep the recording fixed. Select **Initial source · seed 7**, then click Run prediction. Record the result. Select **Teacher–student · seed 7**, click Run prediction again and record the result.

You are comparing two models on one example. One example cannot establish that either method is generally better. Use the completed experimental study for that conclusion.

## 5. Watch real commissioning

Click **Live commissioning**.

Choose:

| Control | First practice run | Study-length demonstration |
| --- | --- | --- |
| Target | Reduced speed · 900 rpm | Reduced speed · 900 rpm |
| Seed | Seed 7 | Seed 7 |
| Epochs | 3 | 10 |

An epoch is one training cycle through the source batch schedule. The declared 10-epoch run has 730 source updates in total. A 3-epoch run is a shorter demonstration, not a reproduction of that full study.

Click **Start live training** once. It first checks the data and frozen source artifacts. Wait for actual batch events. Do not start another GPU training job in a separate terminal.

Watch these fields:

| Display | Meaning |
| --- | --- |
| Epoch / batch | How many real training steps have finished |
| Source loss | Error against known source labels |
| Target loss | Learning from accepted teacher pseudo-labels |
| Accepted pseudo-labels | Fraction of teacher guesses passing the confidence gate |
| Confidence | How strongly the teacher prefers its predicted class |
| Disagreement | How often teacher and student choose different classes |
| Source validation F1 | A diagnostic score on source validation bearings, not target test accuracy |

The progress bar follows completed batches. Curves update after completed epochs, so empty curves at startup do not necessarily mean a freeze. Confidence and acceptance can rise even when pseudo-labels are wrong.

Click **Save PNG** after a few epochs, while the top status still says working.
The button works during training and does not stop it. You can rename the export
`03_training_in_progress.png`. Wait for the **Complete** message if you want a
completed checkpoint. You can use **Stop task** to cancel, but a cancelled session
is not a completed training result.

The app adds a successfully completed checkpoint to the prediction model list as **Latest interactive teacher**. Keep both pages set to the same target and seed if you use it for prediction. The existing saved Teacher–student model and the new interactive model are distinct.

## 6. Find the saved evidence

Click **Open session folder** after the relevant task.

Each action gets a separate directory under:

```text
C:\Users\TUF Gaming\Documents\Thesis\outputs\desktop_sessions
```

A prediction session can contain its prediction report and window scores. A training session can contain events, training history, pseudo-label traces and checkpoints. Preserve that folder if you want us to inspect the run.

You do not need to upload the whole dataset again. Send screenshots first. If needed, send the small JSON, JSONL or CSV reports from the relevant session.

## 7. View the completed research study

Click **Experiments**. Select each target condition.

This screen reads the previously saved comparisons between Initial source, Extra source, Source EMA and Teacher–student. A new interactive training run does not automatically recalculate or replace these results.

Click **Save PNG** on this screen and optionally rename the image
`04_saved_experiments.png`. For reduced speed it should identify the chosen
condition and show the four methods. We should also acknowledge the harder
reduced-force result in the presentation.

## 8. What to send back

Send these four images:

1. Healthy prediction, with settings and file name visible.
2. Faulty prediction, with the same settings visible.
3. Training while it is running, with completed epochs and curves visible.
4. Experiments, with the target selector and results visible.

Use **Save PNG** or **Ctrl+Shift+S** inside AtaScope. The app saves a 2×-resolution
PNG of the visible window. Maximize the app first for presentation images. Click
**Open PNG folder** and attach the images here. Files save automatically under:

```text
C:\Users\TUF Gaming\Documents\Thesis\outputs\presentation_exports
```

If AtaScope was already open before the Save PNG feature was installed, close it
after any active task finishes and launch it again to load the new buttons.

Tell me whether your training run used 3 or 10 epochs and whether it completed. If any error occurs, send the complete error text and a screenshot rather than changing random settings.

## What you can say in the presentation

> I loaded recorded bearing vibration data and ran a saved model to obtain window-level scores and a recording-level healthy or faulty decision. I also launched a separate commissioning session and observed real teacher–student training events. The training loop uses source labels and unlabeled target inputs. The experiment screen displays the completed controlled study separately from my new interactive run.

Your screenshots demonstrate that you can operate the prototype. They do not establish a new accuracy result. The current saved study still does not demonstrate an average teacher–student advantage over the matched source EMA control.

## If something goes wrong

- **No window:** use the terminal command above and send the error.
- **Empty model list:** send a screenshot. Do not choose an unrelated `.pt` file.
- **Recording missing:** click an example button again after selecting the target condition.
- **Wrong result:** preserve the result, file name, model and session report. A diagnostic mistake is evidence to investigate.
- **Training error or failed provenance check:** send the log. Do not delete or modify the frozen manifests to bypass the check.
- **Plots appear unchanged:** check completed epoch count. Curves refresh per epoch, not on every batch.
- **Experiments did not change after training:** expected. It displays saved research results.
