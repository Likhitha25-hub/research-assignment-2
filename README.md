# Does photometric jitter make a segmentation model less sensitive to brightness?

Likhitha Jonnala (24077942)

## What the notebook investigates

`Likhitha-photometric-jitter.ipynb` trains one five-class segmentation network (background, person, car, chair, clock) in three arms that differ only in the colour jitter applied to the training crops: none, mild and strong. The jitter ranges are in the configuration cell. Each arm is trained with three seeds. Every trained model is then scored on the test split at several brightness multipliers, so each arm gets a degradation curve next to its ordinary test score, and I can ask whether jitter makes that curve flatter and what it costs at natural brightness.

The network is a DenseNet-121 encoder with ImageNet weights and a U-Net style decoder. All arms share the split, the seeds, the starting weights, the crop sequence, the RAdam optimiser with a linearly decaying rate, the class-balanced cross-entropy and the number of updates. A pretrained torchvision FCN-ResNet50 is run through the same stress test as a reference on the three classes it shares with my task.

## Where to put the data

The notebook looks for `RMDS_segmentation_dataset_semA_2026.zip`, or an extracted copy that holds `annotations.json` and the images, in the working folder. On Colab the working folder is `/content`. If the data is not there, the data cell opens an upload dialog on Colab and stops with a message anywhere else.

The generated images are read from the `gemini` folder, or from `Gemini-images.zip` if the folder is missing. Both are supplied with the notebook. On Colab, upload `Gemini-images.zip` to `/content` before running, or choose it when the upload dialog appears.

## Running on Google Colab

1. Open the notebook in Colab and set the runtime type to T4 GPU.
2. Upload the dataset zip and `Gemini-images.zip` to `/content` using the file panel.
3. Choose Run all. The cells are meant to be run once, top to bottom.
4. When the last cell finishes, the browser downloads `photometric_jitter_evidence.zip`. Keep it, because Colab deletes the files when the session ends.

`START_CLEAN = True` in the first code cell removes the `evidence` and `checkpoints` folders before the run, so every table and figure comes from that run. If a session drops part of the way through training, set it to `False` and run all again. Finished runs are reused only when the hash of their configuration, split and loss weights matches the current one, and their saved epoch log is printed again.

The expected runtime is the projection printed by the timing cell, just before training starts. In the saved run on a Tesla T4 the timing cell projected 88.9 minutes, the training cell reported 71.4 minutes elapsed when all nine runs had finished, and the last cell printed a total session time of 75.4 minutes.

## Results of the saved run

Test split, IoU in %, seed mean +/- sample SD over three seeds at natural brightness. Retention is the lowest score on the brightness curve divided by the natural score.

| arm | fg4 | fg3 | fg4 retention | fg3 retention |
| --- | --- | --- | --- | --- |
| none | 46.18 +/- 3.18 | 48.86 +/- 0.76 | 0.870 +/- 0.018 | 0.954 +/- 0.006 |
| mild | 45.54 +/- 5.59 | 48.35 +/- 2.07 | 0.921 +/- 0.037 | 0.973 +/- 0.015 |
| strong | 49.52 +/- 1.67 | 49.78 +/- 0.84 | 0.904 +/- 0.036 | 0.974 +/- 0.004 |

## Run order

The sections follow the questions in the headings: settings and environment, data loading and annotation audit, split and loss weights, exploration of the training split, the model and the shared training recipe, the timing pilot, training, selection on validation, the brightness stress test on the test split, the comparison between arms, the test galleries, the pretrained comparator, inference on the generated images, and packaging.

## What the run writes

Everything is written under `evidence/`.

| File or folder | Contents |
| --- | --- |
| `config.json` | every setting in the configuration cell |
| `environment.json` | Python version, package versions, device and GPU name |
| `split_manifest.json` | image IDs of the training, validation and test splits |
| `duplicates.json` | near-duplicate pairs found by the difference hash and the threshold used |
| `loss_weights.json` | class-balanced loss weights and the training image counts they come from |
| `model_parameters.json` | encoder, decoder and total parameter counts of the built model |
| `runs/<arm>-<seed>/history.json` | per-epoch loss, learning rate, validation scores per class and elapsed time |
| `runs/<arm>-<seed>/run.json` | configuration hash, best epoch and its validation scores |
| `runs/<arm>-<seed>/val_counts.npz` | per-image confusion counts on validation at the best epoch |
| `runs/<arm>-<seed>/test_counts.npz` | per-image confusion and boundary counts on test for every brightness level, at original resolution |
| `selection.json` | the validation rule, the arm means, the selected run and the time it was written |
| `selected_model.pt` | weights of the selected run |
| `tables/category_audit.csv` | instances and images per annotated category and the label it maps to |
| `tables/class_table_by_split.csv` | images, pixels and pixel shares per class and split |
| `tables/eda_stress_levels.csv`, `tables/eda_class_size_and_brightness.csv` | exploration tables from the training split |
| `tables/validation_by_run.csv` | validation scores of every run at its best epoch |
| `tables/test_per_run.csv`, `tables/test_by_arm.csv` | IoU, Dice, precision and recall on test per run, and seed mean and sample SD per arm |
| `tables/test_confusion_natural.npz` | summed test confusion matrix of every run at natural brightness |
| `tables/stress_curves.csv`, `tables/stress_summary_by_arm.csv` | scores per run and brightness level, and the curve measures per arm |
| `tables/bootstrap.csv`, `tables/arm_contrasts.csv` | paired image-level bootstrap intervals and per-seed differences between arms |
| `tables/class_contrasts.csv`, `tables/image_cases.csv` | per-class differences against the none arm, and per-image scores used to find where jitter helped and hurt |
| `tables/comparator.csv` | FCN-ResNet50 scores per brightness level and the gap to my models |
| `tables/gemini_class_shares.csv` | predicted class share and measured luminance of every generated image |
| `figures/` | exploration figures, training curves, stress curves, confusion matrix of the selected run, two test galleries, comparator curves and the generated-image grid |
| `inference_demo/` | one test image with its predicted label map and overlay |
| `gemini/` | predicted label map and overlay for every generated image |

Checkpoints of all runs are kept in `checkpoints/` during the session and are not part of the zip. Only the selected model is.

## Inference on a new image

After the notebook has run, call the function from a new cell:

```python
labels = segment_image("my_photo.jpg", DEPLOYED, "my_predictions")
```

It applies the evaluation transform, returns a label map with the same height and width as the picture (0 background, 1 person, 2 car, 3 chair, 4 clock) and saves `my_photo_labels.png` and `my_photo_overlay.png`, the second with a class legend, in the folder given.

The weights of the selected model are in `selected_model.pt` inside the evidence zip. The inference cell shows how they are loaded back into `DenseUNet`, and it reads them from that file and not from memory, so the same lines work in a later session once the cells above it have been run.

## Requirements

`requirements.txt` lists the packages the notebook imports. Colab already has all of them except `pycocotools`, which the first cell installs if it is missing. The exact versions used in a run are recorded in `evidence/environment.json`.
