# Brain MRI Explorer

A PyTorch model trained from scratch predicts a four-class label and a binary tumor mask from the same T1 MRI slice. The Streamlit demo runs the saved checkpoint on CPU and displays class scores, an overlay and a downloadable mask. Upload a de-identified slice in the Inspect a slice tab.

See [ML experiments](#ml-experiments) for encoder comparisons, CBAM, loss ablations and robustness testing.

## Run the demo

From this folder, use Python 3.11 or later:

```sh
python3.11 -m venv .venv-app
source .venv-app/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

In the prepared Mac workspace the environment is already installed. Run `.venv-app/bin/streamlit run app.py`.

## Data and evaluation

BRISC 2025 supplies 5,000 training and 1,000 test slices. The model sees grayscale images resized to 128 × 128. We hashed those input pixels to identify identical samples, retained the test copy first across splits, and removed 144 repeated inputs. We split development images by class with seed 42. Final counts were 4,134 training, 730 validation and 992 test slices. Splits are image-level. The manifest lacks patient identifiers, and near-duplicates or repeated patients could span splits.

The shared four-stage convolutional encoder feeds a pooled classification head and a skip-connected mask decoder. Training used AdamW, cosine learning-rate decay, horizontal flips, mixed precision and batch size 64. Images and masks were preloaded onto the GPU. The loss combines classification cross-entropy, mask binary cross-entropy and soft Dice loss. No-tumor examples use empty reference masks. Checkpoint selection maximized validation macro F1 plus tumor-slice Dice over 12 epochs. Epoch 12 was selected. Both heads make predictions independently, with a fixed mask probability threshold of 0.5.

## Held-out results

| Measure | Result |
| --- | ---: |
| Four-class accuracy | 893/992 (90.02%) |
| Macro precision / recall / F1 | 0.888 / 0.914 / 0.892 |
| Tumor-positive mean Dice / IoU (853 slices) | 0.663 / 0.544 |
| Tumor area fraction RMSE / R² (all 992 slices) | 0.01353 / 0.554 |

Area fraction is the number of mask pixels divided by the number of pixels in the resized frame. Its RMSE is equivalent to 1.35 percentage points of frame area. Positive-slice overlap is the unweighted mean over individual masks.

| True class | Precision | Recall | F1 | Slices |
| --- | ---: | ---: | ---: | ---: |
| Glioma | 0.975 | 0.929 | 0.951 | 253 |
| Meningioma | 0.929 | 0.737 | 0.822 | 300 |
| No tumor | 0.704 | 0.993 | 0.824 | 139 |
| Pituitary | 0.943 | 0.997 | 0.969 | 300 |

The largest error was meningioma predicted as no tumor (58 of 300 meningioma slices). Validation macro F1 was 0.971 versus 0.892 on the held-out split. Research demonstration only. Scores are uncalibrated, and external clinical performance is unknown.

## ML experiments

[Experiment report](reports/README.md) · [Frozen checkpoint measurements](reports/robustness.json)

Adding synthetic Gaussian noise to the 992 held-out inputs reduced the saved model's macro F1 from 0.892 to 0.521. The experiments investigate this failure with paired fine-tuning runs, compare alternative CNN encoders and isolate the effects of attention and loss functions. The demo continues to load the original checkpoint.

### Run the comparisons

Use the BRISC directory described below. Each command expects a **new output directory**. The standard demo dependencies cover BrainNet, CBAM, the loss comparisons and the audit. Only the alternative encoders need torchvision.

```sh
python -m pip install -r requirements-study.txt
DATA=/path/to/brisc2025

# One change at a time. Use a fixed stratified training subset for this short pilot.
python study.py --root "$DATA" --out runs/ablation --train-limit 1024 --epochs 2 \
  --variants baseline cbam focal bce dice

# Fine-tune all layers of three ImageNet encoders. The first run downloads weights.
python study.py --root "$DATA" --out runs/encoders --train-limit 1024 --epochs 2 \
  --variants resnet18 efficientnet_b0 resnet50 --pretrained

# Keep the same EfficientNet-B0 weights and add bottleneck attention.
python study.py --root "$DATA" --out runs/attention --train-limit 1024 --epochs 2 \
  --variants efficientnet_b0_cbam --pretrained

# Start both runs from the same published BrainNet checkpoint.
python study.py --root "$DATA" --out runs/tuning --train-limit 1024 --epochs 2 \
  --variants tune_clean tune_noise

# Evaluate the two selected checkpoints on validation data.
for variant in tune_clean tune_noise; do
  python audit.py --root "$DATA" --model "runs/tuning/$variant" \
    --out "runs/audit-$variant" --split validation --cams 0
done
```

A comparison writes `comparison.csv`, the selected training filenames, split fingerprints and a separate checkpoint and `validation.json` for every variant. Selection uses the highest validation macro F1 + positive-slice Dice. The comparison never scores the test set. Remove `--train-limit` and set `--epochs 12` for a longer run. The default is CPU. Use `--device cuda` or `--device mps` on supported hardware. Reduce `--batch` from 32 if needed.

### Inspect failure cases

```sh
# Reproduce the frozen baseline audit. For new models, use validation during development.
python audit.py --root "$DATA" --model artifacts --split test --out runs/frozen --threads 2
python -m unittest discover -s tests -v
```

The audit writes an aggregate report, a CSV of classification errors sorted by score within each condition, and a list of clean positive-mask cases sorted by Dice. For the eight highest-scoring clean mistakes, `cam_*.png` shows the normalized Grad-CAM attribution for the predicted class at the final shared feature map. Match a map to the source filename using `errors.csv`. These maps describe classifier sensitivity. They do not establish tumor boundaries or explain a diagnosis. Set `--cams 0` to disable them. Keep all slice-level files local.

## Reproduce and inspect

Download and unzip [BRISC 2025](https://www.kaggle.com/datasets/briscdataset/brisc2025). Point the commands below at the folder containing `classification_task` and `segmentation_task`.

```sh
python train.py --root /path/to/brisc2025 --out reproduction --epochs 12
```

The [private Kaggle run](https://www.kaggle.com/code/kartikouhigu/brisc-mri-classification-and-segmentation) used a Tesla T4. The original results, validation history, confusion matrix, and checkpoint are in `artifacts/`. Replaying the downloaded checkpoint on Mac CPU reproduced all 992 predicted classes and mean tumor Dice to five decimal places.

## Dataset credit

Training images and reference masks come from BRISC 2025 by Amirreza Fateh and colleagues, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [dataset](https://www.kaggle.com/datasets/briscdataset/brisc2025) and [paper](https://arxiv.org/abs/2506.14318). Display overlays and predictions are generated by this project.

## CV bullet

Built a multitask PyTorch and Streamlit MRI demo that classifies four brain MRI categories and segments tumor regions. Trained on a Kaggle T4 and achieved 90.0% accuracy and 0.892 macro F1 on 992 held-out BRISC slices, with 0.663 mean Dice on 853 tumor-positive slices.
