# Which changes help Brain MRI Explorer?

The deployed BrainNet checkpoint has a specific weakness. It classified 893 of 992 clean slices correctly, but only 536 after adding Gaussian noise. A paired follow-up recovered much of the lost performance on **noisy validation inputs** while reducing performance on clean inputs. The demo still uses the original weights.

## 1. Stress test of the original model

Each row uses the same 992 test slices, labels, masks and saved weights. Dice is the mean over the 853 slices with a nonempty reference mask. A changed label means a different prediction from the clean run, including changes between two wrong answers.

| Input | Correct / 992 | Macro F1 | Dice | Changed labels |
| --- | ---: | ---: | ---: | ---: |
| Clean | 893 | 0.892 | 0.663 | 0 |
| Gaussian noise | 536 | 0.521 | 0.162 | 383 |
| Gaussian blur | 838 | 0.850 | 0.547 | 156 |
| Half resolution | 885 | 0.890 | 0.631 | 70 |

Each perturbation starts from a fresh grayscale input in [0, 1]. Noise uses independent normal draws with standard deviation 0.05 and clipping to [0, 1]. Blur uses a 9 × 9 Gaussian kernel with a 1.5-pixel standard deviation and reflected padding. The resolution test downsamples from 128 to 64 pixels per side by area averaging, then upsamples with bilinear interpolation. These synthetic conditions do not simulate a particular scanner.

**Failure analysis.** Meningioma classified as no tumor accounts for 58 of 99 clean errors. The segmentation head produced an empty mask on 27 positive slices in the clean run and 503 under noise. Even when class accuracy stayed close to baseline at half resolution, nonempty predictions on the 139 empty reference masks rose from 10 to 52. Reporting both heads exposes failures that one accuracy figure hides.

[Full metrics, class scores, confusion matrices and checkpoint fingerprint](robustness.json)

## 2. Does adding noise during training help?

Both runs started from the same published 12-epoch checkpoint, previously trained on 4,134 images. Each then fine-tuned all layers for two epochs using the **same** 1,024 training images, optimizer, order, flips, starting learning rate of 0.0001 and validation selection rule. The noise run independently adds the above noise to each training image with probability 0.5, using a separate random stream. Targets stay unchanged.

| Validation input | Control F1 | Noise-trained F1 | Control Dice | Noise-trained Dice |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.965 | 0.941 | 0.687 | 0.655 |
| Gaussian noise | 0.595 | 0.912 | 0.138 | 0.592 |
| Gaussian blur | 0.844 | 0.814 | 0.527 | 0.470 |
| Half resolution | 0.926 | 0.879 | 0.627 | 0.561 |

On noisy validation data, correct predictions rose from 462 to 667 out of 730. On clean data they fell from 705 to 688. Only the matched Gaussian noise condition improved. Blur and resolution scores also fell. This pilot is exploratory because the original test audit motivated the question. The tuned checkpoints were evaluated on validation only. A fresh independent dataset would be needed to confirm generalization.

[Paired validation measurements](noise_validation.csv)

## 3. Encoder, attention and loss comparisons

These runs start from random or ImageNet weights, separately from the checkpoint fine-tuning above. Each used the same 1,024 training slices for two epochs. The pilot only measures early learning. The demo used 12 epochs on the full training split and reports test metrics separately.

| Variant | Parameters | Selected epoch | Validation macro F1 | Validation Dice |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 430,341 | 2 | 0.724 | 0.129 |
| `cbam` | 432,487 | 2 | 0.746 | 0.216 |
| `focal` | 430,341 | 2 | 0.726 | 0.237 |
| `bce` | 430,341 | 2 | 0.742 | 0.010 |
| `dice` | 430,341 | 2 | 0.771 | 0.164 |
| `resnet18` | 11,400,661 | 2 | 0.873 | 0.338 |
| `resnet50` | 23,993,301 | 2 | 0.905 | 0.453 |
| `efficientnet_b0` | 4,317,329 | 2 | 0.925 | 0.398 |
| `efficientnet_b0_cbam` | 4,319,475 | 2 | 0.909 | 0.390 |

Among the three pretrained encoders, EfficientNet-B0 had the highest validation macro F1 (0.925) with 4.3 million parameters. ResNet50 achieved the highest Dice (0.453) with 24.0 million. Which one to pursue depends on whether classification or mask overlap matters more.

CBAM raised the small CNN's F1 from 0.724 to 0.746 and Dice from 0.129 to 0.216. The effect reversed on EfficientNet-B0, where F1 fell from 0.925 to 0.909 and Dice fell from 0.398 to 0.390. The change was too small and the training too short to recommend attention universally. BCE alone gave a Dice score of just 0.010 at the fixed threshold of 0.5, despite F1 of 0.742 on the classification task.

- **BrainNet** starts from random weights. The baseline adds four-way cross-entropy, binary cross-entropy (BCE) and soft Dice loss. The CBAM run applies channel and spatial attention at the shared bottleneck. It adds 2,146 parameters. The focal run replaces classification cross-entropy with focal loss (gamma 2, no class weighting). The BCE and Dice rows each remove the other mask term. Removing a term also changes the relative weight of segmentation.
- **Transfer learning** uses torchvision ImageNet weights, a three-channel normalized copy of the grayscale slice and trainable 1 × 1 channel projections into the two heads. All layers train. ResNet18 and EfficientNet-B0 use ImageNet V1 weights, ResNet50 uses V2. These encoders have lower-resolution features than BrainNet. Comparisons with BrainNet reflect initialization and feature resolution as well as architecture.
- **Attention follow-up** compares EfficientNet-B0 with its CBAM variant. It was selected for this follow-up because it had the higher validation F1 + Dice of the first two completed transfer runs (ResNet18 and EfficientNet-B0).

[Learning curves and settings by epoch](validation.csv) · [Split counts and fingerprints](split_summary.json)

## Reproducibility and limits

The [run commands](../README.md#run-the-comparisons) use BRISC 2025, Kaggle dataset version 6. The test side has priority during exact pixel deduplication. The pilot is a stratified subsample of the original training split. Validation uses all 730 validation slices, including 571 positive masks. Splits are image-level because the manifest lacks patient identifiers. Cross-patient independence cannot be confirmed.

Training used seed 42, batch size 32, AdamW, cosine decay, horizontal flips and a starting learning rate of 0.001 unless fine-tuning the published checkpoint. The selected epoch maximizes clean validation macro F1 plus positive-slice Dice. Outcomes from one seed and two epochs do not establish a reliable ranking. No new checkpoint was selected using the test set.

The CPU runs used Python 3.12, PyTorch 2.8.0, torchvision 0.23.0, scikit-learn 1.8.0, NumPy 2.3.5 and Pillow 13.0.0. Training used three PyTorch threads. Bitwise reproducibility across hardware and library versions is not guaranteed. All results are for a research demonstration.
