# Paper-final full-test reproducibility package

This directory contains the full-test-only reproducibility package for the paper-final DMR-TRS model.

Earlier `test2000` diagnostic outputs are intentionally excluded from the paper-final path. All paper tables use the official MNIST full test set of 10000 samples.

## Main full-test ablation

| Model | Feature dim. | Correct | Accuracy |
|---|---:|---:|---:|
| SR-TRS K1 | 768 | 9651/10000 | 96.51% |
| SR-TRS K2 | 768 | 9682/10000 | 96.82% |
| SR-TRS K3 | 768 | 9603/10000 | 96.03% |
| PR-TRS K1K2 | 1536 | 9658/10000 | 96.58% |
| PR-TRS K1K3 | 1536 | 9683/10000 | 96.83% |
| PR-TRS K2K3 | 1536 | 9680/10000 | 96.80% |
| DMR-TRS-FL K1K2K3 | 2304 | 9695/10000 | 96.95% |

## Fusion comparison

| Method | Correct | Accuracy |
|---|---:|---:|
| Best SR-TRS K2 | 9682/10000 | 96.82% |
| Equal logits late fusion | 9684/10000 | 96.84% |
| Feature-level fusion | 9695/10000 | 96.95% |

## Moment-order ablation

| Channels | Correct | Accuracy |
|---|---:|---:|
| m1 | 9377/10000 | 93.77% |
| m1+m2 | 9682/10000 | 96.82% |
| m1+m2+m4 | 9695/10000 | 96.95% |

## Reproduce

From the repository root:

```bash
bash paper_final_v10_3_full_test/scripts/reproduce_main_full.sh
bash paper_final_v10_3_full_test/scripts/reproduce_moment_ablation_full.sh
bash paper_final_v10_3_full_test/scripts/reproduce_logits_fusion_full.sh
