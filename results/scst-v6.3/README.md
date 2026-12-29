# SCST V6.3 evaluation

Results imported from the author's completed Kaggle run, not recomputed during repository integration. The supplied run summary reports 48 shards, 8 epochs, best shard 48, 28,453 updates, 11 AMP skips, finished training and final test.

| Split | Model | EN CIDEr | VI CIDEr | Harmonic CIDEr |
| --- | --- | ---: | ---: | ---: |
| COCO validation (4,392) | CE baseline | 1.2640 | 1.5465 | 1.3910 |
| COCO validation (4,392) | SCST best | 1.3834 | 1.6903 | 1.5215 |
| XM3600 test (3,600) | SCST final | 0.6711 | 0.4391 | 0.5309 |

The validation harmonic CIDEr improved by 9.38% relative to the CE baseline. Validation and XM3600 scores are not interchangeable; no CE XM3600 baseline is supplied for comparison. The CIDEr scale is not accuracy or a percentage.

The JSON files retain BLEU, ROUGE-L, METEOR_exact, repetition/empty rates, checkpoint identity, runtime and shard history. The training settings omit author-specific input paths. Raw predictions and weights are excluded. Source fingerprints are in `source-provenance.json`. The results archive does not prove deployment checkpoint parity; verify the actual artifact before serving.
