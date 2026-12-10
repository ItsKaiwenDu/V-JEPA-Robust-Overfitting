# Held-Out Test Evaluation Summary

## Per-Checkpoint Results

| Label | Clean | PGD-20 Adv | Adv - Clean | FGSM | Embed L2 | Probe Clean | Probe Transfer | Probe Direct | PGD-50/EOT-8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pretrained | 0.5798 | 0.6774 | +0.0976 | 0.6040 | 6.5731 | — | 0.617 | 0.000 | 0.7222 |
| clean-finetune__seed-11__best | 0.5642 | 0.6595 | +0.0953 | 0.5854 | 6.7911 | — | 0.617 | 0.000 | — |
| clean-finetune__seed-11__final | 0.5642 | 0.6620 | +0.0978 | 0.5855 | 6.7787 | — | 0.633 | 0.000 | — |
| adversarial-finetune__seed-11__best | 0.5820 | 0.5983 | +0.0163 | 0.5875 | 0.6472 | — | 0.867 | 0.183 | 0.6077 |
| adversarial-finetune__seed-11__final | 0.5821 | 0.5984 | +0.0163 | 0.5876 | 0.6469 | — | 0.883 | 0.183 | — |
| clean-finetune__seed-11-stress-lr5e5__best | 0.5726 | 0.6417 | +0.0691 | 0.5865 | 6.6575 | — | 0.633 | 0.000 | — |
| clean-finetune__seed-11-stress-lr5e5__final | 0.5849 | 0.6428 | +0.0579 | 0.5950 | 6.6296 | — | 0.750 | 0.000 | — |
| adversarial-finetune__seed-11-stress-lr5e5__best | 0.5850 | 0.5955 | +0.0105 | 0.5890 | 0.3340 | — | 0.850 | 0.517 | — |
| adversarial-finetune__seed-11-stress-lr5e5__final | 0.5957 | 0.6056 | +0.0099 | 0.5992 | 0.3425 | — | 0.833 | 0.567 | 0.6096 |
| clean-finetune__seed-22__best | 0.5646 | 0.6574 | +0.0928 | 0.5863 | 6.7897 | — | 0.617 | 0.000 | — |
| clean-finetune__seed-22__final | 0.5641 | 0.6598 | +0.0956 | 0.5859 | 6.8668 | — | 0.583 | 0.000 | — |
| adversarial-finetune__seed-22__best | 0.5818 | 0.5978 | +0.0160 | 0.5872 | 0.6363 | — | 0.850 | 0.200 | — |
| adversarial-finetune__seed-22__final | 0.5818 | 0.5976 | +0.0158 | 0.5872 | 0.6454 | — | 0.850 | 0.200 | — |
| clean-finetune__seed-22-stress-lr5e5__best | 0.5726 | 0.6410 | +0.0684 | 0.5874 | 6.8533 | — | 0.717 | 0.000 | — |
| clean-finetune__seed-22-stress-lr5e5__final | 0.5847 | 0.6460 | +0.0613 | 0.5956 | 6.3427 | — | 0.767 | 0.000 | — |
| adversarial-finetune__seed-22-stress-lr5e5__best | 0.5848 | 0.5958 | +0.0110 | 0.5892 | 0.4548 | — | 0.817 | 0.433 | — |
| adversarial-finetune__seed-22-stress-lr5e5__final | 0.5959 | 0.6061 | +0.0102 | 0.5996 | 0.2903 | — | 0.817 | 0.517 | — |
| clean-finetune__seed-33__best | 0.5642 | 0.6565 | +0.0923 | 0.5857 | 6.6907 | — | 0.633 | 0.000 | — |
| clean-finetune__seed-33__final | 0.5642 | 0.6565 | +0.0923 | 0.5857 | 6.6907 | — | 0.633 | 0.000 | — |
| adversarial-finetune__seed-33__best | 0.5818 | 0.5980 | +0.0162 | 0.5873 | 0.6309 | — | 0.867 | 0.167 | — |
| adversarial-finetune__seed-33__final | 0.5818 | 0.5979 | +0.0162 | 0.5873 | 0.6092 | — | 0.867 | 0.183 | — |
| clean-finetune__seed-33-stress-lr5e5__best | 0.5846 | 0.6440 | +0.0594 | 0.5944 | 6.5397 | — | 0.767 | 0.000 | — |
| clean-finetune__seed-33-stress-lr5e5__final | 0.5846 | 0.6440 | +0.0594 | 0.5944 | 6.5397 | — | 0.767 | 0.000 | — |
| adversarial-finetune__seed-33-stress-lr5e5__best | 0.5853 | 0.5968 | +0.0116 | 0.5897 | 0.4361 | — | 0.800 | 0.450 | — |
| adversarial-finetune__seed-33-stress-lr5e5__final | 0.5952 | 0.6053 | +0.0102 | 0.5988 | 0.3174 | — | 0.817 | 0.550 | — |

## Multi-Seed Mean +/- Std

| Condition | Regime | Ckpt | N | Clean | PGD-20 Adv | Adv - Clean | Probe Clean | Probe Transfer | Probe Direct |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean-finetune | lr1e5 | best | 3 | 0.5643 +/- 0.0002 | 0.6578 +/- 0.0016 | +0.0935 +/- 0.0016 | — | 0.622 +/- 0.010 | 0.000 +/- 0.000 |
| clean-finetune | lr1e5 | final | 3 | 0.5642 +/- 0.0000 | 0.6594 +/- 0.0028 | +0.0952 +/- 0.0027 | — | 0.617 +/- 0.029 | 0.000 +/- 0.000 |
| adversarial-finetune | lr1e5 | best | 3 | 0.5819 +/- 0.0001 | 0.5980 +/- 0.0003 | +0.0162 +/- 0.0001 | — | 0.861 +/- 0.010 | 0.183 +/- 0.017 |
| adversarial-finetune | lr1e5 | final | 3 | 0.5819 +/- 0.0002 | 0.5980 +/- 0.0004 | +0.0161 +/- 0.0003 | — | 0.867 +/- 0.017 | 0.189 +/- 0.010 |
| clean-finetune | lr5e5 | best | 3 | 0.5766 +/- 0.0069 | 0.6422 +/- 0.0015 | +0.0656 +/- 0.0054 | — | 0.706 +/- 0.067 | 0.000 +/- 0.000 |
| clean-finetune | lr5e5 | final | 3 | 0.5847 +/- 0.0001 | 0.6443 +/- 0.0016 | +0.0595 +/- 0.0017 | — | 0.761 +/- 0.010 | 0.000 +/- 0.000 |
| adversarial-finetune | lr5e5 | best | 3 | 0.5850 +/- 0.0002 | 0.5961 +/- 0.0007 | +0.0110 +/- 0.0005 | — | 0.822 +/- 0.025 | 0.467 +/- 0.044 |
| adversarial-finetune | lr5e5 | final | 3 | 0.5956 +/- 0.0004 | 0.6057 +/- 0.0004 | +0.0101 +/- 0.0002 | — | 0.822 +/- 0.010 | 0.544 +/- 0.025 |

## Paired Final - Best Held-Out Gap

| Condition | Regime | N | Final - Best Clean | Final - Best PGD-20 Adv |
| --- | --- | ---: | ---: | ---: |
| clean-finetune | lr1e5 | 3 | -0.0001 +/- 0.0002 | +0.0016 +/- 0.0014 |
| adversarial-finetune | lr1e5 | 3 | +0.0000 +/- 0.0001 | -0.0000 +/- 0.0001 |
| clean-finetune | lr5e5 | 3 | +0.0081 +/- 0.0070 | +0.0020 +/- 0.0026 |
| adversarial-finetune | lr5e5 | 3 | +0.0105 +/- 0.0006 | +0.0096 +/- 0.0010 |
