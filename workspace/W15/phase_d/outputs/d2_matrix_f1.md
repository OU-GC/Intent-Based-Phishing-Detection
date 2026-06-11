# Phase D2/D3 - robustness evaluation matrix

## F1 by method and test set

| Method | clean | typo | urlobf | paraphrase | bayesian |
|---|---|---|---|---|---|
| zero_shot | 0.858 | 0.916 | 0.894 | 0.819 | 0.431 |
| fewshot_cot | 0.876 | 0.904 | 0.907 | 0.862 | 0.439 |
| lora | 0.998 | 1.000 | 0.998 | 0.998 | 1.000 |
| main | 0.995 | 0.998 | 0.997 | 0.993 | 1.000 |

## Robustness gap (clean F1 - perturbed F1)

| Method | typo | urlobf | paraphrase | bayesian |
|---|---|---|---|---|
| zero_shot | -0.058 | -0.036 | +0.039 | +0.426 |
| fewshot_cot | -0.028 | -0.031 | +0.014 | +0.437 |
| lora | -0.002 | +0.000 | +0.000 | -0.002 |
| main | -0.003 | -0.002 | +0.002 | -0.005 |
