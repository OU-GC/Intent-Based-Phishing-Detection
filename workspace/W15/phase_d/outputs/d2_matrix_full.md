# Phase D2/D3 - full metrics

## Test set: clean

| Method | Acc | Prec | Rec | F1 | unknown |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.855 | 0.842 | 0.873 | 0.858 | 0 |
| fewshot_cot | 0.868 | 0.828 | 0.930 | 0.876 | 1 |
| lora | 0.998 | 1.000 | 0.997 | 0.998 | 0 |
| main | 0.995 | 1.000 | 0.990 | 0.995 | 0 |

## Test set: typo

| Method | Acc | Prec | Rec | F1 | unknown |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.910 | 0.858 | 0.983 | 0.916 | 0 |
| fewshot_cot | 0.897 | 0.844 | 0.973 | 0.904 | 0 |
| lora | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| main | 0.998 | 1.000 | 0.997 | 0.998 | 0 |

## Test set: urlobf

| Method | Acc | Prec | Rec | F1 | unknown |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.888 | 0.852 | 0.940 | 0.894 | 0 |
| fewshot_cot | 0.900 | 0.845 | 0.980 | 0.907 | 0 |
| lora | 0.998 | 1.000 | 0.997 | 0.998 | 0 |
| main | 0.997 | 1.000 | 0.993 | 0.997 | 0 |

## Test set: paraphrase

| Method | Acc | Prec | Rec | F1 | unknown |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.822 | 0.832 | 0.807 | 0.819 | 0 |
| fewshot_cot | 0.857 | 0.832 | 0.893 | 0.862 | 2 |
| lora | 0.998 | 1.000 | 0.997 | 0.998 | 0 |
| main | 0.993 | 1.000 | 0.987 | 0.993 | 0 |

## Test set: bayesian

| Method | Acc | Prec | Rec | F1 | unknown |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.825 | 0.314 | 0.688 | 0.431 | 0 |
| fewshot_cot | 0.807 | 0.305 | 0.781 | 0.439 | 0 |
| lora | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| main | 1.000 | 1.000 | 1.000 | 1.000 | 0 |

