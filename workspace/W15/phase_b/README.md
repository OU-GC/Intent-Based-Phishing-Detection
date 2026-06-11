# W15 Phase B — Hybrid Layer 1 (Deterministic Pre-filter)

`prefilter.py` 實作計畫中的 **B1（確定性過濾機制）** 與 **B2（特徵擴展整合）**：
讀入 W14 Phase A 的 `preprocessed.parquet`，對每封信抽取 regex/字串規則訊號，
再把訊號摺回原信組成 `augmented_input`，供 W15 Phase D 的「LoRA + Hybrid L1」
主系統條件使用。**純 CPU、不連網、只寫入 `--out`。**

## 產出特徵

- **B1.1 URL 混淆**：homoglyph/IDN punycode、lookalike 品牌網域（leetspeak/typo，如 `paypa1`）、
  IP-literal host、`@` userinfo trick、品牌深層子網域（`paypal.com.evil.io`）、短網址、高風險 TLD
- **B1.2 Sender 異常**：freemail 冒充品牌、display-name 與網域不符、
  自動產生／流水號 local-part（涵蓋 W14 F5 的 `refnumber_*@bbt.com`）、高風險 TLD、缺寄件人
- **B1.3 社交工程關鍵字**：urgency / credential_request / financial_lure / threat /
  generic_greeting / attachment_lure 各類命中次數
- **彙整**：透明加權的 `layer1_risk_score`（**特徵**，非最終判決）、`layer1_risk_band`、
  `layer1_flags`、`layer1_summary`（人類可讀，注入 LLM prompt 用）

## 輸出檔（落在 `--out`，預設 `./outputs`）

| 檔案 | 內容 |
|---|---|
| `prefiltered.parquet` | 原欄位 + Layer-1 特徵欄 + `layer1_summary` + `augmented_input` |
| `layer1_feature_stats.md` / `.json` | 各訊號在 phishing vs benign 的盛行率、平均風險分數 |
| `layer1_threshold_sweep.md` | Layer-1-only 風險分數基準（precision/recall/F1 掃描）= 方法比較矩陣的 deterministic baseline 列 |

---

## 在共用伺服器上執行（隔離注意事項）

> 你與他人共用伺服器。下列步驟確保所有讀寫、安裝都只落在你的 `guanshin` 資料夾與
> `guanshin_env` 內，不碰到他人環境。

### 1. 把檔案放進你的專用資料夾

只需要兩樣東西。在伺服器建好目錄後上傳：

```
guanshin/code/W15/phase_b/
├── prefilter.py                  # 本腳本
└── data/
    └── preprocessed.parquet      # 輸入資料（W14 產出，從本機上傳，3.7 MB）
```

`prefilter.py` 預設讀取「腳本同層的 `./data/preprocessed.parquet`」，
保持上面的結構就不用帶任何路徑參數。

```bash
# 在伺服器建目錄（只建在你的 guanshin 內）
mkdir -p "guanshin/code/W15/phase_b/data"

# 在本機專案根目錄上傳（路徑含空格，記得加引號）
cd "c:/Users/user/Documents/作業/LLM/Term project"
scp "workspace/W14/phase_a/outputs/preprocessed.parquet" '<user>@<host>:"guanshin/code/W15/phase_b/data/"'
scp "workspace/W15/phase_b/prefilter.py"                  '<user>@<host>:"guanshin/code/W15/phase_b/"'
```

### 2. 啟用你的環境並隔離他人 site-packages

```bash
conda activate guanshin_env
export PYTHONNOUSERSITE=1          # 阻絕系統層 / 他人全域套件干擾（沿用你 W15 Phase A 的做法）
```

### 3. 確認相依套件（只裝進你的環境）

只需要 `pandas` 與一個 parquet 引擎（`pyarrow`）。若 `guanshin_env` 已有就跳過；
若缺少，下列安裝只會寫進你環境的 site-packages，不影響他人：

```bash
python -c "import pandas, pyarrow" 2>/dev/null && echo OK || pip install pandas pyarrow
```

### 4. 執行

```bash
cd "guanshin/code/W15/phase_b"

# 先用小樣本煙霧測試（建議）
python prefilter.py --sample 200

# 全量
python prefilter.py
```

輸出固定寫到 `guanshin/code/W15/phase_b/outputs/`，不會寫到資料夾外。

### 常用參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `--input` | `./data/preprocessed.parquet`（腳本同層） | 輸入 parquet 路徑 |
| `--out` | `./outputs` | 輸出目錄（只會寫這裡） |
| `--limit-chars` | `3500` | `augmented_input` 內文截斷長度 |
| `--sample N` | `0`（全量） | 只處理前 N 列，供煙霧測試 |

---

## 下游銜接

- `prefiltered.parquet` 的 `augmented_input` 欄 = Phase D「主系統（LoRA + Hybrid L1）」
  條件的 Layer 2 輸入。
- `layer1_threshold_sweep.md` 可直接當方法比較矩陣裡的 **deterministic rule baseline**。
- `layer1_feature_stats.md`（phishing vs benign 盛行率對比）是 W15 報告 p.3
  「Hybrid Layer 1 integration」段落的實證素材。

## 已知限制

W14 預處理只保留 `subject/sender/body/urls`，原始 RFC822 標頭（Received 鏈、SPF、DKIM）
已捨棄，故本階段 header anomaly 僅以 sender 字串樣式涵蓋（已足以捕捉 F5）。
完整標頭分析需另寫一支重解析原始信件的腳本，列為 W15 limitation。
