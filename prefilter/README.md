# Hybrid Layer 1 — Deterministic Pre-filter

`prefilter.py` 實作 **B1（確定性過濾機制）** 與 **B2（特徵擴展整合）**：
讀入 `preprocessed.parquet`，對每封信抽取 regex/字串規則訊號，再把訊號摺回原信
組成 `augmented_input`,供「LoRA + Hybrid L1」主系統條件使用。
**純 CPU、不連網、只寫入 `--out`。**

## 產出特徵

- **B1.1 URL 混淆**：homoglyph/IDN punycode、lookalike 品牌網域（leetspeak/typo，如 `paypa1`）、
  IP-literal host、`@` userinfo trick、品牌深層子網域（`paypal.com.evil.io`）、短網址、高風險 TLD
- **B1.2 Sender 異常**：freemail 冒充品牌、display-name 與網域不符、
  自動產生／流水號 local-part（涵蓋 `refnumber_*@bbt.com` 類樣式）、高風險 TLD、缺寄件人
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

## 執行

只需要 `pandas` 與一個 parquet 引擎（`pyarrow`）。輸入預設讀「腳本同層的
`./data/preprocessed.parquet`」，也可用 `--input` 指定（例如倉庫根的
`../data/outputs/preprocessed.parquet`）。

```bash
# 先用小樣本煙霧測試
python prefilter.py --input ../data/outputs/preprocessed.parquet --sample 200

# 全量
python prefilter.py --input ../data/outputs/preprocessed.parquet
```

### 常用參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `--input` | `./data/preprocessed.parquet`（腳本同層） | 輸入 parquet 路徑 |
| `--out` | `./outputs` | 輸出目錄（只會寫這裡） |
| `--limit-chars` | `3500` | `augmented_input` 內文截斷長度 |
| `--sample N` | `0`（全量） | 只處理前 N 列，供煙霧測試 |

## 下游銜接

- `prefiltered.parquet` 的 `augmented_input` 欄 = 「主系統（LoRA + Hybrid L1）」
  條件的 Layer 2 輸入。
- `layer1_threshold_sweep.md` 可直接當方法比較矩陣裡的 **deterministic rule baseline**。
- `layer1_feature_stats.md`（phishing vs benign 盛行率對比）是報告「Hybrid Layer 1
  integration」段落的實證素材。

## 已知限制

預處理只保留 `subject/sender/body/urls`，原始 RFC822 標頭（Received 鏈、SPF、DKIM）
已捨棄，故本階段 header anomaly 僅以 sender 字串樣式涵蓋（已足以捕捉 F5）。
完整標頭分析需另寫一支重解析原始信件的腳本，列為已知限制。
