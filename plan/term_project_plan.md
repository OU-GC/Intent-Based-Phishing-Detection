# LLM Cybersecurity Term Project 規畫書

> **課程**：LLM Applications in Cybersecurity
> **學生**：冠新，NDHU CSIE，solo team
> **建立時間**：Week 13
> **狀態**：W13 規畫快照。W14 執行實況見 [W14_plan.md](W14_plan.md)
> **語言策略**：報告中英混合，技術詞用英文、論述用繁中
>
> ---
>
> **W14 更新（2026-05-25）**：以下原始規畫於 W14 執行過程出現若干 delta，已 inline 註記於受影響段落，可搜尋「W14 delta」標記。Section 十的 Day 1–7 W13 task list 保留為歷史記錄不修改。實作真相以 W14_report.docx 與 W14_plan.md 為準。
>
> **主要 delta 摘要**：
> 1. Inference 從「vLLM 單一 track」改為 dual-track。W14 prototype 為 Ollama 加 Q4_K_M，於 4070 Laptop 執行；W15 evaluation 為 vLLM 加 BF16，於 4090 執行，不再經由雲端。
> 2. JSON schema enforcement 方式改變。W14 使用 Ollama `format=`，底層為 llama.cpp GBNF；W15 改用 vLLM `structured_outputs`，取代已 deprecated 的 `guided_json`。
> 3. Dataset 實測樣本數與規畫估計有差距，詳見 Section 四。
> 4. BEC 樣本實際僅取得 84 筆，低於原訂 100–300 目標，risk 部分 materialized，詳見 Section 九。

---

## 目錄

1. [專案定位](#一專案定位)
2. [評分策略](#二評分策略)
3. [系統架構](#三系統架構三層-hybrid-pipeline)
4. [Tech Stack & 資料集](#四tech-stack--資料集)
5. [方法比較矩陣](#五方法比較矩陣)
6. [Robustness Evaluation 設計](#六robustness-evaluation-設計差異化亮點)
7. [四週時程表](#七四週時程表)
8. [報告章節骨架](#八報告章節骨架)
9. [風險與依賴](#九風險與依賴)
10. [Week 13 立即啟動清單](#十week-13-立即啟動清單)
11. [Lecture 對應檢查表](#十一lecture-對應檢查表)

---

## 一、專案定位

**標題（建議）**

*Intent-Based Phishing Detection with Hybrid Architecture and Robustness Evaluation against AI-Generated Adversarial Inputs*

**一句話描述**

建立一個結合 regex pre-filter 與 LLM intent analyzer 的 phishing 偵測 PoC，並以對抗性 perturbation 量化系統對 AI-generated phishing 的 robustness gap。

**為什麼是這個方向**

- Phishing detection 對 ML/NLP background 最友善，公開資料集成熟。硬體方面，RTX 4090 24GB 透過 gradient checkpointing 與 LoRA 即可負載 8B BF16 訓練，不需走 AWQ/GPTQ 量化路線。
- 「Intent-Based Detection」是 Week 12 slide 10 老師明確點名的解方。
- 「Hybrid，即 regex 加 LLM」呼應 slide 23 的 Hybrid Necessity。
- 「Robustness vs AI-generated phishing」對接 slide 32 的 Evasion Attacks，以及 slide 10 所述攻擊者運用 GenAI 改寫的威脅。

---

## 二、評分策略

**Strategy A**：兩次個人報告各寫 6 頁以上鎖定 E，最終報告以 E 為目標，O 不強求。

| Checkpoint | 目標頁數 | 目標等級 |
|---|---|---|
| Week 14 個人報告 | 6+ 頁 | E |
| Week 15 個人報告 | 6+ 頁 | E |
| Week 16 整合報告 | 完整 PoC + report | E，O 不強求 |

**Outstanding 追溯條款**：若 W16 拿到 O，前面兩次自動升級成 O。此為 bonus，不當主要目標。

**時間預算**：每週固定 block，週末半天加平日晚上 2 至 3 小時，不採 open-ended 投入，以保護 VLA 研究時間。

---

## 三、系統架構（三層 Hybrid Pipeline）

```
┌────────────────────────────────────────────────────────┐
│  Email Input (subject + body + sender + URLs)          │
└────────────────────┬───────────────────────────────────┘
                     ↓
┌────────────────────────────────────────────────────────┐
│  Layer 1: Deterministic Pre-filter                     │
│  - Regex: URL extraction, homoglyph detection          │
│  - Known malicious domain lookup (PhishTank list)      │
│  - SPF/DKIM-style header anomalies (簡化版)            │
│  → 產生 structured features 餵給 Layer 2               │
└────────────────────┬───────────────────────────────────┘
                     ↓
┌────────────────────────────────────────────────────────┐
│  Layer 2: LLM Intent Analyzer (Llama 3.1 8B)           │
│  - 輸入: email + Layer 1 features                      │
│  - Prompt: zero-shot / few-shot CoT / fine-tuned       │
│  - 輸出 JSON: {label, intent, evidence[]}              │
└────────────────────┬───────────────────────────────────┘
                     ↓
┌────────────────────────────────────────────────────────┐
│  Layer 3: Final Classification + Explanation           │
│  - 結合 Layer 1 + Layer 2 訊號                         │
│  - intent 分類: BEC / credential_theft / malware /     │
│    benign                                              │
│  - 附 evidence 給 SOC analyst                          │
└────────────────────────────────────────────────────────┘
```

**Lecture 對應**

- Layer 1 與 Layer 2 整體對應 slide 23 的 *Hybrid Necessity*。
- Layer 2 對應 slide 10 的 *LLM/SLM + Intent analysis*。
- Layer 3 的 evidence 輸出對應 slide 33 的 *XAI*。

---

## 四、Tech Stack & 資料集

### 模型

| 角色 | 模型 | 備註 |
|---|---|---|
| 主模型 | `meta-llama/Llama-3.1-8B-Instruct` | W15 target 為 BF16 @ 4090 24GB。**W14 delta**：W14 prototype 因 4090 暫不可用，改於 4070 Laptop 8 GB 執行 Q4_K_M GGUF，約 4.7 GB，prompt iteration 與 parsing rate validation 皆於此 tier 完成 |
| 備案 small model | Phi-3-mini-4k-instruct | 若要做 small-vs-large 對照 |
| ~~70B~~ | ~~Llama 3.1 70B~~ | 對 Strategy A overkill |

> 註（W13 原始論述）：原本考慮的 bitsandbytes 與 GGUF 量化跟 vLLM 不相容，vLLM 只支援 AWQ、GPTQ、FP8。Llama 3.1 8B BF16 約 16GB，4090 24GB 還剩約 8GB 給 KV cache 與訓練 activations，透過下列配置即可放掉量化：
> - **vLLM serving**：`--max-model-len 4096` 對 phishing email 已足夠，`--gpu-memory-utilization 0.90`。
> - **LoRA 訓練**：`gradient_checkpointing=True`、`per_device_train_batch_size=1~2`、`gradient_accumulation_steps=8~16`、optimizer 採 `paged_adamw_8bit`。
>
> **W14 delta**：W14 prototype tier 反向採用 Ollama 加 Q4_K_M GGUF，因為 4070 Laptop 8 GB 無法承載 BF16。Ollama 走 llama.cpp 後端，原本「GGUF 不相容 vLLM」的論點仍成立，但僅適用於 W15 evaluation tier。Q4_K_M 與 BF16 在 8B 規模的 prompt-aligned task 上，F1 drift 預期不超過 1 至 2 個百分點，W15 報告會正式量化此 drift 並列入 limitation。

### Inference & Training 框架

- **Inference（W13 原始）**：採 vLLM，throughput 好且提供 OpenAI-compatible API，備案為 Ollama。
  - **W14 delta**：改為 dual-track。W14 prototype 為 Ollama，host-native on Windows，port 11434，搭配 Docker 上的 OpenWebUI；W15 evaluation 為 vLLM 0.21 @ 4090 BF16。
- **JSON 輸出可靠性（W13 原始）**：使用 vLLM 的 `guided_json` 參數強制 schema 約束，另加 robust parser，流程為 JSON parse、regex fallback、再標 `"unknown"` tag，避免個別樣本導致整個 evaluation 中斷，目標 parsing success rate 達 95% 以上。
  - **W14 delta**：W14 啟用 Ollama `format=<schema>`，底層為 llama.cpp GBNF grammar，屬等效約束；W15 改用 vLLM `structured_outputs`，取代已 deprecated 的 `guided_json`。Two-layer fallback parser 維持不變。
- **Fine-tuning**：Hugging Face TRL `SFTTrainer` 搭配 PEFT 的 LoRA。
- **Adversarial**：TextAttack library 加上自寫的 LLM-paraphrase 腳本。

### 資料集（三層）

| 用途 | 資料集 | 樣本數預估 (W13) | **實測 (W14 delta)** |
|---|---|---|---|
| Phishing positive | Nazario Phishing Corpus，phishing2.mbox 加 phishing3.mbox | ~2000 | **3,697**，較預估高 85%，另有 5 封 malformed header 被棄，loss 0.13% |
| Benign negative | SpamAssassin easy_ham | ~2000，求平衡 | **2,500**，較預估高 25%，與 phishing 形成 1.48:1 mild imbalance，evaluation 時以 stratified down-sample 平衡 |
| BEC 特殊樣本 | Nazario sub-corpus / IWSPA-AP 2018 / LLM 合成 | ~100–300 | **84**，**低於下限**，以 keyword 對 subject 與 body 過濾取得，risk 部分 materialized，見 Section 九 |
| Adversarial test set | 自己生成（W14–W15） | ~500 | 待 W15 執行 |

**BEC 取得 fallback 順序**

公開且有 BEC 標記的資料稀少，依以下順序嘗試：

1. 以 subject line keyword filter 從 Nazario sub-corpus 抓 BEC-like 樣本，關鍵字包含 `invoice`、`payroll`、`wire transfer`、`CEO`、`urgent payment`。
2. 補上 IWSPA-AP 2018 dataset 的 BEC 部分。
3. 以 LLM 基於公開 BEC 新聞案例生成合成樣本，並須在 limitation 章節說明這是 synthetic data。
4. 最差情況是把 BEC 從主要 evaluation 降級為次要 case study，主結果只報 binary phishing/benign 分類。

**Dataset 老舊問題提醒**

Nazario corpus 為 2004 至 2007 年資料，SpamAssassin 亦屬 2000 年代早期，兩者都早於 AI-era phishing。這對 robustness evaluation 反而是優點，因為本專案的 LLM paraphrasing 對抗測試正是模擬 AI-generated phishing，把 distribution gap 轉化為 evaluation feature。但必須在 W14 報告的 dataset 章節與 final report 的 limitation 章節明確標註這個 gap，否則會被質疑既有資料根本不含 AI-generated phishing，如何驗證 robustness。

---

## 五、方法比較矩陣

實驗目標是在同一個 test set 上比較這些 method，產出一張清楚的 F1 table。

| Method | 模型 | 訓練成本 | 預期 F1 | 完成 Week |
|---|---|---|---|---|
| Baseline 1: Keyword rules | — | 零 | 低 | W14 |
| Baseline 2: Zero-shot prompt | Llama 3.1 8B | 零 | 中 | W14 |
| Method A: Few-shot prompt | Llama 3.1 8B | 零 | 中高 | W14 |
| Method B: Few-shot CoT | Llama 3.1 8B | 零 | 高 | W14 |
| Method C: LoRA fine-tuned | Llama 3.1 8B | 中，單卡數小時 | 最高 | W15 |
| 主系統: Method C + Hybrid L1 | Llama 3.1 8B + regex | 中 | 最高 | W15 |

> 註：W13 只做 prototype validation，以 5 至 30 樣本確認 pipeline 可運作，完整 evaluation 全部於 W14 期間進行。

---

## 六、Robustness Evaluation 設計（差異化亮點）

對四個 method 執行三種對抗測試，每組報告 robustness gap，定義為 clean F1 減 perturbed F1。跨 method 比較可揭示 fine-tuned 與 prompt-based 何者更脆弱，這也是 W15 p.6 fragility 比較的依據。

> **W14 delta，natural evasion 已於 corpus 內被發現**：W14 Phase D 量測以 20 samples、Q4_K_M prompt-only 進行，意外發現 2/20 phishing 被誤判 benign，即 F5，見 W14_report.docx VI.B。root cause 為 2005 至 2007 年的 phishing 已採用 *Bayesian poisoning* 規避技術，在 body 內嵌文學作品片段以稀釋 phishing token 的統計顯著度。Schema enforcement 對此無助益，因為這屬 semantic reasoning failure 而非 format failure；但 Layer 1 對 sender 與 header anomaly 的 regex 可獨立捕捉，誤判樣本的 sender 呈現如 `refnumber_*@bbt.com` 的明顯異常 ID pattern。此 finding 升格為 W15 hybrid integration 的硬性 empirical 依據，不需等對抗實驗即已證明 Layer 2 only 不足。W15 將把 Bayesian-poisoning natural evasion 與三類 synthetic perturbation 並列為 robustness baseline，5 類 evasion 乘以 4 method 共 20 組 robustness gap，矩陣維度從原 4×3 擴為 4×4，含 natural baseline。

### 受測 method（4 個）

1. **Zero-shot prompt** baseline
2. **Few-shot CoT** prompt
3. **LoRA fine-tuned** Llama 3.1 8B
4. **主系統**：LoRA fine-tuned + Hybrid Layer 1

### Perturbation 類型（3 種）

| Perturbation 類型 | 工具 / 方法 | 對應 lecture 威脅 |
|---|---|---|
| Character-level typo | TextAttack `DeepWordBug` 或自寫 swap/delete/insert | slide 32 Evasion |
| LLM paraphrasing | 以另一個 LLM session 改寫 phishing 並保留 intent | slide 10 GenAI 改寫 / slide 32 Deepfake |
| URL obfuscation | Homoglyph 如 `paypa1.com`、subdomain trick 如 `paypal.com.evil.io` | slide 32 Evasion |

### 評估矩陣

4 個 method 乘以 3 種 perturbation 共 12 組 robustness gap 數據，輸出成一張 4×3 矩陣表。另加一張 clean baseline F1 表，共 4 行，作為對照組，總共產出 4×4 結果矩陣供 W15 報告 p.5 使用。

### 評估指標

- **Standard**：Accuracy、Precision、Recall、F1。
- **Robustness**：Robustness Gap、Attack Success Rate。
- **Cross-method comparison**：fragility ranking，分析哪個 method 在哪種 perturbation 下最脆弱，以及 fine-tuned 是否真的比 prompt-based 更脆弱。
- **Explainability（bonus）**：Evidence consistency under perturbation。

---

## 七、四週時程表

| Week | 主要工作 | 交付物 | 狀態 |
|---|---|---|---|
| **W13** | 環境建置、資料集準備、完成 prototype pipeline 驗證（5 至 30 樣本）、撰寫 W14 報告 | W14 報告草稿 | 已完成 |
| **W14** | 交 W14 報告，執行完整 baseline evaluation（keyword、zero-shot、few-shot、CoT），開始 LoRA fine-tuning，準備 adversarial test set | **個人報告 #1** | 已完成。W14 報告於 2026-05-25 完成，Phase A 至 E 全部 done，達成 100% schema 合規並發現 F5 Bayesian poisoning。完整 baseline evaluation（keyword/few-shot/CoT/LoRA）與 adversarial test set 順延至 W15，因 W14 handout 只要求 prototype，不要求 evaluation metrics |
| **W15** | 完成 LoRA、Hybrid Layer 1 整合，對 4 個 method 執行三種 robustness 測試並加上 Bayesian poisoning baseline，撰寫 W15 報告 | **個人報告 #2** | 進行中 |
| **W16** | 整合報告寫作、補完 limitation 分析、整理 final PoC 程式碼 | **Final Integrated Report + PoC** | 待執行 |

---

## 八、報告章節骨架

### Week 14 個人報告（6+ 頁）

> 按 handout 字面，W14 要求 "initial research, environment setup, and module prototypes"，不要求 evaluation metrics，完整實驗數字留到 W15。
>
> **標註說明**：「純寫作」表示靠文獻或規畫即可完成，「需實驗」表示需要真實實驗結果才能寫。

| 頁 | 內容 | 類型 |
|---|---|---|
| p.1 | Introduction：phishing 在 AI 時代的新型態（cite slide 10）、PoC 目標、貢獻 summary | 純寫作 |
| p.2 | Related Work：傳統方法（rule, NB, BERT）對比 LLM-based，以及 Intent-Based Detection framework（cite slide 10） | 純寫作 |
| p.3 | Dataset：Nazario 加 SpamAssassin 加 BEC samples、preprocessing、train/val/test split，並說明 dataset age gap，即 Nazario 2004–2007 對比 AI-era phishing 2023+，以及透過 adversarial test set 補洞的論述 | 純寫作，外加簡單統計如 avg length、label distribution，下載完資料即可算 |
| p.4 | Methodology：Three-layer hybrid architecture 圖、Llama 3.1 8B 選型理由、prompt 設計 | 純寫作 |
| p.5 | Environment Setup & Prompt Design：conda env、vLLM serving（含 `max-model-len` 與 `gpu-memory-utilization` 設定）、Llama 3.1 8B BF16 不量化的硬體論述、完整 prompt template、JSON output schema、parsing logic | 需實驗，環境必須完成驗證、prompt template 是迭代後的成品。**2026-05-25 完成**：dual-track inference（Ollama Q4_K_M / vLLM BF16）、iterated final prompt、Table III parsing rate，A 與 B 兩 condition 皆 100% |
| p.6 | Prototype Demonstration & Next Steps：5 至 10 個 representative example 顯示 pipeline 正確輸出，並說明 W15 計畫做 full evaluation、LoRA 與 robustness | 需實驗，example 必須是 pipeline 真實產生的輸出。**2026-05-25 完成**：4 examples（VI.A）、5 failure modes F1–F5（VI.B，其中 F5 為意外 finding，強化 hybrid 設計依據）、W15 roadmap（VI.C） |

**寫作順序建議**：先把純寫作的 p.1、p.2、p.4 寫完，這些不依賴實驗，再回頭補 p.3 的統計與 p.5、p.6 的實作內容。

### Week 15 個人報告（6+ 頁）

| 頁 | 內容 | 類型 |
|---|---|---|
| p.1 | Recap 與 W14 結果摘要 | 純寫作，複用 W14 內容 |
| p.2 | LoRA fine-tuning：setup、hyperparameter、training curve | 需實驗，training curve 必須真實 |
| p.3 | Hybrid Layer 1 integration：regex rules、URL analyzer、實作 detail | 需實驗，實作完才能寫具體 detail |
| p.4 | Adversarial test set 建構：三種 perturbation 設計、樣本範例 | 需實驗，perturbation 樣本必須真實生成 |
| p.5 | Robustness results：robustness gap table、各 method 的下降幅度 | 需實驗，整張表是核心數據 |
| p.6 | Discussion：哪些 perturbation 最有效、為什麼 fine-tuned 比 prompt 更脆弱（若結果如此） | 需實驗，基於 p.5 結果分析 |

**寫作順序建議**：p.1 是 W14 內容 recap，可以最早寫。其餘全部依賴 W14 至 W15 期間的實驗，必須先完成 LoRA、Hybrid、robustness 三件事才能寫實質內容，W15 是實驗密集週。

### Week 16 Final Report

整合 W14 與 W15 內容，加入完整 system architecture diagram、ethics & limitation、future work、references，預期 12 至 15 頁。

| 章節類型 | 來源 | 類型 |
|---|---|---|
| Introduction、Related Work、Methodology、Dataset | 複用 W14 | 純寫作 |
| Setup、Prototype、Baseline results、LoRA、Robustness | 複用 W14 加 W15 實驗結果 | 需實驗，已有 |
| **Ethics & Limitations** | 新寫 | 純寫作 |
| **Future Work** | 新寫 | 純寫作 |
| **References** | 整理 | 純寫作 |
| **Conclusion** | 新寫 | 純寫作 |

> W16 的新內容全部是純寫作章節，沒有新實驗，重點在整合與補完論述。

---

## 九、風險與依賴

| Risk | 影響 | 緩解策略 |
|---|---|---|
| Week 13 還有 in-class Timeline Reconstruction assignment（slide 35–36） | 時程被瓜分 | 先把 term project 環境與資料拉好，timeline 作業等 TA 公告再評估 |
| **W13 工作量超出單週時間預算** | Day 1–5 約 16 至 21 小時，Day 6–7 寫作另需 12 至 16 小時，合計 28 至 37 小時，超過 17 小時的週預算 | Day 6–7 寫作可順延到 W14 前幾天，報告繳交本就在 W14 期間；W13 重點放在完成 Day 1–5 |
| **BEC 樣本取得困難** | 公開且有 BEC 標記的資料稀少，可能拿不到目標 100 至 300 筆 | 採四層 fallback，見第 4 節，最差情況把 BEC 降為次要 case study。**W14 outcome**：實測僅取得 84 筆，低於下限，risk 部分 materialized。處置上，W14 prototype 保留 84 筆作為次要 case study，W15 視評估需要再決定是否觸發 fallback 2 的 IWSPA-AP 或 fallback 3 的 LLM 合成。Phase C borderline sample 觀察到 Nazario 的「CEO」keyword 命中以 false positive 為主，label noise 多於真 BEC，印證 Nazario corpus 對 BEC class 覆蓋不足 |
| **JSON 輸出 parsing 失敗** | Llama 3.1 8B 自由輸出可能有 5 至 10% parse error，影響 evaluation 結果 | 採 schema-enforced output，**W14 delta** 為 Ollama `format=<schema>`，W15 為 vLLM `structured_outputs`，取代 deprecated 的 `guided_json`，並加上 two-layer fallback parser，流程為 `json.loads()`、regex 抽 fields、再標 `"unknown"` tag，目標 success rate 達 95% 以上，W14 Phase D 已量化 |
| **Dataset age gap** | Nazario 與 SpamAssassin 早於 AI-era phishing，可能被質疑 robustness 結論的代表性 | W14 報告 dataset 章節明確說明 gap，並論述 adversarial test set 如何涵蓋這個 gap |
| LoRA fine-tuning 不一定 beat few-shot CoT | 結果不如預期 | 不是真風險，即便輸了也是 finding，照實寫即可 |
| Robustness gap 太小或太大 | 結果難解讀 | 太小則調 attack budget，太大則本身就是 finding |
| VLA 研究時間擠壓 | 主業受影響 | 以 Strategy A 控制投入，用固定 block 管理時間 |

---

## 十、Week 13 立即啟動清單

| Day | 任務 | 完成標準 |
|---|---|---|
| Day 1 | 建立 conda env、安裝套件（vLLM, transformers, peft, trl, textattack, pandas） | `import` 全部無錯誤 |
| Day 2 | 下載 Nazario phishing 與 SpamAssassin ham，撰寫 unified data loader | 能輸出 `(subject, body, label)` DataFrame |
| Day 3 | 完成 vLLM serve Llama 3.1 8B 驗證，撰寫 inference helper 函數 | 能對單封 email 回 JSON |
| Day 4 | 設計 Zero-shot prompt 與 JSON output，含 evidence 欄位，啟用 vLLM `guided_json`，執行 5 至 10 樣本確認 prototype | 輸出 JSON schema 正確，**parsing success rate 達 95% 以上** |
| Day 5 | 再執行 20 至 30 樣本，觀察輸出品質，refine prompt template | 收集 representative example 供報告 p.6 使用 |
| Day 6 | 撰寫 W14 報告 p.1 至 p.4（Intro、Related Work、Dataset、Architecture） | 4 頁草稿完成 |
| Day 7 | 撰寫 W14 報告 p.5 至 p.6（Environment Setup、Prototype Demonstration），並整體 review | 6 頁草稿完成 |

---

## 十一、Lecture 對應檢查表

報告寫作時逐項檢核，確保每個 design decision 都有 lecture 依據。**W14 status（2026-05-25）**：W14 docx 採學術 citation [1]–[15] 取代 slide 直引，但對應的 lecture 概念皆已涵蓋：

- **slide 9 BERT/DistilBERT baseline**：docx Section II.A 透過 Otieno [2]，COMPSAC 2023 BERT phishing classifier 涵蓋。
- **slide 10 Intent-Based Detection framework**：docx Section II.C 全段，cite Eilertsen [6] 為核心 prior art。
- **slide 10 pipeline mapping**：docx Section IV.A 的 three-layer hybrid 設計即此 mapping，Layer 1 為 ML/regex pre-filter，Layer 2 為 LLM，Layer 3 為 Intent classification。
- **slide 23 Hybrid Necessity**：docx Section IV.A 明寫呼應 slide 23 *Hybrid Necessity*，且 F5 為 hybrid 必要性的 empirical 證據。
- **slide 16 parameter-efficient fine-tuning (LoRA)**：docx Section IV.D 與 V.A 規畫 LoRA，cite Hu [10] 的 LoRA 原論文。
- **slide 32 Evasion Attacks**：docx Section II.D 全段，cite Gao [8] DeepWordBug、Jin [9] TextFooler、Morris [7] TextAttack；F5（VI.B）為 corpus 內 natural evasion 觀察。
- **slide 10 GenAI-generated phishing**：docx Section I motivation 與 II.B，cite Heiding [3]，GPT-4 phishing 達 30 至 44% click rate。
- **slide 33 XAI / Explainability**：docx Section IV.A 結尾的「Layer 3 evidence 輸出設計給 SOC analyst」直接呼應，evidence field 即 explainability mechanism。
- **slide 10 BEC / CEO fraud / payroll**：docx Section IV.C 的 prompt intent rules 明列 BEC sub-type，含 wire transfer、invoice、payroll、gift card、W-2、direct deposit，並有 Section VI.A Example 3 的 borderline BEC case study。

全部 9 項已於 W14 docx 滿足。

---

## 附錄：有用連結

- Nazario Phishing Corpus: https://monkey.org/~jose/phishing/
- SpamAssassin Public Corpus: https://spamassassin.apache.org/old/publiccorpus/
- TextAttack: https://github.com/QData/TextAttack
- vLLM: https://docs.vllm.ai/
- Hugging Face TRL: https://huggingface.co/docs/trl
- PEFT (LoRA): https://huggingface.co/docs/peft

---

*This document is the single source of truth for the term project plan. Update as execution reveals new constraints.*
