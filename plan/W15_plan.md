# 第十五週 (W15) 任務執行規劃

> **專案目標**：執行完整之基準效能評估、完成模型微調 (LoRA)、建構對抗性測試集，並產出第十五週 (W15) 個人學術報告（篇幅要求 6 頁以上，預期達成 E 級評分）。
> **硬體環境配置**：移轉至高效能運算環境，採用配備 RTX 4090 (24GB VRAM) 之本地主機，並搭配 vLLM 推論框架與 BF16 精度進行模型運算。

---

## 狀態總覽

此階段定位為「實驗密集週」，主要目標在於執行 W14 階段所規劃之後續實驗，並產出具體量化數據與成效評估結果。

### 報告章節規劃狀態

| 報告區塊 | 執行狀態 |
|---|---|
| p.1 Recap & W14 結果摘要 | 已撰寫 (Phase E，2026-05-31) |
| p.2 LoRA fine-tuning (訓練設定與曲線) | 已撰寫 (Phase E，2026-05-31) |
| p.3 Hybrid Layer 1 integration (特徵擷取實作) | 已撰寫 (Phase E，2026-05-31) |
| p.4 Adversarial test set 建構 (對抗性樣本設計) | 已撰寫 (Phase E，2026-05-31) |
| p.5 Robustness results (效能與強健性數據矩陣) | 已撰寫 (Phase E，2026-05-31) |
| p.6 Discussion (各方法之脆弱性與原因分析) | 已撰寫 (Phase E，2026-05-31) |

### 階段執行進度

| 階段 | 內容 | 狀態 |
|---|---|---|
| Phase A | 運算環境移轉與推論框架設定 | 已完成 (2026-05-28) |
| Phase B | 混合架構第一層 (Hybrid Layer 1) 實作 | 已完成 (2026-05-30) |
| Phase C | 模型微調 (LoRA Fine-tuning) | 已完成 (2026-05-31) |
| Phase D | 對抗性測試集建構與強健性評估 | 已完成 (2026-05-31) |
| Phase E | 第十五週報告彙整撰寫 | 已完成 (2026-05-31) |

---

## Phase A：運算環境移轉與推論框架設定 (預估耗時：1.5 小時，實際耗時約 2.5 小時)

### 原始計畫

**A1. 系統環境架設**
於配備 RTX 4090 (24GB VRAM) 之主機建置 Python 獨立虛擬環境，並安裝相容之最新版本 vLLM、TRL、PEFT 以及 TextAttack 等必要函式庫。

**A2. vLLM 推論服務部署與測試**
載入 `meta-llama/Llama-3.1-8B-Instruct` 模型（採 BF16 精度）。依據硬體資源設定適當之 `--max-model-len` (設定為 4096) 與 `--gpu-memory-utilization`，確保推論效率。

**A3. 結構化輸出機制驗證**
實作並測試 vLLM 提供之 `structured_outputs` 參數功能（用以取代已廢棄之 `guided_json` 參數），確保模型在大量推論時能穩定產出符合既定 Schema 之 JSON 格式，作為後續自動化評估腳本之基石。

### 執行結果（完成於 2026-05-28）

**檔案系統結構**

```text
Term project/phase_a/
├── test_vllm_basic.py            (基礎推論測試腳本：驗證模型載入與記憶體佔用)
└── test_structured_output.py     (結構化輸出測試腳本：驗證 JSON Schema 強制約束能力)
```

**軟體執行環境**：
使用獨立虛擬環境 `guanshin_env` 於 Linux 伺服器 (CUDA 12.8) 上執行。由於早期套件相依性衝突，最終鎖定之核心版本為：`vllm==0.7.3`、`torch==2.5.1` 與 `transformers<4.49`。同時透過設定 `export PYTHONNOUSERSITE=1` 環境變數，阻絕系統層級其他使用者全域套件的潛在干擾。

**執行差異與觀察分析**

1. **套件相依性衝突排除**：在建置初期，遭遇 `vLLM`、`transformers` 與 JSON 解析後端 (`outlines` 與 `lm-format-enforcer`) 之間錯綜複雜的版本衝突與匯入錯誤 (ImportError)。最終捨棄零碎的降級修補策略，直接將 vLLM 升級至最新的 0.7.3 穩定版，並將 `transformers` 版本鎖定在 4.49 之前，徹底解決底層模組依賴問題。
2. **推論後端架構演進**：升級至 vLLM 0.7.3 後，其預設的結構化輸出引擎已由 Python 基礎的 `outlines` 轉換為基於 C++ 之 `xgrammar`。儘管 `xgrammar` 目前尚未完整支援進階 Schema 特徵（例如：特定模式與數值範圍），但系統已實證具備穩定的退回 (Fallback) 機制，能在必要時自動調用升級後之 `outlines` 進行處理，確保 100% 符合 JSON Schema。
3. **記憶體佔用實測**：使用 `meta-llama/Llama-3.1-8B-Instruct` 配合 BF16 精度載入後，實際佔用約 15 GB VRAM。將腳本中的 `gpu_memory_utilization` 設定為 0.85 (約 20 GB VRAM)，確保模型載入與 KV Cache 分配過程不會引發記憶體耗盡 (OOM) 問題。

**交付物狀態**：
基礎推論驗證腳本 (`test_vllm_basic.py`) 與結構化輸出強制驗證腳本 (`test_structured_output.py`) 皆已通過測試。推論結果精確命中分類標籤並能擷取正確之證據段落。目前環境基礎已完全具備承接 Phase B 批次自動化推論之能力。

---

## Phase B：混合架構第一層 (Hybrid Layer 1) 實作 (預估耗時：2 小時)

### 計畫內容

**B1. 實作確定性過濾機制 (Deterministic Pre-filter)**
依據 W14 所觀察到之對抗特徵（例如：貝氏毒化規避），撰寫 Python 腳本建立基礎文本分析規則：
1. 網址提取與混淆偵測（例如：Homoglyph 網址替換）。
2. 寄件人網域與異常郵件標頭 (Header anomaly) 分析。
3. 特殊社會工程關鍵字與語意特徵值提取。

**B2. 資料集特徵擴展整合**
將 Layer 1 所產出之結構化特徵，結合原始電子郵件內文，組成擴充後之輸入資料，提供予 Layer 2 之意圖分析模型作為判讀參考。

### 執行結果（完成於 2026-05-30）

**檔案系統結構**

```text
workspace/W15/phase_b/
├── prefilter.py                  # Layer 1 確定性過濾與特徵擴展主程式
├── README.md                     # 伺服器操作說明與隔離注意事項
├── data/
│   └── preprocessed.parquet      # W14 Phase A 產出，自本機上傳，3.7 MB
└── outputs/
    ├── prefiltered.parquet       # 6,197 列、39 欄，含 augmented_input
    ├── layer1_feature_stats.md   # 各訊號於 phishing 與 benign 之盛行率對比
    ├── layer1_feature_stats.json # 同上，機器可讀格式
    └── layer1_threshold_sweep.md # Layer-1-only 風險分數之 precision/recall 掃描
```

**軟體執行環境**

本階段程式於本機開發，實際執行則在一台配備 RTX 4090 的共用伺服器上進行。執行環境為使用者專用的 conda 環境 guanshin_env，建置於個人資料夾 `~/guanshin/envs` 之下並以完整路徑啟用。為避免共用主機上其他使用者的全域套件造成干擾，執行前設定 `PYTHONNOUSERSITE=1` 加以隔離。由於 Layer 1 僅涉及正規表示式與字串規則運算，全程使用 CPU 而未動用 GPU，所需套件亦僅 pandas 2.3.3 與 pyarrow 24.0.0 兩項。所有讀寫操作均限縮於個人資料夾內，未對共用主機上的其他使用者造成影響。

**實作差異與設計取捨**

- **標頭分析範圍的限縮**：原計畫 B1 第二項要求進行異常郵件標頭分析，然而 W14 Phase A 的預處理僅保留 subject、sender、body 與 urls 四個欄位，原始 RFC 822 的完整標頭，包括 Received 轉送鏈與 SPF、DKIM 認證結果，在該階段即已捨棄。因此本階段改以寄件人字串樣式來涵蓋標頭異常，所採規則包含冒用品牌的免費信箱、顯示名稱與寄件網域不符，以及自動產生或流水號形式的帳號名稱等。完整標頭鏈的分析則列為研究限制，待日後需要時再另行撰寫重新解析原始信件的腳本。值得一提的是，此一範圍限縮仍足以捕捉 W14 所發現的 F5 貝氏毒化規避樣本，因為這類樣本的寄件人正呈現如 `refnumber_*@bbt.com` 的異常識別碼樣式。
- **風險分數定位為特徵而非判決**：Layer 1 以透明的加權方式將各項訊號彙整為單一的 `layer1_risk_score`，此分數的用途在於提供 Layer 2 結構化的判讀參考，並充當方法比較矩陣中確定性基準的依據，而非取代 Layer 2 所做的最終分類。

**特徵盛行率分析**

對全部 6,197 筆樣本，其中 phishing 3,697 筆、benign 2,500 筆，各項 Layer 1 訊號在兩類別中的盛行率如下表：

| Layer 1 訊號 | phishing (%) | benign (%) | 區辨力評述 |
|---|---:|---:|---|
| sender_auto_localpart | 17.2 | 0.8 | 最強訊號，約 21 倍差距，對應 W14 F5 寄件人樣式 |
| sender_name_domain_mismatch | 4.2 | 0.0 | benign 零誤報，為冒名寄件之純訊號 |
| url_ip_host | 0.6 | 0.0 | 弱訊號但方向正確 |
| sender_freemail | 1.0 | 3.7 | 於本語料呈反向，benign 較高 |
| url_deep_subdomain | 7.0 | 8.2 | 無區辨力，原因詳後 |
| url_lookalike_brand | 3.0 | 4.0 | 無區辨力，原因詳後 |
| **平均風險分數** | **2.42** | **0.53** | 兩類分離度約 4.5 倍 |

**值得注意的觀察**

- **寄件人異常訊號是 Layer 1 的核心價值所在**：`sender_auto_localpart` 與 `sender_name_domain_mismatch` 兩項在 phishing 與 benign 之間呈現顯著落差，後者更在 benign 上達到零誤報。此結果為 Section IV.A 所提的混合三層設計提供了必要性的直接實證，因為 Layer 1 能夠獨立捕捉屬於語意推理失敗而非格式失敗的 F5 規避樣本，正呼應計畫中 slide 23 的 Hybrid Necessity 論述。
- **網址類訊號在本語料上不具區辨力，根源在於資料的時代落差**：`url_deep_subdomain` 與 `url_lookalike_brand` 在 benign 上反而略高，主要原因是 2004 至 2007 年間的 Nazario 語料尚未普遍出現網址混淆手法，而正常郵件本就含有較多帶有多層子網域的真實連結。此現象是資料時代落差的真實反映，應於研究限制中據實敘明；同時它也構成 Phase D 人為注入網址混淆對抗樣本的動機，因為真實威脅在既有語料中覆蓋不足，必須藉由對抗測試集加以補強。
- **確定性基準本身已具一定效能**：以 `layer1_risk_score` 進行閾值掃描，當門檻值設為 2 時可達 0.833 的 F1 分數，此時精確率為 0.909、召回率為 0.768。此數據可直接填入方法比較矩陣中最底層的確定性規則基準列。

**交付物狀態**

Layer 1 的全量推論已經完成。`prefiltered.parquet` 中的 `augmented_input` 欄位可直接作為 Phase D 主系統，亦即 LoRA 加 Hybrid Layer 1 條件下 Layer 2 的輸入。特徵盛行率對比與確定性基準數據則可供 W15 報告第三頁的 Hybrid Layer 1 整合一節撰寫使用。伺服器產出的四項檔案均已下載備份至本機 `workspace/W15/phase_b/outputs/`。

---

## Phase C：模型微調 (LoRA Fine-tuning) 執行 (預估耗時：4 小時)

### 計畫內容

**C1. 訓練資料集準備**
自 W14 階段建立之資料庫中，執行訓練集 (Training Set) 與驗證集 (Validation Set) 劃分作業。需確保資料抽樣具備代表性，且分類標籤分佈均衡。

**C2. 微調參數設定與啟動**
運用 Hugging Face TRL 之 `SFTTrainer` 模組，搭配 PEFT 進行 LoRA (Low-Rank Adaptation) 微調。
為最佳化記憶體使用率，需啟用梯度檢查點機制 (`gradient_checkpointing=True`)、設定適當之梯度累積步數 (`gradient_accumulation_steps`)，並配置 `paged_adamw_8bit` 優化器。

**C3. 訓練成效監控**
持續追蹤並紀錄訓練損失 (Training Loss) 曲線變化，避免過度擬合 (Overfitting)，並於訓練結束後儲存最佳之模型權重檔。

### 設計補充（原計畫未明定，執行前補充於 2026-05-30）

原計畫僅載明採 LoRA 進行微調，未指定微調目標之輸出格式，亦未說明監督訊號之來源。由於 W14 資料集僅具二元標籤 (phishing／benign) 之可靠真值，`intent` 為 W14 以關鍵字弱標之提示 (BEC 僅 84 筆)，且 `evidence` 無標準答案，故須就以下兩點作出明確設計決定，並據實納入報告之方法論章節。

**補充一：微調目標格式採完整 JSON (label + intent + evidence)**

微調後模型之輸出格式與 W14 系統及 Layer 2 意圖分析器一致，皆為 `{label, intent, evidence}` 三欄結構。如此 Phase D 之四種偵測方法（零樣本提示、少樣本思維鏈、LoRA 微調、LoRA 加 Hybrid Layer 1 主系統）方能於同一 Schema 上橫向比較，確保強健性矩陣之可比性，並維持報告敘事之連貫。此決定亦呼應計畫所列 slide 16 之 parameter-efficient fine-tuning 主軸。

**補充二：監督訊號採少樣本思維鏈教師蒸餾，並以真值標籤過濾**

針對 `intent` 與 `evidence` 缺乏標準答案之問題，採知識蒸餾 (knowledge distillation) 策略產生監督目標：

1. 於伺服器以基礎模型搭配 W14 之少樣本思維鏈 (few-shot CoT) 提示詞，對訓練集逐筆推論，生成 `{label, intent, evidence}` 之教師輸出。
2. **以真值標籤過濾**：僅保留教師判定之 `label` 與資料集真值一致之樣本作為訓練目標。此舉確保學生模型所學之 `label` 必然正確，而 `intent` 與 `evidence` 則承接教師之推理品質。

此設計之學術定位為：將高成本之思維鏈推理蒸餾至零額外推論成本之 LoRA 學生模型，使輕量微調模型得以具備教師之結構化判讀能力，為報告之方法論貢獻點。

**補充三：資料分割之具體參數 (對應 C1)**

固定隨機種子切分為三份互斥分割：訓練集 (train) 2,100 + 2,100 筆、驗證集 (val) 100 + 100 筆、測試集 (test) 300 + 300 筆。測試集與驗證集以類別 1:1 平衡，訓練集則將多數類 (phishing) 下採樣至與 benign 相同數量以消除多數類偏誤。測試集全程保留予 Phase D，供四種方法於同一份樣本上評估。

**補充四：訓練後端由 TRL SFTTrainer 改為 transformers Trainer + PEFT（執行時補充於 2026-05-30）**

原計畫 C2 指定以 Hugging Face TRL 之 `SFTTrainer` 進行微調。實作時於伺服器發現相依衝突：環境中 `trl` 1.5.1 之 `SFTConfig` 要求 `transformers >= 4.49`，但 `transformers` 為配合 Phase A／C2 之 vLLM 0.7.3 推論而鎖定於 4.49 之前（升級將破壞教師推論環境），導致 `from trl import SFTConfig` 失敗。考量伺服器為共用環境、不得擅動既有套件版本，故改以 `transformers.Trainer` 搭配 PEFT 直接進行 LoRA 監督微調。`SFTTrainer` 本即為 `Trainer` 之便利封裝，微調目標（PEFT LoRA adapter 之因果語言模型損失）與超參數均不變，此調整僅為相依相容性之工程取捨，不影響方法論本質。

### 執行子步驟規劃

| 子步驟 | 腳本 | 算力 | 對應計畫項目 |
|---|---|---|---|
| C1 | `c1_split.py` | CPU | 訓練／驗證／測試分割 |
| C2 | `c2_make_sft_data.py` | GPU (vLLM 推論) | 教師蒸餾產生 SFT 監督目標 |
| C3 | `c3_train_lora.py` | GPU (LoRA 訓練) | LoRA 微調與訓練曲線監控、最佳權重儲存 |

### 執行結果（完成於 2026-05-31）

**檔案系統結構**

```text
workspace/W15/phase_c/
├── c1_split.py / c2_make_sft_data.py / c3_train_lora.py  # 三子步驟腳本
├── draw_training_curve.py        # 訓練曲線繪製，本機執行
├── data/preprocessed.parquet     # W14 Phase A 產出，伺服器內 cp 複用
├── outputs/                      # C1 分割與 C2 蒸餾產物
│   ├── train/val/test.parquet、split_summary.{md,json}
│   ├── sft_train.jsonl 3,659 筆 / sft_val.jsonl 176 筆
│   ├── teacher_raw_{train,val}.parquet、c2_summary.{md,json}
└── lora_out/                     # C3 訓練產物
    ├── lora_adapter/             # 最佳 LoRA adapter，167 MB，Phase D 載入用
    ├── training_log.{json,csv}、c3_summary.{md,json}
```

**軟體執行環境**

本階段的兩項運算分別採用不同的後端。C2 的教師推論沿用 Phase A 的 vLLM 0.7.3，以離線批次方式進行；C3 的 LoRA 訓練則使用 transformers 4.48.3 的 `Trainer`，搭配 peft 0.19.1 與 accelerate 1.0.1。其中 accelerate 是本階段才補裝的套件，版本選定的原則是與既有的 transformers 4.48.3 相容、且不牽動其他套件。兩項運算同樣在 RTX 4090 上、於 guanshin_env 環境並設定 `PYTHONNOUSERSITE=1` 的條件下執行。

**C1 資料分割**

以固定隨機種子 20250530，將全部 6,197 筆樣本切分為三份互斥的分割：訓練集為 phishing 與 benign 各 2,100 筆、驗證集各 100 筆、測試集各 300 筆。三份分割以樣本 id 嚴格互斥，其中測試集全程保留予 Phase D 評估使用。

**C2 教師蒸餾**

教師模型為 BF16 精度的 Llama-3.1-8B-Instruct，搭配少樣本思維鏈提示，對訓練集與驗證集逐筆生成 `{label, intent, evidence}` 結構，再以真值標籤加以過濾。訓練集方面，4,200 筆中有 4,053 筆成功解析，其中與真值標籤一致而獲保留者為 3,659 筆，保留率 87.1%，教師準確率 90.3%；驗證集則保留 176 筆，保留率 88.0%，教師準確率 91.2%。保留樣本的二元類別接近 1:1 平衡，但 intent 內部並不均衡：credential_theft 佔多數，在訓練集達 1,419 筆，而 BEC 與 malware 各約 200 筆，屬於少數類，其 intent 準確率在報告中須謹慎解讀。

**C3 LoRA 微調**

LoRA 設定為 r=16、alpha=32、dropout=0.05，套用於七個投影層，可訓練參數為 4,194 萬，佔模型總參數 80.7 億的 0.520%。優化器採 adamw_torch，學習率 2e-4，配合 cosine 排程訓練 3 個 epoch。有效批次大小為 16，由每裝置批次 1 與梯度累積 16 步組成；之所以採此配置，是因為 24GB 的顯示記憶體不足以負擔 8B 模型較大批次的完整前向運算，同時並啟用梯度檢查點與 `expandable_segments` 以節省記憶體，最大序列長度設為 1024。訓練共 684 步，訓練損失由 2.52 降至約 0.50；驗證損失在三個 epoch 依序為 0.7185、0.6667 與 0.6727，第二個 epoch 達到最佳，第三個 epoch 略微回升顯示模型開始飽和，`load_best_model_at_end` 已自動保留第二個 epoch 的最佳 adapter。訓練與驗證損失最終相差約 0.18，並無明顯過擬合。訓練曲線見 `report/image/figure2_training_curve.png`，可供 W15 報告第二頁使用。

**實作差異補述**

優化器方面，原計畫列為 `paged_adamw_8bit`，但該選項需要 bitsandbytes 套件，而 LoRA 僅訓練 adapter 參數、優化器狀態本就極小，並無使用 8-bit paged 優化器的必要，因此改用無額外相依的 `adamw_torch`，此調整不影響收斂。

**交付物狀態**

LoRA adapter 已儲存於伺服器的 `lora_out/lora_adapter/`，它既是 Phase D 中 LoRA fine-tuned 方法的模型來源，也是主系統，亦即 LoRA 加 Hybrid Layer 1 條件的模型來源。訓練曲線圖亦已產出。`lora_out/checkpoints/` 中的訓練中間檔則可於 Phase D 完成後清除。

---

## Phase D：對抗性測試集建構與強健性評估 (Robustness Evaluation) (預估耗時：3.5 小時)

### 計畫內容

**D1. 建構干擾樣本 (Perturbation Generation)**
針對乾淨測試集施加以下三種人為干擾策略：
1. **字元級別錯字干擾 (Character-level typo)**：運用 TextAttack 工具集（如 `DeepWordBug` 演算法）產生隨機拼寫變異。
2. **大型語言模型改寫 (LLM paraphrasing)**：模擬惡意攻擊者使用生成式人工智慧改寫釣魚郵件，以改變文風但保留實質攻擊意圖。
3. **網址混淆 (URL obfuscation)**：產生具欺騙性質之相似網域名稱或偽造子網域。

**D2. 評估矩陣架構設定**
建立四種不同複雜度之偵測基準以供橫向對比：
1. 基礎提示詞基準 (Zero-shot prompt baseline)
2. 少樣本思維鏈提示詞 (Few-shot CoT prompt)
3. 微調後語言模型 (LoRA fine-tuned Llama 3.1 8B)
4. 混合主系統 (LoRA fine-tuned 模型加上 Hybrid Layer 1 機制)

**D3. 執行推論測驗與數據彙整**
將前述四種偵測機制，分別應用於乾淨樣本、三類人為干擾樣本，以及含有「貝氏毒化規避」特質之天然邊緣樣本。
詳實記錄整體準確率 (Accuracy)、精確率 (Precision)、召回率 (Recall) 與 F1 分數，並藉此計算各方法之強健性差距 (Robustness Gap)。

### 執行結果（完成於 2026-05-31）

**檔案系統結構**

```text
workspace/W15/phase_d/
├── d1_cpu_perturb.py            # 字元錯字與網址混淆對抗樣本，純 CPU
├── d1b_llm_paraphrase.py        # LLM 改寫對抗樣本，base model 推論
├── d1c_bayesian_poison.py       # 貝氏毒化天然樣本篩選
├── d2_eval_matrix.py            # 四方法五測試集評估與矩陣彙整
└── outputs/
    ├── testset_clean / typo / urlobf / paraphrase / bayesian.parquet
    ├── predictions_<method>_<testset>.parquet   # 共 20 組逐筆預測
    ├── d2_metrics.json、d2_matrix_f1.md、d2_matrix_full.md
    └── 各階段 summary 與候選清單
```

**設計與實作差異**

- **對抗樣本只施加於 phishing**。三類人工擾動與貝氏毒化篩選皆只作用於 phishing，benign 維持原樣。每份測試集因此由擾動後的 phishing 與原始 benign 組成，規模與乾淨測試集一致，使 robustness gap 定義為乾淨 F1 減去擾動 F1 時能直接對比。
- **字元錯字自寫，未採用 TextAttack**。原計畫提及 TextAttack 的 DeepWordBug，但該套件相依較重，極可能與目前鎖定的 transformers 版本再度衝突。DeepWordBug 本質為 black-box 字元擾動，故以自寫的 swap、delete、insert、substitute 等效實作，並保持鎖定環境不受影響。
- **四方法統一以 transformers generate 推論，搭配 robust parser**。zero-shot 與 few-shot CoT 使用 base model，後者複用 C2 教師的少樣本思維鏈提示；LoRA 與主系統載入 C3 的 adapter，主系統另在輸入前注入 Layer 1 的確定性訊號摘要。輸出以 W14 既有的兩層 parser 解析，流程為 `json.loads`、regex 抽取、再標 `unknown`，未採 schema 強制解碼。base model 僅載入一次，adapter 以 PEFT 動態掛載與卸載。
- **LLM 改寫器為 base model 而非 LoRA 學生**，模擬攻擊者使用獨立於防禦方的通用模型改寫釣魚信，300 筆全數成功改寫、無退回原文，平均長度由 1,457 字元縮短至 961 字元，文風明顯改變而攻擊意圖保留。
- **貝氏毒化天然樣本經啟發式篩選取得 32 筆**。以長內文、低釣魚關鍵字密度、夾帶敘事填充為訊號，於門檻 3.0 篩出 32 筆。被篩出樣本的釣魚關鍵字密度中位數為 0.0027，遠低於全體的 0.0781，相差約 29 倍，與 W14 F5 的觀察一致。此類樣本數量較少，於後續解讀時須留意。

**效能與強健性矩陣**

四方法在五個測試集上的 F1 如下表，phishing 為正類：

| 方法 | clean | typo | urlobf | paraphrase | bayesian |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.858 | 0.916 | 0.894 | 0.819 | 0.431 |
| fewshot_cot | 0.876 | 0.904 | 0.907 | 0.862 | 0.439 |
| lora | 0.998 | 1.000 | 0.998 | 0.998 | 1.000 |
| main | 0.995 | 0.998 | 0.997 | 0.993 | 1.000 |

強健性差距，定義為乾淨 F1 減去各擾動測試集之 F1，數值越大表示該擾動造成的效能衰退越嚴重：

| 方法 | typo | urlobf | paraphrase | bayesian |
|---|---:|---:|---:|---:|
| zero_shot | -0.058 | -0.036 | +0.039 | +0.426 |
| fewshot_cot | -0.028 | -0.031 | +0.014 | +0.437 |
| lora | -0.002 | +0.000 | +0.000 | -0.002 |
| main | -0.003 | -0.002 | +0.002 | -0.005 |

**結果判讀**

- **貝氏毒化是提示詞方法的核心弱點，這是本階段最有力的發現**。zero-shot 與 few-shot CoT 在貝氏毒化測試集上的 F1 分別崩落至 0.431 與 0.439，precision 僅約 0.31，意即大量釣魚信被誤判為 benign，正是 W14 F5 的重演。兩種提示詞方法的 robustness gap 在此皆超過 0.42，遠高於三類人工擾動。少樣本思維鏈並未改善此弱點，顯示問題不在提示工程而在語意層面的規避。
- **三類人工擾動對所有方法的衝擊都不大**。字元錯字與網址混淆下，提示詞方法的 F1 甚至略升，原因在於擾動有時讓文本看起來更可疑，反而提高了召回率。LLM 改寫對提示詞方法略有衝擊但有限。這說明本專案的偵測主要倚賴語意而非表面字串，對表面擾動天生較不敏感。
- **微調後模型在分布內近乎完美，但此分數須謹慎解讀**。LoRA 與主系統在所有測試集的 F1 皆達 0.99 以上，robustness gap 接近零。然而此近完美表現有相當部分來自訓練集與測試集同源：兩者皆取自相同的 Nazario 與 SpamAssassin 語料、屬同一分布，微調模型在訓練時已充分擬合此分布的特徵。貝氏毒化欄的 1.000 尤須留意，因為該類樣本與訓練資料同源，模型可能已見過高度相似的樣本。因此這些數字反映的是分布內的擬合程度，而非對未見過之新型釣魚的真實泛化能力，須於報告中明確列為研究限制。
- **Hybrid Layer 1 的貢獻在此矩陣中不易顯現**。主系統與純 LoRA 的 F1 幾乎並列，因為 LoRA 在分布內已接近上限，Layer 1 難以再加分。Layer 1 的真正價值在於 W14 F5 所展示的情境，即當 Layer 2 純語意判讀失效時，確定性的寄件人訊號能獨立捕捉規避樣本，此點應透過 case study 而非此矩陣的 F1 數字來論述。

**對報告論述的定調建議**

本階段的主論點不宜定為「微調模型表現最佳」，而應為：提示詞方法對貝氏毒化天然規避極度脆弱，此為真實且重要的發現；微調與混合系統在分布內穩固，但其近完美分數須歸因於訓練與測試同源並列為限制；混合架構的價值在語意判讀失效的特定情境，須以 case study 佐證。此定調亦呼應本專案一貫強調的資料時代落差，真正的考驗是超出本語料範圍的 AI 世代新型釣魚。

**交付物狀態**

四方法五測試集共 20 組逐筆預測、完整效能矩陣與強健性差距矩陣均已產出，可供 W15 報告第五頁的強健性結果與第六頁的討論使用。伺服器產出已下載備份至本機 `workspace/W15/phase_d/outputs/`。

---

## Phase E：第十五週報告彙整撰寫 (預估耗時：3 小時)

### 計畫內容

**E1. 實驗圖表與數據可視化**
彙整並輸出微調過程之訓練曲線圖。依據 Phase D 產生之數據，編製完整之效能與強健性數據矩陣表。

**E2. 實驗結果分析與探討 (Discussion)**
1. **脆弱性排名 (Fragility Ranking)**：對比不同防禦機制面對對抗攻擊時的表現落差。
2. **方法論反思**：深入分析經微調之模型 (Fine-tuned) 與純賴提示詞工程 (Prompt-based) 之模型，在應對未知威脅時的優劣勢。
3. **攻擊有效性評估**：探討何種干擾或規避手段對現行 AI 防禦體系最具威脅性。

**E3. 報告文件最終排版**
檢驗各章節之邏輯連貫性、圖表引用正確性，確保文件符合學術報告排版規範，並完成第十五週個人報告之定稿作業。

### 執行結果（完成於 2026-05-31）

**檔案系統結構**

```text
report/
├── engine/
│   └── build_word_w15.py        # W15 報告專屬產生器，獨立於 W14
├── image/
│   └── figure2_training_curve.png   # LoRA 訓練曲線，由 Phase C 產出
└── W15_report.docx              # 最終報告，IEEE 雙欄、六章
```

**報告結構**

W15 報告沿用 W14 的 IEEE 雙欄樣式與中英字型配置，但另建獨立的產生器 `build_word_w15.py`，未更動 W14 既有的報告與其產生器。全文分為六章，對應狀態總覽的六頁規劃：第一章回顧前期架構與貝氏毒化動機；第二章為 LoRA 微調，涵蓋教師蒸餾、訓練配置與訓練曲線，並嵌入 Figure 1 的損失曲線；第三章為 Hybrid Layer 1 整合，含確定性訊號與盛行率分析；第四章為對抗測試集建構，說明四類 evasion；第五章為強健性結果，含 F1 矩陣與 robustness gap 矩陣兩張表；第六章為討論，涵蓋脆弱性排名、提示詞與微調方法的對比、確定性過濾層的角色，以及限制與後續工作。

**撰寫規範遵循**

報告正文依 `term-project-report-writing` skill 撰寫，並通過該 skill 檢核表的自動掃描：無提示詞版本標籤、無正文中的階段標籤、無投影片引用、無工作日期戳記、無內部樣本識別碼、無課程相關字眼，自我指稱一律為「本專案」，摘要亦未出現前向引用。Discussion 與 Limitation 的定調為據實突出微調與混合系統的成效，同時誠實說明 train 與 test 同源對近完美分數的影響，但以可改進方向的語氣陳述而非過度強調。

**交付物狀態**

W15 個人報告已定稿於 `report/W15_report.docx`。Phase B 至 Phase D 的實驗數據、Phase C 的訓練曲線圖均已整合入報告對應章節。
