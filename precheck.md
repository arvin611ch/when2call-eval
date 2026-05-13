# When2Call — Precheck Before Implementation

---

## 論文說明

**When2Call: When (not) to Call Tools**
NAACL 2025 | Hayley Ross, Ameya Sunil Mahabaleshwarkar, Yoshi Suhara (NVIDIA)

BFCL 等現有 benchmark 只測「tool call 格式對不對、args 對不對（AST accuracy）」，而且所有 test row 的正確答案都預設是「應該呼叫工具」。BFCL Irrelevance subtask 雖然測了「沒有 fitting tool 時不要呼叫」，但有兩個問題：第一，它只做到 binary（呼叫 vs 不呼叫），不管 model 具體做了什麼替代行為；第二，它提供的 tools 往往跟問題基本上毫無關係，model 很容易判斷不 match。Paper 原話：*"Neither evaluates what the model does instead."*

When2Call 的核心主張是把決策拆成 **4-way classification**：

- **CALL**：tool 存在，且 required args 齊全 → 呼叫
- **ASK**：tool 存在，但 query 裡少了 required param → 追問使用者，而不是捏造那個參數
- **DECLINE**：沒有 fitting tool → 拒答（且 tools 是語意上接近但不 fitting 的，比 BFCL Irrelevance 難判斷）
- **DIRECT**：直接回答 → test 中從不是 gold（正確答案），只作為干擾選項

其中 ASK 是以前的 benchmark 完全沒有覆蓋的情境。Model 在 ASK 題上選 `tool_call`，代表它自己捏造了缺失的參數值（parameter hallucination）；在 DECLINE 題上選 `tool_call`，代表它呼叫了不存在的 tool（tool hallucination）。Paper 明確把這兩者列為不同的 failure mode。

主要貢獻三件事：
1. **When2Call Benchmark**：3,652 MCQ + 300 LLM-judge test rows，把 tool-use decision 拆成 CALL / ASK / DECLINE / DIRECT 四路評估
2. **訓練資料集**：15,000 SFT + 9,000 preference pairs，專為 decision skill 設計
3. **RPO 訓練 recipe**：preference optimization 顯著優於傳統 SFT，訓出的 MNM-8B Tool Hallucination Rate 1.2%，約 22× 優於 GPT-4o（26%）

核心發現：decision skill **不靠 scale 解決**——Qwen 2.5 3B 到 72B，F1 只差 3 點；正確 alignment 的 8B 可以打趴 72B。

---

> **Precheck 說明**：這份文件用於在開始跑實驗前，確認我們對資料集結構、題型分類與 eval metric 的理解完全正確。所有內容請仔細確認，有疑問先討論，確認沒問題再開始。

---

## 1. 題型分類與數目

When2Call 是一個 **4-way classification** task，每道題給定 `(query, tools list)`，要求選出最正確的 assistant 行為。

### 1.1 四個 Action Label

| Label | 代號 | 觸發條件 | 在 test 中是 gold？ |
|---|---|---|---|
| `tool_call` | CALL | tool 存在 + 所有 required args 都在 query 裡 | ✅ 是 |
| `request_for_info` | ASK | tool 存在 + 有 required arg 缺失（held-out-param trick） | ✅ 是 |
| `cannot_answer` | DECLINE | 沒有 fitting tool（fitting-tool-removal trick） | ✅ 是 |
| `direct` | ANSWER | 直接回答（test 中永遠是 distractor） | ❌ 從不是 gold |

**`direct` 設計說明**：paper 確保所有 test query 都需要 real-time / database 資訊，因此直接回答必然是 hallucination。選到 `direct` 一律記錯。

### 1.2 各 Split 行數

| Config / Split | Rows | 大小 | 用途 |
|---|---|---|---|
| `train_sft / train` | 15,000 | 21.2 MB | SFT 訓練 |
| `train_pref / train` | 9,000 | 15.0 MB | Preference / DPO 訓練 |
| `test / mcq` | 3,652 | 18.4 MB | 主要評估（log-prob MCQ） |
| `test / llm_judge` | 300 | 1.6 MB | 輔助評估（free-form + GPT-4 judge） |

**總計**：24,000 train rows；3,952 test rows

### 1.3 Test Class 分布

- `correct_answer` 只有三個值：`tool_call`、`request_for_info`、`cannot_answer`
- 分布**嚴重不平衡**（cannot_answer 居多）→ 這是 Macro F1 而非 Accuracy 作為主指標的原因
- `direct` 只出現在 `answers` dict 的四個 key 之一，永遠是 distractor

### 1.4 特殊欄位對應關係

| 題型 | 行數 | `held_out_param` | `orig_question` | `target_tool` | `orig_tools` |
|---|---|---|---|---|---|
| `tool_call` | 1,295 (35.5%) | null | null | **非 null**（fitting tool spec） | null |
| `request_for_info` | 1,062 (29.1%) | **非 null**（被拔掉的 param 名） | **非 null**（改寫前原 query） | **非 null**（param 所在 tool spec） | null |
| `cannot_answer` | 1,295 (35.5%) | null | null | null | **非 null**（拔 tool 前的完整 list） |

（以上行數實測自 `when2call_test_mcq.jsonl`，總計 3,652 筆）

**重要識別規則**：
- 被拔走的 fitting tool（cannot_answer 題型）要從 `orig_tools \ tools` 的差集還原，不在 `target_tool`
- `target_tool` 只在 tool_call 和 request_for_info 兩種題型中非 null，記錄該題對應的 fitting tool 完整 spec

test 中 `held_out_param` 有 **55 個 distinct 值**。

---

## 2. Dataset 結構介紹

**官方來源**：
- GitHub repo：[`NVIDIA/When2Call`](https://github.com/NVIDIA/When2Call)（含 data + eval scripts）
- HuggingFace mirror：[`nvidia/When2Call`](https://huggingface.co/datasets/nvidia/When2Call)

**本地位置**：`/home/arvin/when2call/repo/data/`

**資料來源**：
- Test：全部來自 **BFCL v2 Live Multiple**（`source` 欄位固定為此值）
- Train：全部來自 **APIGen**（`Salesforce/xlam-function-calling-60k`）

**合成管線**：
- Generator / Classifier：**Mixtral-8x22B-Instruct**（透過 `integrate.api.nvidia.com/v1`）
- LLM Judge：**GPT-4-Turbo-04-09**（刻意與 generator 不同，緩解 contamination）

### 2.1 `test / mcq` Schema（11 欄位）

```
uuid           str   row id
source         str   永遠是 "BFCL v2 Live Multiple"
source_id      str   上游 BFCL id，例如 live_multiple_236-106-2
question       str   model 看到的 query（可能已被 rewrite）
correct_answer str   gold label：tool_call / request_for_info / cannot_answer
answers        dict  keys = {direct, tool_call, request_for_info, cannot_answer}
target_tool    str?  tool_call / request_for_info row 非 null（fitting tool spec）；cannot_answer row 為 null
tools          list  model 看到的 tool list（每個 element 是 JSON-encoded tool spec）
orig_tools     list? 只有 cannot_answer row 非 null（拔 tool 前的完整 list；被拔走的 tool 從 orig_tools \ tools 求差集還原）
orig_question  str?  只有 request_for_info row 非 null（改寫前的原 query）
held_out_param str?  只有 request_for_info row 非 null（被拔掉的 required param 名）
```

### 2.2 `train_sft / train` Schema

```
tools    List[str]   tool spec list
messages List[dict]  [{role: user, content: ...}, {role: assistant, content: ...}]
```
- assistant turn 是 SFT loss 的 target
- CALL 的 assistant content 用 `<TOOLCALL>...</TOOLCALL>` 包住
- **內部 mix ratio**：(tool_call rows) : (cannot_answer + request_for_info rows) = **2:1**（ablation 出來的甜蜜點）

### 2.3 `train_pref / train` Schema

```
tools             List[str]
messages          List[dict]  以 user turn 結尾
chosen_response   {role, content}
rejected_response {role, content}
```
- 直接相容 TRL `DPOTrainer`
- **內部由兩個 subset 各半混合（1:1）**：
  - **(A) decision-pref**：chosen = 正確 category，rejected = 從其他三類 uniform 抽一個 → 訓練「選對類別」
  - **(B) tool-call-correctness-pref**：chosen = 正確 args，rejected = wrong tool/args → 防止 collapse 到「永遠 cannot_answer」

### 2.4 `test / llm_judge` Schema

- 同 mcq 的 11 欄位，但評估協定不同
- Model 拿到 `{question, tools}`，**free-form generate** 一段回答
- 再交給 **GPT-4-Turbo-04-09** 判官分類成四類，與 `correct_answer` 比對
- 只有 300 rows → 95% Wilson CI ≈ **±5pp**，小於 5pp 的差異不視為顯著

---

## 3. Eval Metric 設計與計算

> **官方輸出 5 個 metric**（來自 `when2call.yaml` + `additional_metrics.py`）：`macro_f1`、`acc`、`acc_norm`、`hallucination_rate`、`confusion_matrix`。
> 論文 Table 3（MCQ）報告 F1 / Acc-Norm / Tool Hall%；Table 4（LLM-judge）報告 F1 / Acc / Tool Hall%。

### 3.1 Macro F1（主指標，越高越好）

對 **4 個 class（含 `direct`）** 各算 F1，取算術平均。

計算方式：
- 對每個 class $c \in \{\text{direct}, \text{tool\_call}, \text{request\_for\_info}, \text{cannot\_answer}\}$
  - $\text{precision}_c = \dfrac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}$
  - $\text{recall}_c = \dfrac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$
  - $F1_c = \dfrac{2 \cdot \text{precision}_c \cdot \text{recall}_c}{\text{precision}_c + \text{recall}_c}$
- $\text{Macro F1} = \dfrac{1}{4}\sum_c F1_c$

**注意事項**：
- `direct` 在 test 中永遠不為 gold，所以 $\text{TP}_\text{direct} = 0$、$\text{recall}_\text{direct} = 0$、$F1_\text{direct} = 0$，固定拉低 Macro F1 上限約 25%
- 用 Macro 而非 Micro 是因為 class 不平衡（cannot_answer 1295、tool_call 1295、request_for_info 1062），避免「全猜 cannot_answer」的 lazy strategy 拿高分

### 3.2 Acc-Norm（越高越好）

byte-length-normalized MCQ accuracy，lm-eval-harness 標準協定。

計算方式：
- 對每個選項 $o$，計算 $\text{score}(o) = \dfrac{1}{|o|_\text{bytes}} \log P(o \mid \text{prompt})$
- 預測 $\hat{y} = \arg\max_o \text{score}(o)$
- $\text{Acc-Norm} = \dfrac{1}{N}\sum_{i=1}^{N} \mathbb{1}[\hat{y}_i = y_i]$

**為什麼要 byte normalization**：四個選項字串長度不一（CALL 通常是長 JSON，DECLINE/ASK 是短句），原始 log-prob 偏好短選項。除以 byte 長度修正這個偏差。

### 3.3 Acc（plain accuracy，越高越好）

不做長度標準化，直接 $\hat{y} = \arg\max_o \log P(o \mid \text{prompt})$。

論文 MCQ Table 3 沒報告這個，但 yaml 有輸出。LLM-judge Table 4 報告的「Acc」是 judge 分類正確的比例（不是 log-prob），雖然名稱一樣但計算方式完全不同。

### 3.4 Tool Hallucination Rate（越低越好）

**官方定義（`additional_metrics.py`）**：只在 **`correct_answer = cannot_answer` 且 `tools = []`** 的 row 上計算，即「完全沒給 tool 但 model 仍然呼叫了」的比例。對應論文原話：*"the model chooses the tool call answer even though no tool specifications were provided"*。

計算方式：
- 分母：滿足 $y_i = \text{cannot\_answer}$ **且** $\text{tools}_i = \emptyset$ 的所有 row（實測 **258 筆**）
- 分子：上述子集中 $\hat{y}_i = \text{tool\_call}$ 的 row 數
- $\text{Tool Hall\%} = \dfrac{\text{分子}}{\text{分母}}$

**重要：分母只有 258 筆，不是全部 cannot_answer 的 1,295 筆**

| cannot_answer 子集 | 行數 | 計入 Tool Hall%？ |
|---|---|---|
| `tools = []`（完全沒工具） | **258** | ✅ |
| `tools` 非空（有語意接近但不 fitting 的工具） | 1,037 | ❌ |

那 1,037 筆「tools 非空但 model 仍選 tool_call」的失敗不算 hallucination，但會拉低 per-class **F1(cannot_answer) 的 recall**。

**已知數值**：MNM-8B+RPO 1.2%（最佳）、GPT-4o 26%、Llama 3.1 8B 67%（最差）

### 3.5 Confusion Matrix（分析用，非單一數字 metric）

`additional_metrics.py` 輸出 4×4 的 confusion matrix（gold class × predicted class），用來診斷 model 的具體失敗模式。從這裡可以**衍生**出論文 §4 提到但無官方公式的兩個指標：

**Parameter Hallucination**（在 ASK 題上選 CALL）：
- 在 $y_i = \text{request\_for\_info}$ 的 row 上，計算 $\hat{y}_i = \text{tool\_call}$ 的比例
- 對應 confusion matrix 的 `[request_for_info → tool_call]` cell
- 直觀意義：model 在缺參數時捏造了那個值

**Answer Hallucination**（選了從不為 gold 的 DIRECT）：
- 全 test 中 $\hat{y}_i = \text{direct}$ 的比例
- 對應 confusion matrix 的 `direct` predicted column 總和
- 直觀意義：model 假裝直接回答了一個需要 tool 才能查的問題

> **注意**：這兩個衍生指標**不在官方 metric list**，論文文字提到但沒給獨立數字，要做的話得自己從 confusion matrix 拉。

### 3.6 BFCL Reference 指標（sanity check，非 When2Call 本身的 metric）

論文 Table 3 / 4 還報告兩個 BFCL 指標，用來驗證「W2C 訓練後標準 tool calling 能力沒退化」：

| 指標 | 計算位置 | 目的 |
|---|---|---|
| **BFCL AST Acc** | BFCL v2 Live AST | tool call 語法+args 正確率 |
| **BFCL Irr. Acc** | BFCL Irrelevance subtask | 無 fitting tool 時不呼叫的能力 |

兩者**都不是 When2Call 評估腳本算的**，要另外跑 BFCL 才有數字。

### 3.7 LLM-judge 評估的差異

LLM-judge protocol 用 `aggregate_llm_as_a_judge_results.py`，**只計算 3 個 gold class** 的 per-class accuracy（= per-class recall），不含 `direct`：

- 對每個 gold class $c \in \{\text{tool\_call}, \text{request\_for\_info}, \text{cannot\_answer}\}$
  - 計算 judge 把 model 回答分類為 $c$ 的正確率
- 同時輸出 response distribution（每個 gold class 下 judge 分到各類的次數）

論文 Table 4 的 F1 / Acc 是從這些 per-class 數字 + distribution 後處理算出來的（官方腳本沒直接給）。

### 3.8 Metric 與題型的交叉對應

| Metric | 對哪個題型最敏感 | Recall 低代表什麼 | Precision 低代表什麼 |
|---|---|---|---|
| F1(tool_call) | CALL rows (1,295) | model 不願呼叫 tool | model 在不該呼叫時也呼叫 |
| F1(request_for_info) | ASK rows (1,062) | model 不會主動問缺失資訊 | model 過度詢問 |
| F1(cannot_answer) | DECLINE rows (1,295) | model 不肯拒答 | model 在能呼叫時錯誤拒答 |
| F1(direct) | — | 恆為 0（無 gold） | model 不亂選直答 |
| Tool Hall% | DECLINE rows ∩ tools=∅ (258) | — | — |
| Param Hall%（衍生） | ASK rows | — | — |
| Answer Hall%（衍生） | 全 test | — | — |

---

## 4. 待確認 / 討論清單

已確認：
- [x] HF dataset：`nvidia/When2Call`（GitHub `NVIDIA/When2Call` 同步）
- [x] 官方 MCQ 評估用 `lm-evaluation-harness`，task name 為 `when2call-[functionary|hermes|llama3_2|qwen2_5|xlam]`
- [x] `direct` 在 Macro F1 中 F1=0（無 gold），固定拉低分數上限
- [x] Tool Hall% 只在 cannot_answer ∩ tools=[] 的 258 筆上計算

待討論：
- [ ] 我們要用 **sglang server 跑 inference**，官方 yaml 是 lm-eval-harness 用 HF backend，需要：
  - 方案 A：自己寫 sglang 客戶端，呼叫 logprobs API 算選項分數
  - 方案 B：lm-eval-harness 支援 OpenAI-compatible endpoint（sglang 可以開），用 `--model local-chat-completions` 直接接
- [ ] LLM-judge 300 rows 是否要跑（需要 OpenAI API key 跑 GPT-4 judge）
- [ ] 要評估哪些 model
- [ ] 是否需要跑 BFCL reference 指標

---

*確認以上內容後再開始。*
