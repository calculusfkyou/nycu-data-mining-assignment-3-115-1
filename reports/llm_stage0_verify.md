# LLM 產生檢索文字 階段 0 驗收報告

驗收者：獨立驗收 agent（沒有參考實作者的結論，檢查程式都自己寫）
日期：2026-12-01
檢查程式：`C:/Users/USER/AppData/Local/Temp/claude/fe14cbff555e6f57/d373308c-18f8-473c-b611-205a919fdee1/scratchpad/llm_verify0/`（`check_files.py`、`gen_check.py`、`speed_long.py`）
執行環境：`.venv` Python 3.9，torch 2.8.0+cu126，transformers 4.57.6，RTX 4070 12 GB；`HF_HOME=work3/models`、`HF_HUB_OFFLINE=1`

## 總表

| # | 驗收標準 | 結果 | 重點數字 |
|---|---|---|---|
| 0-1 | 不連網時從 `work3/models/` 載入並產生文字 | PASS | 載入 6.6 秒，bf16、cuda:0；路徑是 `work3/models/Qwen3-4B-Instruct-2507`；網路連線被我封鎖，仍正常生成 |
| 0-2 | 不抽樣解碼可以重現 | PASS | 單題生成 2 次相同；16 題一批連跑 3 次，16 題全部相同；較長前文的 16 題一批跑 2 次也相同 |
| 0-3 | 模型檔和 Hugging Face 記錄一致 | PASS | 12 個檔全部吻合：4 個 LFS 檔大小和 SHA256 相同，8 個一般檔大小和 git blob SHA1 相同；只少 `.gitattributes`（刻意不下載） |
| 0-4 | 套件版本和 `requirements-vec.txt` 一致 | PASS | 34 個套件，33 行完全相同；torch 只差在寫法（`torch==2.8.0+cu126` 對 `torch @ file:///...torch-2.8.0+cu126-cp39...whl`），版本相同 |

速度和記憶體（不是驗收項目，對照計畫的數字）：

| 測法 | 每批 16 題 | 每題 | 顯示卡記憶體高峰 |
|---|---|---|---|
| 短前文（4 則、每則幾個字），平均生成 80 token | 5.24 秒 | 0.33 秒 | 已配置 8.91 GB，保留 9.14 GB |
| 長一點的前文（10 則、每則 5–30 字，提示詞約 370–420 token），平均生成 97 token | 8.97–9.23 秒 | 0.56–0.58 秒 | 已配置 9.65 GB，保留 10.16 GB |
| 計畫寫的 | 12.5 秒 | 0.78 秒 | 9.2 GB |

我測到的速度比計畫快，記憶體差不多。差別應該來自前文長度和輸出長度：計畫用真實前文（每則最多 300 字），提示詞和輸出都可能比我的假資料長。數量級一致，計畫用 0.78 秒估全部約 1.4 小時，算是保守的估法，沒有問題。

## 細節

### 0-1 不連網載入與生成

- 用 `llm_query.load_llm()` 載入。執行前確認 `HF_HUB_OFFLINE=1`，另外把 Python 的 `socket.connect` 和 `socket.create_connection` 改成一呼叫就報錯，所以只要有任何連網動作程式就會中斷。結果沒有中斷。
- `model.config._name_or_path` 是 `D:\dataMining\work3\models\Qwen3-4B-Instruct-2507`，型別 bfloat16，在 cuda:0。
- 用自己編的群聊前文（`prompt_text(tok, 'p1', group, ctx)`），輸出是正常的 JSON，例如：`{"reaction": "Excited about the new character reveal", "stickers": ["A smiling character holding a glowing 5-star card", ...]}`。16 題全部能用 `parse` 解析成 JSON。

### 0-2 不抽樣解碼可以重現

- 同一個提示詞單獨跑 2 次（`run_batch` 一次 1 題）：輸出完全相同。
- 16 個不同提示詞一批，連跑 3 次：3 次的 16 個輸出逐字相同（不同的個數 0、0）。
- 10 則前文的 16 題一批，跑 2 次：完全相同。

### 0-3 模型檔完整

- 自己抓 `https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507/revision/cdbee75f17c01a7cc42f958dc650907174af0554?blobs=true`，記錄中的版本號就是 `cdbee75f17c01a7cc42f958dc650907174af0554`。
- LFS 檔（比大小和 SHA256）：

| 檔案 | 大小（位元組） | SHA256 開頭 |
|---|---|---|
| model-00001-of-00003.safetensors | 3,957,900,840 | 75311d91bb08cf0b |
| model-00002-of-00003.safetensors | 3,987,450,520 | 0b48adbb1f60e901 |
| model-00003-of-00003.safetensors | 99,630,640 | 7dd39ccca5e4de12 |
| tokenizer.json | 11,422,654 | aeb13307a71acd8f |

- 一般檔（HF 只給 git blob 雜湊，所以我算 `sha1("blob <大小>\0" + 內容)` 來比）：LICENSE、README.md、config.json、generation_config.json、merges.txt、model.safetensors.index.json、tokenizer_config.json、vocab.json，大小和雜湊都相同。
- 本機沒有多出 HF 上沒有的檔；HF 上有、本機沒有的只有 `.gitattributes`。

### 0-4 套件版本

- `pip freeze` 和 `requirements-vec.txt` 去掉換行差異、去掉 `--extra-index-url` 那行後排序比對，各 34 個套件，只有 torch 那一行寫法不同，版本都是 2.8.0+cu126。實際 import 也確認 torch 2.8.0+cu126（CUDA 12.6）、transformers 4.57.6。

## 需要注意的地方

1. **同一題放在不同批次，輸出可能不同。** 第 1 題單獨跑時第 3 個描述是 "A player pointing at a screen with a 'YES!' expression"，放在 16 題一批裡跑時變成 "A player jumping with a 'YES!' text"。這是批次左側補位加上 bf16 運算造成的小差異，不是錯誤，但代表「重現」必須用同樣的批次組合。`llm_query.py` 的快取有存 `batch`（同一批的題目），階段 1 驗收 1-3 抽題重新生成時，要用整批原樣重跑才比得起來，不能只拿單題重跑。
2. **速度記錄沒有獨立檔案。** 計畫的產出寫了「生成速度記錄」，但我只在計畫和確認清單裡看到 0.78 秒、12.5 秒、9.2 GB 這幾個數字，沒有找到量測用的 log 或程式。數字和我的量測同一個量級，不影響 PASS。
3. **確認清單的寫法稍微不精確。** 清單寫「12 個檔的大小和 SHA256 都和 HF 記錄相同」，但 HF 只對 4 個 LFS 檔提供 SHA256，其他 8 個檔只有 git blob SHA1。我兩種都比過，全部相同，結論不變。
4. **torch 是從暫存資料夾的 wheel 安裝的**（`scratchpad/wheels/torch-2.8.0+cu126...whl`）。版本正確，但那個資料夾可能被清掉；之後要重建環境時，要照 `requirements-vec.txt` 的 `--extra-index-url` 從 PyTorch 官方來源安裝。
