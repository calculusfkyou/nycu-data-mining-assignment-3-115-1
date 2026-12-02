# Stage 0 本地環境 獨立驗證報告

驗證日期：2026-11-30。所有指令由驗證者自行執行，Python 一律用 `D:/dataMining/work3/.venv/Scripts/python.exe`（Python 3.9.1）。

| 標準 | 結果 | 證據 |
|---|---|---|
| 0-1 `torch.cuda.is_available()` 為 True | PASS | `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"` → `2.8.0+cu126 12.6 True NVIDIA GeForce RTX 4070` |
| 0-2 離線從本地載入 CLIPModel / CLIPProcessor，檔案確實在 `work3/models` | PASS | 設 `HF_HOME=D:/dataMining/work3/models HF_HUB_OFFLINE=1`，以 `python -I` 執行驗證腳本：`huggingface_hub.constants.HF_HUB_OFFLINE=True`、cache=`D:/dataMining/work3/models\hub`；`CLIPModel.from_pretrained('openai/clip-vit-large-patch14')` 與 `CLIPProcessor.from_pretrained(...)` 皆成功（`loaded CLIPModel CLIPProcessor projection_dim 768`）。`try_to_load_from_cache` 解析到 `D:/dataMining/work3/models\hub\models--openai--clip-vit-large-patch14\snapshots\32bd6428...\model.safetensors`。`ls` snapshot：`model.safetensors` 1,710,540,580 bytes，另有 config / tokenizer / preprocessor 檔；`du -sh models` = 1.5G。預設快取 `~/.cache/huggingface/hub` 內**沒有** `models--openai--clip-vit-large-patch14`（只有 timm 模型與資料集，非本階段產物）。 |
| 0-3 一張圖、一句話的特徵維度 768 且為有限值 | PASS | 用 PIL 產生 64×64 紅色方塊、句子 `"a red square"`，在 GPU 上跑 `get_image_features` / `get_text_features`：`img (1, 768) True txt (1, 768) True`（True = `torch.isfinite(...).all()`）；兩者餘弦相似度 0.2766。 |
| 0-4 `requirements-vec.txt` 與 `pip freeze` 一致 | PASS | `pip freeze` 與 `requirements-vec.txt`（去掉 `--extra-index-url` 行）排序後 `diff`：兩邊都是 30 個套件，僅 torch 一行寫法不同：requirements 為 `torch==2.8.0+cu126`，freeze 為 `torch @ file:///C:/Users/USER/AppData/Local/Temp/claude/.../scratchpad/wheels/torch-2.8.0%2Bcu126-cp39-cp39-win_amd64.whl`（從暫存資料夾的本地 wheel 安裝）。`pip list` 確認版本：torch 2.8.0+cu126、transformers 4.57.6、numpy 2.0.2、pandas 2.3.3、pillow 11.3.0，與 requirements 完全相同。其餘 25 個套件逐行相同。 |
| 附註：README 記載 HF_HOME / HF_HUB_OFFLINE | 有記載 | `scripts/vec/README.md`「環境」一節列出 bash（`export HF_HOME=D:/dataMining/work3/models`、`export HF_HUB_OFFLINE=1`）與 PowerShell 兩種設定方式，並說明 venv 位置與 requirements 檔。README 未寫出啟用 venv 的指令（如 `.venv\Scripts\Activate.ps1`），但執行表格直接用 `.venv/Scripts/python`，實際可用。 |

## 附註

- torch 的 freeze 指向暫存 wheel 檔，不影響版本記錄；requirements 裡的 `torch==2.8.0+cu126` 加上 `--extra-index-url https://download.pytorch.org/whl/cu126` 可在別台機器重裝。重裝流程本身未驗證。
- 載入時有 `use_fast` 慢速 image processor 的提示訊息，屬正常警告，不影響結果。
- venv 內沒有 torchvision，本階段規格不需要。

**整體結論：PASS（0-1、0-2、0-3、0-4 全數通過）**
