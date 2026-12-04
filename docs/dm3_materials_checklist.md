# 論文補充材料：完成確認清單

> 對應 [執行計畫](dm3_materials_plan.md) 和 [驗收標準](dm3_materials_acceptance.md)。每項做完打勾；每階段最後一項是新 agent 驗收全部 PASS，沒勾不進下一階段。

- [x] 計畫、驗收標準、清單已經你確認（2026-12-04）

## 階段 1：特徵重要度、錯誤分解

- [x] `scripts/vec/materials.py importance` 完成，`analysis/materials/feature_importance.csv` 已產生
- [x] `scripts/vec/materials.py errors` 完成，`analysis/materials/errors_{val,test}.csv`、`reports/materials/errors.md` 已產生
- [x] 新 agent 驗收報告 `reports/materials_stage1_verify.md`，1-1～1-4、C-1、C-2 全部 PASS（第 2 次驗收；第 1 次 FAIL 的報告保留為 `materials_stage1_verify_round1_FAIL.md`）

## 階段 2：成本

- [x] `scripts/vec/materials.py cost` 完成，`analysis/materials/cost.csv` 已產生（每個方法的加總在 `cost_by_method.csv`，由 `materials.py cost_summary` 產生；執行紀錄 `cost_run.log`）
- [x] 重新向量化和重新訓練的比對紀錄已存（`analysis/materials/cost_checks.json`）
- [x] 新 agent 驗收報告 `reports/materials_stage2_verify.md`，2-1～2-4、C-1、C-2 全部 PASS（第 3 次驗收；前兩次 FAIL 保留為 `materials_stage2_verify_round{1,2}_FAIL.md`）

## 階段 3：流程圖、處理後實例、候選池敏感度

- [x] `reports/materials/pipeline.{png,svg}` 已產生
- [x] `reports/materials/example.md`、`example_*.png`、`analysis/materials/example.json` 已產生
- [x] `analysis/materials/pool_sensitivity_val.csv`、`reports/materials/pool_sensitivity.md` 已產生（seen 池重算的特徵在 `data/materials/seenpool/`）
- [x] 新 agent 驗收報告 `reports/materials_stage3_verify.md`，3-1～3-5、C-1、C-2 全部 PASS（驗收後依建議修了流程圖和說明文字，資料檔不變；修改由階段 4 驗收一併核對）

## 階段 4：彙整

- [x] `dm3_materials_result.md` 完成，每項標出對應論文章節
- [x] `scripts/vec/README.md` 加上這一輪的指令
- [x] 檔案同步到 repo（不 commit）
- [x] 新 agent 驗收報告 `reports/materials_stage4_verify.md`，4-1～4-3 全部 PASS（第 4 次驗收；前三次 FAIL 保留為 `materials_stage4_verify_round{1,2,3}_FAIL.md`）
- [x] 結果已交給你看過（2026-12-05）
