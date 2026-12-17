# KeepFit

Windows 本地饮食记录应用，使用 Electron、React 和 TypeScript。Python 源码包含食物识别、模型训练和份量估算实验。

## 运行桌面应用

需要 Node.js 24 和 Python 3。将下列三个 [USDA FoodData Central](https://fdc.nal.usda.gov/download-datasets/) 的 JSON 压缩包放入 `data/raw/nutrition/`，按表中名称保存，无需解压。

| 下载地址 | 本地文件名 |
| --- | --- |
| [Foundation Foods · 2026-10](https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_foundation_food_json_2026-10-29.zip) | `usda-foundation-2026-10.zip` |
| [SR Legacy · 2018-04](https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_json_2018-04.zip) | `usda-sr-legacy-2018.zip` |
| [FNDDS · 2021–2023](https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_json_2024-10-31.zip) | `usda-fndds-2021-2023.zip` |

在项目根目录执行以下命令。第二步根据 `scripts/common_foods.tsv` 的条目编号和中文检索配置，在本地生成 `src/data/common-foods.json`。

```powershell
npm ci
npm run build:catalog
npm start
```

## 可选的训练与实验数据

手动记录饮食无需下载以下数据。按使用的脚本选择数据集，部分来源需登录或申请访问。仓库不包含数据集、训练权重或实验产物。

| 数据集 | 下载地址 | 默认位置 |
| --- | --- | --- |
| CAFSD | [ZIP](https://issai.nu.edu.kz/wp-content/themes/issai-new/data/models/CAFSD/CAFSD.zip) · [Hugging Face](https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset/tree/main) | `data/raw/cafsd/CAFSD.zip` |
| MetaFood3D | [Purdue 申请与下载](https://lorenz.ecn.purdue.edu/~food3d/) | `data/raw/archive.zip` |
| MFP3D | [预处理 H5](https://drive.google.com/drive/folders/1GKkS69KkgK3n4s-zma4dVKvbTFDyld2-) · [作者仓库](https://github.com/jingema99/MFP3D) | `data/raw/metafood3d-mfp3d/` |
| Nutrition5k | [Google Research](https://github.com/google-research-datasets/Nutrition5k#download-data) | `data/raw/nutrition5k-pilot/` |
| ECUSTFD | [作者仓库](https://github.com/Liang-yc/ECUSTFD-resized-) | `data/raw/ecustfd-resized-author-v1/` |
| NutritionVerse-3D | [Kaggle](https://www.kaggle.com/datasets/amytai/nutritionverse-3d) | `data/raw/nutritionverse-3d-pilot/` |
| NutritionVerse-Real | [Kaggle](https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real) | `data/raw/nutritionverse-real-v2/` |
| ASA24 | [训练份量表](https://raw.githubusercontent.com/yongshenglian/foodmass-transfer/main/sets/asa24_train.csv) | `data/raw/asa24-portions-v1/asa24_train.csv` |
| FoodKit | [Figshare](https://figshare.com/articles/dataset/VolE_A_Point-cloud_Framework_for_Food_3D_Reconstruction_and_Volume_Estimation/31158847) | `data/raw/foodkit-figshare-v1/` |
| VLM Food Benchmark | [作者仓库](https://github.com/Metabolic-Intelligence-Lab/vlm-food-benchmark/tree/d715df0c0debe65da805618431e67f6d0fa01c71) | `data/raw/vlm-food-benchmark-v1/` |
| Food Portion Benchmark | [Hugging Face](https://huggingface.co/datasets/issai/Food_Portion_Benchmark/tree/53fcacf4b9dbe24c1c6ffa5a2cdb9d8c502e482f) | 由 `ml.portionnet.metafood3d_v2_phase4_support_fpb_acquire` 获取 |
| AAU Volume Estimation | [AAU 下载页](https://www.aau.at/en/smart-systems-technologies/control-of-networked-systems/datasets/volumeestimation/) | 仅用于可选的体积估算对照 |
