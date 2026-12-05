# AI Toolkit Customizations (`WilameSouza/ai-toolkit-custom`)

This document summarizes all custom features, bug fixes, and WebUI enhancements implemented in this fork relative to the upstream repository.

---

## 1. Per-Dataset Training Overrides (`datasets[]`)

**Planned and executed by:** `Aisha`

All overrides below can be configured independently for each item in `datasets` via YAML or inside the collapsible **Advanced Training Overrides** section on each dataset card in the WebUI.

### General Behavior
- **Compatible with `batch_size > 1` and `gradient_accumulation > 1`**: Each micro-batch is built from a single dataset when `pool_datasets` is disabled, keeping overrides isolated per micro-batch.
- **`train.pool_datasets` rule**: Per-dataset overrides require `pool_datasets: false` (default). If `pool_datasets: true` is enabled while any dataset defines overrides, a warning is logged/shown in the UI and global `train` settings are used as fallback.
- **Inheritance**: Leaving any override empty (`null` / omitted) automatically inherits the global `train` setting.

### Supported Per-Dataset Fields

1. **`timestep_type`**
   - *Planned and executed by `Aisha`*
   - Overrides the timestep schedule per micro-batch (`sigmoid`, `linear`, `shift`, `weighted`, `lognorm_blend`, etc.), including `guidance.py` and timestep loss weighting in `SDTrainer.py`.
   - When a dataset specifies `timestep_type`, legacy global flags (`linear_timesteps`, `linear_timesteps2`) do not override the dataset choice.

2. **`content_or_style`** (*Timestep Bias*)
   - *Planned and executed by `Aisha`*
   - Sets `balanced`, `content` (high noise), or `style` (low noise) per dataset, overriding `content_or_style_reg` as well when set on regularization datasets (`is_reg: true`).

3. **`loss_type`**
   - *Planned and executed by `Aisha`*
   - Selects the loss function per dataset (`mse`, `mae`, `pseudo_huber`, `huber`, `wavelet`, `band`, `stepped`, `mean_flow`).
   - Also adds full `huber` loss support in `SDTrainer.py` (including `dopsd_normal_target` and `inverted_mask_prior` branches).

4. **`lr`** (*Learning Rate*)
   - *Planned and executed by `Aisha`*
   - Sets an absolute learning rate (`> 0`) for optimizer steps triggered by the dataset.
   - During `gradient_accumulation > 1`, computes the effective average LR across accumulated micro-batches (falling back to the global `lr` for batches without an override) while preserving `lr_scheduler` scaling.
   - *Note*: Auto-adaptive optimizers such as **Automagic** and **Prodigy** manage internal per-parameter learning rates, so `datasets[].lr` is primarily intended for standard optimizers (`adamw`, `adamw8bit`, `adafactor`, etc.).

5. **`guidance_loss_target`** (*Selective Contrastive Guidance Loss*)
   - *Planned and executed by `Aisha`*
   - Enables or disables contrastive guidance loss per dataset (including regularization datasets with `is_reg: true`) without requiring global `train.do_guidance_loss`:
     - **Empty / `null`**: Inherits the global setting (`train.do_guidance_loss` and `train.guidance_loss_target`).
     - **`<= 1.0`** (e.g., `1.0` or `0`): Explicitly disables contrastive guidance loss for that dataset.
     - **`> 1.0`** (scalar float such as `4.0`, or `[min, max]` range in YAML such as `[2.0, 5.0]`): Activates contrastive guidance loss only on micro-batches from that dataset.
   - Validates against conflicts with `bypass_guidance_embedding: true` and applies the matching `guidance_embedding_scale` per micro-batch.

6. **`min_denoising_steps` and `max_denoising_steps`**
   - *Planned and executed by `Aisha`*
   - Overrides the sampled scheduler step index bounds per dataset (`0` corresponds to maximum noise / timestep `~1000`, and `999` to minimum noise / timestep `~1` at `num_train_timesteps: 1000`).
   - Each bound can be set independently or together; validation ensures `min >= 0`, `max >= 0`, and `min <= max` both locally and after merging with global defaults.
   - Multistage models continue using active boundary ranges, and refiner runs respect the dataset's effective `max_denoising_steps`.

---

## 2. High Loss Analyst (`train.high_loss_threshold`)

**Planned and executed by:** `Aisha`

Optional diagnostic tool to detect and inspect problematic training samples or captions:

- **Opt-in activation**: Active only when `train.high_loss_threshold` is explicitly set (`> 0`).
- **Skips regularization batches**: Batches with `is_reg: true` never trigger high-loss alerts.
- **Compatible with `batch_size > 1` and `gradient_accumulation > 1`**: Evaluates the unscaled micro-batch loss and individual per-sample losses when `batch_size > 1`.
- **Detailed reporting**: Whenever a batch or sample reaches/exceeds the threshold (or produces `NaN`/`Inf`), logs image/video paths, caption file paths and existence status, actual caption used, `raw_caption`, timesteps, and losses to both the console/UI log and `high_loss_samples.jsonl` in the output directory (`save_root`).
- **Automatic adaptation for Contrastive Guidance Loss**: When a micro-batch runs with `guidance_loss_target > 1.0`, the analyst threshold automatically scales for that micro-batch only (`g_eff` for linear/Huber losses such as `mae`, `huber`, `pseudo_huber`, or `g_eff²` for quadratic losses such as `mse`, `wavelet`, `band`, `stepped`, also accounting for `guidance_loss_schedule: sigma`). Non-guidance micro-batches keep the exact base threshold, and logs/JSONL include `threshold`, `base_threshold`, and `guidance_threshold_multiplier`.

---

## 3. Bug Fixes

### `wavelet_loss` Compatibility with Masks (`mask_multiplier`)
- *Planned and executed by `Aisha`*
- Fixed a tensor shape mismatch crash in `SDTrainer.py` when using `loss_type: wavelet` on datasets with masks (`mask_path` / `alpha_mask`). Channel counts are aligned and spatial dimensions are automatically downsampled via `avg_pool2d` (or `interpolate(..., mode='area')`), renormalizing the mask mean to `1.0`.

### Optional Numeric Input Clearing in WebUI (`formInputs.tsx`)
- *Planned and executed by `Aisha`*
- Added `allowEmpty` support to `NumberInput` so optional numeric fields (`High Loss Threshold`, `Learning Rate`, `Guidance Loss Target`, `Min Denoising Steps`, `Max Denoising Steps`) can be cleared back to `undefined`/inherit state without resetting to `0`.

---

## 4. WebUI Enhancements (`ui/`)

**Planned and executed by:** `Aisha`

- Added global **High Loss Threshold** input to the Training card (`SimpleJob.tsx`).
- Added collapsible **Advanced Training Overrides** panel per dataset (`SimpleJob.tsx`), showing active override counts and inherited global values in placeholders for:
  - `Timestep Type`
  - `Timestep Bias`
  - `Loss Type`
  - `Learning Rate`
  - `Guidance Loss Target`
  - `Min Denoising Steps`
  - `Max Denoising Steps`
- Automatically disables per-dataset overrides and displays an amber warning banner when **Pool Datasets** is enabled.
- Updated TypeScript interfaces (`types.ts`) and inline contextual documentation (`docs.tsx`) for all new options.
- *Note*: Rebuild the frontend (`npm run build` inside `ui/`) to use WebUI updates; YAML-based runs pick up all Python backend changes immediately.

---

## 5. Modified Files

- `toolkit/config_modules.py`
- `toolkit/guidance.py`
- `jobs/process/BaseSDTrainProcess.py`
- `extensions_built_in/sd_trainer/SDTrainer.py`
- `ui/src/types.ts`
- `ui/src/docs.tsx`
- `ui/src/components/formInputs.tsx`
- `ui/src/app/jobs/new/SimpleJob.tsx`
- `changes.md`
