# Functions added

- **Per-dataset Training Overrides (`timestep_type`, `content_or_style`, `loss_type`, `lr`)**: Allows overriding the timestep schedule, timestep bias, loss function, and absolute learning rate independently for each dataset in YAML and WebUI (`get_batch_dataset_config`, `get_effective_timestep_type`, `get_effective_content_or_style`, `get_effective_loss_type`, `get_effective_lr`) (planned by Wilame, executed by Aisha 💜)
- **High Loss Analyst (`train.high_loss_threshold`, `_analyze_high_loss_batch`)**: Inspects unscaled micro-batch and per-sample losses against a user-defined minimum threshold (skipping regularization batches) and logs offending image paths, caption paths, captions, timesteps, and losses to console/UI and `high_loss_samples.jsonl` (planned by Wilame, executed by Aisha 💜)
- **Per-dataset Contrastive Guidance Loss (`datasets[].guidance_loss_target`, `get_effective_guidance_loss_config`)**: Enables selective contrastive guidance loss per dataset (including `is_reg: true` datasets) without forcing global `do_guidance_loss`, plus automatic per-micro-batch `high_loss_threshold` adaptation (planned by Wilame & Aisha 💜, executed by Aisha 💜)
- **Per-dataset Denoising Step Bounds (`datasets[].min_denoising_steps`, `datasets[].max_denoising_steps`, `get_effective_denoising_steps`)**: Allows overriding the sampled scheduler step index range independently per dataset in YAML and WebUI (planned by Wilame, executed by Aisha 💜)
- **WebUI Advanced Training Overrides & Pool Datasets Safeguards (`SimpleJob.tsx`, `types.ts`, `docs.tsx`)**: Adds the collapsible **Advanced Training Overrides** panel per dataset card with active override counter, inherited global value placeholders, contextual docs, and automatic disable + warning banner when `pool_datasets` is enabled (planned and executed by Aisha 💜)
- **Huber Loss Backend Support (`SDTrainer.py`)**: Implements `torch.nn.functional.huber_loss` when `loss_type` resolves to `huber` across main loss, D-OPSD bleed loss, and inverted masked prior loss (planned and executed by Aisha 💜)
- **Optional Empty Numeric Inputs (`allowEmpty` in `NumberInput`, `formInputs.tsx`)**: Allows clearing optional numeric WebUI inputs back to `undefined`/inherit state instead of snapping to `0` (planned and executed by Aisha 💜)
- **Global & Per-dataset Shuffle Control (`train.shuffle_datasets`, `datasets[].shuffle`, `DatasetAwareSampler`)**: Allows disabling dataset shuffling globally or per dataset in YAML and WebUI, sorting folder files in natural filename order, preserving bucket order, and iterating batches sequentially across epochs (planned by Wilame & Aisha 💜, executed by Aisha 💜)

# Functions changed

- **`DatasetConfig` & `validate_configs` (`toolkit/config_modules.py`)**: Extended dataset config parsing with `timestep_type`, `content_or_style`, `loss_type`, `lr`, `guidance_loss_target`, `min_denoising_steps`, `max_denoising_steps`, and `has_training_overrides()`; added `train.high_loss_threshold` validation, `bypass_guidance_embedding` conflict detection against dataset-level guidance loss, effective `min <= max` denoising step validation, and `pool_datasets` override fallback warning (planned by Wilame & Aisha 💜, executed by Aisha 💜)
- **`BaseSDTrainProcess.process_general_training_batch` (`jobs/process/BaseSDTrainProcess.py`)**: Updated scheduler timestep generation, legacy `linear_timesteps`/`linear_timesteps2` guards, `content_or_style` bias selection, per-dataset `min_denoising_steps`/`max_denoising_steps` bounds (including refiner batches and narrow-range DDPM index guard), and `pool_datasets` warning (planned by Wilame & Aisha 💜, executed by Aisha 💜)
- **`SDTrainer` (`extensions_built_in/sd_trainer/SDTrainer.py`)**:
  - Updated `calculate_loss`, `get_prior_prediction`, `predict_noise`, and `train_single_accumulation` to resolve `guidance_loss_target` per micro-batch (`guidance_embedding_scale`, `[min, max]` range sampling, `is_reg` support, and dynamic `high_loss_threshold` multiplier `g_eff` / `g_eff²` with `sigma` schedule support) (planned by Wilame & Aisha 💜, executed by Aisha 💜)
  - Fixed `wavelet_loss` + dataset mask (`mask_multiplier`) shape mismatch in `calculate_loss` by aligning channels and resizing spatial dimensions via `avg_pool2d` / `interpolate(..., mode='area')` while normalizing the mask mean back to `1.0` (reported by Wilame, planned and executed by Aisha 💜)
  - Updated `hook_train_loop` and `train_single_accumulation` to average per-dataset `lr` across gradient accumulation micro-batches, capture per-sample losses, and trigger `_analyze_high_loss_batch` on unscaled micro-batch losses (planned by Wilame & Aisha 💜, executed by Aisha 💜)
- **`get_targeted_guidance_loss` (`toolkit/guidance.py`)**: Updated flow-matching scheduler setup to respect per-dataset `timestep_type` overrides when `pool_datasets` is disabled (planned and executed by Aisha 💜)
- **DataLoader & Bucketing (`toolkit/data_loader.py`, `toolkit/dataloader_mixins.py`, `toolkit/config_modules.py`, `jobs/process/BaseSDTrainProcess.py`)**: Added `train.shuffle_datasets` (with `train.shuffle` YAML alias) and `datasets[].shuffle`, natural path sorting (`_natural_sort_key`), conditional `shuffle_buckets()` skip, `DatasetAwareSampler` for mixed per-dataset shuffle setups, and `pool_datasets` fallback warnings (planned by Wilame & Aisha 💜, executed by Aisha 💜)

# Detailed use and explaining

## Per-dataset Training Overrides (`timestep_type`, `content_or_style`, `loss_type`, `lr`)
- **How to use (YAML / WebUI)**: Set `timestep_type`, `content_or_style` (`balanced`, `content`, or `style`), `loss_type` (`mse`, `mae`, `pseudo_huber`, `huber`, `wavelet`, `band`, `stepped`, `mean_flow`), or `lr` (`> 0`) directly under any entry in `datasets:` or inside **Advanced Training Overrides** on each dataset card. Leave fields blank (`null`) to inherit global `train` defaults.
- **How it works**: With `train.pool_datasets: false` (default), each micro-batch belongs to a single dataset, so `BaseSDTrainProcess` and `SDTrainer` resolve the effective configuration from `batch.file_items[0].dataset_config`. This makes all overrides compatible with `batch_size > 1` and `gradient_accumulation > 1`.
- **Per-dataset `lr` with Gradient Accumulation**: During `gradient_accumulation > 1`, `hook_train_loop` averages the effective learning rate across all accumulated micro-batches (using global `train.lr` for datasets without an `lr` override) and preserves `lr_scheduler` scaling.
- **Adaptive optimizer note**: Auto-adaptive optimizers like **Automagic** and **Prodigy** manage internal per-parameter step sizes, so `datasets[].lr` works predictably on standard optimizers (`adamw`, `adamw8bit`, `adafactor`, etc.).
- **`pool_datasets` rule**: When `train.pool_datasets: true` is active, batches mix files across folders, so per-dataset training overrides are disabled with a warning and fall back to global `train` settings.

## High Loss Analyst (`train.high_loss_threshold`)
- **How to use**: Set `high_loss_threshold` (e.g., `0.35`) under `train:` in YAML or in the **High Loss Threshold** field in the WebUI Training card. Leave blank (`null`) to disable.
- **How it works**: Evaluates the unscaled micro-batch loss (before `accum_scale` division) as well as individual per-sample losses when `batch_size > 1`. Regularization batches (`is_reg: true`) are automatically skipped.
- **Output**: Whenever the batch loss, any sample loss, or a `NaN`/`Inf` value triggers the threshold, a detailed report (step, batch/sample losses, timesteps, image paths, caption file paths/existence, actual caption used, and `raw_caption`) is printed to the console/UI log and appended to `high_loss_samples.jsonl` inside the job's output directory.

## Per-dataset Contrastive Guidance Loss (`guidance_loss_target`)
- **How to use**: Set `guidance_loss_target` on any dataset (including `is_reg: true` datasets) without needing global `train.do_guidance_loss`:
  - **Empty / `null`**: Inherits global `train.do_guidance_loss` and `train.guidance_loss_target`.
  - **`<= 1.0`** (e.g., `1.0` or `0`): Explicitly disables contrastive guidance loss for that dataset, even if global guidance loss is enabled.
  - **`> 1.0`** (scalar float like `4.0`, or `[min, max]` range like `[2.0, 5.0]` in YAML): Enables contrastive guidance loss exclusively on micro-batches from that dataset.
- **How it works**: Resolved per micro-batch in `train_single_accumulation`, `calculate_loss`, `get_prior_prediction`, and `predict_noise`, ensuring `unconditional_target` extrapolation and `guidance_embedding_scale` remain isolated per micro-batch. Conflicts with `bypass_guidance_embedding: true` are caught by `validate_configs`.
- **Automatic `high_loss_threshold` adaptation**: On micro-batches where guidance loss is active, `_last_guidance_threshold_multiplier` automatically scales `high_loss_threshold` for that micro-batch only (`g_eff` for linear/Huber losses `mae`, `huber`, `pseudo_huber`, or `g_eff²` for quadratic losses `mse`, `wavelet`, `band`, `stepped`, accounting for `guidance_loss_schedule: sigma`). Non-guidance micro-batches keep the exact base threshold, and logs/JSONL record `threshold`, `base_threshold`, and `guidance_threshold_multiplier`.

## Per-dataset Denoising Step Bounds (`min_denoising_steps`, `max_denoising_steps`)
- **How to use**: Set `min_denoising_steps` and/or `max_denoising_steps` (`>= 0`) per dataset in YAML or WebUI. Leave blank to inherit the global `train` values (`0` and `999` by default).
- **How it works**: Controls the scheduler index slice sampled for that dataset (`0` = highest noise / timestep `~1000`; `999` = lowest noise / timestep `~1` when `num_train_timesteps: 1000`). Note that with `timestep_type: sigmoid`, the scheduler already concentrates ~83% of its 1000 entries between `800` and `200`, so narrowing indices alone acts as a percentile slice of that curve, whereas `timestep_type: linear` distributes indices uniformly from `1000` to `1`. Validation ensures `min <= max` both per dataset and when merged with global defaults.

## `wavelet_loss` + Dataset Mask Fix (`mask_multiplier`)
- **Problem fixed**: Datasets with masks (`mask_path` or `alpha_mask`) previously raised a tensor dimension mismatch error when trained with `loss_type: wavelet` because the wavelet decomposition reduces spatial dimensions.
- **How it works**: Before multiplying `loss * mask_multiplier` in `SDTrainer.calculate_loss`, `mask_multiplier` channel count is aligned to `loss` and its spatial resolution is downsampled via `avg_pool2d` (or `interpolate(..., mode='area')`), renormalizing the mean to `1.0` so loss scaling remains consistent.

## Global & Per-dataset Shuffle Control (`train.shuffle_datasets`, `datasets[].shuffle`)
- **How to use (YAML / WebUI)**: Uncheck **Shuffle Datasets** under **Advanced** (`train.shuffle_datasets: false`, or `train.shuffle: false` in YAML) to disable shuffling globally for both training and regularization datasets, or set **Shuffle Dataset** (`datasets[].shuffle`: `true`, `false`, or `null` to inherit) inside **Advanced Training Overrides** per dataset.
- **How it works**:
  - When shuffling resolves to `false` on a folder-based dataset, scanned files are sorted using natural filename ordering (`img2.png` before `img10.png`), while JSON manifests preserve their declared key order.
  - Inside `setup_buckets()`, `shuffle_buckets()` is skipped so items inside every resolution bucket remain in natural appearance order and `build_batch_indices()` builds batches sequentially.
  - When all datasets are unshuffled, `DataLoader` runs with `shuffle=False` (pure sequential bucket and batch progression across epochs). When a run mixes shuffled and unshuffled datasets, `DatasetAwareSampler` keeps unshuffled datasets strictly sequential while permuting shuffled datasets each epoch.
  - When `train.pool_datasets: true` is active, per-dataset `shuffle` overrides are disabled with a warning and fall back to `train.shuffle_datasets`.

## WebUI & Build Note
- Rebuilding the Next.js frontend (`npm run build` inside `ui/`) is required to see WebUI changes; running trainings directly from YAML configs immediately uses all Python backend changes.
