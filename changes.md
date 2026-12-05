# Customizações do AI Toolkit (`WilameSouza/ai-toolkit-custom`)

Este documento resume todas as funcionalidades, correções de bugs e ajustes de interface implementados neste fork em relação ao repositório base.

---

## 1. Overrides de Treino por Dataset (`datasets[]`)

Todos os overrides abaixo podem ser configurados individualmente em cada item de `datasets` no YAML ou pela seção expansível **Advanced Training Overrides** em cada card de dataset na WebUI.

### Regras gerais
- **Compatibilidade com `batch_size > 1` e `gradient_accumulation > 1`**: totalmente compatível, pois cada micro-batch é montado a partir de um único dataset quando `pool_datasets` está desativado.
- **Regra do `train.pool_datasets`**: os overrides por dataset exigem `pool_datasets: false` (padrão). Caso `pool_datasets: true` esteja ativo e algum dataset possua overrides definidos, um aviso é exibido no log/WebUI e as configurações globais de `train` são usadas no lugar.
- **Herança**: qualquer campo deixado vazio (`null` / omitido) herda automaticamente o valor global de `train`.

### Campos suportados por dataset

1. **`timestep_type`**
   - Sobrescreve o agendador de timesteps por micro-batch (`sigmoid`, `linear`, `shift`, `weighted`, `lognorm_blend`, etc.), incluindo fluxo de `guidance.py` e pesagem de timesteps em `SDTrainer.py`.
   - Quando um dataset define `timestep_type`, flags globais legadas como `linear_timesteps` e `linear_timesteps2` não sobrescrevem a escolha do dataset.

2. **`content_or_style`** (*Timestep Bias*)
   - Permite definir `balanced`, `content` (ruído alto) ou `style` (ruído baixo) por dataset, sobrescrevendo inclusive `content_or_style_reg` quando configurado em datasets de regularização (`is_reg: true`).

3. **`loss_type`**
   - Permite escolher a função de perda por dataset (`mse`, `mae`, `pseudo_huber`, `huber`, `wavelet`, `band`, `stepped`, `mean_flow`).
   - Também foi adicionado suporte completo a `huber` no trainer (`SDTrainer.py` e fluxo `dopsd_normal_target` / `inverted_mask_prior`).

4. **`lr`** (*Learning Rate*)
   - Define uma taxa de aprendizado absoluta (`> 0`) para o dataset.
   - Em passos com `gradient_accumulation > 1`, calcula a média efetiva dos micro-batches acumulados (usando o `lr` global nos batches sem override) e preserva o comportamento do `lr_scheduler`.
   - *Observação*: otimizadores auto-adaptativos como **Automagic** e **Prodigy** gerenciam sua própria taxa de aprendizado interna por parâmetro, portanto `datasets[].lr` tem efeito previsível em otimizadores tradicionais (`adamw`, `adamw8bit`, `adafactor`, etc.).

5. **`guidance_loss_target`** (*Contrastive Guidance Loss seletivo*)
   - Permite ativar ou desativar o *contrastive guidance loss* individualmente por dataset (inclusive em datasets de regularização com `is_reg: true`), sem precisar ativar `train.do_guidance_loss` globalmente:
     - **Vazio / `null`**: herda a configuração global (`train.do_guidance_loss` e `train.guidance_loss_target`).
     - **`<= 1.0`** (ex.: `1.0` ou `0`): desativa o contrastive guidance loss especificamente para aquele dataset.
     - **`> 1.0`** (escalar, ex.: `4.0`, ou faixa `[min, max]` no YAML, ex.: `[2.0, 5.0]`): ativa o contrastive guidance loss apenas nos micro-batches daquele dataset.
   - Validação automática impede uso simultâneo com `bypass_guidance_embedding: true` e aplica `guidance_embedding_scale` corretamente por micro-batch.

6. **`min_denoising_steps` e `max_denoising_steps`**
   - Sobrescrevem os limites de índices do scheduler amostrados para aquele dataset (`0` corresponde ao ruído máximo / timestep `~1000`, e `999` ao ruído mínimo / timestep `~1` com `num_train_timesteps: 1000`).
   - Cada campo pode ser definido separadamente ou em conjunto; validações garantem `min >= 0`, `max >= 0` e `min <= max` (tanto no dataset quanto após combinar com os padrões globais).
   - Em modelos *multistage*, os limites do estágio continuam prevalecendo conforme o boundary ativo; em modelos com *refiner*, o `max_denoising_steps` efetivo do batch também é respeitado.

---

## 2. Analista de Loss Alto (`train.high_loss_threshold`)

Recurso opcional para investigar amostras ou captions problemáticas durante o treino:

- **Ativação sob demanda**: só fica ativo quando `train.high_loss_threshold` é informado com valor `> 0`.
- **Ignora regularização**: batches com `is_reg: true` não disparam alertas.
- **Compatível com `batch_size > 1` e `gradient_accumulation > 1`**: avalia o loss real não escalado de cada micro-batch e também o loss individual de cada amostra quando `batch_size > 1`.
- **Relatório completo**: quando o threshold é atingido (ou em caso de `NaN`/`Inf`), registra no console/UI e salva em `high_loss_samples.jsonl` dentro da pasta de saída (`save_root`) com timestamp, step, `batch_loss`, losses individuais, timesteps, caminhos dos arquivos de imagem/vídeo, caminho/existência da caption, caption usada e `raw_caption`.
- **Adaptação automática para Contrastive Guidance Loss**: quando o micro-batch atual está com `guidance_loss_target > 1.0`, o limite de alerta do analista é ajustado automaticamente apenas para aquele micro-batch (`g_eff` para perdas lineares/Huber como `mae`, `huber`, `pseudo_huber`, ou `g_eff²` para perdas quadráticas como `mse`, `wavelet`, `band`, `stepped`, respeitando também `guidance_loss_schedule: sigma`). Nos demais micro-batches sem guidance, o limite base permanece inalterado. O log e o JSONL registram `threshold`, `base_threshold` e `guidance_threshold_multiplier`.

---

## 3. Correções de Bugs

- **Compatibilidade de `wavelet_loss` com máscaras (`mask_path` / `alpha_mask`)**:
  - Corrigido o erro de incompatibilidade de tamanho entre o tensor de perda do `wavelet_loss` e o `mask_multiplier` em `SDTrainer.py`. Quando as dimensões espaciais ou de canais diferem (ex.: decomposição wavelet reduzindo resolução pela metade), o `mask_multiplier` agora é alinhado em canais e redimensionado automaticamente via `avg_pool2d` (ou `interpolate(..., mode='area')`), renormalizando a média para `1.0`.
- **Limpeza de inputs numéricos opcionais na WebUI (`formInputs.tsx`)**:
  - Adicionado suporte a `allowEmpty` no `NumberInput` para permitir apagar campos numéricos opcionais (como `High Loss Threshold`, `Learning Rate`, `Guidance Loss Target`, `Min Denoising Steps` e `Max Denoising Steps`) retornando ao estado de herança/desativado sem travar em `0`.

---

## 4. Melhorias na Interface Web (`ui/`)

- **Campo global `High Loss Threshold`** na aba de configurações de treino (`SimpleJob.tsx`).
- **Painel expansível `Advanced Training Overrides`** por dataset (`SimpleJob.tsx`), exibindo contador de overrides ativos e placeholders com o valor global herdado para:
  - `Timestep Type`
  - `Timestep Bias`
  - `Loss Type`
  - `Learning Rate`
  - `Guidance Loss Target`
  - `Min Denoising Steps`
  - `Max Denoising Steps`
- Bloqueio automático desses controles e exibição de alerta visual quando `Pool Datasets` está habilitado.
- Documentação contextual (`docs.tsx`) e tipagens TypeScript (`types.ts`) atualizadas para todos os campos.
- *Nota*: para utilizar as alterações na interface web, é necessário recompilar o frontend (`npm run build` dentro de `ui/`); execuções diretas via YAML utilizam as mudanças imediatamente no backend Python.

---

## 5. Arquivos Modificados

- `toolkit/config_modules.py`
- `toolkit/guidance.py`
- `jobs/process/BaseSDTrainProcess.py`
- `extensions_built_in/sd_trainer/SDTrainer.py`
- `ui/src/types.ts`
- `ui/src/docs.tsx`
- `ui/src/components/formInputs.tsx`
- `ui/src/app/jobs/new/SimpleJob.tsx`
- `changes.md`
