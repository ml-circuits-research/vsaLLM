# vsallm-fit

Fit standalone `vsaLLM` (`training/fit_vsallm.py`) on packed binary shards (`--shards-dir`) with on-GPU HRR bundling (`SOP_GPU_MEM_FRACTION=0.38`), sealed-holdout per-epoch validation, intermediate step checkpoints, best-epoch export, and final-3-epoch uniform weight soup. Set `max_steps` to `30` for a 30-step GPU trial (`0` or e.g. `32000` for a full fit).

## parameters
```json
{"shards":{"type":"path","doc":"folder holding packed binary shards, menu.json and vocab.json"},"out":{"type":"path","doc":"final epoch archive path"},"best":{"type":"path","doc":"best holdout epoch archive path in runs/"},"soup":{"type":"path","doc":"final-3-epoch uniform soup archive path in runs/"},"dump_preds":{"type":"path","doc":"validation predictions JSON path in runs/ for Python-vs-JS parity gate"},"epochs":{"type":"int","doc":"number of training epochs"},"batch":{"type":"int","doc":"mini-batch size"},"lr":{"type":"name","doc":"peak learning rate"},"layers":{"type":"int","doc":"causal transformer layers"},"width":{"type":"int","doc":"hidden width"},"ff":{"type":"int","doc":"feed-forward width"},"seed":{"type":"int","doc":"random seed"},"max_steps":{"type":"int","doc":"0 for full epoch fit, 30 for GPU trial, 32000 for matched step budget"},"arg_conditioning":{"type":"name","doc":"none (Variant 1) or successive (Variant 2)"},"contrastive_margin":{"type":"name","doc":"0.0 for Variant 1 or 0.15 for Variant 2"},"save_every":{"type":"int","doc":"save intermediate .zip checkpoint every N steps (0 to disable)"},"save_dir":{"type":"path","doc":"folder in runs/ for intermediate step checkpoints"}}
```

## command
```
~/nlp-venv/bin/python -Bu training/fit_vsallm.py --shards-dir ${shards} --out ${out} --best-out ${best} --soup-out ${soup} --dump-val-preds ${dump_preds} --epochs ${epochs} --batch-size ${batch} --lr ${lr} --layers ${layers} --width ${width} --ff-width ${ff} --seed ${seed} --max-steps ${max_steps} --arg-conditioning ${arg_conditioning} --contrastive-margin ${contrastive_margin} --save-every-steps ${save_every} --save-dir ${save_dir}
```

## inputs
```json
{"code":"training/fit_vsallm.py"}
```

## resources
```json
{"mode":"shared","memGiB":32,"cwd":"/home/salboaie/work/sopworlds/vsaLLM","env":{"SOP_GPU_MEM_FRACTION":"0.38","OMP_NUM_THREADS":"2"},"stallTimeoutMs":3600000,"progress":"\"step\": (\\d+)"}
```
