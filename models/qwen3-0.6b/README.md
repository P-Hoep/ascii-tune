# Local Qwen3-0.6B Checkpoint Directory

Download your fine-tuned Qwen3-0.6B checkpoint folder from Google Drive (the `final/` folder, containing `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, etc.) and place those files directly inside this directory:

```text
models/qwen3-0.6b/
├── config.json
├── generation_config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── ...
```

Then run from the repository root:

```bash
python3 scripts/run_mac_0_6b.py
```
