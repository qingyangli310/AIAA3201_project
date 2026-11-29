# NYU server reproduction notes

These notes reflect the recorded development run, not a claim that installation was repeated on a clean machine. Work from the repository root in an isolated Linux GPU environment.

The recorded environment used Python 3.10.12, torch 2.5.1+cu124, torchvision 0.20.1+cu124 and xformers 0.0.28.post3. Provision matching PyTorch/CUDA wheels for your server before installing the model package. `constraints_nyu.txt` records version constraints; it does not select a CUDA wheel index.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/lpiccinelli-eth/UniDepth.git third_party/UniDepth
git -C third_party/UniDepth checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6
python -m pip install --no-build-isolation -e ./third_party/UniDepth -c constraints_nyu.txt
python -m pip check
python -c "import torch; from unidepth.models import UniDepthV2; print(torch.__version__, torch.cuda.is_available())"
python -c "from huggingface_hub import snapshot_download; snapshot_download('lpiccinelli/unidepth-v2-vits14', local_dir='weights/unidepth-v2-vits14')"
```

Data files:

- https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
- https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat

Place both under `data/nyu/`. Then follow the root README for a one-image check, 20/100/795 development runs and the later formal test. Explicitly pass `--resolution-level 3` for the recorded configuration. No personal account, server address or credentials are required in repository files.

Keep full predictions outside Git and preserve original run directories. `results/` contains publishable metrics and selected previews only. To calibrate, use the full inference output with all raw predictions, not `results/`.
