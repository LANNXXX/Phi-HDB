# Phi-HDB

Phi-HDB predicts bacterial promoter expression from DNA sequence. It combines a sequence encoder and a graph encoder that incorporates local DNA physical features.

## Requirements

The reference environment uses Python 3.11 on Linux with CUDA 12.1. Install the PyTorch and DGL builds listed in `requirements.txt` before running `pip install -r requirements.txt`. Install [NUPACK 4.0.2.0](https://docs.nupack.org/start/) separately. The default presets also require R with DNAshapeR installed.

## Training

Provide a CSV with `promoter` (DNA sequence) and `expression` (numeric expression) columns. From the repository root, run one of the following commands.

```bash
# MBRS-core
python main.py --preset MBRS-core --data_path /path/to/MBRS-core.csv

# trc-variant
python main.py --preset trc-variant --data_path /path/to/trc-variant.csv
```

Both presets use five-fold cross-validation. Checkpoints and evaluation outputs are written to `result/`, and preprocessing artifacts are stored in `cache/`. Run `python main.py --help` for options such as device selection.

## License

Released under the [MIT License](LICENSE).
