# Every Sign Counts

We release our evaluation code and checkpoints for the paper *Every Sign Counts: Human-in-the-Loop Mining for Sign Spotting in News Videos*. It scores isolated recognition, continuous recognition and sign spotting on the ISL-Spot and ISL-Live benchmarks.

[Project Page](https://vrroom.github.io/everysigncounts/) | [Paper](https://arxiv.org/abs/2612.41394) | [Dataset](https://huggingface.co/datasets/sc0072/every-sign-counts)

## Install

Needs Python 3.10 and one CUDA GPU. The paper's numbers were produced with torch 2.5.0 built for CUDA 12.4.

```bash
git clone https://github.com/Vrroom/every-sign-counts.git
cd every-sign-counts
pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data and models

```bash
bash scripts/download.sh --root /data/every-sign-counts-root
export ISL_ROOT=/data/every-sign-counts-root
```

This needs around 53 GB of disk space and downloads the datasets and the models. Each folder under `runs/` holds a model with its config (`config.yaml`) and weights (`checkpoints/last.safetensors`). 

| Run folder                               | Model                 | Used for            |
|------------------------------------------|-----------------------|---------------------|
| `t03_corpus_swin_full_finetune_raw`      | Video Swin classifier | ISLR and CSLR       |
| `t03_corpus_signmatch_full_finetune_raw` | SignMatch classifier  | ISLR and CSLR       |
| `t01_swin_p100_phase6`                   | Video Swin pair model | spotting            |
| `t01_signmatch_p100_phase6`              | SignMatch pair model  | spotting            |


The following prints statistics regarding the dataset. 

```bash
python -m data.release_dataset
```

## Run

All of it, one command after the other on one GPU:

```bash
bash scripts/reproduce.sh --outdir results
```

## Licences

- This repository's own code is under Apache 2.0, see [LICENSE](LICENSE).
- Code from other projects inside this repository keeps its terms, listed in [NOTICE](NOTICE): SignMatch (non-commercial), Hiera (Apache 2.0), cslr2 (MIT) and Video Swin from Transpeller (bound to the BOBSL terms).
- `sign-detect` is under Apache 2.0.
- The dataset: its annotations are under CC BY 4.0, and the rights to the videos stay with their owners. 

## Citation

```bibtex
@misc{chaturvedi2026signcountshumanintheloopmining,
      title={Every Sign Counts: Human-in-the-Loop Mining for Sign Spotting in News Videos}, 
      author={Sumit Chaturvedi and Suvrat Chaturvedi and Julie Dorsey},
      year={2026},
      eprint={2612.41394},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.41394}, 
}
```
