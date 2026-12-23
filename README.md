# Déjà Vu: Recall-then-Rerank Decoding for Semantic Correspondence

Déjà Vu is a test-time decoder for semantic correspondence. Given a similarity matrix between source and target
patch features, nearest-neighbour matching keeps only the top-1 target patch. Déjà Vu instead

1. **recalls** an adaptive top-*p* pool of candidate target patches for each query, and
2. **re-ranks** them by forward similarity minus a penalty on the *cycle distance*: how far each candidate's reverse
   nearest neighbour lands from the query.

It changes only which patch is selected, so it plugs into any feature extractor or correspondence pipeline at test
time. This repository contains the decoder, one evaluation pipeline for TLR, CleanDIFT and DIY-SC on SPair-71k,
SPair-U, PF-Pascal and AP-10K, and the SOCO evaluation on top of OmniProbe.

## Install

```bash
git clone https://github.com/Voldemort108X/dejavu.git && cd dejavu
pip install -e .            # torch >= 1.13, numpy, pillow, pyyaml, tqdm
```

## Use the decoder

```python
from dejavu import dejavu_decode, nn_decode

# feat_src, feat_tgt: [h*w, d] l2-normalised patch features; query_idx: [M] flat source patch of each query
m_nn = nn_decode(feat_src, feat_tgt, query_idx)                        # greedy top-1
m_dv = dejavu_decode(feat_src, feat_tgt, query_idx, (h, w),            # Déjà Vu
                     src_mask=None, tgt_mask=None,                     # optional [h*w] bool object masks
                     lam=0.5, top_p=0.9, tau=0.1, k_min=1, k_max=30)
```

Both return flat target patch indices. `dejavu.window_soft_argmax` refines a selected patch to sub-patch pixel
coordinates, and `examples/demo.py` runs both decoders on two images with DINOv2 features (the DINOv2 torch.hub
code needs torch >= 2):

```bash
python examples/demo.py --src a.jpg --tgt b.jpg --points 120,200 300,180 --out demo.png
```

## Running the code

Déjà Vu runs on top of each base method's own features, so running it on the paper's benchmarks means setting up those
base methods first: TLR ([GeoAware-SC](https://github.com/Junyi42/GeoAware-SC)), [CleanDIFT](https://github.com/CompVis/cleandift),
[DIY-SC](https://github.com/odunkel/DIY-SC), and [OmniProbe](https://github.com/GenIntel/OmniProbe) for SOCO.

### Environment

We ran all experiments on NVIDIA RTX 4090 with this configuration:

| Used for | Configuration |
|---|---|
| Déjà Vu, the evaluation pipeline, and TLR / CleanDIFT feature extraction | Ubuntu 22.04, Python 3.10, PyTorch 1.13.1 + CUDA 11.7, torchvision 0.14.1, plus GeoAware-SC's requirements (detectron2, ODISE, Mask2Former, SAM) |
| SOCO | OmniProbe's own environment (`uv sync`): Python 3.12, PyTorch 2.5.1 + CUDA 12.1 |

What matters is the PyTorch and CUDA versions; any setup that provides them should work. One candidate is NVIDIA's
public CUDA 11.7 development image, which comes with Ubuntu 22.04 and Python 3.10 (untested: we have not run these
exact commands):

```
docker run --gpus all -it -v "$PWD":/workspace -w /workspace nvidia/cuda:11.7.1-cudnn8-devel-ubuntu22.04
apt-get update && apt-get install -y python3-pip git wget
pip install torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cu117
```

Then install Déjà Vu and, for feature extraction, GeoAware-SC:

```
# Déjà Vu and the evaluation pipeline
cd Code/dejavu && pip install -e .

# Feature extraction for TLR and CleanDIFT: GeoAware-SC's environment
cd Code && git clone https://github.com/Junyi42/GeoAware-SC.git && cd GeoAware-SC
pip install -e .                    # PyTorch 1.13.1; see GeoAware-SC's README for the full setup
pip install git+https://github.com/facebookresearch/segment-anything.git
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

On RTX 40-series GPUs, PyTorch 1.13 does not know the sm_89 architecture: build detectron2 and Mask2Former with
`TORCH_CUDA_ARCH_LIST="8.6+PTX"` and `CUDA_HOME` pointing to a CUDA 11.x toolkit.

### Datasets

| Dataset | How to get it |
|---|---|
| SPair-71k | `bash data/prepare_spair.sh` in GeoAware-SC |
| PF-Pascal | `bash data/prepare_pfpascal.sh` in GeoAware-SC |
| AP-10K | `bash data/prepare_ap10k.sh`, then `prepare_ap10k.ipynb` in GeoAware-SC (builds the correspondence benchmark) |
| SPair-U | the [Jamais Vu annotations](https://groups.inf.ed.ac.uk/hbilen-data/data/JamaisVuData/SPair-U.zip); images and features come from SPair-71k |
| SOCO | OmniProbe's download guide (`data_processing/README.md` in OmniProbe) |

Move each dataset into `Datasets/` as shown in the [directory structure](#default-directory-structure) below.

### Base methods: code and features

Every base method except DIY-SC needs features extracted once per dataset (SPair-71k, PF-Pascal and AP-10K; SPair-U
reuses SPair-71k's). The scripts write them next to the images, with `JPEGImages` replaced by the feature folder:
`<image>_sd[_flip].pt`, `<image>_dino[_flip].pt` and `<image>_mask[_flip].png`. SPair-71k takes about 90 GB per
feature folder.

**TLR**: `features/`, from [GeoAware-SC](https://github.com/Junyi42/GeoAware-SC):
```
cd Code/GeoAware-SC
python preprocess_map.py ../../Datasets/SPair-71k/JPEGImages          # SD + DINOv2 features
python preprocess_mask_sam.py ../../Datasets/SPair-71k/JPEGImages     # object masks (SAM)
# repeat for ../../Datasets/PF-dataset-PASCAL/JPEGImages and ../../Datasets/ap-10k/JPEGImages
```

**CleanDIFT**: `features_cleandift/`, from the
[`geoaware-sc-eval` branch](https://github.com/CompVis/cleandift/tree/geoaware-sc-eval) of CleanDIFT (same
environment as GeoAware-SC):
```
cd Code && git clone -b geoaware-sc-eval https://github.com/CompVis/cleandift.git && cd cleandift
python download_and_convert_model.py                                   # writes cleandift_sd15_unet_ldm.pt
python preprocess_map.py ../../Datasets/SPair-71k/JPEGImages ./cleandift_sd15_unet_ldm.pt
python preprocess_mask_sam.py ../../Datasets/SPair-71k/JPEGImages
# repeat for PF-dataset-PASCAL and ap-10k
```

**DIY-SC**: no extraction. It reads TLR's `features/` and applies DIY-SC's adapter, whose code is included in this
repository. Copy the two released checkpoints from [DIY-SC](https://github.com/odunkel/DIY-SC) (`ckpts/` in that
repository) into `Code/dejavu/ckpts/diysc/`: `0300_dino_spair` (DIY-SC†, DINOv2 only) and `0280_spair` (DIY-SC‡,
SD + DINOv2).

**SOCO backbones**: OmniProbe downloads them itself. Install OmniProbe as its README describes (`uv sync`).

### Default directory structure

```
├── Datasets
│   ├── SPair-71k                      # Place the downloaded dataset here
│   │   ├── JPEGImages
│   │   ├── ImageAnnotation
│   │   ├── PairAnnotation
│   │   ├── ...
│   │   ├── features                   # TLR features and masks (GeoAware-SC)
│   │   └── features_cleandift         # CleanDIFT features and masks
│   ├── SPair-U                        # annotations only
│   │   ├── ImageAnnotation
│   │   └── PairAnnotation
│   ├── PF-dataset-PASCAL
│   │   ├── Annotations
│   │   ├── JPEGImages
│   │   ├── test_pairs_pf_pascal.csv
│   │   ├── features
│   │   └── features_cleandift
│   ├── ap-10k                         # built by GeoAware-SC's prepare_ap10k.ipynb
│   │   ├── JPEGImages
│   │   ├── ImageAnnotation
│   │   ├── PairAnnotation
│   │   ├── features
│   │   └── features_cleandift
│   └── SOCOv1                         # SOCO only
├── Code
│   ├── dejavu                         # this repository
│   │   ├── dejavu                     # decoder (dejavu_decode, nn_decode) and refinement helpers
│   │   ├── dejavu_eval                # evaluation: benchmarks, feature providers, pipeline, run / compare CLIs
│   │   │   └── third_party/diysc      # DIY-SC code (MIT): adapter network and keypoint flip tables
│   │   ├── configs
│   │   │   ├── methods                # one config per base method
│   │   │   ├── soco.yaml              # SOCO settings per backbone
│   │   │   ├── paths.yaml             # dataset roots; the defaults match this tree
│   │   │   └── paper_numbers.yaml     # the paper's numbers, for comparison
│   │   ├── ckpts
│   │   │   └── diysc
│   │   │       ├── 0280_spair         # DIY-SC‡ adapter (best.pth), copied from DIY-SC
│   │   │       └── 0300_dino_spair    # DIY-SC† adapter (best.pth), copied from DIY-SC
│   │   ├── integrations/soco          # SOCO evaluation inside OmniProbe
│   │   ├── scripts                    # reproduction scripts
│   │   ├── examples
│   │   └── tests
│   ├── GeoAware-SC                    # TLR features and masks
│   ├── cleandift                      # branch geoaware-sc-eval: CleanDIFT features and masks
│   └── OmniProbe                      # SOCO evaluation
```

For a different layout, edit `configs/paths.yaml`.

### Run

From `Code/dejavu`:

```bash
python -m dejavu_eval.run --method configs/methods/tlr.yaml --benchmark spair71k --out results/tlr__spair71k
```

Benchmarks: `spair71k`, `spair-u`, `pfpascal`, `ap10k-intra`, `ap10k-cross-species`, `ap10k-cross-family`.
Each run scores the base method (`baseline`) and Déjà Vu (`dejavu`) on the same features in one pass, and writes
`summary.json` (PCK per keypoint and per image) and `errors.npz` (per-keypoint errors). Useful flags:
`--subsample N` (N pairs per category, seed 42), `--categories a,b`, `--set dejavu.lam=1.0`,
`--legacy` (the original code's keypoint handling, which reads patch 0 as "no keypoint").

All main-table cells, followed by a comparison with the paper's numbers (`configs/paper_numbers.yaml`):

```bash
bash scripts/reproduce_keypoint_transfer.sh configs/paths.yaml results
```

### SOCO

`integrations/soco/soco_eval.py` runs [OmniProbe](https://github.com/GenIntel/OmniProbe)'s SOCO protocol unchanged
and replaces only its argmax by Déjà Vu (no masks on SOCO). Run it from the OmniProbe checkout, in OmniProbe's
environment:

```bash
cd Code/OmniProbe
SOCO_ROOT=../../Datasets/SOCOv1 bash ../dejavu/scripts/reproduce_soco.sh results/soco
```

## Adding a base method or a benchmark

- **Base method:** a feature provider maps an image path to `[h*w, d]` features and an optional object mask
  (`dejavu_eval/methods.py`). Methods with GeoAware-style precomputed features only need a config in
  `configs/methods/`; anything else is a `FeatureProvider` subclass registered in `build_method`.
- **Benchmark:** a loader returning image pairs, keypoints on the padded 840 × 840 canvas, the PCK reference size
  and (optionally) a left/right keypoint permutation (`dejavu_eval/benchmarks.py`).
- **Any other pipeline:** call `dejavu_decode` where it takes the argmax of the similarity matrix.

## Acknowledgements

The evaluation follows the protocol of [GeoAware-SC / TLR](https://github.com/Junyi42/GeoAware-SC), with the
base methods [CleanDIFT](https://github.com/CompVis/cleandift) and [DIY-SC](https://github.com/odunkel/DIY-SC)
(whose MIT-licensed aggregation network and flip tables are included in `dejavu_eval/third_party/diysc`), and SOCO
via [OmniProbe](https://github.com/GenIntel/OmniProbe).

## Citation

[Paper](https://arxiv.org/abs/2611.00328) · [Project page](https://voldemort108x.github.io/dejavu/)

```bibtex
@article{zhang2026dejavu,
  title   = {D{\'e}j{\`a} Vu: Recall-then-Rerank Decoding for Semantic Correspondence},
  author  = {Zhang, Xiaoran and Liu, Huidong and Liu, Yang and Wang, Chien-Chih and Huang, Jinfa and
             Kong, Lingkai and Wang, Bryan and Gao, Yan and Li, Hongdong and Wong, Alex and Duncan, James S.},
  journal = {arXiv preprint arXiv:2611.00328},
  year    = {2026}
}
```
