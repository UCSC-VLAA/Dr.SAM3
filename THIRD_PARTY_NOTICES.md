# Third-party materials

- **SAM3** ([facebookresearch/sam3](https://github.com/facebookresearch/sam3)). The model, training
  and inference code under `sam3/` is derived from Meta's SAM 3 and is distributed under the
  [SAM License](LICENSE); Meta's copyright headers are retained. The Dr.SAM3 model weights are
  fine-tuned from SAM 3 and are also subject to the SAM License.
- **SAM 2** ([facebookresearch/sam2](https://github.com/facebookresearch/sam2)).
  `sam3/model/sam2train.py` is adapted from SAM 2's training model, Copyright (c) Meta Platforms,
  Inc. and affiliates, under the Apache License 2.0 ([licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)).
- **BPE vocabulary** (`drsam3/assets/bpe_simple_vocab_16e6.txt.gz`) from OpenAI CLIP
  ([openai/CLIP](https://github.com/openai/CLIP), MIT License), as shipped with SAM 3, included unchanged.
- **Surface Dice** (`drsam3/surface_dice.py`) derives from the [CVPR MedSegFM competition's SurfaceDice.py](https://github.com/JunMa11/CVPR-MedSegFMCompetition/blob/main/SurfaceDice.py)
  under the Apache License 2.0 ([licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)), which credits
  the surface-distance code of the Medical Segmentation Decathlon. Deprecated SciPy and NumPy
  aliases were updated to their equivalent public names.

Python dependencies keep their own licenses and are installed separately. Datasets and the base
SAM 3 checkpoint are not distributed in this repository.
