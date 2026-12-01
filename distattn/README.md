# DistAttn

Third paper model. Observations enter as cross-attention tokens `[x, y, u, v, age]` at every
UNet level, with learned distance and age penalties on the attention logits.

**The training code is not in this repo or in DDPMLibrary.**

- Inference code and shipped weights: DDPMLibrary `src/ddpm_library/distattn/`
  (`unet.py`, `diffusion.py`, `sampler.py`), `distattn_predict.py`, `assets/distattn_weights.pt`.
- The shipped model is warm-started from Sam's base model (see NOTES.md for the config).
- The September retrains (local `Models/distattn_paired/`, `Models/distattn_ablate/`) ran on
  the vast.ai box from `/workspace` on `data_interp.pickle`, warm-started from
  `/workspace/base_distattn.pt`. That trainer was never committed.

Before DistAttn can be retrained (for example on the full-island data), recover the trainer
from Sam/Lin or the GPU box and add it here.

Positions in the tokens are normalized to the 94 x 44 Ram Head grid, so the model is tied to
that grid until the tokens use metric offsets.
