# Third-party notices

This repository contains code derived from the projects below. The files keep
their original headers. Our changes to them are listed in each host's section
of `README.md` and are released under the MIT License in `LICENSE`.

## PILOT (`hosts/pilot/`)

Source: https://github.com/LAMDA-CL/LAMDA-PILOT (commit `7a6e904`).
Used for the L2P, DualPrompt and CODA-Prompt learners, their ViT backbones,
the data pipeline and the training entry point.

```
MIT License

Copyright (c) 2023 Hai-Long Sun, Da-Wei Zhou, Fu-Yun Wang, Changhong Zhong

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The ViT files in `hosts/pilot/backbone/` were adapted by PILOT from earlier
code, as their headers state: `vit_l2p.py` and `vit_dualprompt.py` from the
timm Vision Transformer by Ross Wightman (https://github.com/huggingface/pytorch-image-models,
Apache-2.0) through the L2P and DualPrompt PyTorch ports by Jaeho Lee,
and `vit_coda_promtpt.py` from the ViT of BLIP (https://github.com/salesforce/BLIP).

## InfLoRA (`hosts/inflora/`)

Source: https://github.com/liangyanshuo/InfLoRA (commit `e08b00e`).
Used for the InfLoRA learner, its LoRA ViT backbone and its data pipeline.

```
MIT License

Copyright (c) 2021 Fu-Yun Wang.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`hosts/inflora/models/vit_inflora.py` is likewise based on the timm Vision
Transformer by Ross Wightman (Apache-2.0).
