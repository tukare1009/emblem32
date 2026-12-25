# Credits and licences

- The shape outlines come from [bo2emblem.online](https://bo2emblem.online), an
  independent fan site. **The MIT licence covers the code, not the shape data**; see
  [the data notice](../src/emblem32/data/README.md).
- The subject finder is [U²-Net](https://github.com/xuebinqin/U-2-Net) (its small
  version, Apache 2.0), downloaded from the rembg project and not included here.
- Faces are found and taken apart by three models of Google's MediaPipe (BlazeFace, Face Mesh
  and the multiclass selfie segmenter; Apache 2.0 by their model cards), downloaded from Google
  and not included here. They run on [LiteRT](https://github.com/google-ai-edge/LiteRT)
  (Apache 2.0).
- Writing is found by the detector of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (PP-OCRv3) and
  read by a CRNN, both as published in [OpenCV's model zoo](https://github.com/opencv/opencv_zoo) under Apache 2.0,
  downloaded from Hugging Face and not included here.
- Parts of a photographed subject are found, if you ask for it, by
  [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) (Apache 2.0), in
  [Acly's conversion](https://huggingface.co/Acly/MobileSAM) for ONNX (MIT by its page), downloaded from
  Hugging Face and not included here. It runs on [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT),
  an optional install.
- Optional models for the torch engine, downloaded from their publishers and not included
  here: [DINOv2 small](https://huggingface.co/facebook/dinov2-small) and
  [SAM ViT-B](https://huggingface.co/facebook/sam-vit-base), both Apache 2.0, and
  [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), whose
  [code is MIT licensed](https://github.com/openai/CLIP) and whose model page states
  no licence for the weights.
- The two paintings beside the art style are in the public domain. The photographs of them come by way of
  Wikimedia Commons: [Girl with a Pearl Earring](https://commons.wikimedia.org/wiki/File:1665_Girl_with_a_Pearl_Earring.jpg)
  from the Mauritshuis, and the
  [Mona Lisa](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg)
  from the C2RMF, retouched.
- The paintings beside the cartoon style are [Countess Széchenyi](https://clevelandart.org/art/1988.57)
  and [Benjamin Rouse](https://clevelandart.org/art/1950.346), Cleveland Museum of Art, CC0.
- The older engines' face detector ships with OpenCV under its own BSD-style licence.

## The photographs in the README

- The F-15, and the shuttle and the osprey on the app's shelf: NASA, numbers
  [EC98-44511-1](https://images.nasa.gov/details/EC98-44511-1),
  [EC01-0129-4](https://images.nasa.gov/details/EC01-0129-4) (NASA/Jim Ross) and
  [KSC-04pd1147](https://images.nasa.gov/details/KSC-04pd1147). Cropped, and the badge and lettering on the
  F-15 were painted over. NASA does not endorse this project.
- The others are benchmark pictures, all in the public domain or CC0; [their sources](../benchmark/README.md#the-pictures).
  The coyote is listed there as `snow-wolf`.
