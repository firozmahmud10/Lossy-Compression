# Joint Deep Learning-Based Pattern Classification and Compression of Red Blood Cell Images

Code for:

> **Zerin Nusrat†, Md Firoz Mahmud†, W. David Pan.** "Efficient Compression of Red Blood Cell Image Dataset Using Joint Deep Learning-Based Pattern Classification and Data Compression." *Electronics* 2025, 14(8), 1556. https://doi.org/10.3390/electronics14081556
>
> † These authors contributed equally to this work. Open access (CC BY 4.0).

## Overview

Remote screening and diagnosis of malaria require sending large microscopic images over limited networks, so they must be compressed efficiently without losing diagnostic quality. This work tests a simple idea: **images that are classified well compress better.**

1. **Classify.** Red blood cell images are sorted into normal and malaria-infected classes using a Vision Transformer or an autoencoder-based classifier.
2. **Compress by class.** A convolutional autoencoder (CAE) compressor is trained separately on each class, so it learns the features that images in that class share.
3. **Measure the effect of classification accuracy.** The same compressor is trained on data labelled with different accuracies to show how misclassification affects bit rate and image quality.

## Results (UAB dataset; Bpp = bits per pixel, lower is better; PSNR higher is better)

| Method | Classification accuracy | Normal cells: Bpp / PSNR (dB) | Infected cells: Bpp / PSNR (dB) |
|---|---|---|---|
| **CAE-based compressor** | 100% | **2.90 / 41.35** | **2.90 / 40.58** |
| Dual-purpose autoencoder | 99.6% | 2.91 / 41.20 | 2.92 / 40.56 |
| Hybrid model | 96.18% | 2.92 / 41.20 | 2.92 / 40.47 |
| JPEG 2000 | – | 3.10 / 41.09 | 3.10 / 40.01 |
| JPEG | – | 3.97 / 40.73 | 4.00 / 39.82 |

On the UAB dataset, the class-specific CAE uses fewer bits per pixel than JPEG 2000 and JPEG while giving higher image quality, and its advantage shrinks as classification accuracy drops. On the NIH dataset, whose images vary more, JPEG 2000 performs better than the CAE; see the paper for the full analysis.

## Repository contents

| File | Purpose |
|---|---|
| `Vision_Classifier.m` | Vision Transformer classifier (MATLAB) for normal vs. infected cells |
| `Autoencoder_Classifier.m` | Autoencoder-based classifier (MATLAB) |
| `CAE_Compressor.ipynb` | Convolutional autoencoder compressor (Python, TensorFlow/Keras) |

Before running, replace the placeholder folder paths at the top of each file with the location of your training and test images.

## Datasets

- **UAB_Dataset:** http://www.ece.uah.edu/~dwpan/malaria_dataset/
- **NIH_Dataset** (National Library of Medicine, NIH): https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html

## Related work

- Lossless compression with a Vision Transformer and deep autoencoders: [Lossless-Compression-ViT-Autoencoder](https://github.com/firozmahmud10/Lossless-Compression-ViT-Autoencoder) (*Computers* 2025)
- Image deduplication with perceptual hashing and deep embeddings: [image-deduplication](https://github.com/firozmahmud10/image-deduplication) (*Electronics* 2026)

## Citation

```bibtex
@article{nusrat2025efficient,
  author  = {Nusrat, Zerin and Mahmud, Md Firoz and Pan, W. David},
  title   = {Efficient Compression of Red Blood Cell Image Dataset Using Joint Deep Learning-Based Pattern Classification and Data Compression},
  journal = {Electronics},
  volume  = {14},
  number  = {8},
  pages   = {1556},
  year    = {2025},
  doi     = {10.3390/electronics14081556}
}
```
