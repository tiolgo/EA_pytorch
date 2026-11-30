# Structure-Aware Adversarial Image Generation

An adversarial image looks unchanged to a person but makes a neural network predict a class chosen in advance. This repository contains my thesis on adversarial images and the code behind it. I built four ways of generating these images and compared them on ResNet-50: three evolutionary algorithms and one deterministic algorithm.

**Thesis:** University of Luxembourg, Applied Information Technology, June 2025, 81 pages. [Read the PDF](adversarial_images_thesis_Tidiane_Ciavarella.pdf).

<p align="center">
  <img src="docs/images/adversarial.png" width="720" alt="A dog photo after the attack, which looks unchanged, next to the same photo with the modified pixels exaggerated in pink">
</p>
<p align="center"><sub>Left: an adversarial image. Right: the same image with the modified pixels exaggerated so they can be seen (thesis, Figure 1.9).</sub></p>

## The idea

All attacks in this work are targeted: they pick a class, for example "cat", and change a small part of the image until the network gives that class a high probability. The algorithms only use the network's output probabilities, never its gradients.

<p align="center">
  <img src="docs/images/prediction-shift.png" width="620" alt="The same dog photo classified 90% dog before the attack and 70% cat after">
</p>
<p align="center"><sub>The network's output for a clean image and for its adversarial version (thesis, Figure 1.8).</sub></p>

## The four methods

| Method | How it works | Result (from the thesis) |
|---|---|---|
| **Edge-guided evolutionary algorithm**<br>`2_edges/` | Noise may only be placed on object contours, which are found with Sobel filters: horizontal, vertical, and two diagonal kernels. | Not always better than random placement when the amount of noise is unlimited. Clearly more effective when the noise budget is limited. |
| **Universal masks**<br>`3_noise/` | A single noise mask is blended into any image, aiming to push every image toward the same class. | Did not reliably reach the target class, but changed the top-1 prediction in 30% of cases. |
| **YCbCr evolutionary algorithm**<br>`1.5_YCbCr/` | Noise is applied to luminance and chrominance separately, then the image is converted back to RGB. | Converged significantly faster and fooled the network more often than the RGB version. Changing only chrominance cost much more computation for little visual gain. |
| **best_pixels (deterministic)**<br>`4_best_pixels/` | Measures how much each pixel moves the prediction, then modifies the most influential pixels, step by step. | Tested on 5 random target classes × 5 base images: average target confidence between 96.9% and 99.9% after 4 to 6 iterations. That is about 750,000 forward passes, versus 800,000 in the worst case of the evolutionary algorithm. |

## Two key parameters

<table>
  <tr>
    <td width="50%"><img src="docs/images/reach.png" alt="The same dog with noise strength 0.05, 0.1 and 0.5"></td>
    <td width="50%"><img src="docs/images/divider.png" alt="25% of the image modified with a coarse grid (divider 8) and a fine grid (divider 56)"></td>
  </tr>
  <tr>
    <td><sub><code>reach</code> sets how strong the injected noise is (Figure 2.5).</sub></td>
    <td><sub><code>divider</code> sets how finely the image is cut into zones. A finer grid places the same amount of noise more precisely (Figure 2.6).</sub></td>
  </tr>
</table>

## Repository layout

```text
1_base/             evolutionary algorithm: population, selection, crossover, mutation
1.5_YCbCr/          YCbCr variant
2_edges/            edge-guided variant
3_noise/            universal masks
4_best_pixels/      deterministic best_pixels algorithm
5_Experimentation/  result plots and figures
tools.py            shared code: noise generation, mutation, batching, model calls
dog_images/         test images
```

Each method folder contains:
- the algorithm itself (`ea_*.py`, or `best_pixels_algo.py`);
- `individual_test_*.py`, one run on one image;
- `testing_zone_*.py`, parameter sweeps, run on the University of Luxembourg HPC cluster;
- `show_*.py`, visualization of the results.

## Run

```bash
pip install -r requirements.txt
cd 4_best_pixels
python individual_test_best_pixels.py
```

Run each script from inside its folder: images are loaded from `../dog_images/`, and every script adds the repository root to the Python path to import `tools.py`. Pretrained weights are downloaded on the first run.

## License

Apache 2.0. If you use this work, please cite the thesis.

Contact: tidarell.pro@gmail.com
