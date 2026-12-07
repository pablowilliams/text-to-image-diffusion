# Text-to-image diffusion on Fashion-MNIST

**Dashboard:** https://pablowilliams.github.io/text-to-image-diffusion/

Type a word ("sneaker", "bag", "dress") and get a 28×28 picture of it. A DDPM
(Ho et al. 2020) with a class-conditioned U-Net and classifier-free guidance
(Ho & Salimans 2022), written from scratch. The "text" is one word mapped to one
of the 10 Fashion-MNIST labels; unknown words are rejected rather than guessed.

```bash
python judge.py                          # the harness: a classifier that grades the output
python diffusion.py train                # 10 epochs, ~13 min on an M2
python evaluate.py                       # score w = 0, 1, 3; write the figures
python diffusion.py sample sneaker bag --w 3
```

## How it works

Training adds a random amount of noise to a real image and teaches the U-Net to
predict that noise, given the step and the label. 10% of the time the label is
replaced by a "no prompt" token, so the same network also learns an
unconditional model. Sampling starts from pure static and removes noise over 400
steps, pushing each step away from the unconditional prediction and towards the
prompted one: `eps = (1 + w)·eps_prompt − w·eps_none`.

## The harness

A separate CNN judge (`judge.py`), trained only on real images, reaches **92.83%**
on the real Fashion-MNIST test set. It then labels 1,000 generated images
(100 per word) for each guidance strength. Pure noise is the floor.

## Result (0.51M-parameter U-Net, 10 epochs)

| Images | Judge agrees with the prompt |
|---|---|
| Pure noise (floor) | 10.3% |
| Guidance w = 0 (prompt used, no guidance) | 78.9% |
| Guidance w = 1 | 95.3% |
| Guidance w = 3 | 98.3% |

At w = 3 nine of the ten words score 100%. The exception is "shirt" at 83%,
which is also the judge's weakest class on real photos (82.1%), so part of
that gap is the grader, not the generator. The weakest words without guidance were pullover (53%), shirt (66%) and coat (67%).
Guidance is what turns a vague garment into the one you asked for.

98.3% is above the judge's own 92.83% on real photos. Guided samples are more
"typical" than real ones, which is the known trade of guidance: adherence goes
up and variety goes down.

`grid_all_words.png`: one row per word at w = 3.
`noise_to_image.png`: the denoising steps from static to garment.

## Scope

Ten fixed words, 28×28 greyscale. Real text-to-image models swap the label
embedding for a text encoder (CLIP, T5) and run in a learned latent space.

## Data

```bash
mkdir -p data/fashion && for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do curl -L -o data/fashion/$f.gz https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/$f.gz; done
```

## Requirements

Python 3.12, torch 2.x, numpy, Pillow. Apple GPU (MPS) when present, CPU otherwise.
