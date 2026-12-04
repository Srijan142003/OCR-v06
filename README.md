# OCR-v06 — Pure-Rust Handwriting & Math Symbol Scanner

A modular, end-to-end Optical Character Recognition (OCR) workspace written in Rust using the **Burn 0.22** deep learning framework. `OCR-v06` trains and runs inference natively in Rust across **79 character classes** (`0-9`, `A-Z`, `a-z`, and 17 math/punctuation symbols) with adaptive integral-image thresholding, multi-part character merging, adaptive per-line word-spacing detection, and an embedded HTML5 canvas + camera web scanner.

## Workspace Architecture

* **`crates/ocr-core`**:
  * Integral-image adaptive thresholding for uneven lighting and paper backgrounds.
  * 8-connected component segmentation with vertical multi-part merging (`?`, `!`, `i`, `j`, `:`, `;`).
  * Per-line reading-order grouping and adaptive word-spacing detection (`space_before`).
  * `OcrNet`: 3-block Conv2d + BatchNorm + MaxPool + AdaptiveAvgPool2d + Dropout classifier (`BurnpackStore` `.bpk` weights).
* **`crates/ocr-train`**:
  * Loads EMNIST `byclass` IDX binaries (~825k training / ~126k validation samples across 79 classes) combined with synthetic math/punctuation glyph augmentations.
  * Trains on CUDA (`--features train-cuda`) or CPU (`--features train-cpu`) with AdamW, cosine learning-rate annealing, and label smoothing (`0.05`), exporting the best validation checkpoint (`87.22%` peak validation accuracy) to `weights/ocr_v06_best.bpk`.
* **`crates/ocr-app`**:
  * Multi-threaded TCP/HTTP server (`--serve`, default port `8000` or `PORT` env var) hosting an interactive **Draw Canvas** and **Camera / Photo Upload** web UI.
  * Supports single-image CLI inference on grayscale PGM (`P2` / `P5`) files.

## Supported 79-Class Character Set

* **Digits (`10`):** `0`–`9`
* **Uppercase Letters (`26`):** `A`–`Z`
* **Lowercase Letters (`26`):** `a`–`z`
* **Math & Punctuation Symbols (`17`):** `+`, `-`, `*`, `/`, `=`, `(`, `)`, `[`, `]`, `{`, `}`, `<`, `>`, `.`, `,`, `?`, `!`

## Quick Start (Run the Web Scanner)

Pre-trained weights (`weights/ocr_v06_best.bpk`) are included in the repository:

```bash
git clone [https://github.com/Srijan142003/OCR-v06.git](https://github.com/Srijan142003/OCR-v06.git)
cd OCR-v06
cargo run --release -p ocr-app -- --serve
```

Open **`http://localhost:8000`** in your browser to draw equations/words on the canvas or capture/upload a photo.

### CLI Inference (PGM Images)

```bash
cargo run --release -p ocr-app -- path/to/sample.pgm
```

## Training from Scratch (CUDA / Kaggle)

1. Download and extract the EMNIST `byclass` IDX files into `data/`:
   * `emnist-byclass-train-images-idx3-ubyte`
   * `emnist-byclass-train-labels-idx1-ubyte`
   * `emnist-byclass-test-images-idx3-ubyte`
   * `emnist-byclass-test-labels-idx1-ubyte`
2. Run `ocr-train` on a single CUDA device (`Cuda(0)`):

```bash
cargo run --release -p ocr-train --features train-cuda -- \
    --data-dir data \
    --output-dir weights \
    --epochs 35
```
