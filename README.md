# Image Focus Evaluation Tool

This project evaluates and visualizes image focus using multiple computer vision methods:
- **Laplacian Variance (Global Focus)**
- **Saliency Map (Spectral Residual)**
- **Canny Edge Detection**
- **DeepLabV3 Segmentation**

It downloads sample images from the **Unsplash API**, applies each focus mask, and visualizes how each technique detects areas of visual importance.

---

## Model & Methods

| Technique        | Description                             | Purpose              |
|------------------|-----------------------------------------|----------------------|
| Laplacian Variance | Measures overall sharpness              | Baseline focus metric |
| Saliency Map     | Highlights visually prominent regions   | Region-specific focus |
| Canny Edges      | Detects object boundaries               | Edge-based focus     |
| DeepLabV3        | Semantic segmentation (ResNet101)       | Object-aware focus   |

---

## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended for GPU support)

```bash
conda env create -f environment.yml
conda activate focus-eval-tool
```
### Option 2: pip (CPU-only or lightweight setup)

```bash
pip install -r requirements.txt
```

### Configuration

Before running the script, open `focus_eval_tool.py` and insert your Unsplash Developer Access Key:

```python
ACCESS_KEY = "YOUR_UNSPLASH_API_KEY"
```

## Usage

Run the script:  

```bash
python focus_eval_tool.py
```

The script will:  
- Download 10 random images from Unsplash  
- Apply multiple focus evaluation techniques  
- Display visual comparisons (original vs. masks)  

## Sample Output

Below are example outputs showing how each focus detection method performs:

| Original Image | Laplacian | Saliency | Canny | DeepLabV3 |
|----------------|-----------|----------|--------|------------|
![Sample output: original image with Laplacian, saliency, Canny, and DeepLabV3 masks](results/Sample1.png)

The `samples/` images referenced by an earlier version of this README are not in the repository; the figure above is the committed sample output `results/Sample1.png`.

---

## Repository Contents

| File | Description |
|------|-------------|
| `focus_eval_tool.py` | Script version. |
| `notebooks/focus_eval_tool.ipynb` | Notebook version with saved outputs (about 8 MB because output images are embedded). |
| `results/Sample1.png` | Sample output. |
| `requirements.txt`, `environment.yml` | Dependencies (not pinned). |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |

Images are drawn at random from the Unsplash API, so reruns will not show the same images unless the random selection is fixed.
