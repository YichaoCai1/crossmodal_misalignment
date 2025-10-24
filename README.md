# Cross-Modal Misalignment

**Official Implementation of the NeurIPS 2025 Paper**  
📄 *"On the Value of Cross-Modal Misalignment in Multimodal Representation Learning"* ([PDF](https://arxiv.org/pdf/2504.10143))
🔗 **Project Page:** [https://yichaocai.com/misalignment.github.io/](https://yichaocai.com/misalignment.github.io/)  


---

## 🚀 Overview

This repository contains the official implementation and experiment scripts for our NeurIPS 2025 paper,  
**“On the Value of Cross-Modal Misalignment in Multimodal Representation Learning.”**

The paper introduces a theoretical and empirical study on when *cross-modal misalignment*—arising from selection, perturbation bias—can both help and hinder representation learning, conditioned on the context.
We provide a full simulation framework, controlled multimodal datasets, and zero-shot probing evaluation on OpenCLIP + LAION-400M.

---

## 📦 1. Installation

```bash
# Install dependencies (preferably inside a conda/virtual environment)
pip install -r requirements.txt

# Verify CUDA support
python -c "import torch; assert torch.cuda.device_count() > 0, 'No CUDA support detected'"
```

---

## 🧪 2. Numerical Experiments

### 2.1 Training Representations with MMCL
```bash
# Training artifacts will be saved to the path specified by --model-id

# --theta-value: controls the selected subset (𝕀_θ)
#   - Default: 1022 (full semantics)
#   - Alternatives: 0, 10, 55, 175, 385, 637, 847, 967, 1012 
#     (corresponding to progressive inclusion of latent indices)

# --beta-value: controls the perturbable subset (𝕀_ρ)
#   - Default: -1 (empty set)
#   - Alternatives: same as above

# --causal-dependence: enables statistical dependencies among latent semantics.
#   If not set, assumes independence.

# --encoding-size: dimensionality of the learned representation.
#   If not specified, uses the true unbiased dimensionality.

# Additional arguments can be found in `main_numeric.py`. Default values were used in our experiments.

python main_numeric.py \
    --model-id $OUTPUT_DIR$ \
    --theta-value 1022 \
    --beta-value -1 \
    --causal-dependence \
    --mlp-eval \
    --encoding-size 10
```

### 2.2 Evaluating Downstream Performance
```bash
BASE_DIR="models/{YOUR_ARTIFACTS_DIRS}"

# Evaluate all model directories under BASE_DIR
for MODEL_ID in $(ls -d "$BASE_DIR"/*/ 2>/dev/null); do
    echo "Running evaluation for: $MODEL_ID"
    python eval_numeric_predict.py --model-id "$MODEL_ID"
    wait
done

echo "All evaluations completed!"
```

---

## 🧩 3. MPI3D-Complex Dataset

### 3.1 Preparing the Data 
1. Download [MPI3D-Complex Data](https://drive.google.com/file/d/1Tp8eTdHxgUMtsZv5uAoYAbJR1BOa_OQm/view?usp=sharing)  
   (Originally from [rr-learning/disentanglement_dataset](https://github.com/rr-learning/disentanglement_dataset))
2. Prepare:
```bash
mkdir -p data/MPI_real_complex  # Create directory structure

# Move 'real3d_complicated_shapes_ordered.npz' into data/MPI_real_complex

# Generate multimodal text data for all configurations
python rendering_data/MPI3D/renfer_multimodal_mpi3d.py
```

### 3.2 Running Experiments
```bash
# --model-id: output directory
# --bias-type: "selection" (default) or "perturbation"
# --bias-id:
#   - For selection: 0–4, where 4 means all semantic factors
#   - For perturbation: 0–4, increasing number of perturbed dimensions

python main_mpi3dreal.py \
    --datapath "./data/MPI3d_real_complex/" \
    --model-id $OUTPUT_DIR$ \
    --bias-type "perturbation" \
    --bias-id 2
```

---

## 🧭 4. Causal3DIdent Dataset

### 4.1 Preparing the Data
Extended from [Multimodal3DIdent](https://github.com/imantdaunhawer/Multimodal3DIdent).

```bash
data/Causal3DIDent/
├── images/
│   └── *****.jpg
├── text/
│   ├── perturbations_0/
|   ├── ...
│   ├── perturbations_6/
│   ├── selections_0/
|   ├── ...
│   └── selections_6/
├── latents_image.csv
├── latents_text_perturbations_*.csv
└── latents_text_selections_*.csv
```

### 4.2 Running Experiments
```bash
# --model-id: output directory
# --bias-type: "selections" (default) or "perturbations"
# --bias-id:
#   - Selections: 0–6 (more semantics included)
#   - Perturbations: 0–6 (more perturbations applied)

python main_causal3dident.py \
    --datapath "data/Causal3DIDent" \
    --model-id $OUTPUT_DIR$ \
    --bias-type "selections" \
    --bias-id 1
```

---

## 🔍 5. Zero-Shot Evaluation on OpenCLIP (LAION-400M)

We collect **146 concepts** in **15 groups**, with up to **200 curated images per concept**.

📦 Download: [flickr_images (Google Drive)](https://drive.google.com/file/d/1qZedmuAt9GfRsmkVNzyEqrqomQWV9GGE/view?usp=sharing)

### Instructions
```bash
# Step 1: Download LAION-400M captions
python clip_probing/downloading_laion400_captions.py

# Step 2: Compute concept frequency and plot caption coverage
cd clip_probing
python count_frequency.py
python plot_concept_frequency.py

# Step 3: Run zero-shot image-concept matching evaluation
python plot_zeroshot.py
```

---

## 🧾 Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{cai2025misalignment,
  title     = {On the Value of Cross-Modal Misalignment in Multimodal Representation Learning},
  author    = {Cai, Yichao and Liu, Yuhang and Gao, Erdun and Jiang, Tianjiao and Zhang, Zhen and van den Hengel, Anton and Shi, Javen Qinfeng},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

---

## 🫶 Acknowledgements

This repository builds on the following works:
- [SSL Identifiability (Sharma et al.)](https://github.com/ysharma1126/ssl_identifiability)
- [Contrastive Independent Component Analysis (Brendel et al.)](https://github.com/brendel-group/cl-ica)
- [Multimodal3DIdent (Daunhawer et al.)](https://github.com/imantdaunhawer/multimodal-contrastive-learning)

---
