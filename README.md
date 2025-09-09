# FusionST Inference

This repository contains code for performing inference with the FusionST model to generate embeddings from histology images, demonstrated with TCGA data.

## Description

The core functionality of this project is to load a pre-trained FusionST model and use it to extract feature embeddings from patches of whole-slide images. The `tutorial.ipynb` notebook provides a step-by-step guide on how to use the model for this purpose.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Li-Wentao/FusionST_infer.git
    cd FusionST_infer
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The `tutorial.ipynb` notebook demonstrates how to perform inference with the `fusionST` model. Here are the main steps:

## Directory Structure

-   `fusionst/`: Contains the source code for the FusionST model (`model.py`), configuration (`config.py`), and utility functions (`utils.py`).
-   `saved_models/`: Stores the pre-trained model weights. Please download from my given URL.
-   `TCGA-LUAD/`: Contains the TCGA dataset, split into `images` and `coords`. Please download from my given URL.
-   `tutorial.ipynb`: A Jupyter notebook demonstrating the inference process.
