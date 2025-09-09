import os
import sys
import timm
import torch
import wandb
import torchvision
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import torch.nn as nn
import seaborn as sns
from PIL import Image
from pathlib import Path
import torch.optim as optim
from scipy.stats import mode
import matplotlib.pyplot as plt
import torch.nn.functional as F
from info_nce import InfoNCE, info_nce
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
# fusionST_path = "/root/Projects/cross-modality/fusionst"
# sys.path.append(f"{fusionST_path}/")
from config import hyperparameter
from types import SimpleNamespace
config = SimpleNamespace(**hyperparameter)

# Unselect the patches that have empty gene variations 
def index_unselect(tensor, dim, indices):
    """
    Removes specified indices along a given dimension.
    
    Args:
        tensor (torch.Tensor): Input tensor.
        dim (int): Dimension to remove indices from.
        indices (torch.Tensor or list): Indices to remove.

    Returns:
        torch.Tensor: Tensor with specified indices removed.
    """
    indices = torch.tensor(indices, device=tensor.device)  # Ensure tensor indices
    mask = torch.ones(tensor.shape[dim], dtype=torch.bool, device=tensor.device)  # Create mask
    mask[indices] = False  # Set the indices to remove as False
    return tensor[mask] if dim == 0 else tensor.index_select(dim, mask.nonzero(as_tuple=True)[0])

class TCGAimageDataset(Dataset):
    """Custom Dataset for loading TCGA preprocessed (patched) image data"""
    def __init__(self, image_dir, coord_dir):
        """
        Args:
            image_dir (str): Path to image patches (.npy).
            coord_dir (str): Path to coordinate h5ad files.
        """
        self.image_dir = image_dir
        self.image_files = sorted(os.listdir(image_dir))
        self.slide_name_list = [f.split(".npy")[0] for f in self.image_files]
        self.coord_dir = coord_dir
        self.coord_name_list = [f.split(".h5ad")[0] for f in os.listdir(coord_dir)]
        self.shared_slide_name_list = list(set(self.slide_name_list) & set(self.coord_name_list))
        assert len(self.shared_slide_name_list) > 0, "No shared slide names found between image and gene embeddings."
    
    def __len__(self):
        return len(self.shared_slide_name_list)
    
    def __getitem__(self, idx):
        """Returns image patches and coordinates."""
        slide_name = self.shared_slide_name_list[idx]

        # Load Image Patches
        img_path = os.path.join(self.image_dir, f"{slide_name}.npy")
        slide = np.load(img_path, mmap_mode="r") 
        if slide.ndim == 4 and slide.shape[-1] == 3:  # Convert (num_patches, H, W, C) → (num_patches, C, H, W)
            slide = np.transpose(slide, (0, 3, 1, 2))
        slide = torch.tensor(slide, dtype=torch.float32)
        
        # Load Coordinates
        coord_path = os.path.join(self.coord_dir, f"{slide_name}.h5ad")
        coord_adata = ad.read_h5ad(coord_path)
        coord_adata.uns["slide_name"] = slide_name

        return slide, coord_adata

    def get_slide_name(self, idx):
        """Returns the slide name for a given index."""
        return self.shared_slide_name_list[idx]

    def get_image_path(self, idx):
        """Returns the image path for a given index."""
        slide_name = self.shared_slide_name_list[idx]
        return os.path.join(self.image_dir, f"{slide_name}.npy")

    def get_coord_path(self, idx):
        """Returns the coordinate path for a given index."""
        slide_name = self.shared_slide_name_list[idx]
        return os.path.join(self.coord_dir, f"{slide_name}.h5ad")

class STimageDataset(Dataset):
    """Custom Dataset for loading image and genetic data together with dynamic padding."""
    
    def __init__(self, image_dir, gene_embeddings_dir, coord_dir):
        """
        Args:
            image_dir (str): Path to image patches (.npy).
            gene_embeddings_dir (str): Path to gene expression .h5ad files.
            coord_dir (str): Path to coordinate CSV files.
        """
        self.image_dir = image_dir
        self.gene_embeddings_dir = gene_embeddings_dir
        self.image_files = sorted(os.listdir(image_dir))
        self.gene_embeddings_files = sorted(os.listdir(gene_embeddings_dir))  # changed config.gene_embeddings_dir to gene_embeddings_dir
        self.slide_name_list = [f.split(".npy")[0] for f in self.image_files]
        self.gene_embeddings_name_list = [f.split("_gene_embeddings.h5ad")[0] for f in self.gene_embeddings_files]
        self.shared_slide_name_list = list(set(self.slide_name_list) & set(self.gene_embeddings_name_list))
        assert len(self.shared_slide_name_list) > 0, "No shared slide names found between image and gene embeddings."

    def __len__(self):
        return len(self.shared_slide_name_list)
    
    def get_slide_name(self, idx):
        """Returns the slide name for a given index."""
        return self.shared_slide_name_list[idx]
    
    def __getitem__(self, idx):
        """Returns image patches and genetic tensor with dynamic padding."""
        slide_name = self.shared_slide_name_list[idx]

        # Load Image Patches
        img_path = os.path.join(self.image_dir, f"{slide_name}.npy")
        slide = np.load(img_path)  # Shape: (num_patches, H, W, C) or (num_patches, 3, H, W)
        if slide.ndim == 4 and slide.shape[-1] == 3:  # Convert (num_patches, H, W, C) → (num_patches, C, H, W)
            slide = np.transpose(slide, (0, 3, 1, 2))
        slide = torch.tensor(slide, dtype=torch.float32)

        # Load Genetic Embeddings
        gene_path = os.path.join(self.gene_embeddings_dir, f"{slide_name}_gene_embeddings.h5ad")
        gene_adata = ad.read_h5ad(gene_path)
        dropped_patch_idx = gene_adata.uns["dropped_patch_idx"]
        gene_adata.uns["slide_name"] = slide_name  
        
        # ####### Comment below when retrieving the imaging embeddings ########
        # # Filter out dropped patches 
        # if len(dropped_patch_idx) > 0:
        #     slide = index_unselect(slide, dim=0, indices=dropped_patch_idx)
        
        return slide, gene_adata

class HEST1kDataset(Dataset):
    """Custom Dataset for loading image and genetic data together with dynamic padding."""
    
    def __init__(self, image_dir, gene_embeddings_dir, coord_dir):
        """
        Args:
            image_dir (str): Path to image patches (.npy).
            gene_embeddings_dir (str): Path to gene expression .h5ad files.
            coord_dir (str): Path to coordinate CSV files.
        """
        self.image_dir = image_dir
        self.coord_dir = coord_dir
        self.gene_embeddings_dir = gene_embeddings_dir
        self.image_files = sorted(os.listdir(image_dir))
        self.gene_embeddings_files = sorted(os.listdir(gene_embeddings_dir))  # changed config.gene_embeddings_dir to gene_embeddings_dir
        self.slide_name_list = [f.split(".npy")[0] for f in self.image_files]
        self.gene_embeddings_name_list = [f.split("_gene_embeddings.h5ad")[0] for f in self.gene_embeddings_files]
        self.shared_slide_name_list = list(set(self.slide_name_list) & set(self.gene_embeddings_name_list))
        assert len(self.shared_slide_name_list) > 0, "No shared slide names found between image and gene embeddings."

    def __len__(self):
        return len(self.shared_slide_name_list)
    
    def __getitem__(self, idx):
        """Returns image patches and genetic tensor with dynamic padding."""
        slide_name = self.shared_slide_name_list[idx]

        # Load Image Patches
        img_path = os.path.join(self.image_dir, f"{slide_name}.npy")
        coord_path = os.path.join(self.coord_dir, f"{slide_name}.csv")
        slide = np.load(img_path)  # Shape: (num_patches, H, W, C) or (num_patches, 3, H, W)
        if slide.ndim == 4 and slide.shape[-1] == 3:  # Convert (num_patches, H, W, C) → (num_patches, C, H, W)
            slide = np.transpose(slide, (0, 3, 1, 2))
        slide = torch.tensor(slide, dtype=torch.float32)
        slide_index = pd.read_csv(coord_path, index_col=0).index.tolist()

        # Load Genetic Embeddings
        gene_path = os.path.join(self.gene_embeddings_dir, f"{slide_name}_gene_embeddings.h5ad")
        gene_adata = ad.read_h5ad(gene_path)
        dropped_patch_idx = gene_adata.uns["dropped_patch_idx"]
        gene_adata.uns["slide_name"] = slide_name
        gene_index = gene_adata.obs["patch_loc"].tolist()

        # Find the common indices between slide and gene
        common_indices = list(set(slide_index).intersection(set(gene_index)))
        slide_torch_index_filtered = [i for i in range(len(slide_index)) if slide_index[i] in common_indices]
        
        # Get common indices for further processing
        common_slide_data = slide[slide_torch_index_filtered]
        common_gene_data = gene_adata[gene_adata.obs["patch_loc"].isin(common_indices)]
        
        return common_slide_data, common_gene_data

# Define Knowledge Distillation Loss (MSE)
class DistillationLoss(nn.Module):
    def __init__(self, temperature=config.temperature, alpha=0.5): # tem=4.0
        """
        Implements Knowledge Distillation Loss for embeddings.

        Args:
            temperature (float): Softmax temperature for distillation.
            alpha (float): Weight for balancing soft vs hard loss.
        """
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")  # KL divergence for soft targets
        self.mse_loss = nn.MSELoss()  # Hard alignment loss for embeddings

    def forward(self, student_embeddings, teacher_embeddings):
        """
        Compute the knowledge distillation loss for embeddings.

        Args:
            student_embeddings (Tensor): (batch_size, embed_dim) - Student model embeddings
            teacher_embeddings (Tensor): (batch_size, embed_dim) - Teacher model embeddings

        Returns:
            loss (Tensor): Knowledge distillation loss
        """
        # Normalize embeddings to unit vectors
        student_embeddings = F.normalize(student_embeddings, dim=-1)
        teacher_embeddings = F.normalize(teacher_embeddings, dim=-1)

        # Compute similarity scores
        student_logits = torch.matmul(student_embeddings, student_embeddings.T) / self.temperature
        teacher_logits = torch.matmul(teacher_embeddings, teacher_embeddings.T) / self.temperature

        # Compute KL Divergence Loss (Soft Target Loss)
        soft_loss = self.kl_loss(F.log_softmax(student_logits, dim=-1), F.softmax(teacher_logits, dim=-1)) * (self.temperature ** 2)

        # Compute Mean Squared Error Loss (Embedding Alignment)
        hard_loss = self.mse_loss(student_embeddings, teacher_embeddings)

        # Combine losses
        loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        return loss
    
class Distillation(nn.Module):
    def __init__(self):
        super().__init__()
        if config.teacher_model == "hf_hub:prov-gigapath/prov-gigapath":
            self.teacher_model = timm.create_model(config.teacher_model, pretrained=True)
            self.student_model = timm.create_model(config.student_model, pretrained=False, num_classes=1536)
            self.student_fc = nn.Linear(1536, 512)
        elif config.teacher_model == "hf-hub:MahmoodLab/uni":
            self.teacher_model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
            self.student_model = timm.create_model(config.student_model, pretrained=False, num_classes=1024)
            self.student_fc = nn.Linear(1024, 512)
        # Just infer the teacher model, save the GPU memory
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        self.teacher_model.eval()
        self.student_model.train() 
        self.optimizer = optim.Adam(self.student_model.parameters(), lr=1e-4)
        self.distillation_loss = DistillationLoss()
        self.student_embeddings = None
        self.teacher_embeddings = None
    
    def infer_teacher_embeddings(self, image): # infer means no gradient
        with torch.no_grad():
            return self.teacher_model(image)
    
    def infer_student_embeddings(self, image): # infer means no gradient
        with torch.no_grad():
            return self.student_model(image)
    
    def get_student_embeddings(self, image): # this will be used for training, pretain the gradient for backpropagation
        return self.student_model(image)
        
    def align_teacher_student(self, teacher_embeddings, student_embeddings):
        return self.distillation_loss(student_embeddings, teacher_embeddings)  
    
    def image_loss(self, image):
        student_embeddings = self.get_student_embeddings(image)
        teacher_embeddings = self.infer_teacher_embeddings(image)
        return self.align_teacher_student(teacher_embeddings, student_embeddings)
    
    def forward(self, images):
        total_loss = 0
        loss = self.image_loss(images)
        return loss

class CrossAttentionModule(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=config.dropout):
        super(CrossAttentionModule, self).__init__()
        
        self.cross_attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            # nn.ReLU(),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, image_embeddings, gene_embeddings):
        """
        image_embeddings: Tensor of shape (batch_size, embed_dim)
        gene_embeddings: Tensor of shape (batch_size, embed_dim)

        Returns:
            image_to_gene: Updated image embeddings with gene information
            gene_to_image: Updated gene embeddings with image information
        """
        # Reshape inputs to (batch_size, 1, embed_dim) for MultiheadAttention
        image_embeddings = image_embeddings.unsqueeze(1)
        gene_embeddings = gene_embeddings.unsqueeze(1)

        # Cross Attention: Image as query, Gene as key & value
        image_to_gene, _ = self.cross_attention(query=image_embeddings, key=gene_embeddings, value=gene_embeddings)
        image_to_gene = self.norm(image_embeddings + self.dropout(image_to_gene))

        # Cross Attention: Gene as query, Image as key & value
        gene_to_image, _ = self.cross_attention(query=gene_embeddings, key=image_embeddings, value=image_embeddings)
        gene_to_image = self.norm(gene_embeddings + self.dropout(gene_to_image))

        # Feed-forward network
        image_to_gene = self.norm(image_to_gene + self.ffn(image_to_gene))
        gene_to_image = self.norm(gene_to_image + self.ffn(gene_to_image))

        # Remove the sequence dimension: (batch_size, embed_dim)
        return image_to_gene, gene_to_image

class ContrastiveLoss(nn.Module): #InfoNCE Loss
    def __init__(self, temperature=config.temperature):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.infonce_loss = InfoNCE()

    def forward(self, image_emb, gene_emb):
        """
        image_emb: (batch_size, embed_dim)
        gene_emb: (batch_size, embed_dim)

        Returns:
            Contrastive loss between image and gene embeddings.
        """
        image_emb = F.normalize(image_emb, dim=-1)
        gene_emb = F.normalize(gene_emb, dim=-1)

        sim_matrix = torch.matmul(image_emb, gene_emb.T) / self.temperature
        # targets = torch.arange(sim_matrix.size(0)).to(sim_matrix.device)

        # loss = (F.cross_entropy(sim_matrix, targets) + F.cross_entropy(sim_matrix.T, targets)) / 2
        loss = (self.infonce_loss(image_emb, gene_emb) + self.infonce_loss(gene_emb, image_emb)) / 2
        return loss, sim_matrix

class load_STimage:
    def __init__(self, folder_path, slide_name, is_transform=True):
        Image.MAX_IMAGE_PIXELS = 3080000000000000000000000000000000000  # Removes the restriction of PIL Image setting
        self.slide_path = f"{folder_path}/image/{slide_name}.png"
        self.gene_path = f"{folder_path}/gene_exp/{slide_name}_count.csv"
        self.coord_path = f"{folder_path}/coord/{slide_name}_coord.csv"
        self.slide_name = slide_name
        
        # Load image, coordinates, and gene expression
        self.image = Image.open(self.slide_path).convert('RGB')
        self.coord = pd.read_csv(self.coord_path)
        self.gene_exp = pd.read_csv(self.gene_path)
        self.n_patches = len(self.coord)

        # Get the radius value
        self.r = self.coord.iloc[0]["r"]

    def thumbnail(self, size=(1024, 1024)):
        img = self.image.copy()
        img.thumbnail(size)  # Resize while maintaining aspect ratio
        plt.figure(figsize=(10, 10))
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"{self.slide_name}")
        plt.show()
        del img
        
    def get_patch(self, i, is_transform=True):
        """Extracts and returns a Patch object containing an image crop and gene expression data."""
        if i >= len(self.coord):
            raise IndexError("Index out of bounds for coordinates data.")
        # Extract x, y coordinates
        yaxis = self.coord.iloc[i]["yaxis"]
        xaxis = self.coord.iloc[i]["xaxis"]
        # Crop the image patch centered at (xaxis, yaxis) with radius r, make the square to be fixed (90,90)
        (left, upper, right, lower) = (round(xaxis - self.r), round(yaxis - self.r), round(xaxis - self.r) + round(2*self.r), round(yaxis - self.r) + round(2*self.r))
        image_patch = self.image.crop((left, upper, right, lower))
        # Get corresponding gene expression
        gene_exp_values = self.gene_exp.iloc[i, 1:]       
        # Store patch_name
        patch_name = self.gene_exp.iloc[i, 0]
        return Patch(image_patch, gene_exp_values, patch_name, is_transform)
    
    def save_all_patches(self, save_dir):
        patches = []
        for i in range(self.n_patches):
            image = self.get_patch(i).get_image()
            patches += [image]
        stacked_patches = np.stack(patches, axis=0)
        # Save to a .npy file
        np.save(f"{save_dir}/{self.slide_name}.npy", stacked_patches)

class Patch:
    def __init__(self, image_patch, gene_exp_values, patch_name, is_transform=True):
        self.image_patch = image_patch
        self.gene_exp_values = gene_exp_values
        self.patch_name = patch_name
        # Transform the image
        self.is_transform = is_transform
        if self.is_transform:
            self.image_patch = self.transform(self.image_patch)

    def transform(self, image):
        """Transforms applied to each image patch."""
        transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return transform(image)

    def show(self):
        """Displays the cropped image patch."""
        if isinstance(self.image_patch, torch.Tensor):
            image = np.transpose(self.image_patch, (1,2,0))  # Convert from (C, H, W) to (H, W, C)
        else:
            image = self.image_patch
        plt.imshow(image)
        plt.title(self.patch_name)
        plt.show()

    def get_image(self):
        """Returns the corresponding WSI image data."""
        return np.asarray(self.image_patch)
        
    def get_gene_exp(self):
        """Returns the corresponding gene expression data."""
        return self.gene_exp_values

# Adaptive Loss Weighting
class AdaptiveLossWeighting(torch.nn.Module):
    def __init__(self, loss_names=None):
        """
        Initialize adaptive loss weighting for any number of losses.
        
        Args:
            loss_names (list, optional): Names of losses to track. If None, will be initialized on first forward pass.
        """
        super().__init__()
        self.log_sigmas = torch.nn.ParameterDict()
        
        # Pre-initialize parameters if loss names are provided
        if loss_names:
            for name in loss_names:
                self.log_sigmas[name] = torch.nn.Parameter(torch.tensor(0.0))
    
    def forward(self, losses):
        """
        Apply adaptive weighting to multiple losses.
        
        Args:
            losses (dict): Dictionary of {loss_name: loss_value}
            
        Returns:
            torch.Tensor: Weighted sum of all losses
        """
        # Initialize parameters for new losses if needed
        for loss_name in losses:
            if loss_name not in self.log_sigmas:
                self.log_sigmas[loss_name] = torch.nn.Parameter(torch.tensor(0.0))
        
        total_loss = 0
        for loss_name, loss_value in losses.items():
            log_sigma = self.log_sigmas[loss_name]
            weighted_loss = loss_value / (2 * torch.exp(log_sigma)) + log_sigma
            total_loss += weighted_loss
            
        return total_loss







