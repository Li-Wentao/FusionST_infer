import torch
import wandb
import torch.nn as nn
import anndata as ad
import sys
import torch.nn.functional as F
# fusionST_path = "/root/Projects/cross-modality/fusionst"
# sys.path.append(f"{fusionST_path}/")
from config import hyperparameter
from utils import ContrastiveLoss, Distillation, CrossAttentionModule

# Initialize wandb
run = wandb.init(
    config=hyperparameter,
    project=hyperparameter["project_name"],
    reinit=True,
    settings=wandb.Settings(start_method="fork"),
)
config = wandb.config

class fusionST(nn.Module):
    def __init__(self):
        super(fusionST, self).__init__()
        self.config = config
        self.gene_col = config.gene_col
        self.distill = Distillation()#.to(self.config.device)
        self.cross_attention_module = CrossAttentionModule(embed_dim=config.embeddings_dim)#.to(self.config.device)
        self.contrastive_loss_fn = ContrastiveLoss(temperature=config.temperature)#.to(self.config.device)
        self.gene_to_image_ffn = nn.Sequential(
            nn.Linear(config.embeddings_dim, config.embeddings_dim * 4),
            nn.ReLU(),
            nn.Linear(config.embeddings_dim * 4, config.embeddings_dim),
            nn.Dropout(config.dropout)
        )
        self.image_to_gene_ffn = nn.Sequential(
            nn.Linear(config.embeddings_dim, config.embeddings_dim * 4),
            nn.ReLU(),
            nn.Linear(config.embeddings_dim * 4, config.embeddings_dim),
            nn.Dropout(config.dropout)
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(2 * config.embeddings_dim, config.embeddings_dim),
            nn.ReLU(),
            nn.Linear(config.embeddings_dim, 512)
        )
    
    def get_gene_embeddings(self, adata):
        gene_embeddings = adata.X
        return gene_embeddings

    def knowledge_distillation_loss(self, images):
        loss = self.distill.forward(images)
        return loss

    def contrastive_loss(self, image_embeddings, gene_embeddings):
        # Normalize the embeddings
        image_embeddings = F.normalize(image_embeddings, dim=1)
        gene_embeddings = F.normalize(gene_embeddings, dim=1)

        # Cross-attention output: enrich each with info from the other
        image_to_gene, gene_to_image = self.cross_attention_module(image_embeddings, gene_embeddings)

        # Reduce dimensions to [batch_size, embedding_dim]
        image_emb_pooled = image_to_gene.mean(dim=1)
        gene_emb_pooled = gene_to_image.mean(dim=1)

        # Concatenate original + attended representations
        image_fused = torch.cat([image_embeddings, gene_emb_pooled], dim=-1)  # [B, 2D]
        gene_fused = torch.cat([gene_embeddings, image_emb_pooled], dim=-1)    # [B, 2D] 

        # Project fused embeddings to final contrastive space
        image_proj = F.normalize(self.fusion_proj(image_fused), dim=-1)  # [B, 512]
        gene_proj  = F.normalize(self.fusion_proj(gene_fused), dim=-1)

        # Compute contrastive loss
        loss, sim_matrix = self.contrastive_loss_fn(image_proj, gene_proj)  # With cross-attention

        # # Without cross-attention
        # loss, sim_matrix = self.contrastive_loss_fn(image_embeddings, gene_embeddings)                                            
        return loss, sim_matrix

    def bridge_loss(self, image_embeddings, gene_embeddings):
        # Normalize the embeddings
        image_embeddings = F.normalize(image_embeddings, dim=1)
        gene_embeddings = F.normalize(gene_embeddings, dim=1)
        
        # Feed-forward network
        image_to_gene = self.image_to_gene_ffn(image_embeddings)
        # gene_to_image = self.gene_to_image_ffn(gene_embeddings)

        # # Compute L2 loss
        # loss = F.mse_loss(image_to_gene, gene_embeddings) + F.mse_loss(gene_to_image, image_embeddings)
        
        # Compute L1 Loss
        loss = F.l1_loss(image_to_gene, gene_embeddings) #+ F.l1_loss(gene_to_image, image_embeddings)

        # reg_lambda = 0.01
        # l2_loss = reg_lambda * (torch.norm(image_to_gene) + torch.norm(gene_to_image))
        # loss += l2_loss
        
        return loss
