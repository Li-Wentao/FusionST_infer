hyperparameter = dict(
    project_name="fusionST_infer", # Project name
    lr=1e-4, # Default learning rate for fine-tuning
    seed=42,
    n_hvg=2000, # Default number of highly variable genes
    max_length=20000, # Default maximum sequence length
    temperature=0.5, # Default temperature for sampling
    mini_batch_size=32, # Default mini-batch size for training
    epochs=100, # Default number of epochs for fine-tuning
    n_iteration=100, # Default number of iterations for training
    schedule_ratio=0.5,  # Default rate for learning rate decay
    embeddings_dim=512, # Default embedding dimension
    device="cuda:1", # Default device
    gene_col="gene_name",
    dataset_name="", # Dataset name
    coord_dir="",
    gene_embeddings_dir="",
    image_dir="",
    # teacher_model="hf_hub:prov-gigapath/prov-gigapath",
    teacher_model="hf-hub:MahmoodLab/uni",
    student_model="vit_base_patch16_224.dino",
    # vit_small_patch16_224
    # vit_base_patch16_224 
    # vit_base_patch16_224.dino 
    # vit_base_patch16_clip_224.openai
    # vit_base_patch16_224.mae
    # convnextv2_atto.fcmae
    # convnextv2_base.fcmae # NOT WORKING
    # convnextv2_tiny.fcmae
    # hf-hub:bioptimus/H-optimus-1
    # vit_huge_patch14_224.orig_in21k # NOT WORKING
    # eva02_large_patch14_224.mim_in22k # NOT WORKING
    # eva02_base_patch14_224.mim_in22k
    # vit_base_r50_s16_224.orig_in21k
    # regnety_320.seer
    
    do_train=True, # Flag to indicate whether to do update model parameters during training
    GEPC=True,  # Gene expression modelling for cell objective
    ecs_thres=0.8,  # Elastic cell similarity objective, 0.0 to 1.0, 0.0 to disable
    dab_weight=1.0, # DAR objective weight for batch correction
    mask_ratio=0.4, # Default mask ratio
    n_bins=1024, # Default number of bins for value binning in data pre-processing
    batch_size=64, # Default batch size for fine-tuning
    layer_size=128,
    nlayers=4,
    nhead=4, # if load model, batch_size, layer_size, nlayers, nhead will be ignored
    dropout=0.2, # Default dropout rate during model fine-tuning
    save_eval_interval=5, # Default model evaluation interval
    log_interval=100, # Default log interval
    fast_transformer=False, # Default setting
    pre_norm=False, # Default setting
    amp=True,  # # Default setting: Automatic Mixed Precision
    train_ratio=0.9, # Default training ratio
)
# set_seed(config.seed)
