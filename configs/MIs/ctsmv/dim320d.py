import ml_collections
import torch

def get_config():
    config = ml_collections.ConfigDict()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Experiment settings
    config.experiment_name = "MIs_ctsmv_320d"
    config.experiment_type = "MIs"
    config.seed = 42
    
    # Dataset
    config.dataset_name = "MIs"
    config.dim = 320
    
    # Probability path
    config.prob_path_name = "one_vp"
    
    # Model and path
    config.model_name = "toy_MI_net_full"
    
    # Loss
    config.loss_name = "ctsmv"
    
    # Training settings
    config.batch_size = 256
    config.n_iter = 400000
    config.lr = 1e-3
    config.factor = 1.0
    config.eps1 = 0.0
    config.eps2 = 1e-5
    config.eps_factor = 1.0 - config.eps1 - config.eps2
    config.log_freq = 100
    
    # Evaluation settings
    config.eval_freq = 8000
    config.n_eval_samples = 10000
    config.rtol = 1e-6
    config.atol = 1e-6
    
    return config