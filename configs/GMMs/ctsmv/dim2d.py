import ml_collections
import torch

def get_config():
    config = ml_collections.ConfigDict()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Experiment settings
    config.experiment_name = "gmms_ctsmv_2d"
    config.experiment_type = "GMMs"
    config.seed = 42
    
    # Dataset
    config.dataset_name = "two_sided_gmms"
    config.dim = 2
    config.k = 1.0
    
    # Probability path
    config.prob_path_name = "two_sb"
    
    # Model and path
    config.model_name = "toy_full_time_score_net"
    config.hidden_dim = 256
    
    # Loss
    config.loss_name = "ctsmv"
    
    # Training settings
    config.batch_size = 256
    config.n_iter = 20000
    config.lr = 1e-3
    config.factor = 1.0
    config.two_sb_var = 2.0
    config.eps1 = 1e-5
    config.eps2 = 1e-5
    config.eps_factor = 1.0 - config.eps1 - config.eps2
    config.log_freq = 100
    
    # Evaluation settings
    config.eval_freq = 1000
    config.n_eval_samples = 10000
    config.rtol = 1e-6
    config.atol = 1e-6
    
    return config