"""Main entry point for running experiments with command-line arguments."""

import argparse
import sys
from pipeline.run_gaussians import run_gaussians
from pipeline.run_gmms import run_gmms
from pipeline.run_MIs import run_MIs


def main():
    """Parse command-line arguments and run the experiment."""
    parser = argparse.ArgumentParser(
        description="Run Gaussians density ratio experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        "--experiment_type",
        type=str,
        default="Gaussians",
        help="Type of experiment (e.g., 'Gaussians', 'GMMs', 'MIs')",
    )
    
    parser.add_argument(
        "--loss_type",
        type=str,
        default="ctsmv",
        help="Loss function type (e.g., 'ctsm', 'ctsmv', 'dre-inf')",
    )
    
    parser.add_argument(
        "--dim",
        type=int,
        default=2,
        help="Dimensionality of the experiment",
    )
    
    args = parser.parse_args()
    
    print(f"Running experiment with:")
    print(f"  experiment_type: {args.experiment_type}")
    print(f"  loss_type: {args.loss_type}")
    print(f"  dim: {args.dim}")
    print()
    
    # Import config dynamically based on arguments
    try:
        config_module = f"configs.{args.experiment_type}.{args.loss_type}.dim{args.dim}d"
        exec(f"from {config_module} import get_config")
        config = eval("get_config()")
    except Exception as e:
        print(f"Error loading config: {e}")
        sys.exit(1)
    
    if args.experiment_type == "Gaussians":
        if args.loss_type in ['ctsm', 'ctsmv', 'dre_inf']:
            run_gaussians(config)
        elif args.loss_type == 'TRE':
            pass
        else:
            raise ValueError(f"Unsupported loss type: {args.loss_type}")
    elif args.experiment_type == "GMMs":
        if args.loss_type in ['ctsm', 'ctsmv', 'dre_inf']:
            run_gmms(config)
        elif args.loss_type == 'TRE':
            pass
        else:
            raise ValueError(f"Unsupported loss type: {args.loss_type}")
    elif args.experiment_type == "MIs":
        if args.loss_type in ['ctsm', 'ctsmv', 'dre_inf']:
            run_MIs(config)
        elif args.loss_type == 'TRE':
            pass
        else:
            raise ValueError(f"Unsupported loss type: {args.loss_type}")
    elif args.experiment_type == "MNIST":
        pass
    else:
        raise ValueError(f"Unsupported experiment type: {args.experiment_type}")


if __name__ == "__main__":
    main()
