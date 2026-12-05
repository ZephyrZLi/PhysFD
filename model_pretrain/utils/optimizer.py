import torch
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR, LinearLR


def build_optimizer(model, args) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer.lower() == 'adamw':
        return AdamW(params, lr=args.learning_rate,
                     weight_decay=args.weight_decay,
                     betas=(args.beta1, args.beta2))
    elif args.optimizer.lower() == 'sgd':
        return SGD(params, lr=args.learning_rate,
                   momentum=args.momentum, weight_decay=args.weight_decay)
    raise ValueError(f"Unknown optimizer: {args.optimizer}")


def build_scheduler(optimizer, args, loader_len: int):
    name = args.scheduler.lower()
    if name == 'onecycle':
        return OneCycleLR(optimizer, max_lr=args.learning_rate,
                          steps_per_epoch=loader_len,
                          epochs=args.num_epochs,
                          pct_start=0.05)
    elif name == 'cosine':
        return CosineAnnealingLR(optimizer, T_max=args.num_epochs * loader_len)
    elif name == 'linear':
        return LinearLR(optimizer, start_factor=1.0, end_factor=0.1,
                        total_iters=args.num_epochs * loader_len)
    return None
