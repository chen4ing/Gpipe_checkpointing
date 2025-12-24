import os
import time
import logging
import argparse
import inspect
import torch
import torch.distributed as dist
import numpy as np
from utils.fxs import wrap_operators, model_surgery
from torch.distributed.pipelining import PipelineStage

from utils.arguments import LoadConfig
from torchvision import datasets, transforms

from models import vgg19
global rank, world_size, device

def init_distributed() -> None:
    global rank, world_size, device
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group()


# Create ImageNet data loader with the specified transformations.
def get_data_loader(args: argparse.Namespace) -> torch.utils.data.DataLoader:
    traindir = os.path.join(args.dataset, 'train')
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    train_dataset = datasets.ImageFolder(
        traindir,
        transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]))

    return torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
        sampler=None,
        drop_last=True
    )


# Modified implementation from nanoGPT to deal with partitioned model.
def configure_optimizers(submod, weight_decay, learning_rate, betas):
    # start with all of the candidate parameters
    param_dict = {pn: p for pn, p in submod.named_parameters()}
    # filter out those that do not require grad
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)
    print(f"[{rank}] num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
    print(f"[{rank}] num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
    # Create AdamW optimizer and use the fused version if it is available
    use_fused = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    extra_args = dict(fused=True) if use_fused else dict()
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
    print(f"[{rank}] using fused AdamW: {use_fused}")

    return optimizer


def main():
    parser = argparse.ArgumentParser(description="Pytorch vgg19 Training")
    parser.add_argument(
        "--num-microbatches",
        type=int,
        default=32
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048
    )
    parser.add_argument(
        "--dataset",
        default="/data/imagenet",
        help="path to dataset directory"
    )
    parser.add_argument(
        "--optimizer-config",
        action=LoadConfig,
        help="path to YAML optimizer config file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="vgg19",
        help="resnet model name"
    )
    parser.add_argument(
        "--spec",
        action=LoadConfig,
        help="path to YAML pipeline partition and checkpointing spec file"
    )
    parser.add_argument(
        "--setup",
        type=str,
        default="resnet152x8",
        help="experiment setup"
    )
    args = parser.parse_args()

    # Set the random seed to ensure fisrt and last stage got the same batch.
    torch.manual_seed(332)

    # Set up distributed variable.
    init_distributed()

    # Set up model configuration.
    model = vgg19()

    # Wrap fx node to get layer-wise expression model.
    my_dict = {"features_0": 2, "features_2":2, "features_5":2, "features_7":2, "features_10":2, "features_12":2, "features_14":2, "features_16":2, 
               "features_19":2, "features_21":2, "features_23":2, "features_25":2, "features_28":2, "features_30":2, "features_32":2, "features_34":2}
    model = wrap_operators(vgg19(), my_dict)

    # Partition model into stages and apply activation checkpointing.
    model = model_surgery(
        model,
        args.spec["split_idx"],
        args.spec["checkpoint_idx"]
    )

    # Record cuda memory footprint.
    torch.cuda.memory._record_memory_history()

    # Bulid the pipeline stage on cuda{rank}.
    stage = PipelineStage(getattr(model, f"submod_{rank}"), rank, world_size, device)
    stage.submod.to(device)

    # Configure optimizer and loss function.
    optimizer = configure_optimizers(
            stage.submod, # partitioned submodule assign to this stage.
            args.weight_decay,
            args.learning_rate,
            (args.beta1, args.beta2)
    )

    def loss_fn(logits, targets):
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-1
        )
        # Small memory optimization for releasing useless outputs during training.
        stage.output_chunks.clear()
        stage.output_chunks = [torch.zeros(4) for _ in range(args.num_microbatches)]
        return loss

    # Schedule pipeline in 1F1B manner.
    schedule = torch.distributed.pipelining.ScheduleGPipe(
        stage,
        n_microbatches=args.num_microbatches,
        loss_fn=loss_fn
    )

    # Get data loader.
    train_loader = get_data_loader(args)

    # Configure the logging system
    logging.basicConfig(
        filename=f"{rank}.log", # Specify the log file name
        level=logging.INFO # Set the logging level
    )

    iteration_times = []
    # Trainning loop.
    warmup, active = 2, 6
    num_steps = warmup + active
    for k, (data, target) in enumerate(train_loader):
        if k == num_steps:
            break

        optimizer.zero_grad(set_to_none=True)

        if k >= warmup:
            begin = time.time() # time iteration

        if rank == 0:
            data = data.to(device)
            schedule.step(data)
        elif rank == world_size - 1:
            target = target.to(device)
            losses = []
            schedule.step(target=target, losses=losses)
            print(f"{k + 1}/{num_steps} loss: {sum(l.item() for l in losses)}")
        else:
            schedule.step()

        optimizer.step()

        if k >= warmup:
            torch.cuda.synchronize()
            end = time.time()
            iteration_times.append(end - begin)
        # Clear the cached outputs.
        torch.cuda.empty_cache()

    dist.destroy_process_group()

    iter_time = sum(iteration_times) / len(iteration_times)
    #logging.info(f"{args.setup} iteration time: {iter_time} seconds.")
    logging.info(f"max memory allocated: {torch.cuda.max_memory_allocated(device) / 1024 ** 3} GiB.")
    if rank == 0:
        print(iter_time)
    torch.cuda.memory._dump_snapshot(f"mem_viz_log/{rank}.pickle")


if __name__ == "__main__":
    main()
