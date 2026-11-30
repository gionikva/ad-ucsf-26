import os
from typing import Literal
import torch
import argparse
from models.lightmedseg import LightMedSeg
from models.msr_cog import MSRCog
from utils.dataset import ADNICogDataset, ADNISegDataset
from utils.loss import LightMedSegLoss, MSRCogLoss
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
from tqdm import tqdm
from torch.profiler import profile, ProfilerActivity

def train_model(
    model: MSRCog,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs=100,
    # learning rate range initial (max) to final (min)
    lr=(2e-4, 1e-9),
    w_int=1.0,
    device="cuda",
    last_epoch=-1,
    best_val_loss=float("inf"),
    optimizer_state_dict=None,
    save_path_best="lightmedseg_best.pth",
    save_path_last="lightmedseg_last.pth",
):

    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr[0], weight_decay=0)
    if optimizer_state_dict is not None:
        optimizer.load_state_dict(optimizer_state_dict)

    criterion = MSRCogLoss(w_int=w_int)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, eta_min=lr[1], T_max=num_epochs, last_epoch=last_epoch
    )

    best_val_loss = best_val_loss

    for epoch in range(last_epoch + 1, num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}\n")

        # ==============
        # Training phase
        # ==============
        model.train()

        train_loss, train_mse, train_int = 0.0, 0.0, 0.0

        train_loop = tqdm(train_loader, desc="Train")

        for batch in train_loop:
            images = batch["mri"].to(device)
            demographics = batch["dem"].to(device)
            cogscores = batch["cog"].to(device)

            
            # with profile(activities=[ProfilerActivity.CPU],
            #     profile_memory=True, record_shapes=True, with_stack=True) as prof:
            optimizer.zero_grad(set_to_none=True)

            masks, preds = model(images, demographics)

            loss, l_mse, l_int = criterion(masks, preds, cogscores)
        

            loss.backward()
            optimizer.step()
            
            # print(prof.key_averages().table(sort_by="self_cpu_memory_usage", row_limit=25))

            # # Group by input shapes, to see which conv/interp at which resolution is costly
            # print(prof.key_averages(group_by_input_shape=True)
            #         .table(sort_by="self_cpu_memory_usage", row_limit=25))

            # Memory-over-time plot (open the HTML in a browser)    

            train_loss += loss.item()
            train_mse += l_mse.item()
            train_int += l_int.item()

            free_mem, total_mem = torch.cuda.mem_get_info()

            used_mem = (total_mem - free_mem) / 2**20
            total_mem = total_mem / 2**20

            train_loop.set_postfix(
                Tot=f"{loss.item():.3f}",
                MSE=f"{l_mse.item():.3f}",
                Int=f"{l_int.item():.3f}",
                Mem=f"{used_mem}MiB/{total_mem}MiB",
            )

        num_train_batches = len(train_loader)
        avg_train_loss = train_loss / num_train_batches
        scheduler.step()

        # ================
        # Validation phase
        # ================

        model.eval()
        val_loss, val_mse, val_int = 0.0, 0.0, 0.0

        with torch.no_grad():
            val_loop = tqdm(val_loader, desc="Val")

            for batch in val_loop:
                images = batch["mri"].to(device)
                demographics = batch["dem"].to(device)
                cogscores = batch["cog"].to(device)

                masks, preds = model(images, demographics)

                loss, l_mse, l_int = criterion(masks, preds, cogscores)

                val_loss += loss.item()
                val_mse += l_mse.item()
                val_int += l_int.item()

                val_loop.set_postfix(
                    Tot=f"{loss.item():.3f}",
                    MSE=f"{l_mse.item():.3f}",
                    Int=f"{l_int.item():.3f}",
                    Mem=f"{used_mem}MiB/{total_mem}MiB",
                )

        num_val_batches = len(val_loader)
        avg_val_loss = val_loss / num_val_batches
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Train | Tot: {avg_train_loss:.4f}\n"
            f"MSE: {train_mse / num_train_batches:.4f}\n"
            f"INT: {train_int / num_train_batches:.4f}"
        )
        print(
            f"Val | Tot: {avg_val_loss:.4f}\n"
            f"MSE: {val_mse / num_val_batches:.4f}\n"
            f"INT: {val_int / num_val_batches:.4f}"
        )

        # ==========================
        #       CHECKPOINTING
        # ==========================

        metadata = {
            "epoch": epoch,
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": avg_val_loss,
        }

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(
                f"--> Validation loss improved to {best_val_loss:.4f}. Saving checkpoint!"
            )
            model.save(save_path_best, metadata)

        model.save(save_path_last, metadata)


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-i", "--input", help="Preprocessed images path.", default="./data/images/train"
    )

    parser.add_argument(
        "-w",
        "--seg-weights",
        help="Trained segmentation backbone weights.",
        required=True,
    )

    parser.add_argument(
        "-s",
        "--input-size",
        help="Input image dimensions (4-elements: C D H W).",
        nargs=4,
        type=int,
        default=[1, 192, 192, 192],
    )

    parser.add_argument(
        "-o",
        "--output",
        help="Where to output the best and last weights.",
        default="out",
    )
    
    parser.add_argument(
        "--w-int",
        help="Mean intensity loss weight.",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "-e",
        "--epochs",
        help="Number of epochs for training/eval.",
        type=int,
        default=40,
    )
    parser.add_argument("-b", "--batch-size", help="Batch size.", type=int, default=1)

    parser.add_argument(
        "--lr-range",
        help="Learning rate range in the format max:min. Must follow Python's float format.",
        type=str,
        default="5e-4:1e-8",
    )

    parser.add_argument(
        "-r",
        "--range",
        help="Range of datapoints to train on in the format start_idx:end_idx.",
        type=str,
        default=None,
    )

    parser.add_argument(
        "-c",
        "--cogscore-range",
        help="Range of cogscores to predict in format start_idx:end_idx.",
        default="0:12",
    )

    parser.add_argument(
        "--no-demog", help="Ignore demographic data", action="store_true"
    )

    # parser.add_argument(
    #     "-d",
    #     "--downsample",
    #     help="Downsample the input features to avoid running out of memory.",
    #     action="store_true"
    # )
    # parser.add_argument(
    #     "--deep-supervision", help="Use deep supervision.", action="store_true"
    # )
    parser.add_argument(
        "-a",
        "--domain-augment",
        help="Enable domain augmentation.",
        action="store_true",
    )
    parser.add_argument(
        "--num-workers",
        help="Number of workers for the dataloader.",
        type=int,
        default=4
    )
    parser.add_argument(
        "-p",
        "--resume",
        help="Resume training from the last epoch.",
        action="store_true",
    )
    parser.add_argument("--cpu", help="Run on the cpu.", action="store_true")
    
    args = parser.parse_args()

    parsed = {}

    parsed["images_path"] = args.input
    parsed["input_size"] = args.input_size
    parsed["output_dir"] = args.output
    parsed["w_int"] = args.w_int
    parsed["seg_weights"] = args.seg_weights

    split = args.lr_range.split(":")
    parsed["lr_range"] = (float(split[0]), float(split[1]))
    # parsed["model_size"] = args.model_size
    parsed["epochs"] = args.epochs
    parsed["batch_size"] = args.batch_size
    parsed["domain_augment"] = args.domain_augment
    parsed["num_workers"] = args.num_workers
    # parsed["deep_supervision"] = args.deep_supervision
    # parsed["downsample"] = args.downsample
    parsed["resume"] = args.resume
    rng = args.range
    parsed["data_range"] = None if rng == None else [int(idx) for idx in rng.split(":")]
    cog_rng = args.cogscore_range
    parsed["cogscore_range"] = (
        None if cog_rng == None else [int(idx) for idx in cog_rng.split(":")]
    )
    parsed["no_demog"] = args.no_demog
    parsed["cpu"] = args.cpu

    return parsed


def main():
    torch.manual_seed(42)

    args = parse_arguments()

    images_path = args["images_path"]
    input_size = args["input_size"]
    output_dir = args["output_dir"]
    seg_weights = args["seg_weights"]
    w_int = args["w_int"]
    lr_range = args["lr_range"]
    epochs = args["epochs"]
    batch_size = args["batch_size"]
    domain_augment = args["domain_augment"]
    num_workers = args["num_workers"]
    # deep_supervision = args["deep_supervision"]
    # downsample = args["downsample"]
    resume = args["resume"]
    data_range = args["data_range"]
    cogscore_range = args["cogscore_range"]
    no_demog = args["no_demog"]
    run_on_cpu = args["cpu"]

    dataset = ADNICogDataset(
        split="train",
        images_path=images_path,
        test_ratio=0.1,
        range=data_range,
        domain_augment=domain_augment,
        cogscore_range=cogscore_range,
    )

    print(len(dataset))

    val_ratio = 0.2
    train_ratio = 1.0 - val_ratio

    # Train/validation split
    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, num_workers=num_workers, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, num_workers=num_workers, batch_size=batch_size, shuffle=True)

    if resume:
        last_weights_path = os.path.join(output_dir, "last.pth")
        best_weights_path = os.path.join(output_dir, "best.pth")

        checkpoint = torch.load(last_weights_path)
        model = MSRCog.load(last_weights_path)

        last_epoch = checkpoint["metadata"]["epoch"]
        best_val_loss = torch.load(best_weights_path)["metadata"]["val_loss"]
        optimizer_state_dict = checkpoint["metadata"]["optimizer_state_dict"]
    else:
        last_epoch = -1
        best_val_loss = float("inf")
        optimizer_state_dict = None

        model = MSRCog.from_seg(
            path=seg_weights,
            input_size=input_size,
            demo_size=16,
            demo_film=not no_demog,
            out_size=1,
            mgen_downsample=True,
        )

    if run_on_cpu:
        device = "cpu"
    else:
        device: Literal["cuda", "cpu"] = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(output_dir, exist_ok=True)

    train_model(
        model,
        train_loader,
        val_loader,
        num_epochs=epochs,
        device=device,
        lr=lr_range,
        w_int=w_int,
        last_epoch=last_epoch,
        optimizer_state_dict=optimizer_state_dict,
        best_val_loss=best_val_loss,
        # ce_only=True,
        save_path_best=os.path.join(output_dir, "best.pth"),
        save_path_last=os.path.join(output_dir, "last.pth"),
    )


if __name__ == "__main__":
    main()
