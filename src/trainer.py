import traceback

from denoising_diffusion_pytorch import Trainer

def train_ddpm(diffusion, config, train_folder, save_folder) -> bool:

    trainer = None

    try:
        trainer = Trainer(
            diffusion_model=diffusion,
            folder=train_folder,
            train_batch_size=config["training"]["batch_size"],
            train_lr=config["training"]["lr"],
            train_num_steps=config["training"]["train_num_steps"],
            gradient_accumulate_every=config["training"]["gradient_accumulate_every"],
            ema_decay=config["training"]["ema_decay"],
            amp=config["training"]["amp"],
            calculate_fid=config["training"]["calculate_fid"],
            save_and_sample_every=config["training"]["save_and_sample_every"],
            results_folder=save_folder
        )

        print("Starting training...")

        trainer.train()

        return True

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"\n[ERROR] GPU Out of Memory on train folder {train_folder}.")
            print("Skipping to next size.")

        else:
            print(f"\n[ERROR] Pytorch RuntimeError on train folder {train_folder}: {e}")
            traceback.print_exc()

        return False

    except Exception as e:
        print(f"\n[CRITICAL ERROR] Unexpected failure on train folder {train_folder}: {e}")
        traceback.print_exc()

        return False

    finally:
        if trainer is not None:
            trainer.accelerator.free_memory()
            del trainer
            