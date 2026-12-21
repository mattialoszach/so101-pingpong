"""Run the same locked CPU trainer on Modal and persist checkpoints between calls."""
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("so101-pingpong-ppo")
results = modal.Volume.from_name("so101-pingpong-runs", create_if_missing=True)
base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglfw3")
    .uv_sync(frozen=True)
)


def with_sources(image):
    return (
        image.add_local_dir("sim", "/root/sim", ignore=["**/__pycache__/**", "**/*.pyc"])
        .add_local_dir("assets/so101", "/root/assets/so101")
        .add_local_dir("configs", "/root/configs")
    )


image = with_sources(base_image).add_local_file("weights/taped-1050.pt", "/root/weights/taped-1050.pt")


@app.function(image=image, cpu=8, memory=8192, timeout=6 * 3600, volumes={"/runs": results})
def train(name: str, profile: str, seed: int, stop_at: int, resume: bool, recovery: bool):
    command = [sys.executable, "-m", "sim.train_controller", "--output", "/runs", "--name", name,
               "--profile", f"configs/{profile}.json", "--seed", str(seed), "--stop-at", str(stop_at)]
    if resume:
        command.append("--resume")
    elif recovery:
        command.extend(["--init", "weights/taped-1050.pt", "--push-ramp", "30", "--iters", "100",
                        "--lr", "0.00005", "--save-every", "25"])
    try:
        subprocess.run(command, cwd="/root", check=True)
    finally:
        results.commit()


@app.local_entrypoint()
def main(name: str, profile: str = "taped", seed: int = 0, stop_at: int = 200, resume: bool = False,
         recovery: bool = False):
    if not resume and (Path(profile).name != profile or not Path(f"configs/{profile}.json").is_file()):
        raise ValueError("choose a profile by basename from configs/")
    train.remote(name, profile, seed, stop_at, resume, recovery)
