"""Render a saved controller on Modal without interrupting the headless trainer."""
from pathlib import Path

import modal

from modal_train import base_image, results, with_sources

app = modal.App("so101-pingpong-snapshots")
image = with_sources(
    base_image.apt_install("libosmesa6")
    .run_commands("/.uv/uv pip install --python /.uv/.venv/bin/python pillow==11.3.0")
    .env({"MUJOCO_GL": "osmesa"})
    .add_local_python_source("modal_train")
)


@app.function(image=image, cpu=2, memory=4096, timeout=240,
              volumes={"/runs": results.with_mount_options(read_only=True)})
def render(name: str, seed: int):
    from sim.snapshots import snapshots

    return snapshots(Path("/runs") / name / "last.pt", seed)


@app.local_entrypoint()
def main(name: str = "taped-seed0", seed: int = 10000):
    if not name or Path(name).name != name or name == "..":
        raise ValueError("expected a single run name")
    iteration, images = render.remote(name, seed)
    folder = Path("outputs/snapshots") / name / f"{iteration}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    for filename, data in images.items():
        (folder / filename).write_bytes(data)
        print(folder / filename)
