"""Paired, state-only checkpoint selection and independent Phase 1 checks."""
import json
from pathlib import Path
from statistics import mean

from modal_train import app, image, results

eval_image = image.add_local_python_source("modal_train")


@app.function(image=eval_image, cpu=1, memory=2048, timeout=600, volumes={"/runs": results}, max_containers=15)
def score(job):
    import torch
    from sim.eval_policy import evaluate, pitched
    from sim.env import BalanceEnv
    from sim.model import CONTROL_HZ
    from sim.ppo import ActorCritic

    path, delay, seed, trials, suite = job
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ActorCritic()
    model.load_state_dict(checkpoint["model"])
    actor = model.eval().actor
    rows = []
    for label, seconds, pushes, pitch in suite:
        level = label.startswith("leveled")
        env = BalanceEnv(pitched(checkpoint["profile"], pitch, level))
        if level and env.rotation[2, 2] < 0.999999:
            raise ValueError("wrist compensation did not level the paddle")
        env.max_steps = seconds * CONTROL_HZ
        for record in evaluate(env, actor, trials, seed, pushes, [delay]):
            rows.append(dict(policy=path, scenario=label, **record))
        env.close()
    return rows


@app.local_entrypoint(name="benchmark")
def benchmark(run: str = "recovery-v2", iterations: str = "25,50,75,100", holdout: bool = False,
              trials: int = 20, seed: int = 41000):
    if not run or Path(run).name != run or run in (".", "..") or trials < 1 or seed < 0:
        raise ValueError("invalid run name, trial count or seed")
    paths = ["/root/weights/taped-1050.pt"]
    paths.extend(f"/runs/{run}/iter-{int(number)}.pt" for number in iterations.split(",") if number)
    suite = [("normal", 10, 0, 0), ("one", 10, 1, 0), ("two", 10, 2, 0)]
    if holdout:
        suite.extend([("pitch-1.5", 10, 0, -1.5), ("pitch+1.5", 10, 0, 1.5),
                      ("leveled-1.5", 10, 0, -1.5), ("leveled+1.5", 10, 0, 1.5), ("long", 60, 0, 0)])
    groups = [suite[:3], suite[3:7], suite[7:]] if holdout else [suite]
    jobs = [(path, delay, seed + offset, min(20, trials - offset), group)
            for offset in range(0, trials, 20) for path in paths for delay in range(5) for group in groups]
    rows = [row for group in score.map(jobs) for row in group]
    target = Path("outputs") / run / f"evaluation-{seed}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(suite=suite, rows=rows), indent=2))
    for path in paths:
        for label, *_ in suite:
            sample = [row for row in rows if row["policy"] == path and row["scenario"] == label]
            print(Path(path).name, label, len(sample), "trials",
                  *(f"{key}={mean(row[key] for row in sample):.4f}" for key in
                    ("is_success", "mean_mm", "rms_rad_s", "rms_rad_s2", "bad_qacc")))
