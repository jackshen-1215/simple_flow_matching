import functools
import os
import time
from typing import Dict, Iterator

from absl import logging
from absl.flags.argparse_flags import ArgumentParser

import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils
import numpy as np
import optax

from flax import linen as nn
from flax.jax_utils import replicate, unreplicate
# from flax.training import checkpoints
from flax.training.common_utils import shard

import tensorflow as tf
import tensorflow_datasets as tfds

from tqdm import tqdm

# Implementation follows Conditional Flow Matching with Optimal Transport path
# (eqs. 20–23) from "Flow Matching for Generative Modeling"
# https://arxiv.org/pdf/2210.02747 .


NUM_CLASSES = 10
IMAGE_SHAPE = (32, 32, 3)
TIME_EPS = 1e-5


class ResidualBlock(nn.Module):
    """Simple residual block: Conv -> GN -> swish -> Conv -> GN + skip."""
    features: int
    groups: int = 8

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = x

        x = nn.GroupNorm(num_groups=self.groups)(x)
        x = nn.swish(x)
        x = nn.Conv(self.features, kernel_size=(3, 3), padding="SAME")(x)

        x = nn.GroupNorm(num_groups=self.groups)(x)
        x = nn.swish(x)
        x = nn.Conv(self.features, kernel_size=(3, 3), padding="SAME")(x)

        if residual.shape[-1] != self.features:
            residual = nn.Conv(self.features, kernel_size=(1, 1), padding="SAME")(residual)

        return x + residual


class TinyCFMNet(nn.Module):
    """Bigger ConvNet for Conditional Flow Matching on CIFAR-10.
    """
    base_channels: int = 128
    num_classes: int = NUM_CLASSES

    @nn.compact
    def __call__(self, x_t: jnp.ndarray, t: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        t = jnp.asarray(t, dtype=x_t.dtype)
        if t.ndim == 1:
            t = t[:, None, None, None]
        t_channel = jnp.broadcast_to(t, x_t.shape[:-1] + (1,))

        y_one_hot = jax.nn.one_hot(y, self.num_classes, dtype=x_t.dtype)
        y_one_hot = y_one_hot[:, None, None, :]
        y_one_hot = jnp.broadcast_to(y_one_hot, x_t.shape[:-1] + (self.num_classes,))

        x_in = jnp.concatenate([x_t, t_channel, y_one_hot], axis=-1)

        x = nn.Conv(self.base_channels, kernel_size=(3, 3), padding="SAME")(x_in)

        channels_list = [
            self.base_channels,
            self.base_channels,
            self.base_channels * 2,
            self.base_channels * 2,
        ]

        for ch in channels_list:
            x = ResidualBlock(ch)(x)

        x = nn.GroupNorm(num_groups=8)(x)
        x = nn.swish(x)
        x = nn.Conv(x_t.shape[-1], kernel_size=(3, 3), padding="SAME")(x)
        return x


def build_cifar10_dataset(
    split: str,
    per_proc_batch_size: int,
    training: bool,
    seed: int,
    process_index: int,
    process_count: int,
) -> Iterator[Dict[str, np.ndarray]]:
    """Return a numpy iterator over sharded CIFAR-10 batches."""
    ds = tfds.load("cifar10", split=split, shuffle_files=training)
    ds = ds.shard(num_shards=process_count, index=process_index)

    def preprocess(example: Dict[str, tf.Tensor]) -> Dict[str, tf.Tensor]:
        image = tf.cast(example["image"], tf.float32) / 255.0
        image = image * 2.0 - 1.0  # scale to [-1, 1]
        label = tf.cast(example["label"], tf.int32)
        return {"image": image, "label": label}

    if training:
        ds = ds.shuffle(50_000, seed=seed, reshuffle_each_iteration=True).repeat()

    ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(per_proc_batch_size, drop_remainder=True)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds.as_numpy_iterator()


def psi_t(x0: jnp.ndarray, x1: jnp.ndarray, t: jnp.ndarray, sigma_min: jnp.ndarray) -> jnp.ndarray:
    # ψ_t(x₀) = (1 − (1 − σ_min) t) x₀ + t x₁, eq. (22).
    lambda_t = 1.0 - (1.0 - sigma_min) * t
    return lambda_t * x0 + t * x1


def cfm_target(x0: jnp.ndarray, x1: jnp.ndarray, sigma_min: jnp.ndarray) -> jnp.ndarray:
    # Target vector field x₁ − (1 − σ_min) x₀, eqs. (21) & (23).
    return x1 - (1.0 - sigma_min) * x0


def shard_prng_key(prng: jax.Array) -> jax.Array:
    return jax.random.split(prng, jax.local_device_count())


def save_image_grid(images: np.ndarray, path: str, num_cols: int = 10) -> None:
    images = np.asarray(images)
    images = np.clip(images, -1.0, 1.0)
    images = ((images + 1.0) * 127.5).astype(np.uint8)

    num_images = images.shape[0]
    num_cols = min(num_cols, num_images)
    num_rows = (num_images + num_cols - 1) // num_cols

    grid_h = IMAGE_SHAPE[0] * num_rows
    grid_w = IMAGE_SHAPE[1] * num_cols
    grid = np.zeros((grid_h, grid_w, IMAGE_SHAPE[2]), dtype=np.uint8)

    for idx, img in enumerate(images):
        r = idx // num_cols
        c = idx % num_cols
        grid[
            r * IMAGE_SHAPE[0] : (r + 1) * IMAGE_SHAPE[0],
            c * IMAGE_SHAPE[1] : (c + 1) * IMAGE_SHAPE[1],
        ] = img

    dirpath = os.path.dirname(path)
    if dirpath:
        tf.io.gfile.makedirs(dirpath)
    png = tf.io.encode_png(tf.convert_to_tensor(grid))
    with tf.io.gfile.GFile(path, "wb") as f:
        f.write(png.numpy())


def create_sampler(model: TinyCFMNet, num_steps: int):
    dt = 1.0 / float(num_steps)

    @jax.jit
    def sampler(params: Dict[str, jnp.ndarray], labels: jnp.ndarray, rng: jax.Array) -> jnp.ndarray:
        batch = labels.shape[0]
        x = jax.random.normal(rng, (batch,) + IMAGE_SHAPE, dtype=jnp.float32)

        def step_fn(i, x_curr):
            # Euler integration of the ODE dx/dt = v_θ(x,t,y) implied by eq. (1) in the
            # paper; we evaluate the field at fixed time t_i = i / num_steps.
            t = jnp.full((batch, 1, 1, 1), i / float(num_steps), dtype=jnp.float32)
            v = model.apply({"params": params}, x_curr, t, labels)
            return x_curr + dt * v

        x = jax.lax.fori_loop(0, num_steps, step_fn, x)
        return x

    return sampler


def main(args):
    logging.set_verbosity(logging.INFO)
    logging.set_stderrthreshold(logging.INFO)

    # Distributed initialization
    process_count_env = os.environ.get("JAX_PROCESS_COUNT")
    coordinator_address_env = os.environ.get("JAX_COORDINATOR_ADDRESS")
    try:
        should_init_dist = (
            (process_count_env is not None and int(process_count_env) > 1)
            or (coordinator_address_env is not None and len(coordinator_address_env) > 0)
        )
    except ValueError:
        should_init_dist = bool(coordinator_address_env)
    if should_init_dist:
        jax.distributed.initialize()
    tf.config.experimental.set_visible_devices([], "GPU")
    logging.info(
        "Process %d holds %d/%d devices",
        jax.process_index(),
        jax.local_device_count(),
        jax.device_count(),
    )

    local_device_count = jax.local_device_count()
    if args.per_proc_batch_size % local_device_count != 0:
        raise ValueError(
            f"--per-proc-batch-size ({args.per_proc_batch_size}) must be divisible by "
            f"jax.local_device_count() ({local_device_count})."
        )

    process_index = jax.process_index()
    process_count = jax.process_count()

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)

    model = TinyCFMNet()
    dummy_x = jnp.zeros((1,) + IMAGE_SHAPE, dtype=jnp.float32)
    dummy_t = jnp.zeros((1, 1, 1, 1), dtype=jnp.float32)
    dummy_y = jnp.zeros((1,), dtype=jnp.int32)
    params = model.init(init_rng, dummy_x, dummy_t, dummy_y)["params"]

    optimizer = optax.adam(args.learning_rate)
    opt_state = optimizer.init(params)

    params_repl = replicate(params)
    opt_state_repl = replicate(opt_state)

    sigma_min = jnp.array(args.sigma_min, dtype=jnp.float32)

    @functools.partial(jax.pmap, axis_name="batch")
    def train_step(
        params: Dict[str, jnp.ndarray],
        opt_state: optax.OptState,
        rng: jax.Array,
        batch: Dict[str, jnp.ndarray],
    ):
        rng_t, rng_x0 = jax.random.split(rng)
        # Sample t ~ Uniform(0, 1−ε); the paper samples t ∈ [0, 1], while we keep a
        # tiny margin (ε = 1e-5) to avoid evaluating logits exactly at t = 1 for
        # numerical stability during ψ_t and the loss.
        t = jax.random.uniform(rng_t, (batch["image"].shape[0], 1, 1, 1), minval=0.0, maxval=1.0 - TIME_EPS)
        x0 = jax.random.normal(rng_x0, batch["image"].shape)
        x_t = psi_t(x0, batch["image"], t, sigma_min)
        v_tar = cfm_target(x0, batch["image"], sigma_min)

        def loss_fn(p):
            v_pred = model.apply({"params": p}, x_t, t, batch["label"])
            # Conditional Flow Matching loss (eq. 23) as mean squared error.
            return jnp.mean((v_pred - v_tar) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        loss = jax.lax.pmean(loss, axis_name="batch")
        grads = jax.lax.pmean(grads, axis_name="batch")

        updates, opt_state_new = optimizer.update(grads, opt_state, params)
        params_new = optax.apply_updates(params, updates)
        return params_new, opt_state_new, loss

    train_iter = build_cifar10_dataset(
        split="train",
        per_proc_batch_size=args.per_proc_batch_size,
        training=True,
        seed=args.seed,
        process_index=process_index,
        process_count=process_count,
    )

    if args.workdir:
        tf.io.gfile.makedirs(args.workdir)
    if args.sample_dir:
        tf.io.gfile.makedirs(args.sample_dir)

    # Sync barrier
    multihost_utils.sync_global_devices("dataset_ready")

    sampler = create_sampler(model, args.num_sample_steps)

    if process_index == 0:
        pbar = tqdm(total=args.num_steps, desc="Training")
    else:
        pbar = None

    for step in range(1, args.num_steps + 1):
        batch_np = next(train_iter)
        batch = {
            "image": shard(jnp.asarray(batch_np["image"], dtype=jnp.float32)),
            "label": shard(jnp.asarray(batch_np["label"], dtype=jnp.int32)),
        }

        rng, step_rng = jax.random.split(rng)
        per_device_rng = shard_prng_key(step_rng)

        params_repl, opt_state_repl, loss = train_step(params_repl, opt_state_repl, per_device_rng, batch)
        loss_value = float(jax.device_get(loss)[0])

        if process_index == 0:
            if pbar is not None:
                pbar.set_postfix({"loss": f"{loss_value:.4f}"})
                pbar.update(1)
            if step % args.log_every == 0:
                logging.info("step=%d loss=%.6f", step, loss_value)

        if args.sample_every > 0 and step % args.sample_every == 0:
            multihost_utils.sync_global_devices(f"sample_{step}_barrier")
            if process_index == 0 and args.sample_dir:
                params_single = unreplicate(params_repl)
                sample_labels = jnp.repeat(jnp.arange(NUM_CLASSES, dtype=jnp.int32), 10)
                rng, sample_rng = jax.random.split(rng)
                samples = sampler(params_single, sample_labels, sample_rng)
                save_path = os.path.join(args.sample_dir, f"step_{step:06d}.png")
                save_image_grid(np.array(samples), save_path, num_cols=10)
            multihost_utils.sync_global_devices(f"sample_{step}_done")

        # Checkpoint saving
        # if False and args.workdir and step % args.checkpoint_every == 0:
        #     multihost_utils.sync_global_devices(f"ckpt_{step}_barrier")
        #     if process_index == 0:
        #         pass
        #         checkpoints.save_checkpoint(
        #             ckpt_dir=args.workdir,
        #             target={"params": unreplicate(params_repl), "opt_state": unreplicate(opt_state_repl)},
        #             step=step,
        #             overwrite=True,
        #         )
        #     multihost_utils.sync_global_devices(f"ckpt_{step}_done")

    multihost_utils.sync_global_devices("training_complete")
    if pbar is not None:
        pbar.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--per-proc-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--sigma-min", type=float, default=0.01)
    parser.add_argument("--num-sample-steps", type=int, default=50)
    parser.add_argument("--sample-every", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--workdir", type=str, default="")
    parser.add_argument("--sample-dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)