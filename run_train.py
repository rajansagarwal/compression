import asyncio
import numpy as np
import tinker
import wandb
from tinker import types
from datasets import load_dataset
from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("TINKER_API_KEY")

class Config:
    base_model = "Qwen/Qwen3-4B-Instruct-2507"
    batch_size = 4
    ctx_len = 512
    tgt_len = 64
    max_gist_len = 48
    last_k = 32
    lambda_init = 0.0
    lambda_max = 0.2
    lambda_warmup_steps = 200
    phase = 2

config = Config()

def lambda_coeff(step: int) -> float:
    if config.lambda_warmup_steps <= 0 or config.lambda_max <= config.lambda_init:
        return config.lambda_max
    progress = min(1.0, max(0.0, step / config.lambda_warmup_steps))
    return config.lambda_init + (config.lambda_max - config.lambda_init) * progress

async def main():
    # Initialize wandb
    wandb.init(
        project="gist-compression",
        config={
            "base_model": config.base_model,
            "batch_size": config.batch_size,
            "ctx_len": config.ctx_len,
            "tgt_len": config.tgt_len,
            "max_gist_len": config.max_gist_len,
            "last_k": config.last_k,
            "lambda_init": config.lambda_init,
            "lambda_max": config.lambda_max,
            "lambda_warmup_steps": config.lambda_warmup_steps,
            "phase": config.phase,
        },
    )

    # 1. Initialize Service
    # ---------------------------------------------------------
    service_client = tinker.ServiceClient(api_key=API_KEY)
    print(f"Initializing 3 LoRA clients on {config.base_model}...")

    # [T] Teacher: Reference model (Frozen).
    T_client = await service_client.create_lora_training_client_async(
        base_model=config.base_model, rank=32
    )

    # [G] Generator: Student model (Supervised Learning).
    G_client = await service_client.create_lora_training_client_async(
        base_model=config.base_model, rank=32
    )

    # [S] Compressor: RL Policy (PPO).
    S_client = await service_client.create_lora_training_client_async(
        base_model=config.base_model, rank=32
    )

    # Get tokenizer (shared across all since base model is same)
    tokenizer = S_client.get_tokenizer()

    # Create initial sampler for S (needs to be refreshed periodically)
    S_sampler = await S_client.save_weights_and_get_sampling_client_async(name="step_0")

    # 2. Data Loader (FineWeb-EDU Streaming)
    print("Setting up data stream...")
    hf_dataset = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
    data_iter = iter(hf_dataset)

    def get_batch():
        """Fetches raw text and slices into (C, Y) pairs."""
        batch = []
        while len(batch) < config.batch_size:
            try:
                text = next(data_iter)["text"]
                tokens = tokenizer.encode(text)
                if len(tokens) < config.ctx_len + config.tgt_len:
                    continue

                # Slice: [Context C] [Target Y]
                c_toks = tokens[:config.ctx_len]
                y_toks = tokens[config.ctx_len : config.ctx_len + config.tgt_len]
                last_k = c_toks[-config.last_k:] if len(c_toks) > config.last_k else c_toks
                batch.append((c_toks, y_toks, last_k))
            except StopIteration:
                break
        return batch

    print("Starting training loop...")

    for step in range(1000):
        batch_data = get_batch()
        if not batch_data:
            break
        lambda_len = lambda_coeff(step)

        # --- STEP A: Sample Gist (Z) from Compressor (S) ---
        s_prompt_inputs = []
        prompts_text = []

        instruction = (
            "You are a compression model.\n"
            "Given the context below, output ONLY a short, dense gist.\n"
            "- No preamble.\n"
            "- Do not say 'Okay' or 'Here is'.\n"
            "- Just output the gist text directly.\n\n"
            "Context:\n"
        )

        label_gist = tokenizer.encode("GIST:\n", add_special_tokens=False)
        label_tail = tokenizer.encode("\nLAST K TOKENS:\n", add_special_tokens=False)
        label_cont = tokenizer.encode("\nCONTINUE:\n", add_special_tokens=False)

        for c_toks, _, _ in batch_data:
            prompt_ids = (
                tokenizer.encode(instruction, add_special_tokens=False)
                + c_toks
                + tokenizer.encode("\nGist:\n", add_special_tokens=False)
            )
            s_prompt_inputs.append(types.ModelInput.from_ints(prompt_ids))
            prompts_text.append(prompt_ids)

        s_sampling_params = types.SamplingParams(
            max_tokens=config.max_gist_len,
            temperature=1.0,
        )
        
        s_sample_futures = [
            S_sampler.sample_async(
                prompt=p_input,
                sampling_params=s_sampling_params,
                num_samples=1,
            )
            for p_input in s_prompt_inputs
        ]
        s_sample_results = await asyncio.gather(*s_sample_futures)
        
        datums_T = []
        datums_G = []
        datums_G_local = []
        step_context = []

        for i, (c_toks, y_toks, last_k) in enumerate(batch_data):
            sample_result = s_sample_results[i]
            seq = sample_result.sequences[0]
            z_toks = seq.tokens
            z_logprobs = seq.logprobs

            # Teacher datum: [C][Y]
            t_input = c_toks + y_toks
            t_weights = [0.0] * len(c_toks) + [1.0] * len(y_toks)
            datums_T.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(t_input[:-1]),
                    loss_fn_inputs={
                        "target_tokens": np.array(t_input[1:], dtype=np.int64),
                        "weights": np.array(t_weights[1:], dtype=np.float32),
                    },
                )
            )

            # Generator with Z + last K context
            prefix_with_z_tokens = label_gist + z_toks + label_tail + last_k + label_cont
            g_input = prefix_with_z_tokens + y_toks
            prefix_with_z = len(prefix_with_z_tokens)
            g_weights = [0.0] * prefix_with_z + [1.0] * len(y_toks)
            datums_G.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(g_input[:-1]),
                    loss_fn_inputs={
                        "target_tokens": np.array(g_input[1:], dtype=np.int64),
                        "weights": np.array(g_weights[1:], dtype=np.float32),
                    },
                )
            )

            # Generator baseline (last K only), zero weights to avoid gradients
            prefix_lastk_tokens = label_tail + last_k + label_cont
            gl_input = prefix_lastk_tokens + y_toks
            zero_weights = np.zeros(len(gl_input) - 1, dtype=np.float32)
            datums_G_local.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(gl_input[:-1]),
                    loss_fn_inputs={
                        "target_tokens": np.array(gl_input[1:], dtype=np.int64),
                        "weights": zero_weights,
                    },
                )
            )

            prefix_lastk = len(prefix_lastk_tokens)

            step_context.append(
                {
                    "prompt": prompts_text[i],
                    "action": z_toks,
                    "pi_old": z_logprobs,
                    "prefix_with_z": prefix_with_z,
                    "prefix_last_k": prefix_lastk,
                    "last_k_len": len(last_k),
                }
            )

        future_T = await T_client.forward_backward_async(datums_T, loss_fn="cross_entropy")
        future_G_local = await G_client.forward_backward_async(
            datums_G_local, loss_fn="cross_entropy"
        )
        future_G = await G_client.forward_backward_async(datums_G, loss_fn="cross_entropy")

        result_T = await future_T
        result_G_local = await future_G_local
        result_G = await future_G

        rl_datums_S = []
        total_reward = 0.0
        batch_size_actual = len(batch_data)

        for i, (c_toks, y_toks, last_k) in enumerate(batch_data):
            out_T = result_T.loss_fn_outputs[i]
            out_G_with_z = result_G.loss_fn_outputs[i]
            out_G_local = result_G_local.loss_fn_outputs[i]

            logprobs_T = np.array(out_T["logprobs"].to_numpy(), dtype=np.float32)
            logprobs_G_with_z = np.array(out_G_with_z["logprobs"].to_numpy(), dtype=np.float32)
            logprobs_G_local = np.array(out_G_local["logprobs"].to_numpy(), dtype=np.float32)

            start_T = len(c_toks) - 1
            logprobs_y_given_c = logprobs_T[start_T:]

            z_tokens = step_context[i]["action"]
            prefix_with_z = step_context[i]["prefix_with_z"]
            prefix_last_k = step_context[i]["prefix_last_k"]

            logprobs_y_with_z = logprobs_G_with_z[prefix_with_z - 1 :]
            logprobs_y_local = logprobs_G_local[prefix_last_k - 1 :]

            if not (
                logprobs_y_given_c.shape == logprobs_y_with_z.shape == logprobs_y_local.shape
            ):
                raise ValueError(
                    "Shape mismatch for KL computation: "
                    f"T{logprobs_y_given_c.shape}, "
                    f"G_with_Z{logprobs_y_with_z.shape}, "
                    f"G_local{logprobs_y_local.shape}"
                )

            logprob_with_z = float(np.sum(logprobs_y_with_z))
            logprob_last_k = float(np.sum(logprobs_y_local))
            delta_logprob = logprob_with_z - logprob_last_k

            z_len = len(z_tokens)
            len_penalty = lambda_len * z_len
            reward = delta_logprob - len_penalty
            total_reward += reward

            kl_with_z = float(np.sum(logprobs_y_given_c - logprobs_y_with_z))
            kl_local = float(np.sum(logprobs_y_given_c - logprobs_y_local))

            if step % 10 == 0 and i == 0:
                print(f"Step {step} Example:")
                print(f"  Context: {tokenizer.decode(c_toks)}...")
                print(f"  Gist: {tokenizer.decode(z_tokens)}")
                print(f"  Target: {tokenizer.decode(y_toks)}...")
                print(
                    f"  Reward: {reward:.4f} (ΔlogP: {delta_logprob:.4f}, "
                    f"logP_with_Z: {logprob_with_z:.4f}, logP_lastK: {logprob_last_k:.4f}, "
                    f"KL_lastK: {kl_local:.4f}, KL_with_Z: {kl_with_z:.4f}, "
                    f"LenPen: {len_penalty:.4f}, λ: {lambda_len:.4f})"
                )

            wandb.log(
                {
                    "reward": reward,
                    "delta_logprob": delta_logprob,
                    "logprob_with_z": logprob_with_z,
                    "logprob_last_k": logprob_last_k,
                    "kl_with_z_sum": kl_with_z,
                    "kl_last_k_sum": kl_local,
                    "len_penalty": len_penalty,
                    "gist_len": z_len,
                    "last_k_len": len(last_k),
                    "lambda_len": lambda_len,
                    "step": step,
                }
            )

            prompt_tokens = step_context[i]["prompt"]
            z_logprobs = step_context[i]["pi_old"]

            tokens = prompt_tokens + z_tokens
            input_tokens = tokens[:-1]
            target_tokens_S = tokens[1:]

            ob_len = len(prompt_tokens) - 1
            all_logprobs = [0.0] * ob_len + list(z_logprobs)
            tail_len = len(input_tokens) - ob_len
            all_advantages = [0.0] * ob_len + [reward] * tail_len

            rl_datums_S.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(input_tokens),
            loss_fn_inputs={
                "target_tokens": np.array(target_tokens_S, dtype=np.int64),
                        "logprobs": np.array(all_logprobs, dtype=np.float32),
                        "advantages": np.array(all_advantages, dtype=np.float32),
                    },
                )
            )

        print(f"Step {step}: Avg Reward {total_reward / batch_size_actual:.4f}")

        s_fwd_future = await S_client.forward_backward_async(rl_datums_S, loss_fn="ppo")
        s_opt_future = await S_client.optim_step_async(types.AdamParams(learning_rate=1e-5))

        g_opt_future = None
        if config.phase == 2:
            g_opt_future = await G_client.optim_step_async(
                types.AdamParams(learning_rate=2e-5)
            )

        await s_fwd_future
        await s_opt_future
        if g_opt_future:
            await g_opt_future

        if step % 10 == 0:
            S_sampler = await S_client.save_weights_and_get_sampling_client_async(
                name=f"step_{step:04d}"
            )

if __name__ == "__main__":
    asyncio.run(main())