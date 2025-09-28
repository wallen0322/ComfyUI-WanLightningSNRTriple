
# -*- coding: utf-8 -*-
from typing import Tuple, Dict, Any
import inspect

try:
    from nodes import common_ksampler
except Exception as e:
    raise ImportError("ComfyUI-WanLightningSNRTriple: failed to import 'common_ksampler' from nodes.py.") from e


def _supports_kw(fn, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
        return any(p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name == name for p in sig.parameters.values())
    except Exception:
        return False


class WanLightningSNRTripleNative:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_high_base": ("MODEL",),
                "model_high_lora": ("MODEL",),
                "model_low_lora":  ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "steps_total": ("INT", {"default": 8, "min": 4, "max": 64, "step": 1}),
                "sampler_name": (["euler", "euler_ancestral", "heun", "dpmpp_2m", "dpmpp_sde", "ddim", "unipc"], {"default": "euler"}),
                "scheduler": (["simple", "karras", "exponential", "sgm_uniform"], {"default": "simple"}),
                "cfg_high_base": ("FLOAT", {"default": 3.2, "min": 0.0, "max": 20.0, "step": 0.1}),
                "cfg_high_lora": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "cfg_low_lora":  ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "split_mode": (["auto", "manual"], {"default": "auto"}),
                "split_k": ("FLOAT", {"default": 0.5, "min": 0.15, "max": 0.85, "step": 0.01}),
                "seg_alloc": (["balanced", "motion_first", "manual"], {"default": "balanced"}),
                "seg_a": ("INT", {"default": 2, "min": 1, "max": 60, "step": 1}),
                "seg_b": ("INT", {"default": 2, "min": 1, "max": 60, "step": 1}),
                "seg_c": ("INT", {"default": 4, "min": 1, "max": 60, "step": 1}),
                "seed": ("INT", {"default": 123456789, "min": 0, "max": 0x7FFFFFFF, "step": 1}),
            },
            "optional": {
                "start_step": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    CATEGORY = "Wan/Lightning"

    def _compute_segments(self, N: int, split_mode: str, split_k: float, seg_alloc: str, seg_a: int, seg_b: int, seg_c: int):
        if N < 3:
            raise ValueError("steps_total must be >= 3")
        if split_mode == "manual" or seg_alloc == "manual":
            if seg_a + seg_b + seg_c != N:
                raise ValueError(f"Manual segments must sum to steps_total. Got {seg_a}+{seg_b}+{seg_c}!={N}")
            return seg_a, seg_b, seg_c
        k = max(1, min(N-1, round(split_k * N)))
        if seg_alloc == "balanced":
            a = max(1, k // 2)
            b = max(1, k - a)
            c = N - (a + b)
        elif seg_alloc == "motion_first":
            a = max(1, min(k-1, (k*3)//4))
            b = max(1, k - a)
            c = N - (a + b)
        else:
            a = max(1, k // 2)
            b = max(1, k - a)
            c = N - (a + b)
        if a <= 0 or b <= 0 or c <= 0:
            a, b, c = max(1, min(2, N-2)), max(1, min(2, N-1)), N - (max(1, min(2, N-2)) + max(1, min(2, N-1)))
        return a, b, c

    def run(self,
            model_high_base, model_high_lora, model_low_lora,
            positive, negative, latent,
            steps_total: int, sampler_name: str, scheduler: str,
            cfg_high_base: float, cfg_high_lora: float, cfg_low_lora: float,
            split_mode: str, split_k: float, seg_alloc: str, seg_a: int, seg_b: int, seg_c: int,
            seed: int, start_step: int = 0):

        a, b, c = self._compute_segments(steps_total, split_mode, split_k, seg_alloc, seg_a, seg_b, seg_c)
        s0 = max(0, start_step)
        s1 = s0 + a
        s2 = s1 + b
        s3 = s2 + c
        s1 = min(s1, steps_total)
        s2 = min(s2, steps_total)
        s3 = min(s3, steps_total)
        if not (0 <= s0 < s1 <= s2 <= s3 <= steps_total):
            raise ValueError(f"Invalid segment boundaries: {(s0,s1,s2,s3)} with steps_total={steps_total}")

        # Detect feature support
        has_return_leftover = _supports_kw(common_ksampler, "return_with_leftover_noise")
        has_noise_kw = _supports_kw(common_ksampler, "noise")
        has_disable_noise = _supports_kw(common_ksampler, "disable_noise")
        # Debug banner in console
        print(f"[WanTripleNative] steps={steps_total} segments={a}/{b}/{c} bounds={s0,s1,s2,s3} "
              f"return_leftover={has_return_leftover} noise_kw={has_noise_kw} disable_noise={has_disable_noise}")

        # ---- PASS 1: High (no LoRA) ----
        kwargs1 = dict(denoise=1.0, start_step=s0, last_step=s1)
        if has_disable_noise:
            kwargs1["disable_noise"] = False  # add base noise
        if has_return_leftover:
            kwargs1["return_with_leftover_noise"] = True

        ret1 = common_ksampler(model_high_base, seed, steps_total, cfg_high_base,
                               sampler_name, scheduler, positive, negative, latent, **kwargs1)
        if isinstance(ret1, (list, tuple)) and len(ret1) >= 1:
            out_latent = ret1[0]
        else:
            out_latent = ret1

        leftover_noise = None
        if has_return_leftover and isinstance(ret1, (list, tuple)) and len(ret1) >= 2:
            leftover_noise = ret1[1]

        # ---- PASS 2: High (+LoRA) ----
        kwargs2 = dict(denoise=1.0, start_step=s1, last_step=s2)
        if has_disable_noise:
            kwargs2["disable_noise"] = True   # continue, do NOT re-add noise
        if has_noise_kw and leftover_noise is not None:
            kwargs2["noise"] = leftover_noise

        ret2 = common_ksampler(model_high_lora, seed, steps_total, cfg_high_lora,
                               sampler_name, scheduler, positive, negative, out_latent, **kwargs2)
        if isinstance(ret2, (list, tuple)) and len(ret2) >= 1:
            out_latent2 = ret2[0]
        else:
            out_latent2 = ret2

        leftover_noise2 = None
        if has_return_leftover and isinstance(ret2, (list, tuple)) and len(ret2) >= 2:
            leftover_noise2 = ret2[1]
        else:
            leftover_noise2 = leftover_noise  # fallback: propagate previous

        # ---- PASS 3: Low (+LoRA) ----
        kwargs3 = dict(denoise=1.0, start_step=s2, last_step=s3)
        if has_disable_noise:
            kwargs3["disable_noise"] = True
        if has_noise_kw and leftover_noise2 is not None:
            kwargs3["noise"] = leftover_noise2

        ret3 = common_ksampler(model_low_lora, seed, steps_total, cfg_low_lora,
                               sampler_name, scheduler, positive, negative, out_latent2, **kwargs3)
        if isinstance(ret3, (list, tuple)) and len(ret3) >= 1:
            out_latent3 = ret3[0]
        else:
            out_latent3 = ret3

        return (out_latent3,)

    @classmethod
    def IS_CHANGED(s, **kwargs):
        keys = ["seed", "steps_total", "sampler_name", "scheduler",
                "cfg_high_base", "cfg_high_lora", "cfg_low_lora",
                "split_mode", "split_k", "seg_alloc", "seg_a", "seg_b", "seg_c"]
        return [kwargs.get(k, None) for k in keys]

    @classmethod
    def VALIDATE_INPUTS(s, **kwargs):
        N = kwargs.get("steps_total", 8)
        if N < 3:
            return "steps_total must be >= 3"
        if kwargs.get("split_mode", "auto") == "manual" or kwargs.get("seg_alloc", "balanced") == "manual":
            a = kwargs.get("seg_a", 2); b = kwargs.get("seg_b", 2); c = kwargs.get("seg_c", 4)
            if a + b + c != N:
                return f"Manual segments must sum to steps_total ({N}). Got {a}+{b}+{c}!={N}"
        return True
