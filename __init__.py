
# -*- coding: utf-8 -*-
"""
ComfyUI-WanLightningSNRTriple (Native)
A simple, robust triple-sampling orchestrator for Wan 2.2 Lightning workflows.

Design goals:
- Keep it "Native": use ComfyUI's built-in common_ksampler three times.
- Avoid fragile internal LoRA fiddling: require three MODEL inputs pre-wired:
    1) High-noLoRA model  (for motion/structure at high noise)
    2) High+LoRA   model  (for convergence at high noise tail)
    3) Low+LoRA    model  (for details at low noise)
- Ensure step boundaries are contiguous (end_i == start_{i+1}).
- Single seed & sigma schedule continuity via start/end step routing.

Author: ChatGPT (GPT-5 Thinking)
License: MIT
"""

from .wan_triple_native import WanLightningSNRTripleNative

NODE_CLASS_MAPPINGS = {
    "WanLightningSNRTripleNative": WanLightningSNRTripleNative,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanLightningSNRTripleNative": "Wan Lightning SNR Triple (Native)",
}
