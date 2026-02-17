# Grimm_Sigmas_Start.py
# Minimal SIGMAS start-step slicer for ComfyUI (classic node API)

import torch


class GrimmSigmasStart:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sigmas": ("SIGMAS",),
                "start_step": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas_out",)
    FUNCTION = "slice_sigmas"
    CATEGORY = "sampling/custom_sampling/schedulers"

    def slice_sigmas(self, sigmas, start_step):
        # sigmas should be a 1D torch tensor of length steps+1
        if not isinstance(sigmas, torch.Tensor):
            raise TypeError(f"[GrimmSigmasStart] Expected torch.Tensor for sigmas, got {type(sigmas)}")

        if sigmas.ndim != 1:
            raise ValueError(f"[GrimmSigmasStart] Expected 1D sigmas tensor, got shape {tuple(sigmas.shape)}")

        n = sigmas.shape[0]
        if n < 2:
            return (sigmas,)

        s = int(start_step)
        if s < 0:
            s = 0
        if s > n - 2:
            s = n - 2

        sigmas_out = sigmas[s:]
        if sigmas_out.shape[0] < 2:
            sigmas_out = sigmas[-2:]

        return (sigmas_out,)


NODE_CLASS_MAPPINGS = {
    "GrimmSigmasStart": GrimmSigmasStart
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GrimmSigmasStart": "Grimm Sigmas Start"
}


