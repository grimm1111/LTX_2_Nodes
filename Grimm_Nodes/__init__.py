from .Grimm_Sigmas_Start import NODE_CLASS_MAPPINGS as _NCM3
from .Grimm_Sigmas_Start import NODE_DISPLAY_NAME_MAPPINGS as _NDM3

from .Grimm_Video_Preprocessor import NODE_CLASS_MAPPINGS as _NCM4
from .Grimm_Video_Preprocessor import NODE_DISPLAY_NAME_MAPPINGS as _NDM4

NODE_CLASS_MAPPINGS.update(_NCM3)
NODE_CLASS_MAPPINGS.update(_NCM4)

NODE_DISPLAY_NAME_MAPPINGS.update(_NDM3)
NODE_DISPLAY_NAME_MAPPINGS.update(_NDM4)


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]





