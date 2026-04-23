"""
Eric_ColorCorrection - Professional color correction nodes for ComfyUI
Skin tone alignment, white balance correction, and color cast removal.
"""

from .nodes.color_correction_analyzer import NODE_CLASS_MAPPINGS as ANALYZER_NODES
from .nodes.color_correction_analyzer import NODE_DISPLAY_NAME_MAPPINGS as ANALYZER_NAMES

from .nodes.color_cast_remover import NODE_CLASS_MAPPINGS as WB_NODES
from .nodes.color_cast_remover import NODE_DISPLAY_NAME_MAPPINGS as WB_NAMES

from .nodes.skin_tone_corrector import NODE_CLASS_MAPPINGS as SKIN_NODES
from .nodes.skin_tone_corrector import NODE_DISPLAY_NAME_MAPPINGS as SKIN_NAMES

from .nodes.skin_luminance_adjust import NODE_CLASS_MAPPINGS as LUM_NODES
from .nodes.skin_luminance_adjust import NODE_DISPLAY_NAME_MAPPINGS as LUM_NAMES

from .nodes.batch_tools import NODE_CLASS_MAPPINGS as BATCH_NODES
from .nodes.batch_tools import NODE_DISPLAY_NAME_MAPPINGS as BATCH_NAMES

from .nodes.face_parsing_mask import FaceParsingSkinMask
from .nodes.human_parsing_mask import HumanParsingSkinMask

NODE_CLASS_MAPPINGS = {
    **ANALYZER_NODES,
    **WB_NODES,
    **SKIN_NODES,
    **LUM_NODES,
    **BATCH_NODES,
    "FaceParsingSkinMask": FaceParsingSkinMask,
    "HumanParsingSkinMask": HumanParsingSkinMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **ANALYZER_NAMES,
    **WB_NAMES,
    **SKIN_NAMES,
    **LUM_NAMES,
    **BATCH_NAMES,
    "FaceParsingSkinMask": "Face Parsing Skin Mask",
    "HumanParsingSkinMask": "Human Parsing Skin Mask",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
