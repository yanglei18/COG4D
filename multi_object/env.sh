# Sourced by the isolated model workers.
export SAM4D_MAIN_PYTHON=/opt/main/bin/python
export SAM4D_SAM3D_PYTHON=/opt/sam3d/bin/python
export SAM4D_SAM3_PYTHON="$SAM4D_SAM3D_PYTHON"
export SAM4D_MODEL_ROOT=/opt/backend/data/models
export SAM4D_PI3X_CKPT="$SAM4D_MODEL_ROOT/pi3/model_pi3x.safetensors"
export SAM4D_SAM3_CKPT="$SAM4D_MODEL_ROOT/sam3/sam3.pt"
export SAM4D_MAST3R_CKPT="$SAM4D_MODEL_ROOT/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
export SAM4D_SAM3_LD_LIBRARY_PATH=/opt/sam3d/lib:/opt/sam3d/lib/python3.11/site-packages/nvidia/nvjitlink/lib:/opt/sam3d/lib/python3.11/site-packages/nvidia/cusparse/lib
