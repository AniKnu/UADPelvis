"""UADPelvis: unsupervised anomaly detection in female pelvic MRI with a residual VAE."""

from .model import ResVAE, load_model
from .postprocessing import PostProcConfig, anomaly_map, anomaly_map_volume

__version__ = "1.0.0"
__all__ = ["ResVAE", "load_model", "PostProcConfig", "anomaly_map", "anomaly_map_volume"]
