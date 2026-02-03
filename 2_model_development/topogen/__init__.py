"""
TopoGen model exports for consistent imports
"""
from .diffusion_model import *
# Create alias if class has different name
import sys
import inspect

# Dynamically find the main diffusion model class
module = sys.modules[__name__]
for name, obj in inspect.getmembers(sys.modules['.'.join(__name__.split('.')[:-1]) + '.diffusion_model']):
    if inspect.isclass(obj) and ('Diffusion' in name or 'Model' in name):
        setattr(module, 'SimpleDiffusionModel', obj)
        setattr(module, 'DiffusionModel', obj)
        setattr(module, 'TopoGenModel', obj)
        break

__all__ = ['SimpleDiffusionModel', 'DiffusionModel', 'TopoGenModel']
