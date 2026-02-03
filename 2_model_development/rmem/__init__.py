"""
RMEM model exports for consistent imports
"""
from .lstm_controller import *
# Create alias if class has different name
import sys
import inspect

# Dynamically find the main LSTM controller class
module = sys.modules[__name__]
for name, obj in inspect.getmembers(sys.modules['.'.join(__name__.split('.')[:-1]) + '.lstm_controller']):
    if inspect.isclass(obj) and ('LSTM' in name or 'Controller' in name):
        setattr(module, 'LSTMController', obj)
        setattr(module, 'RMEMController', obj)
        setattr(module, 'LSTMModel', obj)
        break

__all__ = ['LSTMController', 'RMEMController', 'LSTMModel']
