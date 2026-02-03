import sys
sys.path.append('../../2_model_development/cpn')
from model import CorrectedCPN

print("Checking CorrectedCPN model signature...")
import inspect
print(inspect.signature(CorrectedCPN.__init__))
