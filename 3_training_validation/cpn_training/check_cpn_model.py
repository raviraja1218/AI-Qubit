import sys
sys.path.append('../../2_model_development/cpn')
from model import CorrectedCPN

print("Checking CorrectedCPN model signature...")
import inspect
print(inspect.signature(CorrectedCPN.__init__))

# Create an instance to see what it expects
try:
    model = CorrectedCPN()
    print("Model created successfully with default parameters")
except Exception as e:
    print(f"Error: {e}")

# Try with parameters from the original implementation
print("\nTrying with known parameters...")
try:
    model = CorrectedCPN(num_node_features=8, lstm_hidden=128, lstm_layers=2)
    print("Success! Model parameters:")
    print(f"  Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
except Exception as e:
    print(f"Error: {e}")
    
# Show model structure
print("\nModel structure:")
model = CorrectedCPN(num_node_features=8, lstm_hidden=128, lstm_layers=2)
print(model)
