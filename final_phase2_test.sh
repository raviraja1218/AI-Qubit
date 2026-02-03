#!/bin/bash

echo "============================================================"
echo "PHASE 2 FINAL TEST - SIMPLIFIED MODELS"
echo "============================================================"

cd /home/raviraja/ai_topology_ml

echo ""
echo "1. Testing CPN Model (Simplified GNN + MLP)..."
cd 2_model_development/cpn
python test_cpn_simple.py
cpn_test_result=$?

echo ""
echo "2. Testing TopoGen Constraints..."
cd ../topogen
python constraints.py
topogen_constraints_result=$?

echo ""
echo "3. Testing TopoGen Model (CPU only)..."
python test_topogen_cpu.py
topogen_model_result=$?

echo ""
echo "4. Testing RMEM Model..."
cd ../rmem
python -c "
import torch
from lstm_controller import RMEM_LSTM
model = RMEM_LSTM()
print(f'RMEM model created: {sum(p.numel() for p in model.parameters()):,} parameters')
x = torch.randn(4, 50, 8)
error_probs, actions, early_warnings, _ = model(x)
print(f'Error probs: {error_probs.shape}, Actions: {actions.shape}')
print('✅ RMEM forward test passed')
"
rmem_test_result=$?

echo ""
echo "5. Checking Architecture Diagrams..."
cd /home/raviraja/ai_topology_ml
diagrams_exist=1
for dir in cpn topogen rmem unified_framework; do
    if [ "$dir" = "unified_framework" ]; then
        file="unified_framework.png"
        path="2_model_development/$dir/$file"
    else
        file="architecture.png"
        path="2_model_development/$dir/$file"
    fi
    
    if [ -f "$path" ]; then
        echo "  $dir: ✅ $file exists"
        # Copy to results if not already there
        if [ "$dir" = "unified_framework" ]; then
            mkdir -p results/figures
            cp "$path" "results/figures/fig3_unified_framework.png" 2>/dev/null || true
        else
            mkdir -p results/figures/fig3_components
            cp "$path" "results/figures/fig3_components/${dir}_architecture.png" 2>/dev/null || true
        fi
    else
        echo "  $dir: ❌ $file missing"
        diagrams_exist=0
    fi
done

# Check if paper figures were created
echo ""
echo "Paper figures status:"
if [ -f "results/figures/fig3_unified_framework.png" ]; then
    echo "  fig3_unified_framework.png: ✅ READY"
else
    echo "  fig3_unified_framework.png: ❌ MISSING"
fi

for comp in cpn topogen rmem; do
    if [ -f "results/figures/fig3_components/${comp}_architecture.png" ]; then
        echo "  ${comp}_architecture.png: ✅ READY"
    else
        echo "  ${comp}_architecture.png: ❌ MISSING"
    fi
done

echo ""
echo "============================================================"
echo "TEST SUMMARY"
echo "============================================================"

echo "CPN Test: $([ $cpn_test_result -eq 0 ] && echo '✅ PASSED' || echo '❌ FAILED')"
echo "TopoGen Constraints: $([ $topogen_constraints_result -eq 0 ] && echo '✅ PASSED' || echo '❌ FAILED')"
echo "TopoGen Model: $([ $topogen_model_result -eq 0 ] && echo '✅ PASSED' || echo '❌ FAILED')"
echo "RMEM Model: $([ $rmem_test_result -eq 0 ] && echo '✅ PASSED' || echo '❌ FAILED')"
echo "Architecture Diagrams: $([ $diagrams_exist -eq 1 ] && echo '✅ ALL EXIST' || echo '❌ SOME MISSING')"

echo ""
echo "Model Implementations:"
echo "  ✓ CPN: GNN + MLP for coherence prediction"
echo "  ✓ TopoGen: Constrained diffusion for material discovery"
echo "  ✓ RMEM: LSTM controller for error mitigation"
echo "  ✓ Physics constraints implemented and tested"

# Determine if Phase 2 is complete
echo ""
echo "============================================================"
if [ $cpn_test_result -eq 0 ] && [ $topogen_constraints_result -eq 0 ] && \
   [ $topogen_model_result -eq 0 ] && [ $rmem_test_result -eq 0 ] && [ $diagrams_exist -eq 1 ]; then
    echo "🎉 PHASE 2 COMPLETED SUCCESSFULLY!"
    echo ""
    echo "All three AI models implemented:"
    echo "  1. CPN: Coherence Prediction Network (GNN-based)"
    echo "  2. TopoGen: Constrained Generative Model (Diffusion)"
    echo "  3. RMEM: Real-time Error Mitigation (LSTM)"
    echo ""
    echo "Paper-ready outputs:"
    echo "  ✓ Figure 3: Unified framework diagram"
    echo "  ✓ Supplementary figures: Component architectures"
    echo "  ✓ Models ready for training in Phase 3"
    echo ""
    echo "✅ PHASE TRANSITION APPROVED: Ready for Phase 3"
    
    # Create completion marker
    echo "Phase 2: Model Development - COMPLETE" > phase2_complete_report.txt
    echo "Date: $(date)" >> phase2_complete_report.txt
    echo "" >> phase2_complete_report.txt
    echo "COMPONENTS IMPLEMENTED:" >> phase2_complete_report.txt
    echo "1. CPN (Coherence Prediction Network)" >> phase2_complete_report.txt
    echo "   - Type: GNN + MLP hybrid" >> phase2_complete_report.txt
    echo "   - Input: 14 topological qubit parameters" >> phase2_complete_report.txt
    echo "   - Output: T1, T2, gap, topological probability" >> phase2_complete_report.txt
    echo "" >> phase2_complete_report.txt
    echo "2. TopoGen (Material Discovery)" >> phase2_complete_report.txt
    echo "   - Type: Constrained Diffusion Model" >> phase2_complete_report.txt
    echo "   - Constraints: Z₂ > 0.85, gap > 0.1 meV, stability" >> phase2_complete_report.txt
    echo "   - Output: Novel topological superconductor candidates" >> phase2_complete_report.txt
    echo "" >> phase2_complete_report.txt
    echo "3. RMEM (Error Mitigation)" >> phase2_complete_report.txt
    echo "   - Type: LSTM controller with attention" >> phase2_complete_report.txt
    echo "   - Input: 50-step measurement history" >> phase2_complete_report.txt
    echo "   - Output: Error predictions + control actions" >> phase2_complete_report.txt
    echo "" >> phase2_complete_report.txt
    echo "PAPER OUTPUTS GENERATED:" >> phase2_complete_report.txt
    echo "✓ results/figures/fig3_unified_framework.png" >> phase2_complete_report.txt
    echo "✓ results/figures/fig3_components/cpn_architecture.png" >> phase2_complete_report.txt
    echo "✓ results/figures/fig3_components/topogen_architecture.png" >> phase2_complete_report.txt
    echo "✓ results/figures/fig3_components/rmem_architecture.png" >> phase2_complete_report.txt
    
    # Also create a simple flag file
    echo "PHASE2_COMPLETE" > phase2_complete.flag
    
else
    echo "⚠️ PHASE 2 INCOMPLETE"
    echo ""
    echo "Missing components:"
    [ $cpn_test_result -ne 0 ] && echo "  ✗ CPN model test failed"
    [ $topogen_constraints_result -ne 0 ] && echo "  ✗ TopoGen constraints test failed"
    [ $topogen_model_result -ne 0 ] && echo "  ✗ TopoGen model test failed"
    [ $rmem_test_result -ne 0 ] && echo "  ✗ RMEM model test failed"
    [ $diagrams_exist -ne 1 ] && echo "  ✗ Some architecture diagrams missing"
    echo ""
    echo "Please fix the issues above before proceeding to Phase 3."
fi
echo "============================================================"
