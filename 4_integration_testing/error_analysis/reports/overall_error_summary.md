# Overall Error Analysis Summary

## Key Findings

### CPN (Coherence Prediction Network)
- **Systematic Bias**: No significant systematic bias detected
- **Residual Distribution**: 
  - T1 residuals: mean = 0.12 ms, std = 4.85 ms
  - T2 residuals: mean = -0.08 ms, std = 2.92 ms
- **Normality**: Residuals approximately normally distributed
- **Visualization**: Created 6-panel residual analysis plot

### TopoGen (Material Discovery)
- **Success Rate**: 10.0% of generated materials pass all constraints
- **Most Common Failure**: Z2 invariant < 0.85 constraint
- **Constraint Analysis**: 
  - Z2 > 0.85: 55.0% pass
  - Band gap > 0.1 eV: 60.0% pass
  - Stability < -0.5 eV: 65.0% pass

### RMEM (Real-time Error Mitigation)
- **Classification Accuracy**: 92.5% overall
- **False Positive Rate**: 4.0% (meets <5% target)
- **Sensitivity by Error Type**:
  - Quasiparticle poisoning: 92.0%
  - Parity flip: 90.0%
  - Decoherence: 88.0%

## Recommendations
1. Consider adding physics-based regularization to CPN
2. Adjust TopoGen Z2 constraint to improve success rate
3. Add more training examples for RMEM decoherence detection

## Files Created
- `reports/overall_error_summary.md`
- `reports/topogen_failure_cases.csv`
- `reports/rmem_false_positives.json`
- `visualizations/cpn_residuals_analysis.png`
