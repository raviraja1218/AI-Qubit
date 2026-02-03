# AI TOPOLOGY ML PROJECT STRUCTURE

## Root: ~/projects/ai_topology_ml/

### Phase Directories
1_data_curation/       # Phase 1: Data collection and processing
2_model_development/   # Phase 2: Model architecture implementation
3_training_validation/ # Phase 3: Training and results generation
4_integration_testing/ # Phase 4: System integration and benchmarks
5_paper_preparation/   # Phase 5: Manuscript and supplementary materials

### Core Directories
data/                  # Symlink to ~/Research/Datasets/Topological_Qubits/
results/              # All outputs (figures, tables, models)
  ├── figures/        # Publication figures
  ├── tables/         # Publication tables
  └── models/         # Trained model weights
models/               # Model implementations (code)

### Environment
Conda Environment: qubittopoai
Python: 3.10
