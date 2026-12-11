"""
Gemeinsame Konfigurationsdatei fuer beide ML-Projekte
Projekt 1: NHANES DirectChol Regression
Projekt 2: EMNIST Buchstaben Klassifikation
"""

from pathlib import Path
from dataclasses import dataclass

@dataclass
class Config:
    """Konfigurationsklasse fuer beide Projekte"""
    
    base_path: Path = Path(__file__).resolve().parent
    random_state: int = 42
    
    # Projekt 1: Regression
    p1_data: Path = base_path / "projekt1" / "data" / "project_1_train.csv"
    p1_test_size: float = 0.2
    p1_cv_folds: int = 5
    p1_models_dir: Path = base_path / "projekt1" / "models"
    p1_plots_dir: Path = base_path / "projekt1" / "plots"
    p1_results_dir: Path = base_path / "projekt1" / "results"
    
    # Projekt 2: Klassifikation
    p2_data: Path = base_path / "projekt2" / "data" / "projekt2_train.csv"
    p2_test_size: float = 0.2
    p2_val_size: float = 0.2
    p2_models_dir: Path = base_path / "projekt2" / "models"
    p2_plots_dir: Path = base_path / "projekt2" / "plots"
    p2_results_dir: Path = base_path / "projekt2" / "results"
    
    def __post_init__(self):
        """Erstellt alle Verzeichnisse"""
        self.p1_models_dir.mkdir(exist_ok=True, parents=True)
        self.p1_plots_dir.mkdir(exist_ok=True, parents=True)
        self.p1_results_dir.mkdir(exist_ok=True, parents=True)
        self.p2_models_dir.mkdir(exist_ok=True, parents=True)
        self.p2_plots_dir.mkdir(exist_ok=True, parents=True)
        self.p2_results_dir.mkdir(exist_ok=True, parents=True)