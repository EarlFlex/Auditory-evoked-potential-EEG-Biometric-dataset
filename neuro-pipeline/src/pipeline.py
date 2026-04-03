import os
import pandas as pd
from .load_data import load_epochs
from .features import build_dataset
from .models import train_logistic_regression, train_knn


class EEGAnalysisPipeline:
    """Orchestrate end-to-end EEG processing, feature extraction, and model training."""

    def __init__(self, config):
        # Save provided configuration and do early validation.
        self.config = config
        self.validate_config()

    def validate_config(self):
        # All required config sections must be present.
        keys = ['data', 'features', 'model', 'output']
        for k in keys:
            if k not in self.config:
                raise ValueError(f"config missing required section: {k}")

        # Optional: you can validate each sub-key here and raise clearer errors.
        print("Config validation passed")

    def run(self):
        # Load sections from config
        data_cfg = self.config['data']
        feats_cfg = self.config['features']
        model_cfg = self.config['model']
        out_cfg = self.config['output']

        print("Loading epoch data")
        open_epochs, closed_epochs = load_epochs(
            epochs_dir=data_cfg['epochs_dir'],
            open_filename=data_cfg['open_epochs'],
            closed_filename=data_cfg['closed_epochs'],
        )
        print("Epoch data loaded")

        print("Extracting PSD features")
        X, y, feature_names = build_dataset(open_epochs, closed_epochs, {
            'fmin': feats_cfg.get('fmin', 1.0),
            'fmax': feats_cfg.get('fmax', 40.0),
            'n_fft': feats_cfg.get('n_fft', 256),
            'n_overlap': feats_cfg.get('n_overlap', 128),
            'bands': {k: tuple(v) for k, v in feats_cfg.get('bands', {}).items()},
        })

        print(f"Feature extraction complete: X shape {X.shape}, y shape {y.shape}")

        print("Training Logistic Regression")
        lr_stats = train_logistic_regression(
            X, y,
            test_size=model_cfg.get('test_size', 0.2),
            random_state=model_cfg.get('random_state', 42),
            solver=model_cfg.get('logistic', {}).get('solver', 'liblinear'),
            max_iter=model_cfg.get('logistic', {}).get('max_iter', 500),
        )

        print("Training KNN")
        knn_stats = train_knn(
            X, y,
            test_size=model_cfg.get('test_size', 0.2),
            random_state=model_cfg.get('random_state', 42),
            n_neighbors=model_cfg.get('knn', {}).get('n_neighbors', 5),
        )

        # Build a summary table of results
        result_df = pd.DataFrame([
            {"model": lr_stats['name'], "test_accuracy": lr_stats['accuracy'], "cv_mean": lr_stats['cv_mean'], "cv_std": lr_stats['cv_std']},
            {"model": knn_stats['name'], "test_accuracy": knn_stats['accuracy'], "cv_mean": knn_stats['cv_mean'], "cv_std": knn_stats['cv_std']},
        ])

        # Write results to CSV (path relative to src_folder by default)
        results_path = out_cfg.get('results_csv', 'eeg_ml_results.csv')
        results_path_abs = os.path.join(os.path.dirname(os.path.dirname(__file__)), results_path) if not os.path.isabs(results_path) else results_path
        result_df.to_csv(results_path_abs, index=False)

        print(f"Saved results to {results_path_abs}")

        return {
            'logistic': lr_stats,
            'knn': knn_stats,
            'results_path': results_path_abs,
        }
