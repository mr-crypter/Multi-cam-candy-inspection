import importlib

MODULES = [
    'src.pipeline.main',
    'src.sync.frame_sync',
    'src.detector.yolo_detector',
    'src.embedder.embedder',
    'src.tracker.tracker',
    'src.calib.calibration',
    'src.geometry.triangulate',
    'src.association.global_association',
    'src.classifier.model',
    'src.classifier.train',
    'src.io.exporter',
    'src.viz.overlays',
    'src.utils.utils',
]


def test_imports():
    for m in MODULES:
        importlib.import_module(m)
