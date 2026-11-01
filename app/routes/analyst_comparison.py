"""/analyst-comparison: the analyst comparison page (logic unchanged, in app/views/comparison.py)."""
from app.components.data import dataset_selector
from app.views import comparison

comparison.render(dataset_selector())
