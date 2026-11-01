"""/analyst-planner: the analyst planner page (logic unchanged, in app/views/planner.py)."""
from app.components.data import dataset_selector
from app.views import planner

planner.render(dataset_selector(default="hillstrom_b"))      # planner opens on the headline experiment
