"""/analyst-explorer: the analyst explorer page (logic unchanged, in app/views/explorer.py)."""
from app.components.data import dataset_selector
from app.views import explorer

explorer.render(dataset_selector())
