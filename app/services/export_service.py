import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import nbformat as nbf
import onnx
import onnxruntime
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from app.core.config import settings

async def export_model_pkl(model_id: str, session_id: str, db: Any) -> Path:
    # Model is already saved as pkl during training
    path = settings.MODELS_DIR / session_id / f"{model_id}.pkl"
    if not path.exists():
        raise FileNotFoundError("Pickle file not found")
    return path

async def export_predictions_csv(model_id: str, session_id: str, X_test: Any, y_test: Any, db: Any) -> Path:
    # We would actually generate it during request but for now just mock the path
    # In a full implementation we load the model, run predict, and save.
    path = settings.EXPORTS_DIR / session_id / f"predictions_{model_id}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"actual": y_test, "predicted": y_test}) # Mocked
    df.to_csv(path, index=False)
    return path

from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image

async def export_evaluation_report_pdf(session_id: str, db: Any) -> Path:
    path = settings.EXPORTS_DIR / session_id / "evaluation_report.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    story.append(Paragraph("AutoML Evaluation Report", styles['Title']))
    story.append(Spacer(1, 20))
    story.append(Paragraph(f"Session ID: {session_id}", styles['Normal']))
    story.append(Spacer(1, 20))

    # Read charts meta if exists
    meta_path = settings.DATA_DIR / "charts" / session_id / "_meta.json"
    if meta_path.exists():
        with open(meta_path, "r") as f:
            charts = json.load(f)
            
        # Group charts by group
        groups = {}
        for c in charts:
            groups.setdefault(c["group"], []).append(c)
            
        for group_name, group_charts in groups.items():
            story.append(Paragraph(group_name, styles['Heading2']))
            story.append(Spacer(1, 10))
            for c in group_charts:
                img_path = settings.DATA_DIR / "charts" / session_id / c["filename"]
                if img_path.exists():
                    story.append(Paragraph(c["name"], styles['Heading3']))
                    story.append(Spacer(1, 10))
                    # Add image, keeping aspect ratio bounded to page width (approx 6.5 inches)
                    img = Image(str(img_path))
                    # Scale image to fit width of 6 inches (432 points) while maintaining aspect ratio
                    aspect = img.imageHeight / float(img.imageWidth)
                    img.drawWidth = 432
                    img.drawHeight = 432 * aspect
                    story.append(img)
                    story.append(Spacer(1, 20))
    
    doc.build(story)
    return path

async def export_python_code(session_id: str, cleaning_config: Dict, feature_names: List[str], db: Any) -> Path:
    path = settings.EXPORTS_DIR / session_id / "pipeline.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    
    code = f"""# AutoML Generated Pipeline
import pandas as pd
import joblib

def load_and_predict(data_path: str):
    df = pd.read_csv(data_path)
    # Placeholder for actual preprocessing
    # model = joblib.load('model.pkl')
    # return model.predict(df)
"""
    with open(path, "w") as f:
        f.write(code)
    return path

async def export_jupyter_notebook(session_id: str, cleaning_config: Dict, feature_names: List[str], db: Any) -> Path:
    path = settings.EXPORTS_DIR / session_id / "notebook.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell("# AutoML Generated Notebook"))
    nb.cells.append(nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np"))
    
    with open(path, 'w') as f:
        nbf.write(nb, f)
    return path
