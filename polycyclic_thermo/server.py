from fastapi import FastAPI
from pydantic import BaseModel
import logging
from pathlib import Path

from rdkit import Chem
import torch

from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.models.utils import load_model

from custom_featurizer import AtomFeaturizer, BondFeaturizer

logger = logging.getLogger(__name__)

app = FastAPI()

models_s298_cp = None
models_hf298 = None
f_molgraph = None


def _load_ensemble(model_dir: Path):
    model_paths = sorted(list(model_dir.rglob("*.pt")))
    if not model_paths:
        raise FileNotFoundError(f"No model files found in {model_dir}")
    loaded = [load_model(path) for path in model_paths]
    logger.info(f"Loaded {len(loaded)} models from {model_dir}")
    return loaded


def _ensemble_predict(models, bmg: BatchMolGraph) -> list[float]:
    preds = []
    for model in models:
        model.eval()
        preds.append(model(bmg))
    mean_pred = torch.stack(preds).mean(dim=0)
    return mean_pred.detach().cpu().reshape(-1).tolist()


@app.on_event("startup")
def load_models_on_startup():
    global models_s298_cp, models_hf298, f_molgraph

    logger.info("Loading featurizers...")
    f_atom = AtomFeaturizer()
    f_bond = BondFeaturizer()
    f_molgraph = SimpleMoleculeMolGraphFeaturizer(
        atom_featurizer=f_atom, bond_featurizer=f_bond
    )

    logger.info("Loading hf298 models...")
    models_hf298 = _load_ensemble(Path("./converted_models/hf298/"))

    logger.info("Loading s298_cp models...")
    models_s298_cp = _load_ensemble(Path("./converted_models/s298_cp/"))


class PredictionRequest(BaseModel):
    smiles: str


class PredictionResponse(BaseModel):
    smiles: str
    prediction: list[float]


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    try:
        mol = Chem.MolFromSmiles(req.smiles)
        if mol is None:
            return {"error": f"Invalid SMILES: {req.smiles}"}

        mg = f_molgraph(mol)
        bmg = BatchMolGraph([mg])

        with torch.no_grad():
            hf_pred = _ensemble_predict(models_hf298, bmg)
            s298_cp_pred = _ensemble_predict(models_s298_cp, bmg)

        return {
            "smiles": req.smiles,
            "prediction": hf_pred + s298_cp_pred
        }

    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        return {"error": str(e)}


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": (models_hf298 is not None and models_s298_cp is not None),
        "num_hf298_models": len(models_hf298) if models_hf298 is not None else 0,
        "num_s298_cp_models": len(models_s298_cp) if models_s298_cp is not None else 0,
    }


@app.get("/")
def root():
    return {
        "service": "Grambow Thermo Predictor",
        "DOI": "Couldn't find it. But see this PR: https://github.com/ReactionMechanismGenerator/RMG-database/pull/351.",
        "endpoints": {
            "GET /health": "Health check",
            "POST /predict": "Make prediction for a single molecule",
            "POST /predict_batch": "Make predictions for multiple molecules"
        }
    }