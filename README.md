# AI-PIE Copilot: ML + LLM Agent for Semiconductor Yield Prediction & OCAP

A proof-of-concept system implementing a "dual-loop" architecture for semiconductor manufacturing:

- **ML Perception Layer**: Trains XGBoost on UCI SECOM data to predict wafer yield and identify root-cause sensors via feature importance analysis
- **LLM Agent Decision Layer**: Receives top anomalous sensor IDs, retrieves equipment/SOP documentation from a ChromaDB vector knowledge base (RAG), and generates structured OCAP (Out-of-Control Action Plan) reports

## Project Structure

```
pie/
├── README.md
├── config.yaml                    # Central configuration
├── requirements.txt               # Python dependencies
├── scripts/
│   ├── download_data.py           # Download SECOM dataset from UCI
│   └── build_knowledge_base.py    # Build ChromaDB sensor knowledge base
├── src/
│   ├── data_loader.py             # SECOM data parsing
│   ├── preprocessing.py           # NaN handling, feature selection, SMOTE
│   ├── modeling.py                # XGBoost training, grid search, evaluation
│   ├── rca.py                     # Top-K sensor extraction for root cause
│   ├── knowledge_base.py          # Synthetic sensor metadata + ChromaDB
│   ├── agent.py                   # LangChain agent for OCAP generation
│   └── utils.py                   # Config, logging, timing helpers
├── notebooks/
│   ├── 01_ml_pipeline.ipynb       # Phase 1+2: Data engineering + ML + RCA
│   └── 02_agent_demo.ipynb        # Phase 3: RAG retrieval + OCAP generation
├── data/raw/                      # SECOM dataset files
├── chroma_db/                     # Persisted ChromaDB vector store
└── outputs/
    ├── models/                    # Trained model (.pkl)
    ├── reports/                   # Generated OCAP reports (.md)
    ├── figures/                   # Plots and visualizations
    └── metrics/                   # JSON metrics and RCA results
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Data

```bash
python scripts/download_data.py
```

This fetches the UCI SECOM dataset (1567 wafers, 590 sensors) and extracts it to `data/raw/`.

### 3. Build Knowledge Base

```bash
python scripts/build_knowledge_base.py
```

Generates synthetic semiconductor sensor metadata for all 590 features across 10 process modules (Etch, Deposition, Lithography, CMP, Thermal, etc.), embeds with `sentence-transformers/all-MiniLM-L6-v2`, and stores in ChromaDB.

### 4. Run ML Pipeline

Open and run `notebooks/01_ml_pipeline.ipynb` in Jupyter, or execute:

```python
# Equivalent script-based run
python -c "
from src.data_loader import load_secom_data, load_secom_labels, merge_features_labels
from src.preprocessing import drop_high_nan_columns, prepare_data
from src.modeling import grid_search_xgboost, train_xgboost_with_smote, evaluate_model, get_feature_importances
from src.rca import get_top_sensors, save_rca_results
# ... (see notebook for full pipeline)
"
```

### 5. Generate OCAP Report

Open and run `notebooks/02_agent_demo.ipynb` in Jupyter. Requires an Anthropic API key.

## Key Results

| Metric | Value | Notes |
|--------|-------|-------|
| Dataset | 1,567 wafers, 590 sensors | 6.6% fail rate (104 fails) |
| Features after preprocessing | 50 (SelectKBest) | 28 NaN-dropped, 116 constant removed |
| Model | XGBoost (grid search) | `lr=0.01, max_depth=4, n_estimators=200` |
| **Test Recall** | **47.6%** | Captures nearly half of failing wafers |
| **Test BER** | **31.1%** | Beats SECOM baseline of ~34% BER |
| CV Recall | 79.7% ± 8.6% | With SMOTE inside folds |
| Knowledge Base | 590 documents | 10 process modules, ChromaDB |
| RCA Output | Top-3 sensors | With importance scores |

## Technical Decisions

1. **XGBoost over Random Forest**: RF achieved 0% recall on this extremely imbalanced dataset. XGBoost with `scale_pos_weight` and grid search is the recommended model.
2. **SMOTE strategy**: SMOTE on high-dimensional data with few minority samples creates noise. We use it only for feature importance extraction, not for the classifier.
3. **Feature selection**: SelectKBest (f_classif) reduces 446 post-VT features to 50, making SMOTE viable for importance ranking.
4. **Local embeddings**: `sentence-transformers/all-MiniLM-L6-v2` avoids external API dependencies for the RAG layer.
5. **Synthetic knowledge base**: SECOM sensors are anonymous (numeric IDs only). We generate plausible semiconductor identities as a PoC stand-in for real engineering documentation.

## Configuration

Edit `config.yaml` to customize:
- Preprocessing parameters (NaN threshold, feature selection k, SMOTE k)
- Model hyperparameters (XGBoost n_estimators, max_depth, learning_rate)
- LLM provider and model (default: Anthropic Claude Sonnet)
- ChromaDB settings

## Technology Stack

- **Data & ML**: Python, Pandas, Scikit-learn, XGBoost, Imbalanced-learn
- **Agent Framework**: LangChain (v1.3+), LangChain-Anthropic
- **Vector Database**: ChromaDB
- **Embeddings**: Sentence-Transformers (all-MiniLM-L6-v2)
- **LLM**: Anthropic Claude (configurable)
- **Visualization**: Matplotlib, Seaborn

## Production Path

In production, this PoC would be extended with:
- Real fab sensor data (SECS/GEM) replacing the UCI SECOM dataset
- Engineering documentation replacing the synthetic knowledge base
- Real-time sensor streaming (Kafka/MQTT) replacing batch processing
- A Gradio/Streamlit UI for process engineers
- Model monitoring and drift detection
- Docker containerization for fab DMZ deployment
