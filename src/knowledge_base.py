"""
Synthetic semiconductor sensor knowledge base for the RAG layer.

Since the SECOM dataset provides only anonymous numeric sensor IDs,
this module generates plausible semiconductor-manufacturing identities
for each sensor: process module, equipment, measurement description,
failure modes, and OCAP (Out-of-Control Action Plan) steps.

In production, this would be replaced by real engineering documentation.
"""

import logging
from typing import Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sensor metadata templates per process module
# ---------------------------------------------------------------------------

MODULE_DEFINITIONS = [
    {
        "name": "Etch",
        "id_range": (0, 59),
        "equipment": "Lam Research 2300 Flex Kiyo",
        "sensor_types": [
            {"name": "RF Forward Power", "unit": "W", "range": "800–1200",
             "desc": "Forward RF power delivered to the plasma chamber for reactive ion etching"},
            {"name": "RF Reflected Power", "unit": "W", "range": "0–50",
             "desc": "Reflected RF power indicating impedance mismatch in the plasma system"},
            {"name": "Chamber Pressure", "unit": "mTorr", "range": "5–50",
             "desc": "Process chamber pressure during etch, controlled by throttle valve"},
            {"name": "DC Bias Voltage", "unit": "V", "range": "-400 to -100",
             "desc": "Self-induced DC bias voltage on the wafer electrode"},
            {"name": "Gas Flow Rate (CF4)", "unit": "sccm", "range": "20–100",
             "desc": "Mass flow controller setpoint for CF4 etching gas"},
            {"name": "Gas Flow Rate (CHF3)", "unit": "sccm", "range": "10–80",
             "desc": "Mass flow controller setpoint for CHF3 polymer-forming gas"},
            {"name": "Gas Flow Rate (O2)", "unit": "sccm", "range": "0–30",
             "desc": "Oxygen flow for photoresist ashing and chamber cleaning"},
            {"name": "ESC Temperature", "unit": "°C", "range": "40–80",
             "desc": "Electrostatic chuck temperature controlling wafer surface temperature"},
            {"name": "Helium Backside Pressure", "unit": "Torr", "range": "4–12",
             "desc": "Helium cooling gas pressure between wafer and ESC for thermal transfer"},
            {"name": "Etch Rate Endpoint", "unit": "s", "range": "30–180",
             "desc": "Time to reach optical emission endpoint during main etch step"},
        ],
        "failure_modes": [
            "Low RF power leads to incomplete etch, residual material, and electrical shorts",
            "High chamber pressure reduces anisotropy, causing undercut and CD variation",
            "Gas flow drift alters etch selectivity, damaging underlying layers",
            "ESC temperature drift affects etch rate uniformity across wafer",
            "Helium leak causes wafer overheating and resist reticulation",
        ],
    },
    {
        "name": "Deposition",
        "id_range": (60, 119),
        "equipment": "Applied Materials Producer XP",
        "sensor_types": [
            {"name": "Precursor Flow (TEOS)", "unit": "sccm", "range": "200–800",
             "desc": "TEOS precursor flow rate for SiO2 CVD deposition"},
            {"name": "Precursor Flow (TMB)", "unit": "sccm", "range": "50–300",
             "desc": "Trimethylborate flow for BPSG dopant incorporation"},
            {"name": "RF Power (HFRF)", "unit": "W", "range": "300–1200",
             "desc": "High-frequency RF power for plasma-enhanced deposition"},
            {"name": "Susceptor Temperature", "unit": "°C", "range": "300–550",
             "desc": "Wafer susceptor temperature during deposition process"},
            {"name": "Chamber Pressure", "unit": "Torr", "range": "1–10",
             "desc": "Process chamber pressure during film deposition"},
            {"name": "Deposition Rate", "unit": "Å/min", "range": "500–3000",
             "desc": "In-situ measured film deposition rate from ellipsometry"},
            {"name": "Film Stress", "unit": "MPa", "range": "-300 to 100",
             "desc": "Post-deposition wafer bow measurement indicating film stress"},
            {"name": "Refractive Index", "unit": "n/a", "range": "1.44–1.48",
             "desc": "Film refractive index from ellipsometry, indicates film composition"},
            {"name": "Thickness Uniformity", "unit": "%", "range": "0–5",
             "desc": "Within-wafer film thickness non-uniformity (1-sigma)"},
            {"name": "Heater Power", "unit": "kW", "range": "2–8",
             "desc": "Electrical power to resistive heater elements"},
        ],
        "failure_modes": [
            "Precursor flow deviation changes film stoichiometry and etch resistance",
            "Temperature non-uniformity causes within-wafer thickness variation",
            "High film stress causes wafer bow and subsequent lithography overlay errors",
            "RF power drift alters deposition rate and film density",
        ],
    },
    {
        "name": "Lithography",
        "id_range": (120, 179),
        "equipment": "ASML NXT:1980Di",
        "sensor_types": [
            {"name": "Exposure Dose", "unit": "mJ/cm²", "range": "15–45",
             "desc": "Deep UV exposure dose controlling photoresist chemical reaction"},
            {"name": "Focus Offset", "unit": "nm", "range": "-50 to 50",
             "desc": "Lens focus offset relative to best-focus plane"},
            {"name": "Overlay X", "unit": "nm", "range": "-3 to 3",
             "desc": "X-direction overlay error between current and reference layer"},
            {"name": "Overlay Y", "unit": "nm", "range": "-3 to 3",
             "desc": "Y-direction overlay error between current and reference layer"},
            {"name": "Stage Speed", "unit": "mm/s", "range": "200–500",
             "desc": "Wafer stage scanning speed during exposure"},
            {"name": "Laser Power", "unit": "W", "range": "40–80",
             "desc": "Excimer laser output power at 193nm"},
            {"name": "Lens Temperature", "unit": "°C", "range": "21.5–22.5",
             "desc": "Projection lens temperature for thermal stability"},
            {"name": "Reticle Transmission", "unit": "%", "range": "85–99",
             "desc": "Light transmission through reticle, indicates contamination"},
            {"name": "Developer Temperature", "unit": "°C", "range": "22–24",
             "desc": "Post-exposure developer solution temperature on track"},
            {"name": "CD After Develop", "unit": "nm", "range": "35–55",
             "desc": "Critical dimension measured after photoresist development"},
        ],
        "failure_modes": [
            "Focus drift causes line-width variation and pattern collapse",
            "Overlay error causes misalignment between layers leading to opens/shorts",
            "Dose variation changes CD uniformly across field, impacting device performance",
            "Lens heating during long runs causes focus drift within lot",
        ],
    },
    {
        "name": "CMP",
        "id_range": (180, 239),
        "equipment": "Applied Materials Reflexion LK",
        "sensor_types": [
            {"name": "Platen Speed", "unit": "rpm", "range": "30–120",
             "desc": "Rotational speed of the polishing platen"},
            {"name": "Head Pressure", "unit": "psi", "range": "1–6",
             "desc": "Downward pressure applied by the wafer carrier head"},
            {"name": "Slurry Flow Rate", "unit": "mL/min", "range": "100–400",
             "desc": "CMP slurry delivery rate to the polishing pad"},
            {"name": "Pad Temperature", "unit": "°C", "range": "20–40",
             "desc": "Polishing pad surface temperature during process"},
            {"name": "Removal Rate", "unit": "Å/min", "range": "500–3000",
             "desc": "Material removal rate measured in-situ or post-polish"},
            {"name": "Endpoint Signal", "unit": "a.u.", "range": "0–100",
             "desc": "Optical or motor-current endpoint detection signal"},
            {"name": "Conditioner Pressure", "unit": "psi", "range": "2–6",
             "desc": "Pad conditioner downforce for pad surface renewal"},
            {"name": "Retaining Ring Wear", "unit": "µm", "range": "0–500",
             "desc": "Cumulative wear of the wafer retaining ring"},
            {"name": "Slurry pH", "unit": "pH", "range": "9–11",
             "desc": "pH of CMP slurry affecting chemical removal component"},
            {"name": "Post-CMP Thickness", "unit": "Å", "range": "500–5000",
             "desc": "Film thickness measured after CMP processing"},
        ],
        "failure_modes": [
            "Pad glazing reduces removal rate causing under-polish and residual metal",
            "Slurry flow interruption causes scratching and wafer defects",
            "Pressure non-uniformity causes within-wafer dishing and erosion",
            "Endpoint detection failure causes over-polish and loss of interconnect thickness",
        ],
    },
    {
        "name": "Thermal",
        "id_range": (240, 299),
        "equipment": "Tokyo Electron Triase+",
        "sensor_types": [
            {"name": "RTA Peak Temperature", "unit": "°C", "range": "900–1100",
             "desc": "Peak wafer temperature during rapid thermal anneal"},
            {"name": "Ramp Rate", "unit": "°C/s", "range": "50–150",
             "desc": "Temperature ramp-up rate during RTA process"},
            {"name": "Soak Time", "unit": "s", "range": "5–60",
             "desc": "Time at peak temperature for dopant activation or silicide formation"},
            {"name": "Pyrometer Reading", "unit": "°C", "range": "600–1100",
             "desc": "Optical pyrometer wafer temperature measurement"},
            {"name": "Lamp Power", "unit": "kW", "range": "10–50",
             "desc": "Total power to tungsten-halogen lamp array"},
            {"name": "Gas Flow (N2)", "unit": "slm", "range": "1–10",
             "desc": "Nitrogen purge gas flow during anneal"},
            {"name": "Gas Flow (O2)", "unit": "slm", "range": "0–5",
             "desc": "Oxygen flow for oxide growth during RTO"},
            {"name": "Chamber Pressure", "unit": "Torr", "range": "1–760",
             "desc": "Process chamber pressure during thermal processing"},
            {"name": "Cooling Rate", "unit": "°C/s", "range": "20–80",
             "desc": "Wafer cooling rate after peak temperature"},
            {"name": "Temperature Uniformity", "unit": "°C", "range": "0–5",
             "desc": "Within-wafer temperature variation at peak temperature"},
        ],
        "failure_modes": [
            "Temperature overshoot causes dopant over-diffusion and junction leakage",
            "Non-uniform heating causes within-wafer sheet resistance variation",
            "Insufficient soak time results in incomplete dopant activation",
            "Pyrometer miscalibration leads to systematic temperature offset",
        ],
    },
    {
        "name": "Metrology",
        "id_range": (300, 359),
        "equipment": "KLA Archer 700",
        "sensor_types": [
            {"name": "Film Thickness (Oxide)", "unit": "Å", "range": "10–5000",
             "desc": "Spectroscopic ellipsometry measurement of oxide film thickness"},
            {"name": "Film Thickness (Nitride)", "unit": "Å", "range": "100–2000",
             "desc": "Silicon nitride film thickness from ellipsometry"},
            {"name": "Refractive Index (n)", "unit": "n/a", "range": "1.45–2.10",
             "desc": "Film refractive index indicating composition and density"},
            {"name": "Extinction Coefficient (k)", "unit": "n/a", "range": "0.0–0.5",
             "desc": "Film extinction coefficient related to absorption"},
            {"name": "CD-SEM Line Width", "unit": "nm", "range": "25–100",
             "desc": "Critical dimension measurement from top-down SEM"},
            {"name": "CD-SEM Space Width", "unit": "nm", "range": "25–100",
             "desc": "Space width between lines measured by CD-SEM"},
            {"name": "Step Height", "unit": "Å", "range": "50–5000",
             "desc": "Atomic force microscope or profilometer step height"},
            {"name": "Surface Roughness (Ra)", "unit": "nm", "range": "0.1–5",
             "desc": "Surface roughness average from AFM scan"},
            {"name": "Particle Count", "unit": "ea", "range": "0–50",
             "desc": "Surface particle count from laser scanning inspection"},
            {"name": "Sheet Resistance", "unit": "Ω/sq", "range": "1–500",
             "desc": "Four-point probe sheet resistance measurement"},
        ],
        "failure_modes": [
            "Film thickness out of spec indicates upstream deposition or etch process drift",
            "CD variation across wafer indicates lithography or etch non-uniformity",
            "High particle count indicates chamber cleanliness or handling issue",
            "Refractive index shift indicates film composition change",
        ],
    },
    {
        "name": "Implant",
        "id_range": (360, 419),
        "equipment": "Applied Materials VIISta",
        "sensor_types": [
            {"name": "Beam Current", "unit": "µA", "range": "10–2000",
             "desc": "Ion beam current determining dose rate"},
            {"name": "Extraction Voltage", "unit": "kV", "range": "10–80",
             "desc": "Ion extraction and acceleration voltage"},
            {"name": "Source Arc Current", "unit": "A", "range": "1–5",
             "desc": "Arc current in the ion source plasma"},
            {"name": "Dose", "unit": "ions/cm²", "range": "1e11–1e16",
             "desc": "Implanted ion dose measured by Faraday cup"},
            {"name": "Pressure (Source)", "unit": "Torr", "range": "1e-6–1e-3",
             "desc": "Ion source chamber base pressure"},
            {"name": "Pressure (Beamline)", "unit": "Torr", "range": "1e-7–1e-5",
             "desc": "Beamline vacuum pressure"},
            {"name": "Magnet Current", "unit": "A", "range": "10–100",
             "desc": "Analyzing magnet current for mass selection"},
            {"name": "Wafer Tilt Angle", "unit": "°", "range": "0–7",
             "desc": "Wafer tilt angle relative to ion beam for channeling control"},
            {"name": "Scan Speed", "unit": "cm/s", "range": "10–100",
             "desc": "Mechanical scan speed for uniform dose delivery"},
            {"name": "Beam Uniformity", "unit": "%", "range": "0–5",
             "desc": "Ion beam current density non-uniformity across wafer"},
        ],
        "failure_modes": [
            "Beam current drift causes dose error and threshold voltage shift",
            "Incorrect energy causes wrong junction depth and device leakage",
            "Charge build-up causes gate oxide damage (charging damage)",
            "Mass contamination causes unwanted species co-implantation",
        ],
    },
    {
        "name": "Cleaning",
        "id_range": (420, 479),
        "equipment": "SCREEN SU-3300",
        "sensor_types": [
            {"name": "Chemical Concentration (NH4OH)", "unit": "%", "range": "0.5–5",
             "desc": "Ammonium hydroxide concentration in SC1 clean solution"},
            {"name": "Chemical Concentration (HCl)", "unit": "%", "range": "0.5–5",
             "desc": "Hydrochloric acid concentration in SC2 clean solution"},
            {"name": "Chemical Concentration (HF)", "unit": "%", "range": "0.1–2",
             "desc": "Dilute hydrofluoric acid concentration for oxide strip"},
            {"name": "Bath Temperature", "unit": "°C", "range": "25–80",
             "desc": "Chemical bath temperature during wet clean process"},
            {"name": "Megasonic Power", "unit": "W", "range": "50–300",
             "desc": "Megasonic transducer power for particle removal"},
            {"name": "DI Water Resistivity", "unit": "MΩ·cm", "range": "17–18.2",
             "desc": "Deionized water resistivity for final rinse"},
            {"name": "Spin Rinse Speed", "unit": "rpm", "range": "500–2000",
             "desc": "Wafer spin speed during rinse and dry cycle"},
            {"name": "Dry Time", "unit": "s", "range": "30–120",
             "desc": "Spin dry time after final rinse"},
            {"name": "Chemical Flow Rate", "unit": "L/min", "range": "1–10",
             "desc": "Chemical solution delivery flow rate"},
            {"name": "Exhaust Pressure", "unit": "Pa", "range": "-100 to -20",
             "desc": "Exhaust duct pressure for fume extraction"},
        ],
        "failure_modes": [
            "Chemical concentration drift reduces particle removal efficiency",
            "Bath temperature deviation alters etch rate in SC1/SC2",
            "Insufficient DI water rinse leaves chemical residue causing corrosion",
            "Megasonic power loss reduces particle removal leaving surface defects",
        ],
    },
    {
        "name": "PVD",
        "id_range": (480, 539),
        "equipment": "Applied Materials Endura",
        "sensor_types": [
            {"name": "DC Sputter Power", "unit": "kW", "range": "1–20",
             "desc": "DC magnetron sputtering power for metal target erosion"},
            {"name": "RF Bias Power", "unit": "W", "range": "100–600",
             "desc": "RF substrate bias for resputtering and trench filling"},
            {"name": "Base Pressure", "unit": "Torr", "range": "1e-8–1e-6",
             "desc": "Chamber base pressure before sputtering"},
            {"name": "Process Pressure (Ar)", "unit": "mTorr", "range": "1–10",
             "desc": "Argon process gas pressure during sputtering"},
            {"name": "Target Voltage", "unit": "V", "range": "200–600",
             "desc": "DC voltage on the sputter target"},
            {"name": "Deposition Rate", "unit": "Å/s", "range": "5–50",
             "desc": "Real-time deposition rate from quartz crystal monitor"},
            {"name": "Substrate Temperature", "unit": "°C", "range": "25–400",
             "desc": "Wafer temperature during PVD deposition"},
            {"name": "Target Life", "unit": "kWh", "range": "0–2000",
             "desc": "Cumulative energy on target, indicating remaining life"},
            {"name": "Gas Flow (Ar)", "unit": "sccm", "range": "10–100",
             "desc": "Argon process gas mass flow controller setpoint"},
            {"name": "Film Sheet Resistance", "unit": "Ω/sq", "range": "0.05–10",
             "desc": "Post-deposition metal film sheet resistance"},
        ],
        "failure_modes": [
            "Target depletion causes deposition rate drop and thickness variation",
            "Base pressure rise indicates vacuum leak causing film oxidation",
            "DC power drift changes film stress and grain structure",
            "RF bias mismatch causes poor sidewall coverage in vias/trenches",
        ],
    },
    {
        "name": "Inspection",
        "id_range": (540, 589),
        "equipment": "KLA 8935 Broadband",
        "sensor_types": [
            {"name": "Defect Count", "unit": "ea", "range": "0–200",
             "desc": "Total defect count detected by broadband optical inspection"},
            {"name": "Defect Size", "unit": "nm", "range": "20–500",
             "desc": "Median size of detected defects"},
            {"name": "Defect Density", "unit": "cm⁻²", "range": "0–10",
             "desc": "Areal defect density on wafer surface"},
            {"name": "Killer Defect Count", "unit": "ea", "range": "0–50",
             "desc": "Number of defects classified as yield-killing by design overlay"},
            {"name": "Haze Level", "unit": "ppm", "range": "0.01–5",
             "desc": "Surface haze (micro-roughness) signal from scattered light"},
            {"name": "Review Image Contrast", "unit": "a.u.", "range": "0.3–0.95",
             "desc": "Image contrast for automated defect classification"},
            {"name": "Inspection Sensitivity", "unit": "a.u.", "range": "30–70",
             "desc": "Inspection tool sensitivity setting (higher = more sensitive)"},
            {"name": "Laser Power", "unit": "mW", "range": "10–50",
             "desc": "Inspection laser illumination power"},
            {"name": "Stage Velocity", "unit": "mm/s", "range": "50–200",
             "desc": "Wafer stage scan velocity during inspection"},
            {"name": "False Alarm Rate", "unit": "%", "range": "0–10",
             "desc": "Nuisance defect rate from previous inspect-review cycle"},
        ],
        "failure_modes": [
            "Rising defect density indicates upstream process tool excursion",
            "Killer defect increase directly correlates with yield loss",
            "Haze increase indicates surface roughness from poor clean or etch",
            "Inspection sensitivity drift causes missed defects (escapes)",
        ],
    },
]


# ---------------------------------------------------------------------------
# Document generation
# ---------------------------------------------------------------------------

def _build_sensor_document(sensor_id: int, config: dict) -> dict[str, Any] | None:
    """Build a single sensor document with plausible semiconductor metadata.

    Args:
        sensor_id: The sensor index (0–589).
        config: Project configuration.

    Returns:
        Document dictionary or None if sensor_id is out of range.
    """
    # Find which module this sensor belongs to
    module_def = None
    for mod in MODULE_DEFINITIONS:
        lo, hi = mod["id_range"]
        if lo <= sensor_id <= hi:
            module_def = mod
            break

    if module_def is None:
        return None

    # Pick a sensor type by rotating through available types
    sensor_types = module_def["sensor_types"]
    sensor_idx = sensor_id % len(sensor_types)
    sensor_type = sensor_types[sensor_idx]

    # Create a unique but plausible sensor name
    variant = sensor_id % 10
    sensor_name = f"{sensor_type['name']} #{sensor_id % 60 + 1:02d}"

    sensor_id_str = f"sensor_{sensor_id:03d}"

    # Build the text to embed (for semantic retrieval)
    embed_text = (
        f"Sensor {sensor_id_str}: {sensor_name}. "
        f"Module: {module_def['name']}. "
        f"Equipment: {module_def['equipment']}. "
        f"Measures {sensor_type['desc']}. "
        f"Unit: {sensor_type['unit']}, Normal range: {sensor_type['range']}. "
        f"Failure modes: {'; '.join(module_def['failure_modes'])}."
    )

    # Build OCAP steps specific to this sensor
    ocap_steps = [
        f"1. Verify {sensor_name} reading against independent reference measurement",
        f"2. Check {module_def['equipment']} maintenance logs for recent PM or calibration events",
        f"3. Review {sensor_name} trend chart for the last 24 hours of production",
        f"4. If reading exceeds normal range ({sensor_type['range']} {sensor_type['unit']}), "
        f"execute {module_def['name']} tool qualification procedure",
        f"5. Cross-reference with related sensors in the {module_def['name']} module for correlated drift",
        f"6. If confirmed anomaly, initiate {module_def['equipment']} corrective maintenance per "
        f"SOP-{module_def['name'].upper()}-{sensor_id % 60 + 1:03d}",
        f"7. After repair, run qualification wafer and verify sensor reading returns to baseline",
    ]

    return {
        "sensor_id": sensor_id_str,
        "module": module_def["name"],
        "equipment": module_def["equipment"],
        "sensor_name": sensor_name,
        "unit": sensor_type["unit"],
        "normal_range": sensor_type["range"],
        "description": sensor_type["desc"],
        "failure_modes": module_def["failure_modes"],
        "sop_reference": f"SOP-{module_def['name'].upper()}-{sensor_id % 60 + 1:03d}",
        "ocap_steps": ocap_steps,
        "embed_text": embed_text,
    }


def generate_sensor_documents(config: dict) -> list[dict[str, Any]]:
    """Generate synthetic sensor metadata documents for all features.

    Args:
        config: Project configuration.

    Returns:
        List of document dictionaries.
    """
    num_sensors = config["knowledge_base"]["num_sensors"]
    documents = []
    for i in range(num_sensors):
        doc = _build_sensor_document(i, config)
        if doc:
            documents.append(doc)
    logger.info("Generated %d synthetic sensor documents across %d modules",
                len(documents), len(MODULE_DEFINITIONS))
    return documents


# ---------------------------------------------------------------------------
# ChromaDB integration
# ---------------------------------------------------------------------------

def create_chroma_collection(
    documents: list[dict[str, Any]],
    config: dict,
) -> chromadb.Collection:
    """Embed sensor documents and store them in a ChromaDB collection.

    Uses sentence-transformers (all-MiniLM-L6-v2) for local embeddings.

    Args:
        documents: List of sensor document dicts (from generate_sensor_documents).
        config: Project configuration.

    Returns:
        ChromaDB Collection object.
    """
    chroma_cfg = config["chromadb"]
    embed_cfg = config["embeddings"]

    # Initialize embedding model
    logger.info("Loading embedding model: %s ...", embed_cfg["model_name"])
    embedding_model = SentenceTransformer(embed_cfg["model_name"])

    # Create embedding function compatible with ChromaDB
    class SentenceTransformerEmbedding:
        """Wrapper to make SentenceTransformer compatible with ChromaDB.

        ChromaDB requires:
          - __call__(self, input: list[str]) -> list[list[float]]
          - name() -> str
        """

        def __init__(self, model: SentenceTransformer):
            self._model = model
            self._name = "sentence-transformers-all-MiniLM-L6-v2"

        def __call__(self, input: list[str]) -> list[list[float]]:
            if isinstance(input, str):
                input = [input]
            embeddings = self._model.encode(input, normalize_embeddings=True)
            return embeddings.tolist()

        def name(self) -> str:
            return self._name

    # Initialize ChromaDB client (persistent)
    client = chromadb.PersistentClient(
        path=chroma_cfg["persist_directory"],
        settings=Settings(anonymized_telemetry=False),
    )

    # Delete existing collection if present (reproducible builds)
    try:
        client.delete_collection(chroma_cfg["collection_name"])
        logger.info("Deleted existing collection '%s'", chroma_cfg["collection_name"])
    except Exception:
        pass

    collection = client.create_collection(
        name=chroma_cfg["collection_name"],
        embedding_function=SentenceTransformerEmbedding(embedding_model),
        metadata={"description": "Semiconductor sensor knowledge base for AI-PIE Copilot"},
    )

    # Prepare data for batch insertion
    ids: list[str] = []
    embeddings_texts: list[str] = []
    metadatas: list[dict] = []
    documents_text: list[str] = []

    for doc in documents:
        ids.append(doc["sensor_id"])
        embeddings_texts.append(doc["embed_text"])
        metadatas.append({
            "sensor_id": doc["sensor_id"],
            "module": doc["module"],
            "equipment": doc["equipment"],
            "sensor_name": doc["sensor_name"],
            "sop_reference": doc["sop_reference"],
        })
        # Full document as stored text
        documents_text.append(
            f"SENSOR: {doc['sensor_name']}\n"
            f"MODULE: {doc['module']}\n"
            f"EQUIPMENT: {doc['equipment']}\n"
            f"MEASUREMENT: {doc['description']}\n"
            f"UNIT: {doc['unit']}\n"
            f"NORMAL RANGE: {doc['normal_range']}\n"
            f"FAILURE MODES:\n" + "\n".join(f"  - {m}" for m in doc["failure_modes"]) + "\n"
            f"SOP REFERENCE: {doc['sop_reference']}\n"
            f"OCAP STEPS:\n" + "\n".join(doc["ocap_steps"])
        )

    # Batch insert
    logger.info("Embedding and storing %d documents in ChromaDB...", len(documents))
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            documents=documents_text[i:end],
            metadatas=metadatas[i:end],
        )
        logger.info("  Batch %d/%d done", end, len(ids))

    logger.info("ChromaDB collection '%s' created with %d documents",
                chroma_cfg["collection_name"], collection.count())
    return collection


# ---------------------------------------------------------------------------
# Retriever factory
# ---------------------------------------------------------------------------

def get_chroma_retriever(config: dict, k: int = 3):
    """Create a LangChain-compatible retriever from the persisted ChromaDB.

    Args:
        config: Project configuration.
        k: Number of documents to retrieve per query.

    Returns:
        A ChromaDB collection object that supports .query() for retrieval.
        (For LangChain integration, wrap with langchain_chroma.Chroma.)
    """
    chroma_cfg = config["chromadb"]
    embed_cfg = config["embeddings"]

    embedding_model = SentenceTransformer(embed_cfg["model_name"])

    class SentenceTransformerEmbedding:
        def __init__(self, model: SentenceTransformer):
            self._model = model
            self._name = "sentence-transformers-all-MiniLM-L6-v2"

        def __call__(self, input: list[str]) -> list[list[float]]:
            if isinstance(input, str):
                input = [input]
            embeddings = self._model.encode(input, normalize_embeddings=True)
            return embeddings.tolist()

        def name(self) -> str:
            return self._name

    client = chromadb.PersistentClient(
        path=chroma_cfg["persist_directory"],
        settings=Settings(anonymized_telemetry=False),
    )

    collection = client.get_collection(
        name=chroma_cfg["collection_name"],
        embedding_function=SentenceTransformerEmbedding(embedding_model),
    )

    logger.info("Connected to ChromaDB collection '%s' (%d documents)",
                chroma_cfg["collection_name"], collection.count())
    return collection
