# ADS-B Spoofing Detection System

## Master's Thesis: Development and Research of an Intrusion Detection and Adaptive Threat Mitigation System in Avionics

### Overview

This system implements a physics-based navigation filter and machine learning model to detect spoofing attacks on ADS-B (Automatic Dependent Surveillance-Broadcast) systems in civil aviation.

### Key Features

- **Physics-based verification**: Computes consistency coefficient (K_sogl) based on aircraft physical limits
- **Multiple attack detection**: Random jump, gradual drift, and ghost flight attacks
- **Real-time detection**: Live monitoring via OpenSky Network API
- **XGBoost classifier**: Machine learning for adaptive threshold determination
- **Hardware-independent**: Works with existing ground station equipment

### Installation

```bash
# Clone repository
git clone <your-repo>
cd adsb_spoofing_detector

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt