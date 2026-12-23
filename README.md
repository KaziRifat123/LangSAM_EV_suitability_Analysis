# EV charging station siting in Bangladesh

Determining Suitable Locations for EV Charging Stations in Bangladesh: Coupling Spatial Multi-Criteria Analysis with LangSAM-2 Vision Transformer-Guided Ground Verification.

**Live page: https://kazirifat123.github.io/LangSAM_EV_suitability_Analysis/**

An interactive project page (GitHub Pages, plain HTML, no build step).
Repository: https://github.com/KaziRifat123/LangSAM_EV_suitability_Analysis

- **Macroscale:** a GIS weighted overlay of six layers with Delphi-AHP weights (CR ≤ 0.10) finds 87 suitable sites along the national highways.
- **Microscale:** Street View views of each site are segmented with LangSAM (Grounding DINO + SAM 2.1) and scored with an EV Charging Station Suitability Index (EV-CSSI).
- **Result:** 72 of 87 sites confirmed (42 highly suitable, 30 need minor upgrades); 15 GIS false positives.

Kazi Rifat Hossain, Department of Geography and the Environment, University of North Texas.

Street View imagery © Google.
