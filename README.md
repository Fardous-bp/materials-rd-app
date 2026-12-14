# Advanced Materials & 3D CAD R&D Intelligence (Mobile Web App)

A mobile-friendly R&D intelligence suite combining:
1. **Parametric 3D CAD Studio**: Touch-interactive 360° 3D mesh generator for Straight Pipes, Bell-End Pipes, 90° Elbows, Pipe Tees, Extruded Sheets/Panels, and custom AI-generated parts with `.STL` export.
2. **R&D AI Agent**: Powered by the Gemini API with Version 2.0 Master System Instructions and quick-tap slash commands (`/silica`, `/compatibility`, `/pipe`, `/formulation`, `/doe`).
3. **Materials Intelligence Database**: Searchable SQLite database with CSV export and evidence-level tracking (`E1`–`E6`).
4. **Composite Property Predictor**: Physics-informed Halpin–Tsai modulus and Pukánszky tensile strength calculator.
5. **Pipe Engineering Calculator**: ISO/ASTM SDR, Hoop Stress, and Ring Stiffness ($SN$) calculator.

## Deployment on Streamlit Community Cloud
1. Upload all files in this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), select this repository and `app.py`.
3. Under **Advanced settings -> Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_api_key_here"
   ```
4. Deploy and open the link in Chrome on Android -> **Add to Home screen** -> **Install**.
