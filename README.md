# Titanic Survival Prediction – FastAPI + Streamlit

```
titanic-ml-api/
├── train.py                  # trains the model (same steps as the notebook) and saves the pipeline
├── data/titanic dataset.csv  # dataset
├── outputs/                  # charts made by train.py
├── api/                      # → deployed on Render
│   ├── main.py               # FastAPI app
│   ├── titanic_pipeline.joblib
│   └── requirements.txt
└── frontend/                 # → deployed on Streamlit Community Cloud
    ├── app.py
    └── requirements.txt
```

## 1. Run locally
```bash
pip install -r api/requirements.txt matplotlib seaborn
python train.py                      # creates api/titanic_pipeline.joblib
cd api && uvicorn main:app --reload  # Swagger UI: http://127.0.0.1:8000/docs
# new terminal:
cd frontend && pip install -r requirements.txt && streamlit run app.py
```
(Locally, set the API address first: `API_URL=http://127.0.0.1:8000 streamlit run app.py`)

## 2. Push to GitHub
```bash
git init
git add .
git commit -m "Titanic ML API and Streamlit frontend"
git branch -M main
git remote add origin https://github.com/EricVictory01/titanic.git
git push -u origin main
```

## 3. Deploy the API on Render
1. render.com → **New + → Web Service** → connect GitHub → pick the `titanic` repo.
2. **Root Directory:** `api`
3. **Runtime:** Python 3 · **Build Command:** `pip install -r requirements.txt`
4. **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. **Instance type:** Free
6. **Environment → Add variable:** `PYTHON_VERSION` = `3.12.3`
7. **Create Web Service.** When it says *Live*, copy the URL (e.g. `https://titanic-api-xxxx.onrender.com`).
8. Open `<your-url>/docs` and test `POST /predict` (Try it out → Execute).

## 4. Publish the frontend on Streamlit Community Cloud
1. share.streamlit.io → sign in with GitHub → **Create app**.
2. Repository `EricVictory01/titanic`, branch `main`, **Main file path:** `frontend/app.py`
3. **Advanced settings → Python version:** 3.12 · **Secrets:**
   ```
   API_URL = "https://your-render-url.onrender.com"
   ```
4. **Deploy.** You get a public link to share.

Note: Render's free tier sleeps after ~15 min idle, so the first prediction can take about a minute.
