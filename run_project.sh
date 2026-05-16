#!/bin/bash

# AGAP Project Runner

echo "Starting AGAP Backend (FastAPI)..."
cd backend
pip install -r requirements.txt
python -m api.main &
BACKEND_PID=$!

echo "Starting AGAP Frontend (Vite)..."
cd ../frontend
npm install
npm run dev &
FRONTEND_PID=$!

echo "Systems Online!"
echo "Backend: http://localhost:8000"
echo "Frontend: http://localhost:3000"

trap "kill $BACKEND_PID $FRONTEND_PID" EXIT
wait
