# Terminal 1 - Start infrastructure
source venv/bin/activate
cd ~/Documents/placement/devops/vcodez/docker
docker-compose up -d

# Terminal 2 - Run simulator
cd ~/Documents/placement/devops/vcodez
python src/producer/simulate_traffic.py

# Terminal 3 - Run consumer
python src/producer/consumer.py

# Terminal 4 - Run drift detection
python src/drift/detector.py

# Terminal 5 - Launch dashboard
streamlit run src/dashboard/app.py