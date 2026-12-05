Basic Commands: to load local files into server

$KEY = "$env:USERPROFILE\Documents\SS_Instance_medium.pem"
$IP = "YOUR_NEW_EC2_PUBLIC_IP"

scp -i $KEY -r "C:\Users\JAYANTA\Desktop\LLM_Work\models\embeddinggemma2" "ubuntu@${IP}:/opt/semantic-search/model/"

scp -i $KEY `
  "C:\Users\JAYANTA\Desktop\PythonCases\embeddings.npz" `
  "ubuntu@${IP}:/opt/semantic-search/PythonSemanticSearch/"

scp -i $KEY `
  "C:\Users\JAYANTA\Desktop\PythonCases\convert_results.jsonl" `
  "ubuntu@${IP}:/opt/semantic-search/PythonSemanticSearch/"

ssh -i ${KEY} ubuntu@${IP}

Basic Commands: to setup server on startup

# Update package lists
sudo apt update

# Install basic utilities
sudo apt install -y git curl ca-certificates

# Install Docker and the Compose plugin
sudo apt install -y docker.io docker-compose-v2

# Enable Docker at boot and start it now
sudo systemctl enable --now docker

# Verify installations
git --version
sudo docker --version
sudo docker compose version

# Test Docker
sudo docker run hello-world

sudo mkdir -p /opt/semantic-search
sudo chown -R "$USER":"$USER" /opt/semantic-search

cd /opt/semantic-search

# Create directories for the model
mkdir -p model

# Clone your GitHub repository
git clone https://github.com/Sbiswas3011/PythonSemanticSearch.git

cd PythonSemanticSearch

sudo docker compose up --build -d
sudo docker compose logs -f
sudo docker compose ps
VITE_API_BASE=https://your-api.example.com npm run build

openssl req -x509 -newkey rsa:2048 -nodes -days 365   -keyout certs/key.pem -out certs/cert.pem -subj "/CN=localhost"
- /opt/semantic-search/PythonSemanticSearch/certs:/certs:ro

psql -U postgres -h localhost

pg_dump -h localhost -p 5432 -U postgres -d photo_search -F c -f "photo_search_backup.dump"

pg_restore -h localhost -p 5432 -U postgres -d photo_search -c "photo_search_backup.dump"

migrate create -ext sql -dir migrations -seq create_photo_schema

migrate -path migrations -database "$DB" up

migrate -path migrations -database "$DB" down 1

DROP TABLE files_backup_20261129;

CREATE TABLE files_backup_20261129
(LIKE files INCLUDING ALL);

INSERT INTO files_backup_20261129
SELECT * FROM files;

cloudflared tunnel --url http://localhost:5173

remember to update postgres.conf to upgarde shared buffer as needed