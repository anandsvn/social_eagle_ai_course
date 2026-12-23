# Docker Hello World (Frontend + Backend)

A minimal project to learn building and running separate `frontend` and `backend` containers with Docker.

## Project Structure

```text
.
├── backend/
│   ├── app.py            # Python Flask API returning {"message": "hello world"}
│   ├── requirements.txt  # Python dependencies
│   └── Dockerfile        # Backend image instructions
├── frontend/
│   ├── index.html        # Static page that fetches from backend
│   └── Dockerfile        # Nginx image serving index.html
└── docker-compose.yml    # Runs both containers together
```

---

## Option 1: Build and Run Manually (Best for Learning)

Run these commands from this folder (`B14_Docker_installation`):

### 1. Build the Docker images
```bash
docker build -t hello-backend ./backend
docker build -t hello-frontend ./frontend
```

### 2. Run the containers
```bash
docker run -d -p 5000:5000 --name my-backend hello-backend
docker run -d -p 8080:80 --name my-frontend hello-frontend
```

### 3. Test in your browser
- Backend JSON: http://localhost:5000/api/hello
- Frontend UI: http://localhost:8080

### 4. Useful Docker commands to inspect & clean up
```bash
docker images                       # List built images
docker ps                           # List running containers
docker logs my-backend              # View backend logs
docker stop my-backend my-frontend  # Stop containers
docker rm my-backend my-frontend    # Remove containers
```

---

## Option 2: Run Both Together with Docker Compose

If you have Docker Compose installed:
```bash
docker compose up --build
```

Then open http://localhost:8080 in your browser. Press `Ctrl+C` (or run `docker compose down`) to stop.
