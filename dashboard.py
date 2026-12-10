"""Local dashboard for the four project versions."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import json
import os
import subprocess
import sys
import threading
import uuid

ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "dashboard_runs"
PROJECT_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
# Use a fresh port so an older dashboard process cannot handle the browser requests.
HOST, PORT = "127.0.0.1", 8767
PROGRAMS = {}
JOBS = {}
JOBS_LOCK = threading.Lock()


def add_program(version, folder, filename, relative_path, *, needs_data=False,
                epochs=5, description, shared_runner=False):
    program_id = f"{version.lower().replace(' ', '')}_{folder.lower().replace(' ', '_')}_{filename[:-3]}"
    PROGRAMS[program_id] = {
        "version": version,
        "folder": folder,
        "label": filename,
        "path": f"{version}/{relative_path}",
        "needs_data": needs_data,
        "epochs": epochs,
        "description": description,
        "shared_runner": shared_runner,
    }


for version in ("Version 1", "Version 2", "Version 3"):
    add_program(version, "Perceptron", "OR.py", "Perceptron/OR.py",
                epochs=30, description="Single-layer perceptron learns the OR truth table.")
    add_program(version, "Perceptron", "AND.py", "Perceptron/AND.py",
                epochs=30, description="Single-layer perceptron learns the AND truth table.")
    add_program(version, "MLP", "XOR.py", "MLP/XOR.py",
                epochs=3000, description="A multilayer perceptron learns XOR, which a single perceptron cannot separate.")

for version in ("Version 2", "Version 3"):
    add_program(version, "Data Exploration", "data_exploration.py",
                "Data Exploration/data_exploration.py", needs_data=True, epochs=1,
                description="Counts Negative/Positive images and plots example dataset images.")
    add_program(version, "ANN", "ann_crack.py", "ANN/ann_crack.py",
                needs_data=True, epochs=5, shared_runner=True,
                description="Trains a fully-connected ANN crack classifier with ReLU hidden layers.")

for filename, folder_name, description in (
    ("resnet.py", "resnet", "Trains ResNet-18 for concrete-crack classification."),
    ("efficientnet.py", "efficientnet", "Trains EfficientNet-B0 for concrete-crack classification."),
    ("convnext.py", "convnext", "Trains ConvNeXt-Tiny for concrete-crack classification."),
):
    add_program("Version 3", "CNN", filename, f"CNN/{filename}",
                needs_data=True, epochs=5, shared_runner=True, description=description)


for version in ("Version 4",):
    add_program(version, "Perceptron", "OR.py", "Perceptron/OR.py",
                epochs=30, description="Single-layer perceptron learns the OR truth table.")
    add_program(version, "Perceptron", "AND.py", "Perceptron/AND.py",
                epochs=30, description="Single-layer perceptron learns the AND truth table.")
    add_program(version, "MLP", "XOR.py", "MLP/XOR.py",
                epochs=3000, description="A multilayer perceptron learns XOR.")
    add_program(version, "Data Exploration", "data_exploration.py",
                "Data Exploration/data_exploration.py", needs_data=True, epochs=1,
                description="Counts Negative/Positive images and plots sample images.")
    add_program(version, "ANN", "ann_crack.py", "ANN/ann_crack.py",
                needs_data=True, epochs=5, shared_runner=True,
                description="Trains a fully-connected ANN crack classifier.")

for filename, folder_name, description in (
    ("resnet.py", "resnet", "Trains ResNet-18 for concrete-crack classification."),
    ("efficientnet.py", "efficientnet", "Trains EfficientNet-B0 for concrete-crack classification."),
    ("convnext.py", "convnext", "Trains ConvNeXt-Tiny for concrete-crack classification."),
):
    for version in ("Version 3", "Version 4"):
        add_program(version, "CNN", filename, f"CNN/{filename}",
                    needs_data=True, epochs=5, shared_runner=True, description=description)

for model_name, description in (
    ("RNN", "Uses image rows as a sequence with a simple RNN."),
    ("LSTM", "Uses LSTM memory gates across image rows."),
    ("GRU", "Uses GRU update/reset gates across image rows."),
):
    add_program("Version 4", "RNN", f"{model_name}.py", f"RNN/{model_name}.py",
                needs_data=True, epochs=5, shared_runner=True, description=description)

def has_classes(path):
    path = Path(path)
    if not path.is_dir():
        return False
    children = {p.name.lower() for p in path.iterdir() if p.is_dir()}
    return {"negative", "positive"}.issubset(children)


def find_dataset():
    candidates = [
        ROOT / "data" / "raw", ROOT / "Data" / "raw", ROOT / "data", ROOT / "Data",
        Path.home() / "PycharmProjects" / "Concrete_Surface_Crack" / "Data",
        Path.home() / "PycharmProjects" / "Concrete_Surface_Crack _Classification" / "Data" / "Raw",
    ]
    for path in candidates:
        if has_classes(path):
            return str(path)
    return ""


def collect_output(job):
    out_dir = Path(job["output_dir"])
    if not out_dir.is_dir():
        return []
    return sorted(p.name for p in out_dir.glob("*.png") if p.is_file())


def run_reader(job_id, process):
    try:
        for line in process.stdout:
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is not None:
                    job["output"] = (job["output"] + line)[-30000:]
    finally:
        code = process.wait()
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is not None:
                job["returncode"] = code
                job["status"] = "completed" if code == 0 else "error"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return

    def send_json(self, value, status=200):
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_file(ROOT / "templates" / "index.html", "text/html; charset=utf-8")
        elif parsed.path in ("/static/app.css", "/static/app.js"):
            name = Path(parsed.path).name
            mime = "text/css; charset=utf-8" if name.endswith(".css") else "text/javascript; charset=utf-8"
            self.send_file(ROOT / "static" / name, mime)
        elif parsed.path == "/api/source":
            query = parse_qs(parsed.query)
            program = PROGRAMS.get(query.get("id", [""])[0])
            if program is None:
                self.send_json({"error": "Unknown program."}, 404)
                return
            source_path = (ROOT / program["path"]).resolve()
            try:
                source_path.relative_to(ROOT.resolve())
                code = source_path.read_text(encoding="utf-8-sig")
            except (ValueError, OSError) as exc:
                self.send_json({"error": f"Could not read source file: {exc}"}, 500)
                return
            display_path = program["path"]
            if program["shared_runner"]:
                shared_path = (ROOT / program["version"] / "_vision_runner.py").resolve()
                try:
                    shared_path.relative_to(ROOT.resolve())
                    shared_code = shared_path.read_text(encoding="utf-8-sig")
                    code += "\n\n# ===== Shared ANN/CNN training implementation =====\n\n" + shared_code
                    display_path += f" + {program['version']}/_vision_runner.py"
                except (ValueError, OSError) as exc:
                    self.send_json({"error": f"Could not read shared implementation: {exc}"}, 500)
                    return
            self.send_json({"filename": program["label"], "path": display_path, "code": code})
        elif parsed.path == "/api/config":
            versions = {}
            for program_id, program in PROGRAMS.items():
                if not (ROOT / program["path"]).is_file():
                    continue
                groups = versions.setdefault(program["version"], {})
                groups.setdefault(program["folder"], []).append({
                    "id": program_id, "label": program["label"],
                    "version": program["version"], "folder": program["folder"],
                    "description": program["description"],
                    "needs_data": program["needs_data"], "epochs": program["epochs"],
                })
            self.send_json({"project": "Concrete Surface Crack Project",
                            "versions": versions, "data_dir": find_dataset()})
        elif parsed.path == "/api/job":
            query = parse_qs(parsed.query)
            job_id = query.get("id", [""])[0]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is None:
                    self.send_json({"error": "Unknown run."}, 404)
                    return
                snapshot = {"id": job_id, "status": job["status"], "output": job["output"],
                            "returncode": job["returncode"], "images": collect_output(job)}
            self.send_json(snapshot)
        elif parsed.path == "/api/artifact":
            query = parse_qs(parsed.query)
            job_id = query.get("id", [""])[0]
            filename = query.get("name", [""])[0]
            if Path(filename).name != filename or not filename.lower().endswith(".png"):
                self.send_json({"error": "Invalid image name."}, 400)
                return
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                out_dir = Path(job["output_dir"]) if job else None
            image_path = out_dir / filename if out_dir else None
            if not image_path or not image_path.is_file():
                self.send_json({"error": "Image not found."}, 404)
                return
            self.send_file(image_path, "image/png")
        else:
            self.send_json({"error": "Not found."}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/run":
            self.send_json({"error": "Not found."}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(min(length, 10000)).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.send_json({"error": "Invalid request."}, 400)
            return
        program_id = payload.get("program")
        program = PROGRAMS.get(program_id)
        if program is None:
            self.send_json({"error": "Unknown program."}, 400)
            return
        data_dir = str(payload.get("data_dir", "")).strip()
        if program["needs_data"] and not has_classes(data_dir):
            self.send_json({"error": "Dataset folder must directly contain Negative and Positive folders.",
                            "data_dir": data_dir}, 400)
            return

        job_id = uuid.uuid4().hex[:12]
        out_dir = OUTPUTS_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        # Do not let PyCharm's parent process override the child venv imports.
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        env["PYTHONUNBUFFERED"] = "1"
        env["CRACK_OUTPUT_DIR"] = str(out_dir)
        env["CRACK_DATA_DIR"] = data_dir
        epochs = payload.get("epochs", program["epochs"])
        env["CRACK_EPOCHS"] = str(max(1, min(int(epochs), 10000)))
        env["CRACK_MAX_PER_CLASS"] = str(max(1, min(int(payload.get("max_per_class", 1000)), 20000)))
        env["CRACK_BATCH_SIZE"] = str(max(1, min(int(payload.get("batch_size", 32)), 256)))
        env["CRACK_PRETRAINED"] = "1" if payload.get("pretrained") else "0"
        script = ROOT / program["path"]
        # Run learning scripts with this project's environment and packages.
        python_executable = PROJECT_PYTHON if PROJECT_PYTHON.is_file() else Path(sys.executable)
        try:
            process = subprocess.Popen(
                [str(python_executable), "-E", str(script)], cwd=ROOT, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        except OSError as exc:
            self.send_json({"error": f"Could not start program: {exc}"}, 500)
            return
        with JOBS_LOCK:
            JOBS[job_id] = {"status": "running",
                            "output": f"Launching with project Python: {python_executable}\nRunning {program['label']}...\n",
                            "returncode": None, "output_dir": str(out_dir)}
        threading.Thread(target=run_reader, args=(job_id, process), daemon=True).start()
        self.send_json({"id": job_id, "status": "running"})

    def send_file(self, path, content_type):
        path = Path(path)
        if not path.is_file():
            self.send_json({"error": "File not found."}, 404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Dashboard: http://{HOST}:{PORT}")
    print("Stop the local dashboard with Ctrl+C.")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
