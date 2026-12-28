from flask import Flask, request, render_template
import os
import threading

app = Flask(__name__)

PROGRESS_FILE = "progress.txt"

def update_progress(p):
    with open(PROGRESS_FILE, "w") as f:
        f.write(str(p))

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

PROCESS_RUNNING = False   # prevents double runs

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    global PROCESS_RUNNING

    if PROCESS_RUNNING:
        return "Processing already running"

    file = request.files["video"]

    if file.filename == "":
        return "No video uploaded"

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)

    file.save(filepath)

    print("Video saved at:", filepath)

    # reset progress
    with open("progress.txt", "w") as f:
        f.write("0")

    command = f"PYTHONPATH=. /opt/anaconda3/envs/sttran_env/bin/python demo/final.py {filepath}"

    PROCESS_RUNNING = True

    def run_process():
        global PROCESS_RUNNING
        os.system(command)
        PROCESS_RUNNING = False

    threading.Thread(target=run_process).start()

    return "started"


@app.route("/progress")
def progress():

    if not os.path.exists("progress.txt"):
        return "0"

    with open("progress.txt") as f:
        return f.read()


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5050)