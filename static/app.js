const byId = (id) => document.getElementById(id);
let selected = null;
let running = false;
let managed = false;
const folderOrder = ["Perceptron", "MLP", "Data Exploration", "ANN", "CNN", "RNN"];

async function initialize() {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error("Could not load project configuration.");
  const config = await response.json();
  managed = Boolean(config.server_managed_dataset);
  byId("data-dir").value = config.data_dir || "";
  const groups = config.versions["Version 5"] || {};
  const list = byId("model-list");
  const order = [...folderOrder, ...Object.keys(groups).filter(name => !folderOrder.includes(name))];
  for (const name of order) {
    if (!groups[name]?.length) continue;
    const folder = document.createElement("details");
    folder.className = "folder";
    folder.open = true;
    const heading = document.createElement("summary");
    heading.textContent = name;
    folder.append(heading);
    for (const program of groups[name]) {
      const button = document.createElement("button");
      button.className = "model";
      button.textContent = program.label.replace(/\.py$/, "");
      button.dataset.id = program.id;
      button.onclick = () => selectModel(program);
      folder.append(button);
    }
    list.append(folder);
  }
  const first = groups["Data Exploration"]?.[0] || groups.Perceptron?.[0] || Object.values(groups).flat()[0];
  if (first) selectModel(first);
}

function selectModel(program) {
  if (running) return;
  selected = program;
  document.querySelectorAll(".model").forEach(button =>
    button.classList.toggle("active", button.dataset.id === program.id));
  byId("model-title").textContent = program.label.replace(/\.py$/, "");
  byId("model-description").textContent = program.description;
  byId("data-badge").textContent = program.needs_data ? "IMAGE DATA" : "LOGIC MODEL";
  byId("dataset-field").hidden = !program.needs_data || managed;
  byId("training-fields").hidden = !program.needs_data;
  byId("pretrained-field").hidden = program.folder !== "CNN";
  if (program.folder !== "CNN") byId("pretrained").checked = false;
  byId("epochs").value = program.epochs;
  byId("run-button").disabled = false;
  byId("run-hint").textContent = "Ready to run in the local Python environment.";
  const exploration = program.folder === "Data Exploration";
  byId("settings-panel").hidden = exploration;
  byId("results-title").textContent = exploration ? "Dataset overview" : "Run output";
  byId("results-label").textContent = exploration ? "DATASET" : "02 / RESULTS";
  if (exploration) showExploration();
  else {
    status("IDLE");
    byId("console-output").textContent = "Waiting for a model run.";
    byId("output-subtitle").textContent = "Console output and related graphs appear here.";
    byId("artifacts").replaceChildren();
  }
}

function status(text) { byId("status").textContent = text; }

async function showExploration() {
  status("SAVED DATA");
  byId("output-subtitle").textContent = "Saved class distribution and sample images.";
  byId("console-output").textContent = "Loading saved dataset information...";
  try {
    const response = await fetch("/static/exploration/info.json");
    if (!response.ok) throw new Error("Saved dataset information unavailable.");
    const info = await response.json();
    if (selected?.folder !== "Data Exploration") return;
    byId("console-output").textContent =
      "Total images: " + info.total.toLocaleString() + "\n" +
      "Negative (no crack): " + info.counts.Negative.toLocaleString() + "\n" +
      "Positive (crack): " + info.counts.Positive.toLocaleString();
    const area = byId("artifacts");
    area.replaceChildren();
    for (const [file, title] of [["class_counts.png", "Class distribution"],
                                  ["sample_images.png", "Sample images"]]) {
      const card = document.createElement("div");
      card.className = "artifact-card";
      const image = document.createElement("img");
      image.src = "/static/exploration/" + file;
      image.alt = title;
      const caption = document.createElement("div");
      caption.textContent = title;
      card.append(image, caption);
      area.append(card);
    }
  } catch (error) {
    if (selected?.folder === "Data Exploration") {
      status("ERROR");
      byId("console-output").textContent = String(error);
    }
  }
}

function showGraphs(id, names) {
  const area = byId("artifacts");
  area.replaceChildren();
  for (const name of names) {
    const card = document.createElement("div");
    card.className = "artifact-card";
    const image = document.createElement("img");
    image.alt = name.replaceAll("_", " ");
    image.src = "/api/artifact?id=" + encodeURIComponent(id) + "&name=" + encodeURIComponent(name);
    const caption = document.createElement("div");
    caption.textContent = image.alt.replace(/\.png$/, "");
    card.append(image, caption);
    area.append(card);
  }
}

async function poll(id) {
  try {
    const response = await fetch("/api/job?id=" + encodeURIComponent(id));
    if (!response.ok) throw new Error("Run status unavailable.");
    const job = await response.json();
    byId("console-output").textContent = job.output || "";
    byId("console-output").scrollTop = byId("console-output").scrollHeight;
    showGraphs(id, job.images || []);
    if (job.status === "running") {
      status("RUNNING");
      window.setTimeout(() => poll(id), 1200);
      return;
    }
    status(job.status === "completed" ? "COMPLETED" : "ERROR");
    byId("run-hint").textContent = job.status === "completed" ? "Run complete." : "See output for the error.";
  } catch (error) {
    status("CONNECTION LOST");
    byId("console-output").textContent += "\n" + error;
  }
  running = false;
  byId("run-button").disabled = false;
}

async function run() {
  if (!selected || running) return;
  running = true;
  byId("run-button").disabled = true;
  byId("console-output").textContent = "Starting model...";
  byId("artifacts").replaceChildren();
  byId("output-subtitle").textContent = selected.folder + " / " + selected.label;
  status("STARTING");
  try {
    const response = await fetch("/api/run", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        program: selected.id, data_dir: byId("data-dir").value.trim(),
        epochs: Number(byId("epochs").value || selected.epochs),
        max_per_class: Number(byId("max-per-class").value || 1000),
        batch_size: Number(byId("batch-size").value || 32),
        pretrained: byId("pretrained").checked
      })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not start model.");
    poll(result.id);
  } catch (error) {
    byId("console-output").textContent = String(error);
    status("ERROR");
    running = false;
    byId("run-button").disabled = false;
  }
}

byId("run-button").onclick = run;
initialize().catch(error => {
  status("ERROR");
  byId("console-output").textContent = String(error);
});
