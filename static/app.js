const versionOrder = ["Version 1", "Version 2", "Version 3", "Version 4", "Version 5"];
const folderOrder = ["Perceptron", "MLP", "Data Exploration", "ANN", "CNN", "RNN", "Transformer"];
let versions = {};
let selectedProgram = null;
let sourceRequest = 0;
let serverManagedDataset = false;
const byId = (id) => document.getElementById(id);

async function initialize() {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error("Dashboard configuration could not be loaded.");
  const config = await response.json();
  byId("project-name").textContent = config.project;
  versions = config.versions;
  serverManagedDataset = Boolean(config.server_managed_dataset);
  const hosted = !["localhost", "127.0.0.1", ""].includes(window.location.hostname);
  byId("deployment-badge").textContent = hosted ? "PUBLIC DEMO" : "LOCAL WORKSPACE";
  byId("location-note").textContent = hosted ? "Runs on the hosted server" : "Runs on this computer";
  if (config.data_dir) byId("data-dir").value = config.data_dir;
  renderProgramTree();
  const first = versions["Version 5"]?.Transformer?.[0] || versions["Version 4"]?.Perceptron?.[0] || versions["Version 1"]?.Perceptron?.[0];
  if (first) selectProgram(first);
}

function appendProgramButton(items, program) {
  const button = document.createElement("button");
  button.className = "program-item";
  button.textContent = program.label;
  button.dataset.id = program.id;
  button.onclick = () => selectProgram(program);
  items.appendChild(button);
}

function renderProgramTree() {
  const tree = byId("program-tree");
  tree.replaceChildren();
  const versionNames = versionOrder.concat(Object.keys(versions).filter((name) => !versionOrder.includes(name)));
  versionNames.forEach((versionName) => {
    const groups = versions[versionName];
    if (!groups) return;
    const versionGroup = document.createElement("section");
    versionGroup.className = "tree-group";
    const versionToggle = document.createElement("button");
    versionToggle.className = "group-toggle";
    const versionArrow = document.createElement("span");
    versionArrow.className = "chevron";
    versionArrow.textContent = "⌄";
    const versionLabel = document.createElement("span");
    versionLabel.textContent = versionName;
    versionToggle.append(versionArrow, versionLabel);
    versionToggle.onclick = () => versionGroup.classList.toggle("collapsed");
    const versionItems = document.createElement("div");
    versionItems.className = "tree-items";
    const folderNames = folderOrder.concat(Object.keys(groups).filter((name) => !folderOrder.includes(name)));
    folderNames.forEach((folderName) => {
      const programs = groups[folderName];
      if (!programs?.length) return;
      const folderGroup = document.createElement("section");
      folderGroup.className = "tree-group nested-group";
      const folderToggle = document.createElement("button");
      folderToggle.className = "group-toggle";
      const folderArrow = document.createElement("span");
      folderArrow.className = "chevron";
      folderArrow.textContent = "⌄";
      const folderLabel = document.createElement("span");
      folderLabel.textContent = folderName;
      folderToggle.append(folderArrow, folderLabel);
      folderToggle.onclick = () => folderGroup.classList.toggle("collapsed");
      const folderItems = document.createElement("div");
      folderItems.className = "tree-items";
      programs.forEach((program) => {
        appendProgramButton(folderItems, {...program, version: versionName, folder: folderName});
      });
      folderGroup.append(folderToggle, folderItems);
      versionItems.appendChild(folderGroup);
    });
    versionGroup.append(versionToggle, versionItems);
    tree.appendChild(versionGroup);
  });
}

function selectProgram(program) {
  selectedProgram = program;
  const requestNumber = ++sourceRequest;
  document.querySelectorAll(".program-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.id === program.id);
  });
  const path = [program.version, program.folder, program.label].join(" / ");
  byId("breadcrumb").textContent = path;
  byId("program-eyebrow").textContent = `${program.version.toUpperCase()} • ${program.folder.toUpperCase()}`;
  byId("program-title").textContent = program.label.replace(".py", "");
  byId("program-description").textContent = program.description;
  byId("data-requirement").textContent = program.needs_data ? "DATASET REQUIRED" : "DATA NOT REQUIRED";
  byId("data-requirement").classList.toggle("required", program.needs_data);
  byId("data-dir").disabled = !program.needs_data || serverManagedDataset;
  byId("data-dir").placeholder = serverManagedDataset ? "Loaded automatically on the hosted server" : "Folder containing Negative and Positive";
  document.querySelector(".path-hint").textContent = serverManagedDataset
    ? "The public dataset downloads on the first image-model run."
    : "Select the folder that directly contains both class folders.";
  byId("epochs").value = program.epochs;
  document.querySelector(".field-label").hidden = !program.needs_data;
  document.querySelector(".path-row").hidden = !program.needs_data;
  document.querySelector(".setting-grid").hidden = !program.needs_data;
  const isCNN = program.folder === "CNN";
  document.querySelector(".check-setting").hidden = !isCNN;
  if (!isCNN) byId("pretrained").checked = false;
  if (program.needs_data) {
    byId("settings-description").textContent = program.folder === "Data Exploration"
      ? "Choose the dataset folder; exploration will make class-count and sample-image plots."
      : "Set the sample size and training options for this model.";
  } else {
    byId("settings-description").textContent = "This logic-gate or XOR example runs without the crack dataset.";
  }
  byId("run-hint").textContent = program.needs_data
    ? (serverManagedDataset ? "The dataset downloads automatically on first use; that run may take longer." : "Dataset folder must directly contain Negative and Positive folders.")
    : "No dataset required for this example.";
  byId("source-code").textContent = "Loading source code...";
  byId("source-path").textContent = path.replaceAll(" / ", "/");
  fetch("/api/source?id=" + encodeURIComponent(program.id))
    .then((response) => response.json())
    .then((source) => {
      if (requestNumber !== sourceRequest) return;
      if (!source.code) throw new Error(source.error || "Source code unavailable.");
      byId("source-code").textContent = source.code;
      byId("source-path").textContent = source.path;
    })
    .catch((error) => {
      if (requestNumber !== sourceRequest) return;
      byId("source-code").textContent = "Could not load source: " + error;
    });
}

function setStatus(state, label) {
  byId("status-pill").className = "status-pill " + state;
  byId("status-text").textContent = label;
}

function showArtifacts(jobId, names) {
  const area = byId("artifacts");
  area.replaceChildren();
  names.forEach((name) => {
    const card = document.createElement("div");
    card.className = "artifact-card";
    const image = document.createElement("img");
    image.alt = name;
    image.src = "/api/artifact?id=" + encodeURIComponent(jobId)
      + "&name=" + encodeURIComponent(name) + "&t=" + Date.now();
    const caption = document.createElement("div");
    caption.textContent = name.replaceAll("_", " ").replace(".png", "");
    card.append(image, caption);
    area.appendChild(card);
  });
}

async function pollJob(jobId) {
  try {
    const response = await fetch("/api/job?id=" + encodeURIComponent(jobId));
    const job = await response.json();
    byId("console-output").textContent = job.output || "";
    byId("console-output").scrollTop = byId("console-output").scrollHeight;
    showArtifacts(jobId, job.images || []);
    if (job.status === "running") {
      setStatus("running", "RUNNING");
      window.setTimeout(() => pollJob(jobId), 900);
      return;
    }
    byId("run-button").disabled = false;
    if (job.status === "completed") {
      setStatus("done", "COMPLETED");
      byId("run-hint").textContent = "Finished. Program output and graphs are shown below.";
    } else {
      setStatus("error", "ERROR");
      byId("run-hint").textContent = "Program stopped with exit code " + job.returncode + ".";
    }
  } catch (error) {
    byId("run-button").disabled = false;
    setStatus("error", "CONNECTION LOST");
    byId("console-output").textContent += "\nDashboard connection error: " + error;
  }
}

async function runSelectedProgram() {
  if (!selectedProgram) return;
  const payload = {
    program: selectedProgram.id,
    data_dir: byId("data-dir").value.trim(),
    epochs: Number(byId("epochs").value || selectedProgram.epochs),
    max_per_class: Number(byId("max-per-class").value || 1000),
    batch_size: Number(byId("batch-size").value || 32),
    pretrained: byId("pretrained").checked,
  };
  byId("run-button").disabled = true;
  byId("console-output").textContent = "Starting program...\n";
  byId("artifacts").replaceChildren();
  byId("output-subtitle").textContent = [selectedProgram.version, selectedProgram.folder, selectedProgram.label].join(" / ");
  setStatus("running", "STARTING");
  byId("run-hint").textContent = "Program is running. Logs and graphs will update here.";
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not start program.");
    pollJob(result.id);
  } catch (error) {
    byId("run-button").disabled = false;
    setStatus("error", "ERROR");
    byId("console-output").textContent = String(error);
    byId("run-hint").textContent = "Check the dataset folder or the required Python packages.";
  }
}

byId("run-button").addEventListener("click", runSelectedProgram);
byId("copy-source").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(byId("source-code").textContent);
    byId("copy-source").textContent = "Copied";
    window.setTimeout(() => { byId("copy-source").textContent = "Copy code"; }, 1200);
  } catch (_error) {
    byId("copy-source").textContent = "Select code to copy";
    window.setTimeout(() => { byId("copy-source").textContent = "Copy code"; }, 1600);
  }
});
initialize().catch((error) => {
  setStatus("error", "DASHBOARD ERROR");
  byId("console-output").textContent = "Could not load project files: " + error;
});
